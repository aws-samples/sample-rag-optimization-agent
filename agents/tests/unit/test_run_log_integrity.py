"""Unit tests that the run log survives both hosts saving the same session.

The AgentCore agent and the Fargate task both write pipeline_state.json. A save
merges the run log instead of overwriting it, a reload keeps entries that exist only
in memory, and a Fargate task that has stopped is released so the agent saves again.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest

from ds_agent import mcp_server
from ds_agent.context import Context, merge_logs
from ds_agent.session_manager import SessionManager
from ds_agent.session_store import (
    HEARTBEAT_STALE_THRESHOLD_SEC,
    release_stopped_fargate_task,
    task_needs_release,
)

SID = "log-session"
BUCKET = "amzn-s3-demo-bucket"
STATE_KEY = f"sessions/{SID}/pipeline_state.json"
TASK_ARN = "arn:aws:ecs:us-east-1:000000000000:task/c/old"


class _NoSuchKey(Exception):
    """An absent-object S3 error, shaped like botocore's."""

    def __init__(self) -> None:
        super().__init__("not found")
        self.response = {"Error": {"Code": "NoSuchKey"}}


class FakeAws:
    """In-memory S3 plus a settable ECS task status, behind one boto3 session."""

    def __init__(self) -> None:
        self.objects: Dict[str, bytes] = {}
        self.fail_reads = False
        self.ecs_tasks: List[Dict[str, Any]] = []

    # S3
    def put_object(self, Bucket, Key, Body, **_):  # noqa: N803 - boto3 casing
        self.objects[Key] = Body.encode() if isinstance(Body, str) else Body

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        if self.fail_reads:
            raise RuntimeError("S3 is down")
        if Key not in self.objects:
            raise _NoSuchKey()
        data = self.objects[Key]
        return {"Body": type("Body", (), {"read": lambda self: data})()}

    # ECS
    def describe_tasks(self, cluster, tasks):
        return {"tasks": self.ecs_tasks}

    def saved(self) -> Dict[str, Any]:
        return json.loads(self.objects[STATE_KEY])


@pytest.fixture
def aws(monkeypatch):
    """Point every boto3 client the state code builds at one in-memory fake."""
    fake = FakeAws()
    session = type("Session", (), {"client": lambda self, *_a, **_k: fake})()
    monkeypatch.setattr("ds_agent.utils.aws.get_boto3_session", lambda: session)
    monkeypatch.setenv("DS_S3_BUCKET", BUCKET)
    return fake


def _ctx(tmp_path, name: str = "host") -> Context:
    return Context(
        data_source="s3://amzn-s3-demo-bucket/docs",
        ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
        project_dir=str(tmp_path / name),
        session_id=SID,
    )


def _ts(age_seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()


def _actions(log: List[Dict[str, Any]]) -> List[str]:
    return [e["action"] for e in log]


class TestMergeLogs:
    def test_entries_from_two_logs_come_back_once_in_time_order(self):
        a = [
            {
                "ts": "2026-10-05T13:00:00-04:00",
                "phase": "p",
                "action": "a",
                "detail": "",
            }
        ]
        b = [
            {
                "ts": "2026-10-05T16:59:00+00:00",
                "phase": "p",
                "action": "b",
                "detail": "",
            },
            a[0],
        ]
        # 13:00 at -04:00 is 17:00 UTC, so "b" comes first in real time.
        assert _actions(merge_logs(a, b)) == ["b", "a"]

    def test_naive_and_missing_timestamps_do_not_break_the_sort(self):
        log = [
            {
                "ts": "2026-10-05T12:00:00",
                "phase": "p",
                "action": "naive",
                "detail": "",
            },
            {"phase": "p", "action": "no_ts", "detail": ""},
        ]
        assert _actions(merge_logs(log)) == ["no_ts", "naive"]


class TestSaveMergesTheLog:
    def test_two_hosts_saving_keep_each_others_entries(self, aws, tmp_path):
        agentcore = _ctx(tmp_path, "agentcore")
        agentcore.append_log("optimization", "phase_start")
        agentcore.save_state()
        fargate = _ctx(tmp_path, "fargate")
        fargate.adopt_saved_state(aws.saved())
        fargate.append_log("optimization", "fargate_started")
        fargate.save_state()
        agentcore.append_log("optimization", "phase_refused")
        agentcore.save_state()  # its own copy lacks fargate_started
        assert _actions(aws.saved()["log"]) == [
            "phase_start",
            "fargate_started",
            "phase_refused",
        ]

    def test_repeated_saves_add_no_duplicates(self, aws, tmp_path):
        ctx = _ctx(tmp_path)
        ctx.append_log("optimization", "phase_start")
        for _ in range(3):
            ctx.save_state()
        assert len(aws.saved()["log"]) == 1

    def test_a_fresh_project_directory_saves(self, aws, tmp_path):
        ctx = _ctx(tmp_path, "never-saved")
        ctx.append_log("optimization", "fargate_started")
        ctx.save_state()
        assert _actions(aws.saved()["log"]) == ["fargate_started"]

    def test_a_failed_s3_read_still_writes(self, aws, tmp_path):
        ctx = _ctx(tmp_path)
        ctx.append_log("optimization", "phase_start")
        aws.fail_reads = True
        ctx.save_state()
        assert _actions(aws.saved()["log"]) == ["phase_start"]

    def test_merge_off_replaces_the_log(self, aws, tmp_path):
        ctx = _ctx(tmp_path)
        ctx.append_log("initialization", "phase_start")
        ctx.save_state()
        ctx.log = [
            {"ts": _ts(0), "phase": "reporting", "action": "phase_start", "detail": ""}
        ]
        ctx.save_state(merge_log=False)
        assert [e["phase"] for e in aws.saved()["log"]] == ["reporting"]

    def test_saving_while_another_thread_appends_loses_no_entry(self, aws, tmp_path):
        ctx = _ctx(tmp_path)
        stop = threading.Event()

        def heartbeat() -> None:
            while not stop.is_set():
                ctx.save_state()

        saver = threading.Thread(target=heartbeat)
        saver.start()
        for i in range(50):
            ctx.append_log("optimization", "experiment_complete", str(i))
        stop.set()
        saver.join()
        ctx.save_state()
        assert len(aws.saved()["log"]) == 50

    def test_append_log_returns_the_entry_timestamp(self, tmp_path):
        ctx = _ctx(tmp_path)
        ts = ctx.append_log("optimization", "phase_start")
        assert ctx.log[-1]["ts"] == ts


class TestAdoptSavedState:
    def test_entries_only_in_memory_survive_a_reload(self, aws, tmp_path):
        ctx = _ctx(tmp_path)
        ctx.append_log("optimization", "phase_refused", "only here")
        saved = {
            "log": [
                {
                    "ts": _ts(10),
                    "phase": "optimization",
                    "action": "phase_complete",
                    "detail": "",
                }
            ]
        }
        ctx.adopt_saved_state(saved)
        assert sorted(_actions(ctx.log)) == ["phase_complete", "phase_refused"]


def _tracked(tmp_path, **fields: Any) -> Context:
    ctx = _ctx(tmp_path)
    ctx.fargate_task_arn = TASK_ARN
    ctx.fargate_cluster_arn = "arn:aws:ecs:us-east-1:000000000000:cluster/c"
    ctx.running_phase = "optimization"
    for name, value in fields.items():
        setattr(ctx, name, value)
    return ctx


def _launched(age_seconds: float) -> List[Dict[str, Any]]:
    return [
        {
            "ts": _ts(age_seconds),
            "phase": "optimization",
            "action": "fargate_launched",
            "detail": TASK_ARN,
        }
    ]


class TestReleaseStoppedTask:
    def test_a_killed_task_is_released_without_a_log_entry(self, aws, tmp_path):
        # The task died before it could clear itself: its saved state still names it.
        aws.objects[STATE_KEY] = json.dumps(
            {"fargate_task_arn": TASK_ARN, "running_phase": "optimization", "log": []}
        ).encode()
        ctx = _tracked(tmp_path)
        error = release_stopped_fargate_task(ctx, "exit 137")
        assert ctx.fargate_task_arn == ""
        assert ctx.running_phase == ""
        assert error == "[optimization/fargate] exit 137"
        saved = aws.saved()
        assert saved["fargate_task_arn"] == ""
        assert not any(e["action"] == "phase_error" for e in saved["log"])

    def test_a_task_that_cleared_itself_is_adopted_without_a_save(self, aws, tmp_path):
        aws.objects[STATE_KEY] = json.dumps(
            {"fargate_task_arn": "", "last_error": "", "log": []}
        ).encode()
        before = dict(aws.objects)
        ctx = _tracked(tmp_path)
        assert release_stopped_fargate_task(ctx, "task stopped") == ""
        assert ctx.fargate_task_arn == ""
        assert aws.objects == before  # nothing written

    def test_a_newer_task_in_the_saved_state_is_left_alone(self, aws, tmp_path):
        newer = "arn:aws:ecs:us-east-1:000000000000:task/c/new"
        aws.objects[STATE_KEY] = json.dumps(
            {"fargate_task_arn": newer, "log": []}
        ).encode()
        ctx = _tracked(tmp_path)
        assert release_stopped_fargate_task(ctx, "task stopped") is None
        assert ctx.fargate_task_arn == newer

    def test_an_unreadable_saved_state_changes_nothing(self, aws, tmp_path):
        aws.fail_reads = True
        ctx = _tracked(tmp_path)
        assert release_stopped_fargate_task(ctx, "task stopped") is None
        assert ctx.fargate_task_arn == TASK_ARN

    def test_a_task_ecs_just_cannot_find_yet_is_not_released(self, tmp_path):
        ctx = _tracked(tmp_path, log=_launched(5))
        assert not task_needs_release(ctx, "not_found")

    def test_a_long_forgotten_task_is_released(self, tmp_path):
        ctx = _tracked(tmp_path, log=_launched(HEARTBEAT_STALE_THRESHOLD_SEC + 60))
        assert task_needs_release(ctx, "not_found")

    def test_a_running_or_unknowable_task_is_never_released(self, tmp_path):
        ctx = _tracked(tmp_path, log=_launched(10_000))
        assert not task_needs_release(ctx, "running")
        assert not task_needs_release(ctx, None)


class TestStatusReleasesAFailedTask:
    """/status releases a task that stopped badly or that ECS has forgotten."""

    def _status(self, aws, tmp_path, monkeypatch, fargate_status, saved=None, log=None):
        aws.objects[STATE_KEY] = json.dumps(
            saved
            or {
                "fargate_task_arn": TASK_ARN,
                "running_phase": "optimization",
                "log": [],
            }
        ).encode()
        manager = SessionManager()
        monkeypatch.setattr(
            manager, "_get_fargate_task_status", lambda _ctx: fargate_status
        )
        monkeypatch.setattr(manager, "_cost_summary", lambda _sid: None)
        ctx = _tracked(tmp_path, log=log or [])
        return manager._build_status_from_context(ctx, SID), ctx

    def test_exit_one_reports_failed_and_clears_the_task(
        self, aws, tmp_path, monkeypatch
    ):
        status, ctx = self._status(
            aws,
            tmp_path,
            monkeypatch,
            {
                "state": "STOPPED",
                "exit_code": 1,
                "reason": "Essential container exited",
            },
        )
        assert status["status"] == "failed"
        assert "Essential container exited" in status["error"]
        assert ctx.fargate_task_arn == ""

    def test_a_long_forgotten_task_is_released(self, aws, tmp_path, monkeypatch):
        status, ctx = self._status(
            aws,
            tmp_path,
            monkeypatch,
            {"state": "UNKNOWN", "reason": "Task not found in ECS"},
            log=_launched(HEARTBEAT_STALE_THRESHOLD_SEC + 60),
        )
        assert status["status"] == "failed"
        assert ctx.fargate_task_arn == ""

    def test_a_just_launched_task_ecs_cannot_find_yet_is_kept(
        self, aws, tmp_path, monkeypatch
    ):
        status, ctx = self._status(
            aws,
            tmp_path,
            monkeypatch,
            {"state": "UNKNOWN", "reason": "Task not found in ECS"},
            log=_launched(5),
        )
        assert status["status"] != "failed"
        assert ctx.fargate_task_arn == TASK_ARN

    def test_a_forgotten_task_with_a_fresh_heartbeat_is_kept(
        self, aws, tmp_path, monkeypatch
    ):
        saved = {
            "fargate_task_arn": TASK_ARN,
            "running_phase": "optimization",
            "heartbeat_ts": _ts(10),
            "log": [],
        }
        _status, ctx = self._status(
            aws,
            tmp_path,
            monkeypatch,
            {"state": "UNKNOWN", "reason": "Task not found in ECS"},
            saved=saved,
            log=_launched(HEARTBEAT_STALE_THRESHOLD_SEC + 60),
        )
        assert ctx.fargate_task_arn == TASK_ARN


class TestChatAndTheFargateTask:
    def _wire(self, monkeypatch, ctx: Context) -> List[str]:
        saves: List[str] = []
        monkeypatch.setattr(
            mcp_server.session_manager, "get_or_create", lambda _sid: (ctx, None)
        )
        monkeypatch.setattr(mcp_server.session_manager, "save_session", saves.append)
        monkeypatch.setattr(mcp_server.job_runner, "is_running", lambda _sid: False)
        monkeypatch.setattr(mcp_server, "_handle_slash_command", lambda *_a: "ok")
        return saves

    def test_no_save_while_a_fargate_task_is_running(self, aws, tmp_path, monkeypatch):
        aws.ecs_tasks = [{"lastStatus": "RUNNING"}]
        ctx = _tracked(tmp_path)
        saves = self._wire(monkeypatch, ctx)
        mcp_server.chat("/status", SID)
        assert saves == []
        assert ctx.fargate_task_arn == TASK_ARN

    def test_a_stopped_task_is_released_before_the_message_applies(
        self, aws, tmp_path, monkeypatch
    ):
        aws.ecs_tasks = [{"lastStatus": "STOPPED"}]
        aws.objects[STATE_KEY] = json.dumps(
            {"fargate_task_arn": TASK_ARN, "max_experiments": 5, "log": []}
        ).encode()
        ctx = _tracked(tmp_path)
        seen: Dict[str, Any] = {}

        def apply_config(message, session_id, c):
            seen["arn_when_applied"] = c.fargate_task_arn
            c.max_experiments = 10  # what /config would do
            return "ok"

        saves = self._wire(monkeypatch, ctx)
        monkeypatch.setattr(mcp_server, "_handle_slash_command", apply_config)
        mcp_server.chat("/config max_experiments=10", SID)
        assert seen["arn_when_applied"] == ""  # released first
        assert ctx.max_experiments == 10  # the user's change is kept
        assert saves == [SID]


class TestFargateFailureClosesThePhase:
    """A failed Fargate task ends its phase with phase_error and keeps its entries."""

    def _run(self, aws, monkeypatch, saved: Dict[str, Any]) -> int:
        import shutil

        from shared import optimize_cli

        # The task saves under a fixed /tmp directory; each real task starts with an
        # empty one, so clear what an earlier test left there.
        shutil.rmtree(f"/tmp/ds-agent-{SID[:12]}", ignore_errors=True)
        aws.objects[STATE_KEY] = json.dumps(saved).encode()
        monkeypatch.setattr(
            "sys.argv",
            ["optimize_cli", "--session-id", SID, "--s3-bucket", BUCKET],
        )
        monkeypatch.setattr(
            optimize_cli,
            "_load_state_from_s3",
            lambda *_a: json.loads(aws.objects[STATE_KEY]),
        )
        monkeypatch.setattr(
            optimize_cli,
            "_save_state_to_s3",
            lambda data, *_a: aws.put_object(BUCKET, STATE_KEY, json.dumps(data)),
        )
        monkeypatch.setattr(optimize_cli, "_write_error_to_s3", lambda *_a: None)
        monkeypatch.setenv("DS_METRICS_ENABLED", "false")
        return optimize_cli.main()

    def test_the_failure_is_logged_and_the_run_cleared(self, aws, monkeypatch):
        launched = _launched(30)
        # No split_results, so the task fails after it has loaded the state.
        code = self._run(
            aws,
            monkeypatch,
            {"fargate_task_arn": TASK_ARN, "running_phase": "", "log": launched},
        )
        saved = aws.saved()
        assert code == 1
        assert _actions(saved["log"]) == [
            "fargate_launched",
            "fargate_started",
            "phase_error",
        ]
        assert saved["running_phase"] == ""
        assert saved["fargate_task_arn"] == ""
        assert saved["last_error"].startswith("[optimization/fargate] No split_results")

    def test_an_old_error_is_cleared_when_the_task_starts(self, aws, monkeypatch):
        self._run(
            aws,
            monkeypatch,
            {
                "fargate_task_arn": TASK_ARN,
                "last_error": "old failure",
                "heartbeat_progress_ts": _ts(10_000),
                "log": [],
            },
        )
        saved = aws.saved()
        assert "old failure" not in saved["last_error"]
        # The task's start restarts the progress clock, so a cold run whose counters
        # last moved before a long materialization does not read as stalled.
        assert saved["heartbeat_progress_ts"] > _ts(60)


class TestResumeReplacesTheLog:
    def test_resume_of_a_foreign_session_is_refused_and_saves_nothing(
        self, aws, tmp_path, monkeypatch
    ):
        # Spec 22 (F-2d): /resume is own-session only. A foreign target is refused and no
        # state is read or written — the former cross-session log replacement is gone.
        ctx = _ctx(tmp_path)
        ctx.append_log("initialization", "phase_start", "this session")
        ctx.save_state()
        target_log = [
            {
                "ts": _ts(100),
                "phase": "optimization",
                "action": "phase_complete",
                "detail": "target",
            }
        ]
        aws.objects["sessions/target-session/pipeline_state.json"] = json.dumps(
            {"phase_summaries": {}, "log": target_log}
        ).encode()
        monkeypatch.setattr(
            mcp_server.session_manager, "get_or_create", lambda _sid: (ctx, None)
        )
        out = mcp_server._resume_session("target-session", SID)
        assert "only /resume your own" in out
        # This session's own saved log is untouched; the target's log was not adopted.
        assert [e["detail"] for e in aws.saved()["log"]] == ["this session"]


def test_a_phase_command_releases_a_stopped_task_before_its_gates(aws, tmp_path):
    from ds_agent.tools.orchestrator_tools import OrchestratorTools

    aws.ecs_tasks = [{"lastStatus": "STOPPED"}]
    aws.objects[STATE_KEY] = json.dumps(
        {"fargate_task_arn": TASK_ARN, "running_phase": "optimization", "log": []}
    ).encode()
    ctx = _tracked(tmp_path)
    ctx.data_source = ""  # the configuration gate refuses, after the release
    tools = OrchestratorTools(factory=type("Factory", (), {"ctx": ctx})())
    result = tools._run_and_record("optimization")
    assert "error" in result
    assert ctx.fargate_task_arn == ""
