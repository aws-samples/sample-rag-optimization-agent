"""Unit tests that every boundary a run crosses leaves one run-log entry.

A Fargate launch is logged as phase_dispatched, never as phase_complete; a failed
phase is logged as phase_error; /run writes a phase_start per phase and stops after
the hand-off to Fargate; the materialization subprocess is bracketed; /init writes
exactly one start and one end.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from ds_agent.context import Context
from ds_agent.tools.orchestrator_tools import OrchestratorTools

TASK_ARN = "arn:aws:ecs:us-east-1:000000000000:task/c/new"


def _ctx(tmp_path) -> Context:
    return Context(
        data_source="s3://amzn-s3-demo-bucket/docs",
        ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
        project_dir=str(tmp_path),
        session_id="boundary-session",
    )


def _tools(ctx: Context) -> OrchestratorTools:
    return OrchestratorTools(factory=type("Factory", (), {"ctx": ctx})())


def _actions(ctx: Context) -> List[str]:
    return [e["action"] for e in ctx.log]


@pytest.fixture(autouse=True)
def _no_s3(monkeypatch):
    monkeypatch.delenv("DS_S3_BUCKET", raising=False)


class TestPhaseEndEntries:
    """_execute_phase_sync writes one end entry that says what really happened."""

    def _run(self, tmp_path, result: Dict[str, Any], phase: str = "optimization"):
        ctx = _ctx(tmp_path)
        tools = _tools(ctx)
        seen: Dict[str, Any] = {}

        def dispatch(_instructions, phase="optimization"):
            seen["phase"] = phase
            return result

        tools._dispatch_optimization = dispatch
        start_ts = ctx.append_log(phase, "phase_start")
        tools._execute_phase_sync(phase, "", phase, start_ts)
        return ctx, seen, start_ts

    def test_a_fargate_hand_off_is_dispatched_not_complete(self, tmp_path):
        ctx, _, _ = self._run(
            tmp_path,
            {"status": "started", "dispatched": "optimization", "summary": "x"},
        )
        assert _actions(ctx) == ["phase_start", "phase_dispatched"]
        assert json.loads(ctx.log[-1]["detail"]) == {"continues_in": "optimization"}

    def test_an_error_result_is_phase_error(self, tmp_path):
        ctx, _, _ = self._run(tmp_path, {"error": "KB creation failed"})
        assert _actions(ctx) == ["phase_start", "phase_error"]

    def test_a_refused_result_is_paired_with_its_start(self, tmp_path):
        ctx, _, start_ts = self._run(
            tmp_path,
            {
                "error": "already running",
                "status": "refused",
                "check": "fargate_already_running",
            },
        )
        assert _actions(ctx) == ["phase_start", "phase_refused"]
        assert json.loads(ctx.log[-1]["detail"]) == {
            "check": "fargate_already_running",
            "start_ts": start_ts,
        }

    def test_a_paused_result_adds_nothing(self, tmp_path):
        ctx, _, _ = self._run(
            tmp_path, {"error": "breaker tripped", "status": "paused"}
        )
        assert _actions(ctx) == ["phase_start"]

    def test_a_finished_phase_is_complete(self, tmp_path):
        ctx, _, _ = self._run(tmp_path, {"summary": "done"})
        assert _actions(ctx) == ["phase_start", "phase_complete"]

    def test_an_exception_is_phase_error(self, tmp_path):
        ctx = _ctx(tmp_path)
        tools = _tools(ctx)

        def boom(*_a, **_k):
            raise RuntimeError("boom")

        tools._dispatch_optimization = boom
        tools._execute_phase_sync("optimization", "", "optimization")
        assert _actions(ctx) == ["phase_error"]

    def test_materialize_passes_its_own_phase_to_the_dispatch(self, tmp_path):
        _, seen, _ = self._run(tmp_path, {"summary": "done"}, phase="materialization")
        assert seen["phase"] == "materialization"


class _FakeAws:
    def __init__(self) -> None:
        self.objects: Dict[str, bytes] = {}

    def put_object(self, Bucket, Key, Body, **_):  # noqa: N803 - boto3 casing
        self.objects[Key] = Body.encode() if isinstance(Body, str) else Body

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        error = Exception("not found")
        error.response = {"Error": {"Code": "NoSuchKey"}}
        raise error

    def run_task(self, **_kwargs):
        return {"tasks": [{"taskArn": TASK_ARN}], "failures": []}


def test_the_launch_logs_under_the_dispatching_phase(tmp_path, monkeypatch):
    fake = _FakeAws()
    session = type("Session", (), {"client": lambda self, *_a, **_k: fake})()
    monkeypatch.setattr("ds_agent.utils.aws.get_boto3_session", lambda: session)
    monkeypatch.setattr(
        "ds_agent.tools.orchestrator_tools.get_boto3_session",
        lambda: session,
        raising=False,
    )
    for name, value in {
        "DS_S3_BUCKET": "amzn-s3-demo-bucket",
        "DS_OPTIMIZE_CLUSTER": "c",
        "DS_OPTIMIZE_TASK_DEF": "td",
        "DS_OPTIMIZE_SUBNETS": "subnet-1",
    }.items():
        monkeypatch.setenv(name, value)
    ctx = _ctx(tmp_path)
    result = _tools(ctx)._launch_fargate_optimization(ctx, phase="materialization")
    assert result["dispatched"] == "optimization"
    launched = [e for e in ctx.log if e["action"] == "fargate_launched"]
    assert [(e["phase"], e["detail"]) for e in launched] == [
        ("materialization", TASK_ARN)
    ]


class TestMaterializationMarkers:
    def _dispatch(self, tmp_path, monkeypatch, run):
        ctx = _ctx(tmp_path)
        ctx.experiment_config = {"generator_model": "claude-sonnet-v4.5"}
        ctx.split_results = {"train_qa_path": "s3://amzn-s3-demo-bucket/t.jsonl"}
        seen: Dict[str, Any] = {}

        def fake_run(cmd, **_kwargs):
            seen["active"] = ctx.materialization_active
            return run()

        monkeypatch.setattr("subprocess.run", fake_run)
        # The dispatch stops after the subprocess (exit 1 or a raise); not under test.
        with pytest.raises((RuntimeError, OSError)):
            _tools(ctx)._dispatch_optimization("", phase="optimization")
        return ctx, seen

    def test_the_subprocess_is_bracketed_and_the_flag_cleared(
        self, tmp_path, monkeypatch
    ):
        result = type("Done", (), {"returncode": 1, "stdout": "failed"})()
        ctx, seen = self._dispatch(tmp_path, monkeypatch, lambda: result)
        assert seen["active"] is True
        assert ctx.materialization_active is False
        assert _actions(ctx)[:2] == [
            "materialization_subprocess_start",
            "materialization_subprocess_end",
        ]
        assert ctx.log[1]["detail"] == "exit 1"

    def test_the_flag_is_cleared_when_the_subprocess_raises(
        self, tmp_path, monkeypatch
    ):
        def explode():
            raise OSError("no python")

        ctx, _ = self._dispatch(tmp_path, monkeypatch, explode)
        assert ctx.materialization_active is False
        assert ctx.log[1]["detail"] == "OSError"


class TestRunWritesStartsAndStopsAtTheHandOff:
    def test_run_stops_after_the_fargate_hand_off(self, tmp_path):
        ctx = _ctx(tmp_path)
        tools = _tools(ctx)
        calls: List[str] = []

        def phase_sync(phase, _instructions, _label, start_ts=None):
            calls.append(phase)
            assert ctx.log[-1] == {
                "ts": start_ts,
                "phase": phase,
                "action": "phase_start",
                "detail": "",
            }
            if phase == "optimization":
                return {"dispatched": "optimization", "summary": "launched"}
            return {"summary": "done"}

        tools._execute_phase_sync = phase_sync
        tools._build_extra_instructions = lambda _phase: ""
        results = tools._execute_full_pipeline_sync()
        assert calls == ["initialization", "optimization"]  # no reporting
        assert results["stopped_at"] == "optimization"
        assert "/report" in results["message"]


def test_init_writes_no_entries_of_its_own(tmp_path):
    """/init's start and end come from the dispatcher, so the orchestrator adds none."""
    from shared.initialization_orchestrator import InitializationOrchestrator

    ctx = _ctx(tmp_path)
    inst = InitializationOrchestrator.__new__(InitializationOrchestrator)
    inst.ctx = ctx
    inst.logger = __import__("logging").getLogger("test.boundary")
    inst._eda_split_exploration_node = lambda: {}
    inst._data_splitting_node = lambda _rec: {}
    inst._eda_initial_build_node = lambda _splits: {}
    inst.run()
    assert ctx.log == []
