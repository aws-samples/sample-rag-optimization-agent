"""Unit tests for the defects found in the response-time-tracking code review."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import pytest

from ds_agent import mcp_server
from ds_agent.context import Context
from ds_agent.session_manager import SessionManager

SID = "review-session"
STATE_KEY = f"sessions/{SID}/pipeline_state.json"
TASK_ARN = "arn:aws:ecs:us-east-1:000000000000:task/c/old"


class _NoSuchKey(Exception):
    def __init__(self) -> None:
        super().__init__("not found")
        self.response = {"Error": {"Code": "NoSuchKey"}}


class FakeAws:
    def __init__(self) -> None:
        self.objects: Dict[str, bytes] = {}
        self.ecs_tasks: List[Dict[str, Any]] = []

    def put_object(self, Bucket, Key, Body, **_):  # noqa: N803 - boto3 casing
        self.objects[Key] = Body.encode() if isinstance(Body, str) else Body

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        if Key not in self.objects:
            raise _NoSuchKey()
        data = self.objects[Key]
        return {"Body": type("Body", (), {"read": lambda self: data})()}

    def describe_tasks(self, cluster, tasks):
        return {"tasks": self.ecs_tasks}

    def saved(self) -> Dict[str, Any]:
        return json.loads(self.objects[STATE_KEY])


@pytest.fixture
def aws(monkeypatch):
    fake = FakeAws()
    session = type("Session", (), {"client": lambda self, *_a, **_k: fake})()
    monkeypatch.setattr("ds_agent.utils.aws.get_boto3_session", lambda: session)
    monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-bucket")
    return fake


def _tracked(tmp_path) -> Context:
    ctx = Context(
        data_source="s3://amzn-s3-demo-bucket/d",
        ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
        project_dir=str(tmp_path),
        session_id=SID,
    )
    ctx.fargate_task_arn = TASK_ARN
    ctx.fargate_cluster_arn = "arn:aws:ecs:us-east-1:000000000000:cluster/c"
    ctx.running_phase = "optimization"
    return ctx


def test_status_through_chat_reports_a_failed_task(aws, tmp_path, monkeypatch):
    """A killed sweep must read failed on /status, not idle."""
    aws.ecs_tasks = [
        {
            "lastStatus": "STOPPED",
            "containers": [{"exitCode": 137, "reason": "OutOfMemoryError"}],
        }
    ]
    aws.objects[STATE_KEY] = json.dumps(
        {"fargate_task_arn": TASK_ARN, "running_phase": "optimization", "log": []}
    ).encode()
    ctx = _tracked(tmp_path)
    monkeypatch.setitem(mcp_server.session_manager._sessions, SID, (ctx, None))
    monkeypatch.setattr(mcp_server.job_runner, "is_running", lambda _sid: False)
    monkeypatch.setattr(mcp_server.session_manager, "_cost_summary", lambda _sid: None)
    status = json.loads(mcp_server.chat("/status", SID))
    assert status["status"] == "failed"
    assert "OutOfMemoryError" in status["error"]
    assert ctx.fargate_task_arn == ""


def test_the_exit_zero_reconcile_leaves_a_newer_task_alone(aws, tmp_path):
    newer = "arn:aws:ecs:us-east-1:000000000000:task/c/new"
    aws.objects[STATE_KEY] = json.dumps(
        {"fargate_task_arn": newer, "running_phase": "optimization", "log": []}
    ).encode()
    ctx = _tracked(tmp_path)
    before = dict(aws.objects)
    SessionManager()._reconcile_fargate_completion(
        ctx, {"state": "STOPPED", "exit_code": 0}
    )
    assert ctx.fargate_task_arn == newer
    assert aws.objects == before  # nothing overwritten


def test_each_experiment_and_dspy_run_starts_a_progress_mark(monkeypatch):
    from shared import optimization_orchestrator as module

    marks: List[str] = []
    inst = module.OptimizationOrchestrator.__new__(module.OptimizationOrchestrator)
    inst.ctx = type("Ctx", (), {"mark_progress": lambda self: marks.append("mark")})()
    inst.logger = logging.getLogger("test.review")
    inst.config = None
    inst.session_id = "s"
    inst.factory = None

    def stop(*_a, **_k):
        raise RuntimeError("stop here")

    monkeypatch.setattr(module, "MaterializationOrchestrator", stop)
    with pytest.raises(RuntimeError):
        inst._retrigger_dspy("KB1", "mid-sweep")
    assert marks == ["mark"]

    import threading

    inst._experiment_lock = threading.Lock()
    inst.experiment_history = []
    monkeypatch.setattr("subprocess.run", stop)
    monkeypatch.setattr(
        module, "subprocess", type("S", (), {"run": stop}), raising=False
    )
    try:
        inst._run_experiment(
            module.ExperimentConfig(generator_model="claude-sonnet-v4.5"), "r"
        )
    except Exception:  # pylint: disable=broad-exception-caught
        pass  # stopped after the mark; the experiment itself is not under test
    assert marks == ["mark", "mark"]


def test_a_reused_knowledge_base_is_not_a_node_that_ran():
    from shared.materialization_orchestrator import MaterializationOrchestrator
    from shared.models import ExperimentConfig
    from shared.observability import Observability

    inst = MaterializationOrchestrator.__new__(MaterializationOrchestrator)
    inst.logger = logging.getLogger("test.review")
    inst.experiment_id = None
    inst.stage_outcomes = []
    inst.observability = Observability("s")
    inst._ingest_kb_node = lambda **_k: {"kb_id": "KB1", "reused": True}
    inst._execute_experiment_node = lambda **_k: {
        "training_answers": [],
        "validation_answers": [],
    }
    inst._compute_evaluation_node = lambda **_k: {"evaluation_scores": {}}
    inst.run(
        experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
        split_results={},
        phase_key="materialize_3",
        skip_ingestion=True,
        kb_id="KB1",
    )
    (record,) = [r for r in inst.observability.rollup()["records"] if r.get("metric")]
    assert "kb_creation" not in record["properties"]["node_durations"]


def test_the_older_of_two_open_spans_is_the_one_interrupted():
    from ds_agent.tools.results_tools import build_durations

    def e(ts, phase, action, detail=""):
        return {"ts": ts, "phase": phase, "action": action, "detail": detail}

    dispatched = json.dumps({"continues_in": "optimization"})
    # /optimize started first on one host; a /materialize span started later on
    # another and is handed to Fargate while the optimization span is still open.
    log = [
        e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        e("2026-10-05T11:00:00+00:00", "materialization", "phase_start"),
        e(
            "2026-10-05T11:00:05+00:00",
            "materialization",
            "phase_dispatched",
            dispatched,
        ),
        e("2026-10-05T12:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert [(s["phase"], s["closed_by"], s["seconds"]) for s in d["spans"]] == [
        ("optimization", "interrupted", 3600.0),
        ("materialization", "phase_complete", 3600.0),
    ]


def test_the_fargate_task_waits_for_its_heartbeat_before_the_final_save(
    aws, monkeypatch
):
    import shutil

    from shared import optimize_cli

    shutil.rmtree(f"/tmp/ds-agent-{SID[:12]}", ignore_errors=True)
    aws.objects[STATE_KEY] = json.dumps(
        {
            "fargate_task_arn": TASK_ARN,
            "split_results": {"train_count": 1},
            "initial_kb_id": "KB1",
            "experiment_config": {"generator_model": "claude-sonnet-v4.5"},
            "log": [],
        }
    ).encode()
    joined: List[bool] = []

    class _Thread:
        def join(self, timeout=None):
            joined.append(True)

    class _Orchestrator:
        def __init__(self, **_kwargs):
            pass

        def run(self):
            return {"experiment_history": [], "winning_kb_id": "KB1"}

    monkeypatch.setattr(
        "sys.argv", ["optimize_cli", "--session-id", SID, "--s3-bucket", "b"]
    )
    monkeypatch.setattr(optimize_cli, "_load_state_from_s3", lambda *_a: aws.saved())
    monkeypatch.setattr(optimize_cli, "_start_heartbeat", lambda *_a: _Thread())
    monkeypatch.setattr(
        "ds_agent.agents.agent_factory.DSAgentFactory", lambda ctx: None
    )
    monkeypatch.setattr(
        "shared.optimization_orchestrator.OptimizationOrchestrator", _Orchestrator
    )
    monkeypatch.setenv("DS_METRICS_ENABLED", "false")
    assert optimize_cli.main() == 0
    assert joined == [True]
    saved = aws.saved()
    assert saved["running_phase"] == ""
    assert [e["action"] for e in saved["log"]][-1] == "phase_complete"
