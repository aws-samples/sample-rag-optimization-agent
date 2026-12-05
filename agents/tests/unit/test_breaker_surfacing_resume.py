"""Unit tests for group-5 breaker surfacing and resume.

Covers the fresh-dispatch reset (keeping outcomes), the in-process paused return,
the Fargate CLI's exit-0 paused path, the /status overlay (paused outranks
failed/idle/interrupted but not running/stalled, and ignores a non-dict), and the
status read reporting "unknown" when the fetch raises.
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest

from ds_agent.context import Context
from ds_agent.session_manager import SessionManager
from ds_agent.tools.orchestrator_tools import OrchestratorTools, _reset_circuit_breaker

SID = "surface-session"
STATE_KEY = f"sessions/{SID}/pipeline_state.json"
ERROR_KEY = f"sessions/{SID}/last_error.json"


class _NoSuchKey(Exception):
    def __init__(self) -> None:
        super().__init__("not found")
        self.response = {"Error": {"Code": "NoSuchKey"}}


class _Expired(Exception):
    def __init__(self) -> None:
        super().__init__("token expired")
        self.response = {"Error": {"Code": "ExpiredToken"}}


class FakeAws:
    def __init__(self) -> None:
        self.objects: Dict[str, bytes] = {}
        self.get_error: Exception | None = None

    def put_object(self, Bucket, Key, Body, **_):  # noqa: N803 - boto3 casing
        self.objects[Key] = Body.encode() if isinstance(Body, str) else Body

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        if self.get_error is not None:
            raise self.get_error
        if Key not in self.objects:
            raise _NoSuchKey()
        data = self.objects[Key]
        return {"Body": type("Body", (), {"read": lambda self: data})()}

    def saved(self) -> Dict[str, Any]:
        return json.loads(self.objects[STATE_KEY])


@pytest.fixture
def aws(monkeypatch):
    fake = FakeAws()
    session = type("Session", (), {"client": lambda self, *_a, **_k: fake})()
    monkeypatch.setattr("ds_agent.utils.aws.get_boto3_session", lambda: session)
    monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-bucket")
    return fake


def _tripped_breaker(
    reason: str = "An AWS quota that cannot be raised was hit.",
) -> dict:
    return {
        "tripped": True,
        "tripped_stage": "qa",
        "tripped_error_class": "quota_exceeded",
        "reason": reason,
        "outcomes": [{"stage": "qa", "status": "failed"}],
    }


class TestResetCircuitBreaker:
    """D23: a fresh dispatch clears the trip but keeps the recorded outcomes."""

    def test_reset_clears_the_trip_and_keeps_outcomes(self, tmp_path):
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            project_dir=str(tmp_path),
        )
        ctx.circuit_breaker = _tripped_breaker()
        _reset_circuit_breaker(ctx)
        assert ctx.circuit_breaker["tripped"] is False
        assert ctx.circuit_breaker["tripped_stage"] == ""
        assert len(ctx.circuit_breaker["outcomes"]) == 1

    def test_reset_on_an_empty_breaker_is_a_noop(self, tmp_path):
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            project_dir=str(tmp_path),
        )
        _reset_circuit_breaker(ctx)
        assert ctx.circuit_breaker["tripped"] is False


class TestInProcessPaused:
    """D16: an in-process trip returns paused as an error and logs one phase_paused."""

    def test_trip_logs_phase_paused_and_stops_the_pipeline(self, monkeypatch, tmp_path):
        for var in (
            "DS_OPTIMIZE_CLUSTER",
            "DS_OPTIMIZE_TASK_DEF",
            "DS_OPTIMIZE_SUBNETS",
        ):
            monkeypatch.delenv(var, raising=False)
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            project_dir=str(tmp_path),
            session_id=SID,
            initial_kb_id="KB1",  # skip the materialization branch
            experiment_config={"generator_model": "m"},
            split_results={"train_count": 1},
        )
        factory = MagicMock()
        factory.ctx = ctx
        tools = OrchestratorTools(factory=factory)

        reason = "An AWS quota that cannot be raised was hit."

        class _Orchestrator:
            def __init__(self, **_kwargs):
                pass

            def run(self):
                return {
                    "status": "paused",
                    "circuit_breaker": _tripped_breaker(reason),
                    "experiment_history": [{"experiment_id": "exp-001"}],
                }

        monkeypatch.setattr(
            "shared.circuit_breaker.check_kb_quota", lambda *_a, **_k: None
        )
        monkeypatch.setattr("ds_agent.utils.aws.get_boto3_session", lambda: MagicMock())
        monkeypatch.setattr(
            "shared.optimization_orchestrator.OptimizationOrchestrator", _Orchestrator
        )

        result = tools._dispatch_optimization("", phase="optimization")
        assert result == {"error": reason, "status": "paused"}
        actions = [e["action"] for e in ctx.log]
        assert actions.count("phase_paused") == 1
        assert "phase_complete" not in actions
        assert "optimization" not in ctx.phase_summaries
        assert ctx.circuit_breaker["tripped"] is True


class TestOverlayCircuitBreaker:
    """D16: paused outranks failed/idle/interrupted, never running/stalled or a non-dict."""

    def _overlay(self, status_value: str, breaker: Any) -> dict:
        manager = SessionManager()
        status = {"status": status_value}
        manager._overlay_circuit_breaker(status, breaker)
        return status

    @pytest.mark.parametrize("start", ["failed", "idle", "interrupted"])
    def test_paused_outranks_terminal_states(self, start):
        status = self._overlay(start, _tripped_breaker("because reasons"))
        assert status["status"] == "paused"
        assert status["message"] == "because reasons"

    @pytest.mark.parametrize("start", ["running", "stalled"])
    def test_a_live_run_is_never_overridden(self, start):
        status = self._overlay(start, _tripped_breaker())
        assert status["status"] == start

    def test_a_non_dict_breaker_is_ignored(self):
        status = self._overlay("failed", MagicMock())
        assert status["status"] == "failed"

    def test_an_untripped_breaker_is_ignored(self):
        status = self._overlay("idle", {"tripped": False})
        assert status["status"] == "idle"


class TestStatusReadUnknown:
    """D10: a status read that raises reports unknown; a missing object means no state."""

    def test_a_failed_read_reports_unknown(self, aws):
        aws.get_error = _Expired()
        manager = SessionManager()
        status = manager.get_status_dict(SID)
        assert status["status"] == "unknown"
        assert "Could not read" in status["error"]

    def test_a_missing_object_is_no_saved_state(self, aws):
        manager = SessionManager()
        status = manager.get_status_dict(SID)
        assert status["status"] == "idle"
        assert status["has_configuration"] is False

    def test_a_tripped_saved_state_shows_paused(self, aws):
        aws.objects[STATE_KEY] = json.dumps(
            {"circuit_breaker": _tripped_breaker("tripped on quota")}
        ).encode()
        manager = SessionManager()
        manager._cost_summary = lambda _sid: None
        status = manager.get_status_dict(SID)
        assert status["status"] == "paused"
        assert status["message"] == "tripped on quota"


class TestOptimizeCliPaused:
    """D16/D27: a tripped Fargate run exits 0 with the trip saved and last_error.json."""

    def test_paused_exits_zero_and_persists_the_trip(self, aws, monkeypatch):
        import shutil

        from shared import optimize_cli

        shutil.rmtree(f"/tmp/ds-agent-{SID[:12]}", ignore_errors=True)
        aws.objects[STATE_KEY] = json.dumps(
            {
                "split_results": {"train_count": 1},
                "initial_kb_id": "KB1",
                "experiment_config": {"generator_model": "m"},
                "log": [],
            }
        ).encode()
        reason = "An AWS quota that cannot be raised was hit."

        class _Thread:
            def join(self, timeout=None):
                pass

        class _Orchestrator:
            def __init__(self, **_kwargs):
                pass

            def run(self):
                return {
                    "status": "paused",
                    "circuit_breaker": _tripped_breaker(reason),
                    "experiment_history": [],
                }

        monkeypatch.setattr(
            "sys.argv", ["optimize_cli", "--session-id", SID, "--s3-bucket", "b"]
        )
        monkeypatch.setattr(
            optimize_cli, "_load_state_from_s3", lambda *_a: aws.saved()
        )
        monkeypatch.setattr(optimize_cli, "_start_heartbeat", lambda *_a: _Thread())
        monkeypatch.setattr(
            "shared.optimization_orchestrator.OptimizationOrchestrator", _Orchestrator
        )
        # _write_error_to_s3 builds its own boto3 client; record into the fake store.
        monkeypatch.setattr(
            optimize_cli,
            "_write_error_to_s3",
            lambda sid, bucket, region, msg, trace: aws.objects.__setitem__(
                ERROR_KEY, json.dumps({"error": msg}).encode()
            ),
        )
        monkeypatch.setenv("DS_METRICS_ENABLED", "false")

        assert optimize_cli.main() == 0
        saved = aws.saved()
        assert saved["circuit_breaker"]["tripped"] is True
        assert saved["running_phase"] == ""
        actions = [e["action"] for e in saved["log"]]
        assert actions.count("phase_paused") == 1
        assert "phase_complete" not in actions
        assert ERROR_KEY in aws.objects
