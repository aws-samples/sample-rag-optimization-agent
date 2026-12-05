"""Unit tests for the heartbeat's progress counter and the report-only stalled verdict.

A heartbeat proves a worker thread is alive; it does not prove the run is moving. The
heartbeat now also carries the run's progress counters and when they last moved, so
/status can say "stalled" when a live worker has made no progress for an hour.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import pytest

from ds_agent import async_runner as async_runner_module
from ds_agent.async_runner import AsyncJobRunner
from ds_agent.context import Context
from ds_agent.session_manager import SessionManager
from ds_agent.session_store import (
    PROGRESS_STALL_THRESHOLD_SEC,
    running_state_from_state_data,
)


def _ts(age_seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()


STALE_PROGRESS = _ts(PROGRESS_STALL_THRESHOLD_SEC + 600)


def _state(**fields: Any) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "running_phase": "optimization",
        "heartbeat_ts": _ts(20),
        "heartbeat_progress_ts": _ts(30),
    }
    state.update(fields)
    return state


class TestProgressCounter:
    def test_unchanged_counters_keep_the_progress_time(self):
        ctx = Context()
        ctx.publish_heartbeat()
        first = ctx.heartbeat_progress_ts
        ctx.heartbeat_progress_ts = _ts(500)  # as if the first beat was long ago
        earlier = ctx.heartbeat_progress_ts
        ctx.publish_heartbeat()
        assert ctx.heartbeat_progress_ts == earlier
        assert first  # the very first beat sets it

    def test_a_finished_iteration_moves_the_progress_time(self):
        ctx = Context()
        ctx.publish_heartbeat()
        ctx.heartbeat_progress_ts = _ts(500)
        ctx.optimization_iteration = 1
        ctx.publish_heartbeat()
        assert ctx.heartbeat_progress_ts > _ts(5)

    def test_log_entries_are_not_progress(self):
        ctx = Context()
        ctx.publish_heartbeat()
        ctx.heartbeat_progress_ts = _ts(500)
        held = ctx.heartbeat_progress_ts
        ctx.append_log("optimization", "phase_refused")
        ctx.publish_heartbeat()
        assert ctx.heartbeat_progress_ts == held

    def test_mark_progress_restarts_the_progress_time(self):
        ctx = Context()
        ctx.heartbeat_progress_ts = _ts(5000)
        ctx.mark_progress()
        assert ctx.heartbeat_progress_ts > _ts(5)

    def test_the_progress_time_never_moves_backward(self):
        ctx = Context()
        stamps = []
        for i in range(5):
            if i % 2:
                ctx.optimization_iteration += 1
            ctx.publish_heartbeat()
            stamps.append(ctx.heartbeat_progress_ts)
        assert stamps == sorted(stamps)

    def test_the_fields_survive_a_save_and_load(self, tmp_path, monkeypatch):
        monkeypatch.delenv("DS_S3_BUCKET", raising=False)
        ctx = Context(project_dir=str(tmp_path), session_id="s")
        ctx.materialization_active = True
        ctx.publish_heartbeat()
        ctx.save_state()
        loaded = Context(project_dir=str(tmp_path), session_id="s")
        loaded.load_state()
        assert loaded.heartbeat_progress == ctx.heartbeat_progress
        assert loaded.heartbeat_progress_ts == ctx.heartbeat_progress_ts
        assert loaded.materialization_active is True


class TestVerdict:
    def test_fresh_and_advancing_is_running(self):
        assert running_state_from_state_data(_state()) == ("running", "optimization")

    def test_fresh_but_static_past_the_threshold_is_stalled(self):
        state = _state(heartbeat_progress_ts=STALE_PROGRESS)
        assert running_state_from_state_data(state) == ("stalled", "optimization")

    def test_a_stale_heartbeat_is_interrupted(self):
        state = _state(heartbeat_ts=_ts(10_000), heartbeat_progress_ts=STALE_PROGRESS)
        assert running_state_from_state_data(state) == ("interrupted", "optimization")

    def test_materialization_is_never_stalled(self):
        state = _state(
            heartbeat_progress_ts=STALE_PROGRESS, materialization_active=True
        )
        assert running_state_from_state_data(state) == ("running", "optimization")

    def test_state_saved_before_progress_tracking_stays_running(self):
        state = {"running_phase": "optimization", "heartbeat_ts": _ts(20)}
        assert running_state_from_state_data(state) == ("running", "optimization")

    def test_the_recorded_failure_no_longer_reads_running(self):
        # A fresh heartbeat over an hour of zero completed iterations.
        state = _state(
            optimization_iteration=0,
            heartbeat_progress="0:1",
            heartbeat_progress_ts=STALE_PROGRESS,
        )
        assert running_state_from_state_data(state)[0] == "stalled"


class TestStalledBlocksADuplicate:
    def test_a_second_start_is_refused_while_stalled(self, monkeypatch):
        monkeypatch.setattr(
            async_runner_module,
            "load_session_document",
            lambda *_a: _state(heartbeat_progress_ts=STALE_PROGRESS),
        )
        runner = AsyncJobRunner()
        assert runner._running_on_another_worker("s") == "optimization"
        assert runner.start("s", "optimization", lambda: None, Context()) is False


class TestStatusPaths:
    def test_another_workers_stalled_phase_reads_stalled_without_resume(self):
        manager = SessionManager()
        status: Dict[str, Any] = {"status": "idle"}
        manager._overlay_persisted_run_state(
            status, "s", _state(heartbeat_progress_ts=STALE_PROGRESS)
        )
        assert status["status"] == "stalled"
        assert "Resume" not in status["message"]
        assert "not stopped" in status["message"]

    def test_a_local_job_with_static_progress_reads_stalled(self, monkeypatch):
        from ds_agent.session_store import apply_run_verdict

        ctx = Context()
        ctx.running_phase = "optimization"
        ctx.heartbeat_ts = _ts(10)
        ctx.heartbeat_progress_ts = STALE_PROGRESS
        status: Dict[str, Any] = {}
        apply_run_verdict(status, ctx.liveness_state(), "optimization")
        assert status["status"] == "stalled"

    def test_a_local_job_reports_stalled_through_get_status(self, monkeypatch):
        runner = AsyncJobRunner()
        manager = SessionManager(job_runner=runner)
        ctx = Context(session_id="s")
        ctx.running_phase = "optimization"
        ctx.heartbeat_ts = _ts(10)
        ctx.heartbeat_progress_ts = STALE_PROGRESS
        manager._sessions["s"] = (ctx, None)
        monkeypatch.setattr(runner, "is_running", lambda _sid: True)
        monkeypatch.setattr(runner, "get_running_phase", lambda _sid: "optimization")
        monkeypatch.setattr(runner, "get_status", lambda _sid: "running")
        monkeypatch.setattr(manager, "_cost_summary", lambda _sid: None)
        assert manager.get_status_dict("s")["status"] == "stalled"

    @pytest.mark.parametrize(
        "saved,expected",
        [
            (_state(heartbeat_progress_ts=STALE_PROGRESS), "stalled"),
            (_state(), "running"),
            (None, "running"),  # before the task's first save
        ],
    )
    def test_a_running_fargate_task_uses_its_saved_progress(
        self, monkeypatch, saved, expected
    ):
        manager = SessionManager()
        ctx = Context(session_id="s")
        ctx.fargate_task_arn = "arn:aws:ecs:us-east-1:000000000000:task/c/t"
        fargate: Dict[str, Any] = {"state": "RUNNING"}
        if saved is not None:
            fargate["verdict"] = running_state_from_state_data(saved)[0]
        monkeypatch.setattr(manager, "_get_fargate_task_status", lambda _ctx: fargate)
        monkeypatch.setattr(manager, "_cost_summary", lambda _sid: None)
        assert manager._build_status_from_context(ctx, "s")["status"] == expected


class TestPostSweepMarks:
    def test_each_post_sweep_step_starts_with_a_progress_mark(self):
        """DSPy and the test evaluation can each run long; each starts a fresh clock."""
        from shared.optimization_orchestrator import OptimizationOrchestrator

        from shared.circuit_breaker import CircuitBreakerState

        events = []
        inst = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        inst.ctx = type(
            "Ctx", (), {"mark_progress": lambda self: events.append("mark")}
        )()
        inst.dspy_mode = "end_only"
        inst.logger = __import__("logging").getLogger("test.liveness")
        inst._s3_bucket = ""
        inst.circuit_breaker = CircuitBreakerState()
        inst.post_sweep_step = ""
        inst._persist_inner_loop_state = lambda: None  # persistence is not under test
        inst._record_outcome = lambda *a, **k: None

        def dspy(*_a):
            events.append("dspy")
            return type(
                "R", (), {"best_so_far_updated": None, "prompt_changed": False}
            )()

        def test_eval(*_a):
            events.append("test_eval")
            return {"test_composite": 0.8}

        inst._retrigger_dspy = dspy
        inst._run_test_set_evaluation = test_eval
        inst._cleanup_knowledge_bases = lambda *_a: None
        inst.experiment_history = [{"validation_composite": 0.8}]
        inst._run_post_sweep_tail(0, None, "KB1")
        assert events == ["mark", "dspy", "mark", "test_eval"]

    def test_a_context_without_marks_is_left_alone(self):
        from shared.optimization_orchestrator import OptimizationOrchestrator

        inst = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        inst.ctx = object()
        inst._mark_progress()  # no error
