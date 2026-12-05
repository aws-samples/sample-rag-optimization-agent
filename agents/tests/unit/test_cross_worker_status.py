"""Unit tests for status and duplicate-job decisions that span workers.

Two in-memory checks used to answer questions only the shared S3 state can answer.
`get_status_dict` reported "idle" whenever no thread was alive in the answering
container, even though optimization runs on a Fargate task that is never that
process; and `AsyncJobRunner.start` admitted a second job for a session because
`is_running` only sees threads this container started. Both now consult the
persisted heartbeat, and these tests pin that they consult it without overriding
what the local container does know.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from ds_agent.async_runner import AsyncJobRunner
from ds_agent.session_manager import SessionManager
from ds_agent.session_store import HEARTBEAT_STALE_THRESHOLD_SEC


def _ts(age_seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()


FRESH_STATE = {"running_phase": "optimization", "heartbeat_ts": _ts(43.4)}
STALE_STATE = {
    "running_phase": "optimization",
    "heartbeat_ts": _ts(HEARTBEAT_STALE_THRESHOLD_SEC + 120),
}


class TestOverlayPersistedRunState:
    """The heartbeat is a fallback for what this container cannot see."""

    def test_idle_plus_fresh_heartbeat_reports_running(self):
        """The reported defect: a live phase answered as idle."""
        manager = SessionManager()
        status = {"session_id": "s", "status": "idle"}

        with patch.object(manager, "_load_state_from_s3", return_value=FRESH_STATE):
            manager._overlay_persisted_run_state(status, "s")

        assert status["status"] == "running"
        assert status["running_phase"] == "optimization"

    def test_idle_plus_stale_heartbeat_reports_interrupted(self):
        manager = SessionManager()
        status = {"session_id": "s", "status": "idle"}

        with patch.object(manager, "_load_state_from_s3", return_value=STALE_STATE):
            manager._overlay_persisted_run_state(status, "s")

        assert status["status"] == "interrupted"
        assert status["interrupted_phase"] == "optimization"

    def test_a_decided_status_is_not_clobbered(self):
        """A failed Fargate task beats the "interrupted" an uncleared phase implies."""
        manager = SessionManager()
        status = {"session_id": "s", "status": "failed", "error": "task exited 1"}

        with patch.object(manager, "_load_state_from_s3") as mock_load:
            manager._overlay_persisted_run_state(status, "s")
            mock_load.assert_not_called()

        assert status["status"] == "failed"
        assert status["error"] == "task exited 1"

    def test_provided_state_avoids_a_second_read(self):
        manager = SessionManager()
        status = {"session_id": "s", "status": "idle"}

        with patch.object(manager, "_load_state_from_s3") as mock_load:
            manager._overlay_persisted_run_state(status, "s", FRESH_STATE)
            mock_load.assert_not_called()

        assert status["status"] == "running"

    def test_unreadable_state_leaves_status_alone(self):
        manager = SessionManager()
        status = {"session_id": "s", "status": "idle"}

        with patch.object(manager, "_load_state_from_s3", return_value=None):
            manager._overlay_persisted_run_state(status, "s")

        assert status["status"] == "idle"

    def test_cached_session_without_a_job_runner_still_checks_the_heartbeat(self):
        """The cached path used to skip the fallback entirely when no runner existed."""
        manager = SessionManager()
        ctx = MagicMock()
        ctx.phase_summaries = {"initialization": "done"}
        ctx.experiment_history = []
        ctx.max_experiments = 30
        ctx.best_validation_composite = 0.0
        ctx.best_config = None
        ctx.has_valid_configuration.return_value = True
        ctx.data_source = "s3://amzn-s3-demo-bucket/d"
        ctx.task_description = "t"
        ctx.initial_evaluation_scores = None
        ctx.fargate_task_arn = ""
        manager._sessions["s"] = (ctx, MagicMock())

        with patch.object(manager, "_load_state_from_s3", return_value=FRESH_STATE):
            status = manager.get_status_dict("s")

        assert status["status"] == "running"
        assert status["running_phase"] == "optimization"


class TestCrossWorkerDuplicateGuard:
    """One job per session has to hold across containers, not just across threads."""

    @staticmethod
    def _ctx():
        ctx = MagicMock()
        ctx.running_phase = ""
        ctx.heartbeat_ts = ""
        return ctx

    def test_refuses_when_another_worker_holds_a_fresh_heartbeat(self):
        runner = AsyncJobRunner()
        ctx = self._ctx()
        target = MagicMock()

        with patch(
            "ds_agent.async_runner.load_session_document", return_value=FRESH_STATE
        ):
            started = runner.start("s", "optimization", target, ctx)

        assert started is False
        target.assert_not_called()
        ctx.save_state.assert_not_called()

    def test_allows_when_the_heartbeat_is_stale_so_resume_still_works(self):
        """A dead job must not lock its session out of being retried."""
        runner = AsyncJobRunner()
        ctx = self._ctx()
        done = []

        with patch(
            "ds_agent.async_runner.load_session_document", return_value=STALE_STATE
        ):
            started = runner.start("s", "optimization", lambda: done.append(1), ctx)

        assert started is True
        runner._threads["s"].join(timeout=5)
        assert done == [1]

    def test_allows_when_no_state_is_saved_yet(self):
        runner = AsyncJobRunner()
        ctx = self._ctx()
        done = []

        with patch("ds_agent.async_runner.load_session_document", return_value=None):
            started = runner.start("s", "initialization", lambda: done.append(1), ctx)

        assert started is True
        runner._threads["s"].join(timeout=5)
        assert done == [1]
