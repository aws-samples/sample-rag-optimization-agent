"""Unit tests that /status shows which node the inline materialization is running."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pytest

from ds_agent.context import Context
from ds_agent.session_manager import SessionManager


def _ts(age_seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()


@pytest.fixture
def shard(monkeypatch):
    """Serve one fake shard and record the experiment ids read."""
    state: Dict[str, Any] = {"payload": None, "reads": []}

    def read_shard(bucket, session_id, experiment_id, prefix="sessions"):
        state["reads"].append(experiment_id)
        return state["payload"]

    monkeypatch.setattr("shared.observability.read_shard", read_shard)
    monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-bucket")
    return state


def _status(active: bool, payload: Optional[Dict[str, Any]], shard) -> Dict[str, Any]:
    shard["payload"] = payload
    manager = SessionManager()
    ctx = Context(session_id="s")
    ctx.materialization_active = active
    manager._sessions["s"] = (ctx, None)
    manager._cost_summary = lambda _sid: None
    manager._overlay_persisted_run_state = lambda *_a, **_k: None
    return manager.get_status_dict("s")


def test_the_current_node_is_shown(shard):
    status = _status(True, {"current_node": "evaluation", "updated_at": _ts(30)}, shard)
    assert status["materialization"]["current_node"] == "evaluation"
    assert status["materialization"]["stale"] is False


def test_an_old_shard_is_flagged_stale(shard):
    status = _status(
        True, {"current_node": "kb_creation", "updated_at": _ts(900)}, shard
    )
    assert status["materialization"]["stale"] is True


def test_a_missing_shard_adds_nothing(shard):
    assert "materialization" not in _status(True, None, shard)


def test_nothing_is_read_without_an_active_materialization(shard):
    status = _status(False, {"current_node": "evaluation"}, shard)
    assert "materialization" not in status
    assert shard["reads"] == []


def test_the_saved_state_path_shows_it_too(shard, monkeypatch):
    shard["payload"] = {"current_node": "qa_execution", "updated_at": _ts(10)}
    manager = SessionManager()
    monkeypatch.setattr(
        manager,
        "_load_state_from_s3",
        lambda _sid, raise_on_error=False: {
            "materialization_active": True,
            "running_phase": "optimization",
        },
    )
    manager._cost_summary = lambda _sid: None
    assert (
        manager.get_status_dict("s")["materialization"]["current_node"]
        == "qa_execution"
    )
