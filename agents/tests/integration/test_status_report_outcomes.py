"""Outcome checks of what the operator sees, built from a real run's saved state.

Uses the saved pipeline_state.json of a finished e2e run, from S3
(DS_E2E_SESSION) or a local copy (DS_E2E_STATE_FILE), and checks the words and
numbers /status and the report show, not just that they return.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import pytest

from ds_agent.context import Context
from ds_agent.session_manager import SessionManager
from ds_agent.session_store import PROGRESS_STALL_THRESHOLD_SEC

SESSION = os.environ.get("DS_E2E_SESSION", "")
STATE_FILE = os.environ.get("DS_E2E_STATE_FILE", "")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (SESSION or STATE_FILE),
        reason="set DS_E2E_SESSION or DS_E2E_STATE_FILE to a finished e2e run",
    ),
]


def _ts(age_seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()


@pytest.fixture(scope="module")
def saved() -> Dict[str, Any]:
    if STATE_FILE:
        with open(STATE_FILE, encoding="utf-8") as handle:
            return json.load(handle)
    from ds_agent.session_store import load_session_document

    doc = load_session_document(SESSION, "pipeline_state.json")
    assert doc is not None
    return doc


def _status_for(saved: Dict[str, Any], **liveness: Any) -> Dict[str, Any]:
    """Show /status for the run as if it were still running with these fields."""
    state = {**saved, "running_phase": "optimization", **liveness}
    status: Dict[str, Any] = {"status": "idle"}
    SessionManager()._overlay_persisted_run_state(status, "s", state)
    return status


def test_a_live_run_with_no_progress_for_an_hour_reads_stalled(saved):
    status = _status_for(
        saved,
        heartbeat_ts=_ts(30),
        heartbeat_progress_ts=_ts(PROGRESS_STALL_THRESHOLD_SEC + 300),
    )
    assert status["status"] == "stalled"
    assert "60 minutes" in status["message"]
    assert "not stopped" in status["message"]
    assert "Resume" not in status["message"]


def test_a_live_advancing_run_reads_running(saved):
    status = _status_for(saved, heartbeat_ts=_ts(30), heartbeat_progress_ts=_ts(60))
    assert status["status"] == "running"


def test_a_dead_worker_reads_interrupted(saved):
    status = _status_for(saved, heartbeat_ts=_ts(3600), heartbeat_progress_ts=_ts(3600))
    assert status["status"] == "interrupted"


def test_a_stalled_run_refuses_a_second_start(saved, monkeypatch):
    from ds_agent import async_runner

    state = {
        **saved,
        "running_phase": "optimization",
        "heartbeat_ts": _ts(30),
        "heartbeat_progress_ts": _ts(PROGRESS_STALL_THRESHOLD_SEC + 300),
    }
    monkeypatch.setattr(async_runner, "load_session_document", lambda *_a: state)
    runner = async_runner.AsyncJobRunner()
    assert runner.start("s", "optimization", lambda: None, Context()) is False


def test_the_report_time_section_names_every_hour(saved, tmp_path, monkeypatch):
    from ds_agent.tools.orchestrator_tools import OrchestratorTools

    monkeypatch.delenv("DS_S3_BUCKET", raising=False)
    ctx = Context(project_dir=str(tmp_path), session_id="s")
    ctx.log = saved["log"]
    ctx.experiment_history = saved["experiment_history"]
    tools = OrchestratorTools(factory=type("Factory", (), {"ctx": ctx})())
    tools._write_local_report(ctx, saved.get("final_report"))
    text = (tmp_path / "optimization_report.md").read_text()
    section = text.split("## Time", 1)[1].split("\n## ", 1)[0]

    def minutes(value: str) -> int:
        """Read "3 h 11 min", "41 min", or "46 s" back as whole minutes."""
        value = value.strip()
        if value.endswith(" s"):
            return 0
        hours = re.match(r"(\d+) h (\d+) min$", value)
        if hours:
            return int(hours.group(1)) * 60 + int(hours.group(2))
        return int(re.match(r"(\d+) min$", value).group(1))

    assert "Inside optimization (Fargate)" in section
    assert "some parts were not recorded" not in section
    wall = re.search(r"\*\*Wall clock\*\*: (.+?) \(", section)
    assert wall, "the Time section has no wall clock"
    # The phase rows and the gap add up to the wall clock, within rounding.
    rows = re.findall(r"^\| (.+?) \| (.+?) \|$", section, flags=re.M)[1:]
    total = sum(minutes(value) for _label, value in rows)
    assert abs(total - minutes(wall.group(1))) <= len(rows)
    assert "total_duration_hours" not in text
