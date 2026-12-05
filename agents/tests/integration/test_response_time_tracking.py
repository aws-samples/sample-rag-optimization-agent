"""Integration checks of response-time tracking on a real AgentCore + Fargate run.

Run after a cold /optimize (then /report) on the deployed stack, with /status sent
during the sweep and one second /optimize that should be refused:

    DS_E2E_SESSION=<session id> DS_S3_BUCKET=<bucket> \\
        .venv/bin/python -m pytest tests/integration/test_response_time_tracking.py -m integration

The tests read the session's saved state from S3; they skip without DS_E2E_SESSION.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import pytest

from ds_agent.tools.results_tools import build_durations

SESSION = os.environ.get("DS_E2E_SESSION", "")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not SESSION, reason="set DS_E2E_SESSION to a finished e2e run"),
]


def _document(name: str) -> Dict[str, Any]:
    from ds_agent.session_store import load_session_document

    doc = load_session_document(SESSION, name)
    assert doc is not None, f"sessions/{SESSION}/{name} could not be read"
    return doc


@pytest.fixture(scope="module")
def state() -> Dict[str, Any]:
    return _document("pipeline_state.json")


@pytest.fixture(scope="module")
def ledger() -> Dict[str, Any]:
    return _document("observability.json")


def _actions(log: List[Dict[str, Any]], phase: str) -> List[str]:
    return [e["action"] for e in log if e.get("phase") == phase]


def test_the_optimization_boundaries_are_logged_in_order(state):
    actions = [
        a
        for a in _actions(state["log"], "optimization")
        if a
        in (
            "phase_start",
            "materialization_subprocess_start",
            "materialization_subprocess_end",
            "fargate_launched",
            "phase_dispatched",
            "fargate_started",
            "phase_complete",
        )
    ]
    # Refused attempts add a phase_start each; the real sequence is a subsequence.
    expected = [
        "phase_start",
        "materialization_subprocess_start",
        "materialization_subprocess_end",
        "fargate_launched",
        "phase_dispatched",
        "fargate_started",
        "phase_complete",
    ]
    it = iter(actions)
    assert all(step in it for step in expected), actions
    # Exactly one phase_complete for optimization: the Fargate task's, not the launch.
    assert actions.count("phase_complete") == 1


def test_the_refused_second_optimize_was_kept_and_paired(state):
    refusals = [e for e in state["log"] if e["action"] == "phase_refused"]
    assert refusals, "the second /optimize during the sweep left no refusal entry"
    detail = json.loads(refusals[0]["detail"])
    assert detail["check"] in ("job_already_running", "fargate_already_running")
    starts = {e["ts"] for e in state["log"] if e["action"] == "phase_start"}
    assert detail["start_ts"] is None or detail["start_ts"] in starts


def test_the_baseline_duration_is_measured(state, ledger):
    baseline = state["experiment_history"][0]
    assert baseline["experiment_id"] == "exp-001"
    assert isinstance(baseline["duration_seconds"], (int, float))
    assert baseline["duration_seconds"] > 0
    records = [
        r
        for r in ledger["records"]
        if r.get("metric") == "ExperimentDurationSeconds"
        and r.get("experiment_id") == "exp-001"
    ]
    assert len(records) == 1
    assert set(records[0]["properties"]["node_durations"]) >= {
        "kb_creation",
        "qa_execution",
        "evaluation",
    }


def test_the_report_breakdown_adds_up(state):
    d = build_durations(state["log"], state["experiment_history"])
    assert d["breakdown_complete"] is True
    assert d["fargate_breakdown_phase"] == "optimization"
    parts = d["fargate_breakdown_seconds"]
    assert set(parts) == {
        "setup",
        "materialization",
        "dispatch_wait",
        "fargate_start",
        "sweep",
    }
    assert abs(sum(parts.values()) - d["by_phase_seconds"]["optimization"]) < 1
    total = (
        sum(d["by_phase_seconds"].values())
        + d["interrupted_seconds"]
        + sum(d["between_phases_seconds"])
    )
    assert abs(total / 3600 - d["wall_clock_hours"]) < 0.01


def test_the_final_report_carries_the_breakdown(state):
    report = state.get("final_report") or {}
    assert report.get("durations", {}).get("breakdown_complete") is True
    assert "total_duration_hours" not in json.dumps(report)


def test_the_run_ended_cleanly(state):
    assert state["running_phase"] == ""
    assert state["fargate_task_arn"] == ""
    assert state["materialization_active"] is False
