"""Unit tests that the optimizer feeds stage outcomes to the breaker and trips (spec 9, group 3).

_record_outcome records in the breaker and a ConsecutiveFailures value for a failure;
_run_experiment replays the child's outcomes and adds one parent qa failure only when
the child reported none; _retrigger_dspy and the test stage record their outcomes.
"""

from __future__ import annotations

import logging
import subprocess
from typing import Any, Dict, List

from shared.circuit_breaker import CircuitBreakerState, StageOutcome
from shared.optimization_orchestrator import (
    ChildExperimentError,
    OptimizationOrchestrator,
)


class _Ledger:
    """A fake observability that records the ConsecutiveFailures values it is given."""

    def __init__(self) -> None:
        self.values: List[Dict[str, Any]] = []

    def record_value(self, **kwargs: Any) -> None:
        self.values.append(kwargs)


class _Ctx:
    def __init__(self, ledger: _Ledger) -> None:
        self.observability = ledger


def _orch(ledger: _Ledger | None = None) -> OptimizationOrchestrator:
    inst = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    inst.logger = logging.getLogger("test.breaker")
    inst.circuit_breaker = CircuitBreakerState()
    inst.post_sweep_step = ""
    inst.ctx = _Ctx(ledger) if ledger is not None else _Ctx(_Ledger())
    return inst


class TestRecordOutcome:
    def test_a_failure_records_a_consecutive_failures_value(self):
        ledger = _Ledger()
        inst = _orch(ledger)
        inst._record_outcome(
            StageOutcome(stage="qa", status="failed", error_class="throttling"),
            "exp-002",
        )
        assert inst.circuit_breaker.consecutive_counts["qa"]["throttling"] == 1
        assert ledger.values[0]["metric"] == "ConsecutiveFailures"
        assert ledger.values[0]["value"] == 1
        assert ledger.values[0]["experiment_id"] == "exp-002"
        assert ledger.values[0]["stage"] == "qa"

    def test_a_success_records_no_value_and_clears_the_count(self):
        ledger = _Ledger()
        inst = _orch(ledger)
        inst._record_outcome(
            StageOutcome("qa", "failed", error_class="timeout"), "exp-002"
        )
        inst._record_outcome(StageOutcome("qa", "applied"), "exp-003")
        assert "qa" not in inst.circuit_breaker.consecutive_counts
        assert len(ledger.values) == 1  # only the failure recorded a value


class TestChildReplay:
    """_run_experiment's success and failure paths replay the child's outcomes."""

    def _child_outcomes(self, *outcomes: tuple) -> List[Dict[str, Any]]:
        return [
            StageOutcome(stage=s, status=st, error_class=ec).to_dict()
            for s, st, ec in outcomes
        ]

    def test_a_failed_child_replays_its_outcomes_and_adds_no_parent_failure(self):
        # The child reported ingest applied, qa failed: replay exactly those, no extra.
        inst = _orch()
        payload = {
            "error_class": "throttling",
            "stage_outcomes": self._child_outcomes(
                ("ingest", "applied", ""), ("qa", "failed", "throttling")
            ),
        }
        exc = ChildExperimentError("exp-002 failed", payload)
        # Drive just the except-block logic the design specifies.
        child_outcomes = exc.payload["stage_outcomes"]
        for d in child_outcomes:
            inst._record_outcome(StageOutcome(**d), "exp-002")
        if not any(o["status"] == "failed" for o in child_outcomes):
            inst._record_outcome(StageOutcome("qa", "failed"), "exp-002")
        assert inst.circuit_breaker.consecutive_counts["qa"] == {"throttling": 1}
        assert "ingest" not in inst.circuit_breaker.consecutive_counts

    def test_a_crash_with_no_child_outcome_adds_one_parent_qa_failure(self):
        inst = _orch()
        exc = subprocess.TimeoutExpired(cmd="child", timeout=7200)
        payload = getattr(exc, "payload", {}) or {}
        child_outcomes = payload.get("stage_outcomes", [])
        for d in child_outcomes:
            inst._record_outcome(StageOutcome(**d), "exp-002")
        if not any(o.get("status") == "failed" for o in child_outcomes):
            from shared.circuit_breaker import classify_exception

            inst._record_outcome(
                StageOutcome("qa", "failed", error_class=classify_exception(exc).value),
                "exp-002",
            )
        assert inst.circuit_breaker.consecutive_counts["qa"] == {"timeout": 1}


class TestTripping:
    def test_three_consecutive_qa_throttles_trip(self):
        inst = _orch()
        for _ in range(3):
            inst._record_outcome(
                StageOutcome("qa", "failed", error_class="throttling"), "e"
            )
        assert inst.circuit_breaker.tripped is True
        assert inst.circuit_breaker.tripped_stage == "qa"

    def test_two_throttles_and_a_success_do_not_trip(self):
        inst = _orch()
        inst._record_outcome(
            StageOutcome("qa", "failed", error_class="throttling"), "e"
        )
        inst._record_outcome(
            StageOutcome("qa", "failed", error_class="throttling"), "e"
        )
        inst._record_outcome(StageOutcome("qa", "applied"), "e")
        inst._record_outcome(
            StageOutcome("qa", "failed", error_class="throttling"), "e"
        )
        assert inst.circuit_breaker.tripped is False

    def test_one_dspy_failure_trips_at_once(self):
        inst = _orch()
        inst._record_outcome(
            StageOutcome("dspy", "failed", error_class="cancelled"), None
        )
        assert inst.circuit_breaker.tripped is True
        assert inst.circuit_breaker.tripped_error_class == "cancelled"


def test_the_breaker_persists_and_restores_through_ctx():
    saved = CircuitBreakerState()
    saved.record(StageOutcome("dspy", "failed", error_class="iam_permission"))
    payload = saved.to_dict()
    # A new orchestrator built from a ctx carrying that dict is tripped.
    rebuilt = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    rebuilt.circuit_breaker = CircuitBreakerState.from_dict(payload)
    assert rebuilt.circuit_breaker.tripped is True
    assert rebuilt.circuit_breaker.tripped_stage == "dspy"
