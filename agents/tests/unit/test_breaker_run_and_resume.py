"""Unit tests for the trip return, the resume point, and the tool handlers (spec 9, group 3b).

A trip in the loop or the tail makes run() return status paused; the resume point
(post_sweep_step) skips the loop and starts the end-of-run steps where they stopped;
the five optimization tools classify what they catch.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from ds_agent.context import Context
from ds_agent.tools.optimization_tools import build_optimization_tools
from shared.circuit_breaker import CircuitBreakerState, StageOutcome
from shared.optimization_orchestrator import OptimizationOrchestrator


def _orch() -> OptimizationOrchestrator:
    inst = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    inst.logger = logging.getLogger("test.resume")
    inst.circuit_breaker = CircuitBreakerState()
    inst.post_sweep_step = ""
    inst.experiment_history = [
        {
            "experiment_id": "exp-001",
            "config": {},
            "kb_id": "KB1",
            "validation_composite": 0.8,
        }
    ]
    inst.dspy_mode = "end_only"
    inst._s3_bucket = ""
    return inst


class TestPausedReturn:
    def test_a_tripped_breaker_makes_a_paused_result(self):
        inst = _orch()
        inst.circuit_breaker.record(
            StageOutcome("dspy", "failed", error_class="cancelled")
        )
        result = inst._paused_result()
        assert result["status"] == "paused"
        assert result["circuit_breaker"]["tripped"] is True
        assert result["circuit_breaker"]["tripped_stage"] == "dspy"
        assert "experiment_history" in result


class TestResumePoint:
    """post_sweep_step decides whether the tail re-runs DSPy or starts at the test step."""

    def _tail_orch(
        self, events: List[str], post_sweep_step: str
    ) -> OptimizationOrchestrator:
        inst = _orch()
        inst.post_sweep_step = post_sweep_step
        inst.ctx = type("Ctx", (), {"append_log": lambda self, *a: None})()
        inst._mark_progress = lambda: None
        inst._log_boundary = lambda _n: None
        inst._persist_inner_loop_state = lambda: None
        inst._record_outcome = lambda *a, **k: None
        inst._cleanup_knowledge_bases = lambda *_a: None
        inst._best_experiment_index = lambda: 0
        inst._retrigger_dspy = (
            lambda *_a: events.append("dspy")
            or type("R", (), {"best_so_far_updated": None, "prompt_changed": False})()
        )
        inst._run_test_set_evaluation = lambda *_a: (
            events.append("test") or {"test_composite": 0.8}
        )
        inst.observability = None
        inst.ctx.observability = None
        return inst

    def test_a_fresh_tail_runs_dspy_then_test(self):
        events: List[str] = []
        inst = self._tail_orch(events, post_sweep_step="dspy_trigger")
        inst._run_post_sweep_tail(0, None, "KB1")
        assert events == ["dspy", "test"]

    def test_resume_at_test_skips_dspy(self):
        events: List[str] = []
        inst = self._tail_orch(events, post_sweep_step="test_set_evaluation")
        inst._run_post_sweep_tail(0, None, "KB1")
        assert events == ["test"]  # the DSPy step is not re-run

    def test_a_test_step_failure_trips_as_test(self):
        events: List[str] = []
        inst = self._tail_orch(events, post_sweep_step="dspy_trigger")
        recorded: List[StageOutcome] = []
        inst._record_outcome = lambda o, experiment_id=None: recorded.append(o)

        def boom(*_a):
            raise RuntimeError("test eval blew up")

        inst._run_test_set_evaluation = boom
        inst._run_post_sweep_tail(0, None, "KB1")  # caught, cleanup still runs
        assert [o.stage for o in recorded] == ["test"]
        assert recorded[0].status == "failed"


class TestToolHandlersClassify:
    def _tools(self):
        ctx = Context(
            data_source="s3://amzn-s3-demo-b/d",
            ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
        )
        orch = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        orch.logger = logging.getLogger("test.tools")
        orch.ctx = ctx
        orch.circuit_breaker = CircuitBreakerState()
        orch.dspy_mode = "strategic"  # retrigger_dspy_tool is exposed only here
        orch.dspy_trigger_count = 0
        recorded: List[Dict[str, Any]] = []
        orch._record_outcome = lambda o, experiment_id=None: recorded.append(o)
        degradations: List[Dict[str, Any]] = []
        ctx.observability = type(
            "Obs", (), {"record_degradation": lambda self, **k: degradations.append(k)}
        )()

        def raising(*_a, **_k):
            raise RuntimeError("tool blew up")

        orch._retrigger_dspy = raising
        orch._build_state_payload = raising
        tools, acted = build_optimization_tools(orch)
        by_name = {t.__name__: t for t in tools}
        return by_name, acted, recorded, degradations

    def test_retrigger_tool_records_a_dspy_failure(self):
        tools, acted, recorded, degradations = self._tools()
        acted[0] = False
        tools["retrigger_dspy_tool"]("KB1", "r")
        assert [o.stage for o in recorded] == ["dspy"]
        assert degradations == []

    def test_get_state_tool_records_a_degradation(self):
        tools, _acted, recorded, degradations = self._tools()
        tools["get_state_tool"]("summary")
        assert recorded == []
        assert degradations[0]["role"] == "agent_tool"
        assert degradations[0]["step"] == "get_state"
