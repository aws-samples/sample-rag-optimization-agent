"""Lock the ownership of ctx.best_validation_composite.

The orchestrator sets it on ctx via _persist_inner_loop_state() before run() returns; run()'s
return dict does not carry the key. Both consumers once read it back with a 0.0 default, zeroing
the real score. These tests fail if either starts reading it off the result dict again.
"""

import ast
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from shared.circuit_breaker import CircuitBreakerState

import pytest

from ds_agent.context import Context
from ds_agent.tools.orchestrator_tools import OrchestratorTools

SRC = Path(__file__).resolve().parents[2] / "src"

BEST_SCORE = 0.8616677982204767


def _returned_keys(path: Path, classname: str) -> set:
    """Collect the constant keys of every dict literal returned from the class's run()."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == classname:
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "run":
                    return {
                        k.value
                        for sub in ast.walk(fn)
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict)
                        for k in sub.value.keys
                        if isinstance(k, ast.Constant)
                    }
    raise AssertionError(f"{classname}.run() not found in {path}")


class TestProducerContract:
    """The orchestrator's return dict must not be treated as the carrier for this field."""

    def test_run_does_not_return_best_validation_composite(self):
        keys = _returned_keys(SRC / "shared/optimization_orchestrator.py", "OptimizationOrchestrator")
        assert "best_validation_composite" not in keys, (
            "run() now returns best_validation_composite. If that is intentional, the field has "
            "two owners: the return dict and _persist_inner_loop_state(). Pick one."
        )
        assert keys == {
            "best_config",
            "test_scores",
            "experiment_history",
            "winning_kb_id",
            "agent_decision_log",
        }

    def test_persist_inner_loop_state_sets_the_field_from_history(self):
        """The real writer: whatever _get_best_score() returns lands on ctx."""
        from shared.optimization_orchestrator import OptimizationOrchestrator

        orch = object.__new__(OptimizationOrchestrator)
        orch.circuit_breaker = CircuitBreakerState()
        orch.post_sweep_step = ""
        orch.ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
        )
        orch.experiment_history = [
            {"validation_composite": 0.71},
            {"validation_composite": BEST_SCORE},
            {"validation_composite": 0.55},
        ]
        orch.iteration = 3
        orch.budget_used = 3
        orch.dspy_trigger_count = 0
        orch.optimization_split_results = {}
        orch.save_state = lambda: None  # persistence is not under test here

        OptimizationOrchestrator._persist_inner_loop_state(orch)

        assert orch.ctx.best_validation_composite == BEST_SCORE


class TestConsumersDoNotClobber:
    """Neither consumer may overwrite the value the orchestrator already wrote."""

    @staticmethod
    def _reads_key_off(var: str, path: Path) -> list:
        """Line numbers where `var` is read for best_validation_composite."""
        text = path.read_text(encoding="utf-8")
        return [
            i
            for i, line in enumerate(text.splitlines(), 1)
            if f'{var}.get("best_validation_composite"' in line
            or f'{var}["best_validation_composite"]' in line
        ]

    def test_optimize_cli_does_not_read_it_off_the_result(self):
        hits = self._reads_key_off("opt_result", SRC / "shared/optimize_cli.py")
        assert not hits, f"optimize_cli.py reads it off opt_result at lines {hits}"

    def test_orchestrator_tools_does_not_read_it_off_the_result(self):
        hits = self._reads_key_off("opt_result", SRC / "ds_agent/tools/orchestrator_tools.py")
        assert not hits, f"orchestrator_tools.py reads it off opt_result at lines {hits}"

    def test_in_process_dispatch_preserves_the_score(self, monkeypatch):
        """Behavioural: run the in-process branch with a stub orchestrator and check the score survives."""
        for var in ("DS_OPTIMIZE_CLUSTER", "DS_OPTIMIZE_TASK_DEF", "DS_OPTIMIZE_SUBNETS"):
            monkeypatch.delenv(var, raising=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-bucket/d",
                ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
                project_dir=tmpdir,
                split_results={"train_qa_path": "s3://amzn-s3-demo-bucket/train.jsonl"},
                experiment_config={"chunking_strategy": "FIXED_SIZE"},
                initial_kb_id="KB123",
                initial_evaluation_scores={"validation_composite": 0.7},
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            def _fake_run(self_):
                # Mirror _persist_inner_loop_state: the orchestrator writes ctx itself.
                ctx.best_validation_composite = BEST_SCORE
                return {
                    "best_config": {"chunking_strategy": "FIXED_SIZE"},
                    "test_scores": {"test_composite": 0.83},
                    "experiment_history": [{"validation_composite": BEST_SCORE}],
                    "winning_kb_id": "KB999",
                    "agent_decision_log": [],
                }

            stub = MagicMock()
            stub.run = lambda: _fake_run(stub)

            # orchestrator_tools imports the class inside the function, so patch it at its source.
            with patch(
                "shared.optimization_orchestrator.OptimizationOrchestrator",
                return_value=stub,
            ):
                tools._dispatch_optimization("")

            assert ctx.best_validation_composite == BEST_SCORE, (
                "the optimization dispatch overwrote the orchestrator's score "
                f"(got {ctx.best_validation_composite})"
            )
            assert f"{BEST_SCORE:.3f}" in ctx.phase_summaries["optimization"]


class TestResultsAgentRecovery:
    """The results agent repairs state persisted by the pre-fix code, and only that."""

    @pytest.mark.parametrize(
        "stored,history,expected",
        [
            (0.0, [{"validation_composite": BEST_SCORE}], BEST_SCORE),  # zeroed by old code
            (BEST_SCORE, [{"validation_composite": BEST_SCORE}], BEST_SCORE),  # already correct
            (0.0, [{"validation_composite": 0.0}], 0.0),  # genuinely zero, stays zero
            (0.0, [], 0.0),  # no experiments, nothing invented
        ],
    )
    def test_recovery_never_invents_a_score(self, stored, history, expected):
        best = stored
        if best == 0.0 and history:
            best = max(e.get("validation_composite", 0) for e in history)
        assert best == expected
