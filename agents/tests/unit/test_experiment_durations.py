"""Unit tests that each experiment's duration is measured, never a stand-in 0.

MaterializationOrchestrator.run() records one ExperimentDurationSeconds value with
the time of each node that ran. The baseline (exp-001) is seeded from that value,
or None when it was not measured, and a shard writer names its running node so
/status can show live progress during the inline materialization.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from shared.experiment_naming import MATERIALIZATION_PHASE
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.models import ExperimentConfig
from shared.observability import Observability, S3MetricSink
from shared.optimization_orchestrator import OptimizationOrchestrator


class _CollectingSink(S3MetricSink):
    """Keep every checkpointed payload in memory."""

    def __init__(self) -> None:  # pylint: disable=super-init-not-called
        self.payloads: List[Dict[str, Any]] = []

    def write(self, payload: Dict[str, Any]) -> None:
        self.payloads.append(payload)


def _orchestrator(
    experiment_id: Any, sink: _CollectingSink
) -> MaterializationOrchestrator:
    inst = MaterializationOrchestrator.__new__(MaterializationOrchestrator)
    inst.logger = logging.getLogger("test.durations")
    inst.experiment_id = experiment_id
    inst.stage_outcomes = []
    inst.observability = Observability("dur-session", sinks=[sink])
    inst._ingest_kb_node = lambda **_k: {"kb_id": "KB1"}
    inst._execute_experiment_node = lambda **_k: {
        "training_answers": [],
        "validation_answers": [],
    }
    inst._dspy_optimization_node = lambda **_k: {}
    inst._compute_evaluation_node = lambda **_k: {"evaluation_scores": {}}
    return inst


def _run(inst: MaterializationOrchestrator, **kwargs: Any) -> Dict[str, Any]:
    inst.run(
        experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
        split_results={},
        phase_key="materialize_0",
        **kwargs,
    )
    (record,) = [r for r in inst.observability.rollup()["records"] if r.get("metric")]
    return record


class TestRunRecordsItsDuration:
    def test_only_the_nodes_that_ran_are_listed(self):
        record = _run(_orchestrator("exp-001", _CollectingSink()), run_dspy=False)
        assert record["metric"] == "ExperimentDurationSeconds"
        assert record["experiment_id"] == "exp-001"
        nodes = record["properties"]["node_durations"]
        assert set(nodes) == {"kb_creation", "qa_execution", "evaluation"}
        assert sum(nodes.values()) <= record["value"] + 0.1

    def test_dspy_and_reused_answers_change_the_node_list(self):
        record = _run(
            _orchestrator("exp-002", _CollectingSink()),
            run_dspy=True,
            prebuilt_answers={"training_answers": [], "validation_answers": []},
        )
        assert set(record["properties"]["node_durations"]) == {
            "kb_creation",
            "dspy",
            "evaluation",
        }

    def test_a_shard_writer_reports_each_node_as_it_starts(self):
        sink = _CollectingSink()
        _run(_orchestrator("exp-001", sink), run_dspy=True)
        assert [p.get("current_node") for p in sink.payloads] == [
            "kb_creation",
            "qa_execution",
            "dspy",
            "evaluation",
        ]

    def test_a_run_on_the_session_ledger_writes_no_node(self):
        # The DSPy trigger re-scores through run() without an experiment_id.
        sink = _CollectingSink()
        _run(_orchestrator(None, sink))
        assert sink.payloads == []


class TestBaselineSeed:
    def test_the_measured_duration_is_used(self):
        observability = Observability("dur-session")
        observability.record_value(
            MATERIALIZATION_PHASE,
            "materialization",
            "ExperimentDurationSeconds",
            1698.0,
            "Seconds",
            experiment_id="exp-001",
        )
        ctx = type("Ctx", (), {"observability": observability})()
        assert OptimizationOrchestrator._baseline_duration(ctx) == 1698.0

    def test_an_unmeasured_baseline_is_none_not_zero(self):
        empty = type("Ctx", (), {"observability": Observability("dur-session")})()
        assert OptimizationOrchestrator._baseline_duration(empty) is None
        assert OptimizationOrchestrator._baseline_duration(object()) is None

    def test_a_none_duration_reaches_the_optimizer_state(self):
        # This conversion runs on every iteration; a None used to fail validation.
        inst = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        summary = inst._to_experiment_summary(
            {
                "experiment_id": "exp-001",
                "config": {"generator_model": "claude-sonnet-v4.5"},
                "duration_seconds": None,
            }
        )
        assert summary.duration_seconds is None
