"""Unit tests that each stage reports a machine-readable outcome (spec 9, group 2).

MaterializationOrchestrator.run() records one outcome per stage attempt (ingest, qa,
judge), the DSPy node returns a stage_outcome from each run_dspy=True exit, a failed
DSPy stage skips the batch judge, and the child's stdout carries the outcomes.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from typing import Any, Dict, List

import pytest

from shared.circuit_breaker import ErrorClass
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.models import ExperimentConfig
from shared.observability import Observability


def _orch(**nodes: Any) -> MaterializationOrchestrator:
    inst = MaterializationOrchestrator.__new__(MaterializationOrchestrator)
    inst.logger = logging.getLogger("test.stage")
    inst.ctx = None
    inst.experiment_id = "exp-001"
    inst.stage_outcomes = []
    inst.observability = Observability("stage-session")
    inst.config = type("Cfg", (), {"get_dspy_config": lambda self: {}})()
    inst._ingest_kb_node = nodes.get("ingest", lambda **_k: {"kb_id": "KB1"})
    inst._execute_experiment_node = nodes.get(
        "qa", lambda **_k: {"training_answers": [], "validation_answers": []}
    )
    inst._dspy_optimization_node = nodes.get("dspy", lambda **_k: {})
    inst._compute_evaluation_node = nodes.get(
        "judge", lambda **_k: {"evaluation_scores": {"validation_composite": 0.8}}
    )
    return inst


def _run(inst: MaterializationOrchestrator, **kwargs: Any) -> Dict[str, Any]:
    return inst.run(
        experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
        split_results={},
        phase_key="materialize_0",
        **kwargs,
    )


def _stages(inst: MaterializationOrchestrator) -> List[tuple]:
    return [(o["stage"], o["status"]) for o in inst.stage_outcomes]


class TestRunRecordsEachStage:
    def test_a_healthy_run_records_ingest_and_qa_and_judge_applied(self):
        inst = _orch()
        result = _run(inst)
        assert _stages(inst) == [
            ("ingest", "applied"),
            ("qa", "applied"),
            ("judge", "applied"),
        ]
        assert result["stage_outcomes"] == inst.stage_outcomes

    def test_a_reused_kb_and_prebuilt_answers_record_no_ingest_or_qa(self):
        inst = _orch()
        _run(
            inst,
            skip_ingestion=True,
            kb_id="KB1",
            prebuilt_answers={"training_answers": [], "validation_answers": []},
        )
        assert _stages(inst) == [("judge", "applied")]

    def test_a_qa_failure_records_ingest_applied_qa_failed_and_no_judge(self):
        def boom(**_k):
            raise RuntimeError("qa blew up")

        inst = _orch(qa=boom)
        with pytest.raises(RuntimeError, match="qa blew up"):
            _run(inst)
        assert _stages(inst) == [("ingest", "applied"), ("qa", "failed")]
        assert inst.stage_outcomes[1]["error_class"] == ErrorClass.UNKNOWN.value

    def test_a_node_reraises_the_same_exception_object(self):
        sentinel = RuntimeError("exact object")

        def boom(**_k):
            raise sentinel

        inst = _orch(ingest=boom)
        with pytest.raises(RuntimeError) as caught:
            _run(inst)
        assert caught.value is sentinel


class TestDspyNodeOutcomes:
    """The three run_dspy=True exits each return a stage_outcome."""

    def _dspy_node(self, result: Dict[str, Any]):
        return lambda **_k: result

    def test_a_failed_dspy_skips_the_judge(self):
        judge_calls = []

        def judge(**_k):
            judge_calls.append(1)
            return {"evaluation_scores": {}}

        failed = {
            "stage_outcome": {
                "stage": "dspy",
                "status": "failed",
                "error_class": "cancelled",
            }
        }
        inst = _orch(dspy=self._dspy_node(failed), judge=judge)
        result = _run(inst, run_dspy=True)
        assert judge_calls == []  # the wasted judge never ran
        assert result["evaluation_scores"] is None
        assert result["stage_outcome"]["status"] == "failed"
        assert ("judge", "applied") not in _stages(inst)

    def test_an_applied_dspy_runs_the_judge(self):
        applied = {
            "optimized_prompt": "new",
            "training_answers": [],
            "validation_answers": [],
            "retrieval_resilience": {},
            "experiment_config": ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            "stage_outcome": {"stage": "dspy", "status": "applied"},
        }
        inst = _orch(dspy=self._dspy_node(applied))
        result = _run(inst, run_dspy=True)
        assert ("judge", "applied") in _stages(inst)
        assert result["stage_outcome"]["status"] == "applied"


class TestChildStdout:
    """run_single_experiment prints stage_outcomes and a classified error_class."""

    def _run_child(self, env_extra: Dict[str, str]) -> subprocess.CompletedProcess:
        import os
        import pathlib

        src = pathlib.Path(__file__).resolve().parents[2] / "src"
        env = {**os.environ, "PYTHONPATH": str(src), **env_extra}
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "shared.run_single_experiment",
                "--config-file",
                "/does/not/exist.json",
                "--split-results-file",
                "/nope.json",
                "--session-id",
                "child-session",
                "--iteration",
                "0",
            ],
            cwd=str(src.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_a_failure_before_the_orchestrator_prints_classified_empty_outcomes(self):
        # The config file is missing, so it fails before the orchestrator is built.
        proc = self._run_child({})
        assert proc.returncode == 1
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["status"] == "failed"
        assert payload["stage_outcomes"] == []
        assert "error_class" in payload


class TestQaStageRecordsConcurrency:
    """The qa stage records its worker count; ingest and judge stay empty."""

    def _qa(self, inst: MaterializationOrchestrator) -> Dict[str, Any]:
        return next(o for o in inst.stage_outcomes if o["stage"] == "qa")

    def test_qa_outcome_records_the_default_worker_count(self, monkeypatch):
        monkeypatch.delenv("DS_QA_PARALLEL_WORKERS", raising=False)
        inst = _orch()
        _run(inst)
        assert self._qa(inst)["concurrency"] == {"qa_threads": 20}

    def test_qa_concurrency_follows_the_env_override(self, monkeypatch):
        monkeypatch.setenv("DS_QA_PARALLEL_WORKERS", "8")
        inst = _orch()
        _run(inst)
        assert self._qa(inst)["concurrency"] == {"qa_threads": 8}

    def test_ingest_and_judge_concurrency_stay_empty(self):
        inst = _orch()
        _run(inst)
        empties = {
            o["stage"]: o["concurrency"]
            for o in inst.stage_outcomes
            if o["stage"] in ("ingest", "judge")
        }
        assert empties == {"ingest": {}, "judge": {}}
