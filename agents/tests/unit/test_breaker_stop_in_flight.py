"""Unit tests for group-6: stopping in-flight work on a failure.

Covers the judge poll cancelling on the stop event, stopping a sibling split's
still-running jobs when a later submission fails, the QA pool cancelling queued
questions, and the COPRO metric recording each judge-failure class.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from shared import evaluation
from shared.evaluation import (
    JudgeCancelledError,
    _poll_evaluation_job,
    _stop_unfinished_jobs,
    compute_llm_judge_scores,
)
from shared.materialization_orchestrator import _make_rag_metric


class _ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class TestPollCancel:
    """D22: a set stop event ends the poll with JudgeCancelledError."""

    def test_poll_raises_when_the_event_is_set(self):
        client = MagicMock()
        client.get_evaluation_job.return_value = {"status": "InProgress"}
        event = threading.Event()
        event.set()
        with pytest.raises(JudgeCancelledError):
            _poll_evaluation_job(
                bedrock_client=client,
                job_arn="job-arn",
                poll_interval=1,  # a set event makes wait() return at once regardless
                stop_event=event,
            )


class TestStopUnfinishedJobs:
    """D22: stop only the jobs not yet completed, and never raise."""

    def test_stops_only_incomplete_jobs(self):
        client = MagicMock()
        _stop_unfinished_jobs(
            client,
            [
                {"job_arn": "done", "completed": True},
                {"job_arn": "running", "completed": False},
            ],
        )
        client.stop_evaluation_job.assert_called_once_with(jobIdentifier="running")

    def test_a_stop_that_raises_is_swallowed(self):
        client = MagicMock()
        client.stop_evaluation_job.side_effect = _ClientError("InternalServerException")
        # Must not raise.
        _stop_unfinished_jobs(client, [{"job_arn": "running", "completed": False}])


class TestChunkFailureStopsSubmittedJobs:
    """D22: a later chunk's submission failure stops the earlier chunk's job."""

    def test_second_chunk_failure_stops_the_first_job_and_reraises(self, monkeypatch):
        monkeypatch.setattr(evaluation, "BEDROCK_EVAL_MAX_PROMPTS_PER_DATASET", 1)
        monkeypatch.setattr(
            evaluation, "_prepare_evaluation_dataset", lambda **_k: None
        )
        monkeypatch.setattr(
            evaluation, "_upload_dataset_to_s3", lambda **_k: "s3://b/in.jsonl"
        )
        monkeypatch.setattr(
            evaluation, "_count_batch_judge_tokens", lambda *a, **k: None
        )

        boom = RuntimeError("submit boom")
        monkeypatch.setattr(
            evaluation,
            "_submit_with_retry",
            MagicMock(side_effect=["job-0", boom]),
        )
        fake_client = MagicMock()
        session = type("S", (), {"client": lambda self, *a, **k: fake_client})()
        monkeypatch.setattr(evaluation, "get_boto3_session", lambda: session)
        monkeypatch.setattr(evaluation, "get_boto3_client_config", lambda: None)

        qa = [
            {"question": "q1", "generated_answer": "a1", "ground_truth_answer": "g1"},
            {"question": "q2", "generated_answer": "a2", "ground_truth_answer": "g2"},
        ]
        with pytest.raises(RuntimeError, match="submit boom"):
            compute_llm_judge_scores(
                qa_results=qa,
                s3_bucket="amzn-s3-demo-bucket",
                session_id="s",
                phase_key="materialize_0",
                split_name="train",
                evaluator_model="judge",
                role_arn="arn:role",
                generator_model_id="gen",
            )
        fake_client.stop_evaluation_job.assert_called_once_with(jobIdentifier="job-0")


class TestMakeRagMetricJudgeFailures:
    """D24: the composite metric records each sync-judge failure class and re-raises."""

    def _example(self):
        return type("Ex", (), {"question": "q", "context": "c", "answer": "gold"})()

    def _prediction(self):
        return type("Pred", (), {"answer": "model"})()

    def test_composite_failure_appends_class_and_reraises(self, monkeypatch):
        failures: List[str] = []
        metric = _make_rag_metric(
            "composite", "judge-id", MagicMock(), judge_failures=failures
        )
        monkeypatch.setattr(
            "shared.materialization_orchestrator.compute_sync_judge_scores",
            MagicMock(side_effect=_ClientError("ThrottlingException")),
        )
        with pytest.raises(_ClientError):
            metric(self._example(), self._prediction())
        assert failures == ["throttling"]

    def test_recall_path_never_touches_the_judge(self, monkeypatch):
        failures: List[str] = []
        metric = _make_rag_metric(
            "recall", "judge-id", MagicMock(), judge_failures=failures
        )
        called = MagicMock(side_effect=AssertionError("judge should not run"))
        monkeypatch.setattr(
            "shared.materialization_orchestrator.compute_sync_judge_scores", called
        )
        score = metric(self._example(), self._prediction())
        assert isinstance(score, float)
        assert failures == []


class TestQaPoolCancel:
    """D21: a worker exception shuts the pool down, so queued questions never start."""

    def test_a_failure_cancels_queued_questions(self, monkeypatch):
        from shared import materialization_orchestrator as mod
        from shared.materialization_orchestrator import MaterializationOrchestrator

        monkeypatch.setenv("DS_QA_PARALLEL_WORKERS", "2")
        monkeypatch.setattr(mod.ModelConfig, "from_llm_entry", lambda _e: MagicMock())

        invoked: List[str] = []
        lock = threading.Lock()

        class _FakeChain:
            def __init__(self, **_kwargs):
                pass

            def invoke(self, question, number_of_results=None):
                with lock:
                    invoked.append(question)
                if question == "poison":
                    raise ValueError("worker boom")
                return {"result": "ok", "source_documents": [], "usage": {}}

        monkeypatch.setattr(mod, "KnowledgeBaseRag", _FakeChain)

        inst = MaterializationOrchestrator.__new__(MaterializationOrchestrator)
        inst.logger = logging.getLogger("test.qa")
        inst.ctx = None
        inst.observability = None
        inst.experiment_id = None
        inst.config = MagicMock()
        inst.config.get_llm_entry_for_model.return_value = {}
        inst.config.get_rag_config.return_value = {"persona": ""}

        cfg = MagicMock()
        cfg.generator_model = "m"
        cfg.persona = ""
        cfg.retriever_k = 10
        cfg.search_type = "SEMANTIC"
        cfg.prompt_template = "p"

        # questions[0] is the warmup query (benign); the poison is deeper in the queue.
        questions: List[Dict[str, Any]] = [
            {"question": "ok", "ground_truth_answer": "g"}
        ]
        questions += [{"question": "poison", "ground_truth_answer": "g"}]
        questions += [
            {"question": f"q{i}", "ground_truth_answer": "g"} for i in range(98)
        ]

        with pytest.raises(ValueError, match="worker boom"):
            inst._run_qa_against_kb(questions, "KB1", cfg, phase="materialize_0")

        # cancel_futures stops the queue, so far fewer than 100 questions ran.
        assert len(invoked) < 100
