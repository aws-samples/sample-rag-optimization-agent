"""Unit tests for the group-4 breaker wiring: quota refusal and score integrity.

Covers the knowledge-base quota dispatch refusal (fresh, resumed, fail-open), the
zero-coverage judge guard, the report's degradations note, the one throttling
classifier in the submission retry, and the re-raise-the-original-error changes in
the RAG retry, the ingestion poll loop, and retrieval validation.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.context import Context
from ds_agent.tools.orchestrator_tools import OrchestratorTools
from shared.circuit_breaker import ErrorClass
from shared.evaluation import (
    JudgeIncompleteError,
    _submit_with_retry,
    require_judge_coverage,
)
from shared.ingestion_workflow import BedrockKBIngestionWorkflow


class _ClientError(Exception):
    """Minimal botocore-shaped error carrying a response Error Code."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.response = {"Error": {"Code": code}}


def _tools(**ctx_kwargs) -> tuple[OrchestratorTools, Context]:
    defaults = {
        "data_source": "s3://amzn-s3-demo-bucket/data/",
        "ground_truth_dataset": "s3://amzn-s3-demo-bucket/qa.jsonl",
        "score_target": 0.85,
    }
    defaults.update(ctx_kwargs)
    ctx = Context(**defaults)
    factory = MagicMock()
    factory.ctx = ctx
    return OrchestratorTools(factory=factory), ctx


class TestQuotaDispatchRefusal:
    """D9: the quota check refuses before either launch branch, and fails open."""

    @pytest.mark.parametrize("initial_kb_id", ["", "kb-existing"])
    def test_refuses_fresh_and_resumed_dispatch(self, initial_kb_id):
        tools, _ctx = _tools(initial_kb_id=initial_kb_id)
        message = "The account holds 98 of 100 knowledge bases (headroom 5)."
        with patch(
            "shared.circuit_breaker.check_kb_quota", return_value=message
        ), patch("ds_agent.utils.aws.get_boto3_session", return_value=MagicMock()):
            result = tools._dispatch_optimization("", phase="optimization")
        assert result["status"] == "refused"
        assert result["check"] == "kb_quota_headroom"
        assert result["error"] == message

    def test_a_failed_count_fails_open_and_records_a_degradation(self):
        tools, ctx = _tools(initial_kb_id="", experiment_config=None)
        ctx.observability = MagicMock()
        with patch(
            "shared.circuit_breaker.check_kb_quota",
            side_effect=_ClientError("AccessDeniedException"),
        ), patch("ds_agent.utils.aws.get_boto3_session", return_value=MagicMock()):
            result = tools._dispatch_optimization("", phase="optimization")
        # It continued past the quota block to the next guard rather than refusing.
        assert result["check"] == "no_experiment_configuration"
        ctx.observability.record_degradation.assert_called_once()
        kwargs = ctx.observability.record_degradation.call_args.kwargs
        assert kwargs["step"] == "kb_quota_check"
        assert kwargs["reason"] == ErrorClass.IAM_PERMISSION.value


class TestRequireJudgeCoverage:
    """D6: a weighted dimension scored for no question fails the stage."""

    def test_zero_coverage_raises(self):
        result = {"coverage": {"correctness": [0, 50], "completeness": [50, 50]}}
        with pytest.raises(JudgeIncompleteError) as exc:
            require_judge_coverage(result, "val")
        assert "correctness" in str(exc.value)
        assert "val" in str(exc.value)

    def test_full_coverage_passes(self):
        result = {
            "coverage": {
                "correctness": [50, 50],
                "completeness": [49, 50],
                "faithfulness": [50, 50],
                "helpfulness": [48, 50],
            }
        }
        require_judge_coverage(result, "train")  # does not raise

    def test_empty_or_missing_coverage_is_skipped(self):
        require_judge_coverage({"coverage": {}}, "test")  # empty split
        require_judge_coverage({}, "test")  # no coverage map at all


class TestDegradationsNote:
    """The report lists recorded degradations, and stays silent when there are none."""

    def _agent(self, ctx):
        from ds_agent.agents.results_agent import ResultsAgent

        return ResultsAgent(model=MagicMock(), tools=[], ctx=ctx)

    def _ctx(self):
        return Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
        )

    def test_lists_each_degradation(self):
        ctx = self._ctx()
        ctx.observability = MagicMock()
        ctx.observability.rollup.return_value = {
            "degradations": [
                {
                    "phase": "materialize_0",
                    "role": "llm_judge_batch",
                    "reason": "dropped_scores",
                    "count": 7,
                }
            ]
        }
        note = self._agent(ctx)._degradations_note()
        assert "DEGRADATIONS" in note
        assert "materialize_0" in note
        assert "llm_judge_batch" in note
        assert "dropped_scores" in note
        assert "7" in note

    def test_empty_when_no_degradations(self):
        ctx = self._ctx()
        ctx.observability = MagicMock()
        ctx.observability.rollup.return_value = {"degradations": []}
        assert self._agent(ctx)._degradations_note() == ""

    def test_empty_when_no_substrate(self):
        ctx = self._ctx()
        ctx.observability = None
        assert self._agent(ctx)._degradations_note() == ""


class TestSubmitRetryClassification:
    """D7: one classifier decides the submission retry."""

    def _kwargs(self):
        return dict(
            bedrock_client=MagicMock(),
            job_name="j",
            role_arn="arn:role",
            evaluator_model="judge",
            input_s3_uri="s3://amzn-s3-demo-bucket/in",
            output_s3_uri="s3://amzn-s3-demo-bucket/out",
            rag_source_id="src",
            dataset_name="ds",
            phase_key="test_evaluation",
        )

    def test_throttling_is_retried(self):
        with patch("shared.evaluation.time.sleep"), patch(
            "shared.evaluation._submit_evaluation_job",
            side_effect=[_ClientError("ThrottlingException"), "arn:job"],
        ) as submit:
            arn = _submit_with_retry(base_backoff=0.0, **self._kwargs())
        assert arn == "arn:job"
        assert submit.call_count == 2

    def test_non_throttling_raises_without_retry(self):
        with patch("shared.evaluation.time.sleep"), patch(
            "shared.evaluation._submit_evaluation_job",
            side_effect=_ClientError("AccessDeniedException"),
        ) as submit:
            with pytest.raises(_ClientError):
                _submit_with_retry(base_backoff=0.0, **self._kwargs())
        assert submit.call_count == 1


class TestInvokeWithRetryReRaise:
    """D7: on exhaustion the RAG retry re-raises the original error, not a ValueError."""

    def test_exhaustion_keeps_the_original_type(self):
        from shared.materialization_orchestrator import MaterializationOrchestrator

        inst = MaterializationOrchestrator.__new__(MaterializationOrchestrator)
        inst.logger = logging.getLogger("test.invoke")
        rag_chain = MagicMock()
        rag_chain.invoke.side_effect = _ClientError("ServiceUnavailableException")
        with patch("shared.materialization_orchestrator.time.sleep"):
            with pytest.raises(_ClientError):
                inst._MaterializationOrchestrator__invoke_with_retry(rag_chain, "q", 0)
        assert rag_chain.invoke.call_count == 4  # MAX_RETRIES + 1


class TestIngestionReRaise:
    """D7: the poll loop and retrieval validation re-raise instead of masking."""

    def _workflow(self) -> BedrockKBIngestionWorkflow:
        inst = BedrockKBIngestionWorkflow.__new__(BedrockKBIngestionWorkflow)
        inst.logger = logging.getLogger("test.ingest")
        inst.workflow_config = {"poll_interval_seconds": 30}
        inst.bedrock_agent_client = MagicMock()
        inst.bedrock_runtime_client = MagicMock()
        return inst

    def test_poll_loop_reraises_the_final_poll_error(self):
        wf = self._workflow()
        wf.bedrock_agent_client.get_ingestion_job.side_effect = _ClientError(
            "InternalServerException"
        )
        with patch("shared.ingestion_workflow.time.sleep"):
            with pytest.raises(_ClientError):
                wf._poll_ingestion_status("kb", "ds", "job", timeout_minutes=1)

    def test_poll_loop_times_out_when_polls_succeed(self):
        wf = self._workflow()
        wf.bedrock_agent_client.get_ingestion_job.return_value = {
            "ingestionJob": {"status": "IN_PROGRESS", "statistics": {}}
        }
        with patch("shared.ingestion_workflow.time.sleep"):
            with pytest.raises(TimeoutError):
                wf._poll_ingestion_status("kb", "ds", "job", timeout_minutes=1)

    def test_validate_retrieval_reraises_the_final_error(self):
        wf = self._workflow()
        wf.bedrock_runtime_client.retrieve.side_effect = _ClientError(
            "AccessDeniedException"
        )
        with patch("shared.ingestion_workflow.time.sleep"):
            with pytest.raises(_ClientError):
                wf._validate_retrieval("kb")

    def test_validate_retrieval_returns_on_a_genuine_zero_result(self):
        wf = self._workflow()
        wf.bedrock_runtime_client.retrieve.return_value = {"retrievalResults": []}
        with patch("shared.ingestion_workflow.time.sleep"):
            result = wf._validate_retrieval("kb")
        assert result == {"retrieval_validated": False, "result_count": 0}
