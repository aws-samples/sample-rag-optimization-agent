"""test_optimization_orchestrator_new.py - Integration tests for refactored Phase 3 orchestrator.

Tests the OptimizationOrchestrator with real AWS resources. Requires Phase 1+2
results to be pre-populated (DS_TEST_SESSION_ID env var must point to a completed
Phase 1+2 session).

Usage:
    source .venv/bin/activate
    source env.properties
    python -m pytest tests/integration/test_optimization_orchestrator_new.py -v
"""

import json
import os
import tempfile
import unittest

# pylint: disable=unused-import
try:
    import __setup__
except ModuleNotFoundError:
    import tests.integration.__setup__
# pylint: enable=unused-import

from ds_agent.agents.agent_factory import DSAgentFactory
from ds_agent.context import Context, S3Paths
from ds_agent.utils.aws import get_boto3_session, get_logger, get_session_id
from shared.config import DSConfig
from shared.experiment_naming import experiment_folder, experiment_id
from shared.materialization_orchestrator import (
    PER_QUESTION_SCORES_FILE,
)
from shared.optimization_orchestrator import OptimizationOrchestrator

logger = get_logger(f"{__name__}.TestOptimizationOrchestrator")

# Test data — real S3 paths from env or defaults matching the project fixtures
S3_BUCKET: str = os.environ.get("DS_S3_BUCKET", "")
DATA_SOURCE: str = os.environ.get(
    "DS_TEST_DATA_SOURCE",
    os.environ.get("DS_TEST_DATA_SOURCE", ""),
)
QA_DATASET: str = os.environ.get(
    "DS_TEST_QA_DATASET",
    os.environ.get("DS_TEST_GROUND_TRUTH", ""),
)
TASK_DESCRIPTION: str = (
    "Financial analysis chatbot for Amazon EDGAR filings "
    "to answer investor questions about quarterly earnings"
)


def _get_fixture_session() -> str:
    """Get the fixture session ID from env.

    Raises:
        unittest.SkipTest: If DS_TEST_SESSION_ID is not set
    """
    fixture_session = os.environ.get("DS_TEST_SESSION_ID", "")
    if not fixture_session:
        raise unittest.SkipTest(
            "DS_TEST_SESSION_ID env var is required — "
            "run Phase 1+2 first to produce split files and initial results, "
            "then set this to the session ID"
        )
    return fixture_session


def _get_test_split_results(fixture_session: str) -> dict:
    """Build split_results pointing to pre-existing test Q&A files on S3.

    Args:
        fixture_session: Session ID from a completed Phase 1 run.

    Returns:
        Dict with train_qa_path, val_qa_path, test_qa_path S3 URIs.
    """
    base = f"s3://{S3_BUCKET}/sessions/{fixture_session}/splits"
    return {
        "train_qa_path": f"{base}/train_qa.jsonl",
        "val_qa_path": f"{base}/val_qa.jsonl",
        "test_qa_path": f"{base}/test_qa.jsonl",
    }


def _get_test_per_question_scores() -> dict:
    """Synthetic exp-001 per-question scores, now stored in the S3 sibling artifact.

    Matches the {training_per_question, validation_per_question} shape that
    _build_scored_qa_list loads from experiments/exp-0/per_question_scores.json.
    recall_scores are zipped against the QA files (truncated to the shorter length).

    Returns:
        The per-question scores dict written to the exp-0 sibling in setUp.
    """
    import random
    random.seed(42)
    return {
        "training_per_question": {
            "recall_scores": [random.uniform(0.3, 0.9) for _ in range(900)],
        },
        "validation_per_question": {
            "recall_scores": [random.uniform(0.3, 0.9) for _ in range(220)],
        },
    }


def _get_test_initial_results() -> dict:
    """Build minimal initial_results for optimization.

    Per-question scores are no longer part of initial_results: they moved to the
    exp-0 S3 sibling artifact (see _get_test_per_question_scores, seeded in setUp).

    Returns:
        Dict with evaluation_scores and experiment_config.
    """
    return {
        "evaluation_scores": {
            "training_composite": 0.55,
            "validation_composite": 0.50,
            "training_metrics": {
                "recall_over_words": 0.6,
                "correctness": 0.5,
                "completeness": 0.5,
                "faithfulness": 0.6,
                "helpfulness": 0.5,
            },
            "validation_metrics": {
                "recall_over_words": 0.55,
                "correctness": 0.45,
                "completeness": 0.45,
                "faithfulness": 0.55,
                "helpfulness": 0.45,
            },
        },
        "kb_id": "placeholder-kb-id",
        "experiment_config": {
            "generator_model": os.environ.get(
                "DS_TEST_GENERATOR_MODEL", "claude-haiku-v4.5"
            ),
            "temperature": 0.1,
            "prompt_template": "",
            "prompt_template_version": "v1",
            "retriever_k": 5,
            "search_type": "SEMANTIC",
            "chunking_strategy": "FIXED_SIZE",
            "chunk_size_tokens": 512,
            "chunk_overlap_pct": 10,
            "embedding_model": "amazon.titan-embed-text-v2:0",
        },
    }


def _get_test_eda_findings() -> dict:
    """Build minimal EDA findings dict for optimization context."""
    return {
        "document_structure": {
            "avg_pages": 15,
            "doc_types": ["10-K", "10-Q"],
        },
        "qa_analysis": {
            "total_pairs": 50,
            "question_topics": ["revenue", "expenses", "guidance"],
        },
        "stratification_reasoning": (
            "Data contains 50 Q&A pairs from Amazon EDGAR filings. "
            "Documents are 10-K and 10-Q reports, average 15 pages. "
            "Questions focus on revenue, expenses, and guidance."
        ),
    }


class TestOptimizationOrchestratorSmallBudget(unittest.TestCase):
    """Integration test for Phase 3 with a small experiment budget.

    Uses max_experiments=5 to keep cost low while testing the full
    optimization loop. Requires Phase 1+2 artifacts from a prior run.
    """

    def setUp(self) -> None:
        """Set up test fixtures with real configuration."""
        super().setUp()
        self.fixture_session = _get_fixture_session()
        self.session_id = get_session_id()
        self.config = DSConfig()
        self.ctx = Context(
            project_dir=tempfile.mkdtemp(),
            session_id=self.session_id,
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            score_target=0.85,
            max_experiments=5,  # Small budget for testing
            s3_paths=S3Paths(bucket=S3_BUCKET, session_id=self.session_id),
        )
        self.factory = DSAgentFactory(ctx=self.ctx)
        self.split_results = _get_test_split_results(self.fixture_session)
        self.initial_results = _get_test_initial_results()
        self.eda_findings = _get_test_eda_findings()

        # Per-question scores moved out of pipeline_state into the baseline's exp-001 S3
        # sibling artifact; _build_scored_qa_list loads them from there, so seed it for this
        # test session (mirrors what the initial build persists in the real pipeline).
        if S3_BUCKET:
            key = (
                f"{experiment_folder(self.session_id, experiment_id(0))}/"
                f"{PER_QUESTION_SCORES_FILE}"
            )
            get_boto3_session().client("s3").put_object(
                Bucket=S3_BUCKET,
                Key=key,
                Body=json.dumps(_get_test_per_question_scores()).encode("utf-8"),
            )

        logger.info(
            "Test setup — session: %s, fixture: %s, budget: %d",
            self.session_id,
            self.fixture_session,
            self.ctx.max_experiments,
        )

    def test_optimization_with_small_budget(self) -> None:
        """Test optimization loop runs within budget and improves or terminates."""
        orchestrator = OptimizationOrchestrator(
            factory=self.factory,
            ctx=self.ctx,
            save_state=self.ctx.save_state,
            config=self.config,
            session_id=self.session_id,
            split_results=self.split_results,
            initial_results=self.initial_results,
            eda_findings=self.eda_findings,
            task_description=TASK_DESCRIPTION,
        )

        result = orchestrator.run()

        # ── Must return a result dict ──
        self.assertIsNotNone(result)
        self.assertIsInstance(result, dict)

        # ── Must have ran at least 1 experiment ──
        self.assertGreater(self.ctx.optimization_budget_used, 0)
        self.assertLessEqual(
            self.ctx.optimization_budget_used, self.ctx.max_experiments
        )

        # ── Audit log should have optimization events ──
        self.assertGreater(len(self.ctx.log), 0)
        actions = [e["action"] for e in self.ctx.log]
        self.assertTrue(
            any("optim" in a or "experiment" in a for a in actions),
            f"Expected optimization actions in log, got: {actions}",
        )

        # ── Best config should be populated ──
        self.assertIsNotNone(self.ctx.best_config)
        self.assertGreater(self.ctx.best_validation_composite, 0.0)

        logger.info(
            "Optimization complete — experiments: %d, best_val: %.4f",
            self.ctx.optimization_budget_used,
            self.ctx.best_validation_composite,
        )


class TestOptimizationOrchestratorErrorHandling(unittest.TestCase):
    """Integration tests for error handling in Phase 3."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        super().setUp()
        self.session_id = get_session_id()
        self.config = DSConfig()

    def test_missing_split_results_fails(self) -> None:
        """Test that missing split results causes a clear failure."""
        ctx = Context(
            project_dir=tempfile.mkdtemp(),
            session_id=self.session_id,
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            score_target=0.85,
            max_experiments=3,
            s3_paths=S3Paths(bucket=S3_BUCKET, session_id=self.session_id),
        )
        factory = DSAgentFactory(ctx=ctx)

        bad_splits = {
            "train_qa_path": "s3://amzn-s3-demo-nonexistent/fake_train.jsonl",
            "val_qa_path": "s3://amzn-s3-demo-nonexistent/fake_val.jsonl",
            "test_qa_path": "s3://amzn-s3-demo-nonexistent/fake_test.jsonl",
        }

        orchestrator = OptimizationOrchestrator(
            factory=factory,
            ctx=ctx,
            save_state=ctx.save_state,
            config=self.config,
            session_id=self.session_id,
            split_results=bad_splits,
            initial_results=_get_test_initial_results(),
            eda_findings=_get_test_eda_findings(),
            task_description=TASK_DESCRIPTION,
        )

        with self.assertRaises(Exception):
            orchestrator.run()

        logger.info("Fail-fast with bad split paths confirmed")


if __name__ == "__main__":
    unittest.main()
