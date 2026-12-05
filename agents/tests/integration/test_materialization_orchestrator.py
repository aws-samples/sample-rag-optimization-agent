"""test_materialization_orchestrator.py - Integration tests for Phase 2 orchestrator.

Tests the full MaterializationOrchestrator flow (ingest KB → execute experiment →
DSPy optimization → compute evaluation) with real AWS resources and real Bedrock KB.
Requires env.properties to be sourced before running.

Usage:
    source .venv/bin/activate
    source env.properties
    python -m pytest tests/integration/test_materialization_orchestrator.py -v
"""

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
from ds_agent.utils.aws import (
    get_boto3_client_config,
    get_boto3_session,
    get_logger,
    get_session_id,
)
from shared.config import DSConfig
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.models import ExperimentConfig

logger = get_logger(f"{__name__}.TestMaterializationOrchestrator")

# Test data — real S3 paths from env or defaults matching the project fixtures
S3_BUCKET: str = os.environ.get("DS_S3_BUCKET", "")
DATA_SOURCE: str = os.environ.get(
    "DS_TEST_DATA_SOURCE",
    os.environ.get("DS_TEST_DATA_SOURCE", ""),
)
TASK_DESCRIPTION: str = (
    "Financial analysis chatbot for Amazon EDGAR filings "
    "to answer investor questions about quarterly earnings"
)
QA_DATASET: str = os.environ.get(
    "DS_TEST_QA_DATASET",
    os.environ.get("DS_TEST_GROUND_TRUTH", ""),
)


def _get_test_split_results() -> dict:
    """Build split_results pointing to pre-existing test Q&A files on S3.

    Looks for split files produced by a prior Phase 1 run. Requires
    DS_TEST_SESSION_ID env var to be set.

    Returns:
        Dict with train_qa_path, val_qa_path, test_qa_path S3 URIs

    Raises:
        ValueError: If DS_TEST_SESSION_ID is not set
    """
    fixture_session = os.environ.get(
        "DS_TEST_SESSION_ID", ""
    )
    if not fixture_session:
        raise ValueError(
            "DS_TEST_SESSION_ID env var is required — "
            "run Phase 1 first to produce split files, "
            "then set this to the session ID"
        )

    base = f"s3://{S3_BUCKET}/sessions/{fixture_session}/splits"
    return {
        "train_qa_path": f"{base}/train_qa.jsonl",
        "val_qa_path": f"{base}/val_qa.jsonl",
        "test_qa_path": f"{base}/test_qa.jsonl",
    }


def _get_test_experiment_config() -> ExperimentConfig:
    """Build a minimal ExperimentConfig for testing.

    Uses conservative defaults: haiku model (cheap), small K,
    FIXED_SIZE chunking. Override via env vars if needed.

    Returns:
        The parsed ExperimentConfig, which is what run() takes.
    """
    model = os.environ.get(
        "DS_TEST_GENERATOR_MODEL", "claude-haiku-v4.5"
    )
    return ExperimentConfig(
        generator_model=model,
        temperature=0.1,
        prompt_template="",
        prompt_template_version="v1",
        retriever_k=5,
        search_type="SEMANTIC",
        chunking_strategy="FIXED_SIZE",
        chunk_size_tokens=512,
        chunk_overlap_pct=10,
        embedding_model="amazon.titan-embed-text-v2:0",
    )


class TestMaterializationOrchestratorEndToEnd(unittest.TestCase):
    """Integration test for the full Phase 2 flow.

    Runs the complete 4-node graph (ingest KB → execute experiment →
    DSPy optimization (skipped) → compute evaluation) with real AWS
    resources. DSPy is disabled (run_dspy=False) to keep cost low.
    """

    def setUp(self) -> None:
        """Set up test fixtures with real configuration."""
        super().setUp()
        self.session_id = get_session_id()
        self.config = DSConfig()
        self.split_results = _get_test_split_results()
        self.experiment_config = _get_test_experiment_config()
        self.ctx = Context(
            project_dir=tempfile.mkdtemp(),
            session_id=self.session_id,
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            s3_paths=S3Paths(bucket=S3_BUCKET, session_id=self.session_id),
        )
        self.factory = DSAgentFactory(ctx=self.ctx)
        logger.info(
            "Test setup — session: %s, model: %s",
            self.session_id,
            self.experiment_config.generator_model,
        )

    def test_full_phase2_flow_no_dspy(self) -> None:
        """Test full Phase 2 flow with DSPy disabled."""
        orchestrator = MaterializationOrchestrator(
            config=self.config,
            session_id=self.session_id,
            factory=self.factory,
            ctx=self.ctx,
        )

        result = orchestrator.run(
            experiment_config=self.experiment_config,
            split_results=self.split_results,
            phase_key="materialize_1",
            run_dspy=False,
        )

        # ── Top-level return structure ──
        self.assertIn("evaluation_scores", result)
        self.assertIn("kb_id", result)
        self.assertIn("optimized_prompt", result)
        self.assertIn("experiment_config", result)
        self.assertIsNotNone(result["evaluation_scores"])
        self.assertIsNotNone(result["kb_id"])
        self.assertIsNotNone(result["experiment_config"])

        # Validate each component
        self.__validate_evaluation_scores(result["evaluation_scores"])
        self.__validate_kb_id(result["kb_id"])
        self.__validate_experiment_config(result["experiment_config"])
        self.__validate_audit_log()
        self.__verify_s3_artifacts_exist()

    def __validate_evaluation_scores(self, scores: dict) -> None:
        """Validate evaluation_scores structure and value ranges.

        Args:
            scores: evaluation_scores dict from orchestrator run()
        """
        # Required top-level keys
        for key in [
            "training_composite",
            "validation_composite",
            "training_metrics",
            "validation_metrics",
        ]:
            self.assertIn(key, scores)

        # Composite scores must be between 0 and 1
        self.assertGreaterEqual(scores["training_composite"], 0.0)
        self.assertLessEqual(scores["training_composite"], 1.0)
        self.assertGreaterEqual(scores["validation_composite"], 0.0)
        self.assertLessEqual(scores["validation_composite"], 1.0)

        # Metrics dicts must have all 5 metric keys
        for split_name in ["training_metrics", "validation_metrics"]:
            metrics = scores[split_name]
            for metric_key in [
                "recall_over_words",
                "correctness",
                "completeness",
                "faithfulness",
                "helpfulness",
            ]:
                self.assertIn(metric_key, metrics)
                self.assertGreaterEqual(metrics[metric_key], 0.0)
                self.assertLessEqual(metrics[metric_key], 1.0)

        # Per-question scores are no longer in evaluation_scores: they move to the
        # exp-N sibling artifact (per_question_scores.json) to keep pipeline_state a
        # clean birds-eye view. They must NOT appear here.
        self.assertNotIn("training_per_question", scores)
        self.assertNotIn("validation_per_question", scores)

        logger.info(
            "Evaluation scores — train: %.4f, val: %.4f",
            scores["training_composite"],
            scores["validation_composite"],
        )

    def __validate_kb_id(self, kb_id: str) -> None:
        """Validate KB ID is a non-empty string.

        Args:
            kb_id: Bedrock Knowledge Base ID from orchestrator run()
        """
        self.assertIsInstance(kb_id, str)
        self.assertGreater(len(kb_id), 0)
        logger.info("KB ID: %s", kb_id)

    def __validate_experiment_config(self, exp: dict) -> None:
        """Validate experiment_config is parseable and has valid values.

        Args:
            exp: Experiment config dict from orchestrator run()
        """
        experiment_config = ExperimentConfig(**exp)
        self.assertIn(
            experiment_config.chunking_strategy,
            ["FIXED_SIZE", "HIERARCHICAL", "SEMANTIC", "NONE"],
        )
        self.assertIn(
            experiment_config.search_type, ["SEMANTIC", "HYBRID"]
        )
        self.assertGreaterEqual(experiment_config.retriever_k, 1)
        self.assertTrue(len(experiment_config.generator_model) > 0)

        logger.info(
            "ExperimentConfig — model: %s, chunking: %s, k: %d",
            experiment_config.generator_model,
            experiment_config.chunking_strategy,
            experiment_config.retriever_k,
        )

    def __validate_audit_log(self) -> None:
        """Validate Context audit log has phase events."""
        self.assertGreater(len(self.ctx.log), 0)
        actions = [e["action"] for e in self.ctx.log]
        # Materialization should log at least ingest and evaluation steps
        self.assertTrue(
            any("ingest" in a or "materialize" in a for a in actions),
            f"Expected materialization actions in log, got: {actions}",
        )

    def __verify_s3_artifacts_exist(self) -> None:
        """Verify that experiment answers were persisted to S3."""
        session = get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)

        prefix = f"sessions/{self.session_id}/experiments/exp-1/"
        for filename in [
            "training_answers.json",
            "validation_answers.json",
        ]:
            s3_key = f"{prefix}{filename}"
            response = s3_client.head_object(
                Bucket=S3_BUCKET, Key=s3_key
            )
            self.assertGreater(
                response["ContentLength"],
                0,
                f"S3 file is empty: s3://{S3_BUCKET}/{s3_key}",
            )

        logger.info(
            "S3 artifacts verified at sessions/%s/experiments/exp-1/",
            self.session_id,
        )


class TestMaterializationOrchestratorErrorHandling(unittest.TestCase):
    """Integration tests for error handling and fail-fast behavior."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        super().setUp()
        self.session_id = get_session_id()
        self.config = DSConfig()

    def test_invalid_split_paths_fails_fast(self) -> None:
        """Test fail-fast when split S3 paths are inaccessible."""
        ctx = Context(
            project_dir=tempfile.mkdtemp(),
            session_id=self.session_id,
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            s3_paths=S3Paths(bucket=S3_BUCKET, session_id=self.session_id),
        )
        factory = DSAgentFactory(ctx=ctx)
        orchestrator = MaterializationOrchestrator(
            config=self.config,
            session_id=self.session_id,
            factory=factory,
            ctx=ctx,
        )

        bad_splits = {
            "train_qa_path": "s3://amzn-s3-demo-nonexistent-bucket/fake_train.jsonl",
            "val_qa_path": "s3://amzn-s3-demo-nonexistent-bucket/fake_val.jsonl",
            "test_qa_path": "s3://amzn-s3-demo-nonexistent-bucket/fake_test.jsonl",
        }

        with self.assertRaises(Exception):
            orchestrator.run(
                experiment_config=_get_test_experiment_config(),
                split_results=bad_splits,
                phase_key="materialize_err",
                run_dspy=False,
            )

        logger.info("Fail-fast with inaccessible split paths confirmed")

    def test_invalid_model_name_fails_fast(self) -> None:
        """Test fail-fast when generator_model is not in config.json."""
        ctx = Context(
            project_dir=tempfile.mkdtemp(),
            session_id=self.session_id,
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            s3_paths=S3Paths(bucket=S3_BUCKET, session_id=self.session_id),
        )
        factory = DSAgentFactory(ctx=ctx)
        orchestrator = MaterializationOrchestrator(
            config=self.config,
            session_id=self.session_id,
            factory=factory,
            ctx=ctx,
        )

        # A valid ExperimentConfig — generator_model is a free-form string, so this only
        # fails later, at the config.json lookup, which is what this test asserts.
        bad_config = _get_test_experiment_config().model_copy(
            update={"generator_model": "nonexistent-model-xyz"}
        )

        # Need valid split paths for this to reach the model lookup
        fixture_session = os.environ.get("DS_TEST_SESSION_ID", "")
        if not fixture_session:
            self.skipTest(
                "DS_TEST_SESSION_ID not set — "
                "cannot test model validation"
            )

        splits = _get_test_split_results()

        with self.assertRaises(Exception):
            orchestrator.run(
                experiment_config=bad_config,
                split_results=splits,
                phase_key="materialize_err",
                run_dspy=False,
            )

        logger.info(
            "Fail-fast with invalid model name confirmed"
        )


if __name__ == "__main__":
    unittest.main()
