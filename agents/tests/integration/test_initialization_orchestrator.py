"""test_initialization_orchestrator.py - Integration tests for Phase 1 orchestrator.

Tests the full InitializationOrchestrator flow (EDA split exploration → data splitting
→ EDA initial build) with real AWS resources and real MCP server on localhost:8000.
Requires env.properties to be sourced before running.

Usage:
    source .venv/bin/activate
    source env.properties
    python -m pytest tests/integration/test_initialization_orchestrator.py -v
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
from ds_agent.utils.aws import (
    get_boto3_client_config,
    get_boto3_session,
    get_logger,
    get_session_id,
)
from shared.config import DSConfig
from shared.initialization_orchestrator import InitializationOrchestrator
from shared.models import ExperimentConfig

logger = get_logger(f"{__name__}.TestInitializationOrchestrator")

# Test data — derive S3 paths from DS_S3_BUCKET env var (set via env.properties)
S3_BUCKET = os.environ.get("DS_S3_BUCKET", "")
DATA_SOURCE = os.environ.get(
    "DS_TEST_DATA_SOURCE",
    f"s3://{S3_BUCKET}/ds_agent_kb_raw/AMZN/",
)
QA_DATASET = os.environ.get(
    "DS_TEST_QA_DATASET",
    f"s3://{S3_BUCKET}/qa_data/ground_truth_AMZN_EDGAR.jsonl",
)
TASK_DESCRIPTION = (
    "Financial analysis chatbot for Amazon EDGAR filings "
    "to answer investor questions about quarterly earnings"
)


class TestInitializationOrchestratorEndToEnd(unittest.TestCase):
    """Integration test for the full Phase 1 flow.

    Runs the complete 3-node graph (EDA split exploration → data splitting →
    EDA initial build) with real AWS resources and real MCP server.
    Consolidated into one test to minimize BDA API calls (~10 min per run).
    """

    def setUp(self) -> None:
        """Set up test fixtures with real configuration."""
        super().setUp()
        self.session_id = get_session_id()
        self.config = DSConfig()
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
            "Test setup — session: %s, data_source: %s",
            self.session_id,
            DATA_SOURCE,
        )

    def test_full_phase1_flow(self) -> None:
        """Test full Phase 1 flow: split exploration → data splitting → initial build."""
        orchestrator = InitializationOrchestrator(
            user_inputs=self.ctx.user_inputs_dict(),
            factory=self.factory,
            ctx=self.ctx,
            config=self.config,
            session_id=self.session_id,
        )

        result = orchestrator.run()

        # ── Top-level return structure ──
        self.assertIn("experiment_config", result)
        self.assertIn("split_results", result)
        self.assertIsNotNone(result["experiment_config"])
        self.assertIsNotNone(result["split_results"])

        # Validate each component
        self.__validate_split_results(result["split_results"])
        self.__validate_experiment_config(result["experiment_config"])
        self.__validate_audit_log()
        self.__verify_s3_files_exist(result["split_results"])

    def __validate_split_results(self, split: dict) -> None:
        """Validate split_results structure, counts, and S3 paths.

        Args:
            split: Split results dict from orchestrator run()
        """
        # Required keys
        for key in [
            "train_qa_path",
            "val_qa_path",
            "test_qa_path",
            "split_metadata_path",
            "train_count",
            "val_count",
            "test_count",
            "total_count",
            "strategy",
            "train_doc_count",
            "val_doc_count",
            "test_doc_count",
        ]:
            self.assertIn(key, split)

        # Counts must be positive and sum correctly
        self.assertGreater(split["train_count"], 0)
        self.assertGreater(split["val_count"], 0)
        self.assertGreater(split["test_count"], 0)
        self.assertEqual(
            split["train_count"] + split["val_count"] + split["test_count"],
            split["total_count"],
        )

        # S3 paths must reference the correct session
        for path_key in ["train_qa_path", "val_qa_path", "test_qa_path"]:
            self.assertIn(self.session_id, split[path_key])

        self.assertGreater(split["train_doc_count"], 0)

        logger.info(
            "Split results — strategy: %s, total: %d, train: %d, val: %d, test: %d",
            split["strategy"],
            split["total_count"],
            split["train_count"],
            split["val_count"],
            split["test_count"],
        )

    def __validate_experiment_config(self, exp: dict) -> None:
        """Validate experiment_config is parseable and has valid field values.

        Args:
            exp: Experiment config dict from orchestrator run()
        """
        # Must be parseable into ExperimentConfig Pydantic model
        experiment_config = ExperimentConfig(**exp)

        self.assertIn(
            experiment_config.chunking_strategy,
            ["FIXED_SIZE", "HIERARCHICAL", "SEMANTIC", "NONE"],
        )
        self.assertIn(experiment_config.search_type, ["SEMANTIC", "HYBRID"])
        self.assertGreaterEqual(experiment_config.retriever_k, 1)
        self.assertLessEqual(experiment_config.retriever_k, 50)
        self.assertGreaterEqual(experiment_config.temperature, 0.0)
        self.assertLessEqual(experiment_config.temperature, 1.0)
        self.assertGreater(experiment_config.chunk_size_tokens, 0)
        self.assertTrue(len(experiment_config.generator_model) > 0)

        logger.info(
            "ExperimentConfig — model: %s, chunking: %s, k: %d, temp: %.2f",
            experiment_config.generator_model,
            experiment_config.chunking_strategy,
            experiment_config.retriever_k,
            experiment_config.temperature,
        )

    def __validate_audit_log(self) -> None:
        """Validate Context audit log has phase events."""
        self.assertGreater(len(self.ctx.log), 0)
        actions = [e["action"] for e in self.ctx.log]
        self.assertIn("eda_split_exploration", actions)
        self.assertIn("eda_initial_build", actions)

    def __verify_s3_files_exist(self, split_results: dict) -> None:
        """Verify that split JSONL files and metadata were uploaded to S3.

        Args:
            split_results: Split results dict with S3 paths
        """
        session = get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)

        s3_paths = [
            split_results["train_qa_path"],
            split_results["val_qa_path"],
            split_results["test_qa_path"],
            split_results["split_metadata_path"],
        ]

        for s3_uri in s3_paths:
            # Parse s3://amzn-s3-demo-bucket/key
            parts = s3_uri.replace("s3://", "").split("/", 1)
            if len(parts) != 2:
                self.fail(f"Malformed S3 URI: {s3_uri}")
            bucket = parts[0]
            key = parts[1]

            response = s3_client.head_object(Bucket=bucket, Key=key)
            self.assertGreater(
                response["ContentLength"],
                0,
                f"S3 file is empty: {s3_uri}",
            )

        # Validate split_metadata.json content
        meta_parts = (
            split_results["split_metadata_path"].replace("s3://", "").split("/", 1)
        )
        if len(meta_parts) != 2:
            self.fail(f"Malformed S3 URI: {split_results['split_metadata_path']}")
        meta_response = s3_client.get_object(Bucket=meta_parts[0], Key=meta_parts[1])
        metadata = json.loads(meta_response["Body"].read().decode("utf-8"))
        self.assertIn("strategy", metadata)
        self.assertIn("counts", metadata)
        self.assertIn("actual_ratios", metadata)

        logger.info("All %d S3 split files verified", len(s3_paths))


class TestInitializationOrchestratorErrorHandling(unittest.TestCase):
    """Integration tests for error handling and fail-fast behavior.

    Tests that the orchestrator fails with clear messages when given bad inputs.
    These tests are fast — no BDA calls.
    """

    def setUp(self) -> None:
        """Set up test fixtures."""
        super().setUp()
        self.session_id = get_session_id()
        self.config = DSConfig()

    def test_insufficient_data_fails_fast(self) -> None:
        """Test fail-fast when Q&A dataset has fewer than 10 pairs."""
        ctx = Context(
            project_dir=tempfile.mkdtemp(),
            session_id=self.session_id,
            data_source=DATA_SOURCE,
            ground_truth_dataset="s3://amzn-s3-demo-bucket/fake.jsonl",
            task_description=TASK_DESCRIPTION,
            s3_paths=S3Paths(bucket=S3_BUCKET, session_id=self.session_id),
        )
        factory = DSAgentFactory(ctx=ctx)
        orchestrator = InitializationOrchestrator(
            user_inputs=ctx.user_inputs_dict(),
            factory=factory,
            ctx=ctx,
            config=self.config,
            session_id=self.session_id,
        )

        with self.assertRaises(Exception):
            orchestrator.run()

        logger.info("Fail-fast with inaccessible data confirmed")


if __name__ == "__main__":
    unittest.main()
