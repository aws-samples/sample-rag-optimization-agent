"""test_end_to_end.py - End-to-end integration test for the full CLI flow.

Tests the complete ds-chat pipeline: CLIParams → build_context_and_factory() →
factory.orchestrator() → run_command() dispatch. Validates that the refactored
entry point correctly wires Context, Factory, and Orchestrator together.

Usage:
    source .venv/bin/activate
    source env.properties
    python -m pytest tests/integration/test_end_to_end.py -v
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

from ds_agent.config.params import CLIParams
from ds_agent.context import Context
from ds_agent.utils.aws import get_logger, get_session_id

logger = get_logger(f"{__name__}.TestEndToEnd")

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


class TestEndToEndWiring(unittest.TestCase):
    """Tests that CLIParams → Context → Factory → Orchestrator wires correctly.

    These tests validate the integration between components without running
    expensive BDA/Bedrock calls. They confirm the refactored entry point
    constructs a valid pipeline.
    """

    def test_build_context_and_factory(self) -> None:
        """Test CLIParams.build_context_and_factory() produces valid objects."""
        params = CLIParams(
            project_dir=tempfile.mkdtemp(),
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            score_target=0.85,
            max_experiments=3,
            session_id=get_session_id(),
        )

        ctx, factory = params.build_context_and_factory()

        # Context populated correctly
        self.assertIsInstance(ctx, Context)
        self.assertEqual(ctx.data_source, DATA_SOURCE)
        self.assertEqual(ctx.ground_truth_dataset, QA_DATASET)
        self.assertEqual(ctx.task_description, TASK_DESCRIPTION)
        self.assertEqual(ctx.score_target, 0.85)
        self.assertEqual(ctx.max_experiments, 3)
        self.assertTrue(ctx.has_valid_configuration())

        # Factory references same ctx
        self.assertIs(factory.ctx, ctx)

        logger.info(
            "build_context_and_factory — ctx.session_id: %s, config valid: %s",
            ctx.session_id,
            ctx.has_valid_configuration(),
        )

    def test_factory_orchestrator_creates_agent(self) -> None:
        """Test factory.orchestrator() returns a runnable agent pair."""
        params = CLIParams(
            project_dir=tempfile.mkdtemp(),
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            score_target=0.85,
            max_experiments=3,
            session_id=get_session_id(),
        )

        ctx, factory = params.build_context_and_factory()
        orchestrator, orch_tools = factory.orchestrator()

        # Orchestrator agent exists and has tools
        self.assertIsNotNone(orchestrator)
        self.assertIsNotNone(orch_tools)

        logger.info("factory.orchestrator() — agent created successfully")

    def test_context_user_inputs_dict(self) -> None:
        """Test that ctx.user_inputs_dict() returns expected structure."""
        params = CLIParams(
            project_dir=tempfile.mkdtemp(),
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            score_target=0.85,
            max_experiments=3,
            session_id=get_session_id(),
        )

        ctx, _ = params.build_context_and_factory()
        user_inputs = ctx.user_inputs_dict()

        self.assertIn("data_source", user_inputs)
        self.assertIn("ground_truth_dataset", user_inputs)
        self.assertIn("task_description", user_inputs)
        self.assertIn("score_target", user_inputs)
        self.assertIn("max_experiments", user_inputs)
        self.assertEqual(user_inputs["data_source"], DATA_SOURCE)
        self.assertEqual(user_inputs["ground_truth_dataset"], QA_DATASET)

        logger.info("user_inputs_dict contains all expected keys")

    def test_context_state_persistence_round_trip(self) -> None:
        """Test that Context can save and reload state correctly."""
        project_dir = tempfile.mkdtemp()
        params = CLIParams(
            project_dir=project_dir,
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            score_target=0.85,
            max_experiments=5,
            session_id=get_session_id(),
        )

        ctx, _ = params.build_context_and_factory()

        # Mutate state
        ctx.phase_summaries["initialization"] = "Completed Phase 1 with 50 Q&A pairs"
        ctx.best_validation_composite = 0.72
        ctx.append_log("initialization", "eda_split_exploration", "done")
        ctx.save_state()

        # Reload in a fresh context
        ctx2 = Context(
            project_dir=project_dir,
            session_id=ctx.session_id,
            data_source="",
            ground_truth_dataset="",
            task_description="",
        )
        loaded = ctx2.load_state()

        self.assertTrue(loaded)
        self.assertIn("initialization", ctx2.phase_summaries)
        self.assertAlmostEqual(ctx2.best_validation_composite, 0.72)
        self.assertGreater(len(ctx2.log), 0)

        logger.info("State persistence round-trip validated")


class TestEndToEndPhaseDispatch(unittest.TestCase):
    """Tests that orchestrator.run_command() dispatches phases correctly.

    These tests invoke the orchestrator with commands that exercise the
    real pipeline. They require AWS credentials and MCP server.
    """

    def setUp(self) -> None:
        """Set up with real params."""
        super().setUp()
        self.params = CLIParams(
            project_dir=tempfile.mkdtemp(),
            data_source=DATA_SOURCE,
            ground_truth_dataset=QA_DATASET,
            task_description=TASK_DESCRIPTION,
            score_target=0.85,
            max_experiments=3,
            session_id=get_session_id(),
        )
        self.ctx, self.factory = self.params.build_context_and_factory()

    def test_status_command_without_phases(self) -> None:
        """Test /status works on a fresh context (no phases completed)."""
        orchestrator, _ = self.factory.orchestrator()

        # run_command dispatches /status which reports configuration state
        result = orchestrator.run_command("/status")

        # Should not crash and should include config readiness info
        # The exact format depends on implementation but it should work
        self.assertIsNotNone(result)

        logger.info("/status on fresh context — returned successfully")

    def test_init_command_runs_phase1(self) -> None:
        """Test /init dispatches Phase 1 (initialization).

        This is the most expensive test — it runs the full EDA pipeline.
        Requires MCP server on localhost:8000 and valid AWS credentials.
        """
        orchestrator, _ = self.factory.orchestrator()

        result = orchestrator.run_command("/init")

        # Phase 1 should populate initialization summary
        self.assertIn("initialization", self.ctx.phase_summaries)

        # Context should have split_results and experiment_config
        self.assertIsNotNone(self.ctx.split_results)
        self.assertIsNotNone(self.ctx.experiment_config)

        # Audit log should have phase events
        self.assertGreater(len(self.ctx.log), 0)
        actions = [e["action"] for e in self.ctx.log]
        self.assertTrue(
            any("eda" in a or "split" in a or "init" in a for a in actions),
            f"Expected initialization actions in log, got: {actions}",
        )

        logger.info(
            "/init complete — split_results keys: %s",
            list(self.ctx.split_results.keys()) if self.ctx.split_results else "None",
        )


if __name__ == "__main__":
    unittest.main()
