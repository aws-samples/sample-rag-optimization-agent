"""Unit tests for ds_agent.config.params — CLIParams.build_context_and_factory."""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.config.params import CLIParams


class TestBuildContextAndFactory:
    """Test build_context_and_factory with various configurations."""

    @patch("ds_agent.agents.agent_factory.DSAgentFactory.__init__", return_value=None)
    @patch.dict(os.environ, {"DS_S3_BUCKET": "amzn-s3-demo-bucket"})
    def test_creates_context_with_s3_paths(self, mock_factory_init):
        params = CLIParams(
            project_dir="/tmp/test",
            data_source="s3://amzn-s3-demo-bucket/data/",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
            task_description="Test task",
            score_target=0.85,
            max_experiments=20,
            session_id="test-session-123",
        )
        ctx, factory = params.build_context_and_factory()

        assert ctx.data_source == "s3://amzn-s3-demo-bucket/data/"
        assert ctx.ground_truth_dataset == "s3://amzn-s3-demo-bucket/qa.jsonl"
        assert ctx.score_target == 0.85
        assert ctx.max_experiments == 20
        assert ctx.s3_paths is not None
        assert ctx.s3_paths.bucket == "amzn-s3-demo-bucket"

    @patch("ds_agent.agents.agent_factory.DSAgentFactory.__init__", return_value=None)
    def test_no_s3_bucket_means_no_s3_paths(self, mock_factory_init):
        # Clear DS_S3_BUCKET from env
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DS_S3_BUCKET", None)
            params = CLIParams(
                data_source="s3://amzn-s3-demo-bucket/data/",
                ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
                session_id="test-session",
            )
            ctx, factory = params.build_context_and_factory()
            assert ctx.s3_paths is None

    @patch("ds_agent.agents.agent_factory.DSAgentFactory.__init__", return_value=None)
    @patch.dict(os.environ, {"DS_S3_BUCKET": ""})
    def test_loads_existing_state(self, mock_factory_init):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write a pipeline_state.json
            state = {
                "data_source": "s3://amzn-s3-demo-old/data/",
                "ground_truth_dataset": "s3://amzn-s3-demo-old/qa.jsonl",
                "phase_summaries": {"initialization": "done"},
                "best_validation_composite": 0.72,
            }
            (Path(tmpdir) / "pipeline_state.json").write_text(json.dumps(state))

            params = CLIParams(
                project_dir=tmpdir,
                data_source="s3://amzn-s3-demo-new/data/",
                ground_truth_dataset="",
                session_id="resume-session",
            )
            ctx, factory = params.build_context_and_factory()

            # CLI override: data_source from args takes precedence
            assert ctx.data_source == "s3://amzn-s3-demo-new/data/"
            # Loaded from state (not overridden since ground_truth_dataset is empty in args)
            assert ctx.ground_truth_dataset == "s3://amzn-s3-demo-old/qa.jsonl"
            # From loaded state
            assert ctx.best_validation_composite == 0.72

    @patch("ds_agent.agents.agent_factory.DSAgentFactory.__init__", return_value=None)
    @patch.dict(os.environ, {"DS_S3_BUCKET": ""})
    def test_no_session_id_skips_load(self, mock_factory_init):
        with tempfile.TemporaryDirectory() as tmpdir:
            params = CLIParams(
                project_dir=tmpdir,
                data_source="s3://amzn-s3-demo-bucket/d",
                ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
                session_id="fresh",
            )
            ctx, factory = params.build_context_and_factory()
            # No pipeline_state.json exists, load_state returns False
            assert ctx.phase_summaries == {}
