"""Unit tests for ds_agent.config — CLIParams and DSConfig adapter."""

import argparse
import tempfile
from pathlib import Path

import pytest

from ds_agent.config.params import CLIParams
from ds_agent.config.ds_config import (
    _load_config,
    agent_model_name,
    get_model_entry,
    get_bedrock_model_kwargs,
)


class TestCLIParams:
    """Tests for CLIParams dataclass."""

    def test_defaults(self):
        params = CLIParams()
        assert params.project_dir == "."
        assert params.data_source == ""
        assert params.ground_truth_dataset == ""
        assert params.score_target == 0.90
        assert params.max_experiments == 30
        assert params.session_id == ""

    def test_arg_parser_creates_parser(self):
        parser = CLIParams.arg_parser(prog="ds-test")
        assert isinstance(parser, argparse.ArgumentParser)
        assert parser.prog == "ds-test"

    def test_from_args_basic(self):
        parser = CLIParams.arg_parser()
        args = parser.parse_args([
            "--data-source", "s3://amzn-s3-demo-bucket/docs/",
            "--ground-truth", "s3://amzn-s3-demo-bucket/qa.jsonl",
            "--score-target", "0.85",
            "--max-experiments", "20",
        ])
        params = CLIParams.from_args(args)
        assert params.data_source == "s3://amzn-s3-demo-bucket/docs/"
        assert params.ground_truth_dataset == "s3://amzn-s3-demo-bucket/qa.jsonl"
        assert params.score_target == 0.85
        assert params.max_experiments == 20

    def test_from_args_reads_task_description_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write("# My Task\nOptimize HR chatbot")
            f.flush()
            parser = CLIParams.arg_parser()
            args = parser.parse_args(["--task-description", f.name])
            params = CLIParams.from_args(args)
            assert "Optimize HR chatbot" in params.task_description

    def test_from_args_generates_session_id(self):
        parser = CLIParams.arg_parser()
        args = parser.parse_args([])
        params = CLIParams.from_args(args)
        assert params.session_id != ""  # Auto-generated

    def test_from_args_preserves_session_id(self):
        parser = CLIParams.arg_parser()
        args = parser.parse_args(["--session-id", "my-session-123"])
        params = CLIParams.from_args(args)
        assert params.session_id == "my-session-123"


class TestDSConfig:
    """Tests for DSConfig adapter."""

    def test_load_config_returns_dict(self):
        """config.json loads successfully (comment stripping works)."""
        config = _load_config()
        assert isinstance(config, dict)
        assert "llm" in config

    def test_agent_model_name_known_agent(self):
        """Known agent keys resolve to model names."""
        name = agent_model_name("eda_agent")
        assert name != ""
        assert isinstance(name, str)

    def test_agent_model_name_unknown_agent(self):
        """Unknown agent key falls back to default."""
        name = agent_model_name("nonexistent_agent")
        assert name == "claude-haiku-v4.5"  # Default fallback

    def test_get_model_entry_known_model(self):
        """Known model name resolves to full entry with model_id."""
        entry = get_model_entry("claude-sonnet-v4.5")
        assert entry != {}
        assert "model_id" in entry
        assert "us.anthropic.claude-sonnet" in entry["model_id"]

    def test_get_model_entry_unknown_model(self):
        """Unknown model name returns empty dict."""
        entry = get_model_entry("nonexistent-model-xyz")
        assert entry == {}

    def test_get_bedrock_model_kwargs_structure(self):
        """get_bedrock_model_kwargs returns valid BedrockModel constructor kwargs."""
        kwargs = get_bedrock_model_kwargs("eda_agent")
        assert "model_id" in kwargs
        assert isinstance(kwargs["model_id"], str)
        # Should have max_tokens
        assert "max_tokens" in kwargs
        assert isinstance(kwargs["max_tokens"], int)

    def test_get_bedrock_model_kwargs_unknown_agent(self):
        """Unknown agent still returns valid kwargs (fallback model_id)."""
        kwargs = get_bedrock_model_kwargs("nonexistent_agent")
        assert "model_id" in kwargs
