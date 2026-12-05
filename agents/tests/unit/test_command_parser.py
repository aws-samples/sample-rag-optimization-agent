"""Tests for ds_agent.command_parser — deterministic command dispatch logic."""

from unittest.mock import MagicMock

import pytest

from ds_agent.command_parser import ParsedCommand, apply_inline_config, parse_message


class TestParseMessage:
    """Tests for parse_message slash command and NL keyword dispatch."""

    # ── Slash commands ──

    @pytest.mark.parametrize("cmd,expected_action", [
        ("/init", "initialization"),
        ("/initialize", "initialization"),
        ("/optimize", "optimization"),
        ("/search", "optimization"),
        ("/opt", "optimization"),
        ("/materialize", "materialization"),
        ("/mat", "materialization"),
        ("/report", "reporting"),
        ("/reporting", "reporting"),
        ("/run", "full_pipeline"),
        ("/full", "full_pipeline"),
        ("/pipeline", "full_pipeline"),
        ("/config", "config"),
        ("/set", "config"),
        ("/status", "status"),
        ("/help", "help"),
        ("/resume", "resume"),
    ])
    def test_slash_commands(self, cmd, expected_action):
        result = parse_message(cmd)
        assert result is not None
        assert result.action == expected_action

    def test_slash_command_with_extra(self):
        result = parse_message("/init data_source=s3://amzn-s3-demo-bucket/docs/")
        assert result.action == "initialization"
        assert result.extra == "data_source=s3://amzn-s3-demo-bucket/docs/"

    def test_unknown_slash_command_returns_none(self):
        assert parse_message("/unknown") is None
        assert parse_message("/cancel") is None

    # ── Natural language dispatch ──

    def test_nl_keyword_optimize(self):
        result = parse_message("optimize now")
        assert result is not None
        assert result.action == "optimization"

    def test_nl_keyword_materialize(self):
        result = parse_message("kick off materialize")
        assert result is not None
        assert result.action == "materialization"

    def test_nl_keyword_report(self):
        result = parse_message("report")
        assert result is not None
        assert result.action == "reporting"

    def test_nl_keyword_init(self):
        result = parse_message("init")
        assert result is not None
        assert result.action == "initialization"

    def test_nl_too_long_falls_through(self):
        """Messages longer than 8 words should not trigger NL dispatch."""
        result = parse_message("I want to optimize my pipeline for better results now")
        assert result is None

    def test_nl_question_suppressed(self):
        """Questions should not trigger NL dispatch."""
        assert parse_message("what does optimize do?") is None
        assert parse_message("how do I init?") is None
        assert parse_message("can you report?") is None

    def test_nl_skip_words_suppressed(self):
        """Messages with status/check words should not trigger NL dispatch."""
        assert parse_message("check optimization status") is None
        assert parse_message("show report progress") is None

    def test_nl_word_boundary(self):
        """'init' should not match inside 'initialize' via NL dispatch."""
        # "initialize" IS in PHASE_KEYWORDS, so it matches directly
        result = parse_message("initialize")
        assert result is not None
        assert result.action == "initialization"

    # ── Edge cases ──

    def test_empty_string(self):
        assert parse_message("") is None

    def test_whitespace_only(self):
        assert parse_message("   ") is None

    def test_case_insensitive(self):
        result = parse_message("/INIT")
        assert result is not None
        assert result.action == "initialization"


class TestApplyInlineConfig:
    """Tests for apply_inline_config key=value parsing."""

    def _make_ctx(self):
        ctx = MagicMock()
        ctx.data_source = ""
        ctx.ground_truth_dataset = ""
        ctx.score_target = 0.9
        ctx.max_experiments = 30
        ctx.task_description = ""
        return ctx

    def test_parses_data_source(self):
        ctx = self._make_ctx()
        remaining = apply_inline_config("data_source=s3://amzn-s3-demo-bucket/docs/", ctx)
        assert ctx.data_source == "s3://amzn-s3-demo-bucket/docs/"
        assert remaining == ""

    def test_rejects_non_s3_data_source(self):
        # T008: /config must not accept a non-s3:// data_source; it is left unset and warned.
        ctx = self._make_ctx()
        remaining = apply_inline_config("data_source=/etc/passwd", ctx)
        assert ctx.data_source == ""
        assert "s3://" in remaining

    def test_rejects_non_s3_ground_truth(self):
        ctx = self._make_ctx()
        remaining = apply_inline_config("ground_truth_dataset=file:///tmp/x.jsonl", ctx)
        assert ctx.ground_truth_dataset == ""
        assert "s3://" in remaining

    def test_parses_multiple_keys(self):
        ctx = self._make_ctx()
        remaining = apply_inline_config(
            "data_source=s3://amzn-s3-demo-b/d/ ground_truth_dataset=s3://amzn-s3-demo-b/qa.jsonl score_target=0.85",
            ctx,
        )
        assert ctx.data_source == "s3://amzn-s3-demo-b/d/"
        assert ctx.ground_truth_dataset == "s3://amzn-s3-demo-b/qa.jsonl"
        assert ctx.score_target == 0.85
        assert remaining == ""

    def test_returns_unrecognized_tokens(self):
        ctx = self._make_ctx()
        remaining = apply_inline_config("data_source=s3://amzn-s3-demo-foo extra notes here", ctx)
        assert ctx.data_source == "s3://amzn-s3-demo-foo"
        assert remaining == "extra notes here"

    def test_score_target_clamped(self):
        ctx = self._make_ctx()
        apply_inline_config("score_target=1.5", ctx)
        assert ctx.score_target == 1.0
        apply_inline_config("score_target=-0.5", ctx)
        assert ctx.score_target == 0.0

    def test_max_experiments_clamped(self):
        ctx = self._make_ctx()
        apply_inline_config("max_experiments=200", ctx)
        assert ctx.max_experiments == 100
        apply_inline_config("max_experiments=0", ctx)
        assert ctx.max_experiments == 1

    def test_non_numeric_score_target_graceful(self):
        ctx = self._make_ctx()
        remaining = apply_inline_config("score_target=high", ctx)
        assert "score_target must be a number" in remaining
        assert ctx.score_target == 0.9  # unchanged

    def test_non_numeric_max_experiments_graceful(self):
        ctx = self._make_ctx()
        remaining = apply_inline_config("max_experiments=lots", ctx)
        assert "max_experiments must be an integer" in remaining
        assert ctx.max_experiments == 30  # unchanged

    def test_empty_value_not_applied(self):
        ctx = self._make_ctx()
        remaining = apply_inline_config("data_source=", ctx)
        assert ctx.data_source == ""  # unchanged — empty value skipped
        assert "data_source=" in remaining

    def test_empty_string_input(self):
        ctx = self._make_ctx()
        assert apply_inline_config("", ctx) == ""

    def test_quoted_values_stripped(self):
        ctx = self._make_ctx()
        # Note: multi-word quoted values don't work because tokenization splits on
        # whitespace before quote-stripping. Single-word quoted values work fine.
        apply_inline_config("task_description='FinancialBot'", ctx)
        assert ctx.task_description == "FinancialBot"

    def test_saves_state_on_success(self):
        ctx = self._make_ctx()
        apply_inline_config("data_source=s3://amzn-s3-demo-foo", ctx)
        ctx.save_state.assert_called_once()

    def test_no_save_when_nothing_applied(self):
        ctx = self._make_ctx()
        apply_inline_config("unknown_key=value", ctx)
        ctx.save_state.assert_not_called()
