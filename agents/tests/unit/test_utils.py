"""Unit tests for ds_agent.utils — progress, status_renderer, terminal."""

from unittest.mock import patch

import pytest

from ds_agent.context import Context
from ds_agent.utils.progress import (
    ChatProgressCallback,
    SilentProgressCallback,
    ProgressCallback,
)
from ds_agent.utils.status_renderer import render_status
from ds_agent.utils.terminal import (
    Color,
    banner,
    help_text,
    bold,
    green,
    yellow,
    red,
    cyan,
    blue,
    dim,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Progress Callback tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestChatProgressCallback:
    def setup_method(self):
        self.cb = ChatProgressCallback()

    @patch("ds_agent.utils.progress.logger")
    def test_on_experiment_complete_new_best(self, mock_logger):
        self.cb.on_experiment_complete("exp-001", 0.85, 0.85, 5, 30)
        mock_logger.info.assert_called_once()
        call_str = str(mock_logger.info.call_args)
        assert "exp-001" in call_str
        assert "0.85" in call_str.replace("0.850", "0.85")

    @patch("ds_agent.utils.progress.logger")
    def test_on_experiment_complete_not_best(self, mock_logger):
        self.cb.on_experiment_complete("exp-002", 0.70, 0.85, 6, 30)
        mock_logger.info.assert_called_once()
        call_str = str(mock_logger.info.call_args)
        assert "exp-002" in call_str

    @patch("ds_agent.utils.progress.logger")
    def test_on_kb_created(self, mock_logger):
        self.cb.on_kb_created("kb-abc123", "FIXED_SIZE sz=1024")
        mock_logger.info.assert_called_once()
        call_str = str(mock_logger.info.call_args)
        assert "kb-abc123" in call_str
        assert "FIXED_SIZE" in call_str

    @patch("ds_agent.utils.progress.logger")
    def test_on_phase_start(self, mock_logger):
        self.cb.on_phase_start("optimization")
        mock_logger.info.assert_called_once()
        call_str = str(mock_logger.info.call_args)
        assert "optimization" in call_str

    @patch("ds_agent.utils.progress.logger")
    def test_on_phase_complete(self, mock_logger):
        self.cb.on_phase_complete("initialization", "Split: 100 train, 20 val, 20 test")
        assert mock_logger.info.call_count == 2
        calls_str = str(mock_logger.info.call_args_list)
        assert "initialization" in calls_str


class TestSilentProgressCallback:
    def test_is_noop(self):
        cb = SilentProgressCallback()
        # All methods should execute without error and do nothing
        cb.on_experiment_complete("exp-001", 0.85, 0.85, 5, 30)
        cb.on_kb_created("kb-123", "config")
        cb.on_phase_start("optimization")
        cb.on_phase_complete("optimization", "done")
        # No assertion needed — just verifying no exceptions

    def test_implements_interface(self):
        assert issubclass(SilentProgressCallback, ProgressCallback)
        assert issubclass(ChatProgressCallback, ProgressCallback)


# ═══════════════════════════════════════════════════════════════════════════════
# Status Renderer tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestRenderStatus:
    def test_empty_context(self):
        ctx = Context()
        result = render_status(ctx)
        assert "Pipeline Status" in result
        # All phases should be pending
        assert "[    ]" in result

    def test_completed_phases(self):
        ctx = Context(phase_summaries={"initialization": "done", "optimization": "best: 0.78"})
        result = render_status(ctx)
        assert "[done]" in result
        # initialization and optimization should be done
        count_done = result.count("[done]")
        assert count_done == 2

    def test_score_display_green(self):
        ctx = Context(
            best_validation_composite=0.92,
            score_target=0.90,
        )
        result = render_status(ctx)
        assert "0.92" in result.replace("0.920", "0.92")
        assert Color.GREEN in result

    def test_score_display_yellow(self):
        ctx = Context(
            best_validation_composite=0.87,
            score_target=0.90,
        )
        result = render_status(ctx)
        assert Color.YELLOW in result

    def test_score_display_red(self):
        ctx = Context(
            best_validation_composite=0.60,
            score_target=0.90,
        )
        result = render_status(ctx)
        assert Color.RED in result

    def test_experiment_count(self):
        ctx = Context(
            experiment_history=[
                {"experiment_id": "exp-001", "failed": False},
                {"experiment_id": "exp-002", "failed": True},
                {"experiment_id": "exp-003", "failed": False},
            ]
        )
        result = render_status(ctx)
        assert "3" in result
        assert "1 failed" in result

    def test_winning_kb(self):
        ctx = Context(winning_kb_id="kb-abc-123")
        result = render_status(ctx)
        assert "kb-abc-123" in result

    def test_budget_display(self):
        ctx = Context(optimization_budget_used=15, max_experiments=30)
        result = render_status(ctx)
        assert "15/30" in result


# ═══════════════════════════════════════════════════════════════════════════════
# Terminal utility tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestTerminalColors:
    def test_color_constants_exist(self):
        assert Color.RESET == "\033[0m"
        assert Color.BOLD == "\033[1m"
        assert Color.RED == "\033[31m"
        assert Color.GREEN == "\033[32m"
        assert Color.YELLOW == "\033[33m"
        assert Color.BLUE == "\033[34m"
        assert Color.CYAN == "\033[36m"
        assert Color.GRAY == "\033[90m"
        assert Color.DIM == "\033[2m"


class TestTerminalHelpers:
    def test_bold(self):
        result = bold("hello")
        assert "hello" in result
        assert Color.BOLD in result
        assert Color.RESET in result

    def test_green(self):
        result = green("ok")
        assert Color.GREEN in result
        assert "ok" in result

    def test_yellow(self):
        result = yellow("warn")
        assert Color.YELLOW in result

    def test_red(self):
        result = red("error")
        assert Color.RED in result

    def test_cyan(self):
        result = cyan("info")
        assert Color.CYAN in result

    def test_blue(self):
        result = blue("note")
        assert Color.BLUE in result

    def test_dim(self):
        result = dim("faded")
        assert Color.DIM in result


class TestBanner:
    def test_non_empty(self):
        result = banner()
        assert len(result) > 0
        assert "DS Agent" in result
        assert "RAG Optimizer" in result

    def test_contains_ansi(self):
        result = banner()
        assert "\033[" in result


class TestHelpText:
    def test_non_empty(self):
        result = help_text()
        assert len(result) > 0
        assert "/init" in result
        assert "/quit" in result
        assert "/status" in result
        assert "/report" in result

    def test_contains_formatting(self):
        result = help_text()
        assert Color.CYAN in result
        assert Color.BOLD in result
