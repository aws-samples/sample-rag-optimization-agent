"""Unit tests for ds_agent.ds_chat and ds_agent.ds_dispatcher — CLI transports."""

import json
import sys
from unittest.mock import MagicMock, patch, call

import pytest

from ds_agent.context import Context


# ═══════════════════════════════════════════════════════════════════════════════
# ds_chat tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestDsChatMain:
    """Tests for ds_chat.main() REPL loop."""

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_quit_command(self, mock_print, mock_input, mock_params):
        """Verify /quit exits the REPL."""
        mock_input.side_effect = ["/quit"]
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = MagicMock()
        factory.orchestrator.return_value = (MagicMock(), None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        # Should print "Goodbye." at some point
        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Goodbye" in printed

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_help_command(self, mock_print, mock_input, mock_params):
        """/help prints help text then continues REPL."""
        mock_input.side_effect = ["/help", "/quit"]
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = MagicMock()
        factory.orchestrator.return_value = (MagicMock(), None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        # Help text should include "Available Commands"
        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Available Commands" in printed

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_status_command(self, mock_print, mock_input, mock_params):
        """/status renders pipeline status."""
        mock_input.side_effect = ["/status", "/quit"]
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            best_validation_composite=0.75,
            phase_summaries={"initialization": "done"},
        )
        factory = MagicMock()
        factory.orchestrator.return_value = (MagicMock(), None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Pipeline Status" in printed

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_natural_language_command(self, mock_print, mock_input, mock_params):
        """Natural language is forwarded to orchestrator.run_command."""
        mock_input.side_effect = ["What is my score?", "/quit"]
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        orchestrator = MagicMock()
        orchestrator.run_command.return_value = "Your score is 0.78"
        factory = MagicMock()
        factory.orchestrator.return_value = (orchestrator, None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        orchestrator.run_command.assert_called_once_with("What is my score?")

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_eof_exits(self, mock_print, mock_input, mock_params):
        """EOFError (Ctrl+D) exits gracefully."""
        mock_input.side_effect = EOFError()
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = MagicMock()
        factory.orchestrator.return_value = (MagicMock(), None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Goodbye" in printed

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_empty_input_skipped(self, mock_print, mock_input, mock_params):
        """Empty input should be skipped without error."""
        mock_input.side_effect = ["", "  ", "/quit"]
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        orchestrator = MagicMock()
        factory = MagicMock()
        factory.orchestrator.return_value = (orchestrator, None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        # Orchestrator should not have been called with empty input
        orchestrator.run_command.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════════
# ds_dispatcher tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestDsDispatcherMain:
    """Tests for ds_dispatcher.main() one-shot CLI."""

    @patch("ds_agent.ds_dispatcher.CLIParams")
    @patch("builtins.print")
    def test_missing_data_source_exits(self, mock_print, mock_params):
        """Exits with error if data_source is missing."""
        params_instance = MagicMock()
        params_instance.data_source = ""
        params_instance.ground_truth_dataset = "s3://amzn-s3-demo-bucket/q.jsonl"
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_dispatcher import main
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    @patch("ds_agent.ds_dispatcher.CLIParams")
    @patch("builtins.print")
    def test_missing_ground_truth_exits(self, mock_print, mock_params):
        """Exits with error if ground_truth_dataset is missing."""
        params_instance = MagicMock()
        params_instance.data_source = "s3://amzn-s3-demo-bucket/data"
        params_instance.ground_truth_dataset = ""
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_dispatcher import main
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    @patch("ds_agent.ds_dispatcher.CLIParams")
    @patch("builtins.print")
    def test_successful_command_execution(self, mock_print, mock_params):
        """Runs command through orchestrator and prints result."""
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        orchestrator = MagicMock()
        orchestrator.run_command.return_value = json.dumps({"status": "success"})
        factory = MagicMock()
        factory.orchestrator.return_value = (orchestrator, None)
        factory.response_callback = None

        params_instance = MagicMock()
        params_instance.data_source = "s3://amzn-s3-demo-bucket/d"
        params_instance.ground_truth_dataset = "s3://amzn-s3-demo-bucket/q.jsonl"
        params_instance.build_context_and_factory.return_value = (ctx, factory)

        args = MagicMock()
        args.command = "/optimize"
        mock_params.arg_parser.return_value.parse_args.return_value = args
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_dispatcher import main
        main()

        orchestrator.run_command.assert_called_once_with("/optimize")
        # Should print formatted JSON
        printed_calls = [str(c) for c in mock_print.call_args_list]
        assert any("success" in s for s in printed_calls)

    @patch("ds_agent.ds_dispatcher.CLIParams")
    @patch("builtins.print")
    def test_command_error_exits(self, mock_print, mock_params):
        """On error, exits with code 1."""
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        orchestrator = MagicMock()
        orchestrator.run_command.side_effect = RuntimeError("Boom")
        factory = MagicMock()
        factory.orchestrator.return_value = (orchestrator, None)
        factory.response_callback = None

        params_instance = MagicMock()
        params_instance.data_source = "s3://amzn-s3-demo-bucket/d"
        params_instance.ground_truth_dataset = "s3://amzn-s3-demo-bucket/q.jsonl"
        params_instance.build_context_and_factory.return_value = (ctx, factory)

        args = MagicMock()
        args.command = "/optimize"
        mock_params.arg_parser.return_value.parse_args.return_value = args
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_dispatcher import main
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1


class TestDsChatSlashCommands:
    """Test slash command -> orchestrator dispatch flow."""

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_init_command_calls_orchestrator(self, mock_print, mock_input, mock_params):
        """/init dispatches through orchestrator and shows status."""
        mock_input.side_effect = ["/init", "/quit"]
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            phase_summaries={},
        )
        orchestrator = MagicMock()
        orchestrator.run_command.return_value = "Initialization complete"
        factory = MagicMock()
        factory.orchestrator.return_value = (orchestrator, None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        # Should call orchestrator with the phase command
        orchestrator.run_command.assert_called_once()

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_error_in_orchestrator_is_caught(self, mock_print, mock_input, mock_params):
        """Orchestrator errors are caught and printed without crashing."""
        mock_input.side_effect = ["/init", "/quit"]
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        orchestrator = MagicMock()
        orchestrator.run_command.side_effect = RuntimeError("Agent timeout")
        factory = MagicMock()
        factory.orchestrator.return_value = (orchestrator, None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Error" in printed

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_exit_command(self, mock_print, mock_input, mock_params):
        """/exit works same as /quit."""
        mock_input.side_effect = ["/exit"]
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = MagicMock()
        factory.orchestrator.return_value = (MagicMock(), None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Goodbye" in printed

    @patch("ds_agent.ds_chat.CLIParams")
    @patch("builtins.input")
    @patch("builtins.print")
    def test_incomplete_config_banner(self, mock_print, mock_input, mock_params):
        """Incomplete config shows guidance message."""
        mock_input.side_effect = ["/quit"]
        ctx = Context(data_source="", ground_truth_dataset="")
        factory = MagicMock()
        factory.orchestrator.return_value = (MagicMock(), None)

        params_instance = MagicMock()
        params_instance.build_context_and_factory.return_value = (ctx, factory)
        mock_params.arg_parser.return_value.parse_args.return_value = MagicMock()
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_chat import main
        main()

        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "incomplete" in printed.lower() or "guide" in printed.lower()


class TestDsDispatcherPlainText:
    """Test dispatcher with non-JSON output."""

    @patch("ds_agent.ds_dispatcher.CLIParams")
    @patch("builtins.print")
    def test_plain_text_output(self, mock_print, mock_params):
        """When orchestrator returns non-JSON text, prints as-is."""
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        orchestrator = MagicMock()
        orchestrator.run_command.return_value = "Pipeline running... done."
        factory = MagicMock()
        factory.orchestrator.return_value = (orchestrator, None)
        factory.response_callback = None

        params_instance = MagicMock()
        params_instance.data_source = "s3://amzn-s3-demo-bucket/d"
        params_instance.ground_truth_dataset = "s3://amzn-s3-demo-bucket/q.jsonl"
        params_instance.build_context_and_factory.return_value = (ctx, factory)

        args = MagicMock()
        args.command = "/status"
        mock_params.arg_parser.return_value.parse_args.return_value = args
        mock_params.from_args.return_value = params_instance

        from ds_agent.ds_dispatcher import main
        main()

        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Pipeline running" in printed
