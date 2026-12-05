"""Unit tests for ds_agent.agents.base — LLMAgent system prompt assembly."""

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.agents.base import LLMAgent, SingleTurnDSAgent, ConversationalDSAgent
from ds_agent.context import Context


# ── Concrete test implementations ──


@dataclass
class StubLLMAgent(LLMAgent):
    """Minimal concrete LLMAgent for testing."""

    def _role(self) -> str:
        return "You are a test agent."


@dataclass
class StubSingleTurn(SingleTurnDSAgent):
    """Minimal concrete SingleTurnDSAgent for testing."""

    def _role(self) -> str:
        return "You are a single-turn test agent."

    def _user(self) -> str:
        return "Do the thing."


@dataclass
class StubConversational(ConversationalDSAgent):
    """Minimal concrete ConversationalDSAgent for testing."""

    def _role(self) -> str:
        return "You are a conversational test agent."


class TestSystemPromptAssembly:
    """Tests for LLMAgent.system() template assembly."""

    def test_only_role(self):
        """When only _role() returns content, system prompt has only Role section."""
        agent = StubLLMAgent(model=MagicMock(), tools=[])
        prompt = agent.system()
        assert "## Role" in prompt
        assert "You are a test agent." in prompt
        assert "## Task" not in prompt
        assert "## Input" not in prompt

    def test_multiple_sections(self):
        """Multiple non-empty template methods are assembled."""

        @dataclass
        class MultiAgent(LLMAgent):
            def _role(self): return "Role content"
            def _task(self): return "Task content"
            def _guidelines(self): return "Guidelines content"

        agent = MultiAgent(model=MagicMock(), tools=[])
        prompt = agent.system()
        assert "## Role\nRole content" in prompt
        assert "## Task\nTask content" in prompt
        assert "## Guidelines\nGuidelines content" in prompt
        assert "## Input" not in prompt  # Empty, excluded
        assert "## Output" not in prompt  # Empty, excluded

    def test_empty_string_excluded(self):
        """Empty or whitespace-only template methods are excluded."""

        @dataclass
        class SpaceyAgent(LLMAgent):
            def _role(self): return "Role"
            def _task(self): return "   "  # Whitespace only
            def _output(self): return ""  # Empty

        agent = SpaceyAgent(model=MagicMock(), tools=[])
        prompt = agent.system()
        assert "## Role" in prompt
        assert "## Task" not in prompt
        assert "## Output" not in prompt


class TestSingleTurnDSAgentInput:
    """Tests for SingleTurnDSAgent._input() context injection."""

    def test_input_with_context(self):
        """_input() returns prior_context_prompt when ctx is set."""
        ctx = Context(
            phase_summaries={"initialization": "done"},
            best_validation_composite=0.85,
        )
        agent = StubSingleTurn(model=MagicMock(), tools=[], ctx=ctx)
        input_text = agent._input()
        assert "initialization" in input_text
        assert "0.850" in input_text

    def test_input_with_extra_instructions(self):
        """_input() includes extra_instructions."""
        ctx = Context()
        agent = StubSingleTurn(
            model=MagicMock(), tools=[], ctx=ctx,
            extra_instructions="Use HIERARCHICAL chunking",
        )
        input_text = agent._input()
        assert "HIERARCHICAL" in input_text

    def test_input_without_context(self):
        """_input() returns empty when no ctx."""
        agent = StubSingleTurn(model=MagicMock(), tools=[])
        assert agent._input() == ""


class TestConversationalDSAgentInput:
    """Tests for ConversationalDSAgent._input() context injection."""

    @patch("ds_agent.agents.base.Agent")
    def test_input_with_context(self, mock_agent_cls):
        """_input() returns prior context from ctx."""
        mock_agent_cls.return_value = MagicMock()
        ctx = Context(
            phase_summaries={"optimization": "best 0.85"},
            experiment_history=[{"id": "1"}],
        )
        agent = StubConversational(model=MagicMock(), tools=[], ctx=ctx)
        input_text = agent._input()
        assert "optimization" in input_text
        assert "Experiments run: 1" in input_text
