"""Unit tests for ds_agent.agents.base — _invoke retry, _create_agent, system prompt."""

from unittest.mock import MagicMock, patch, call
from dataclasses import dataclass

import pytest

from ds_agent.agents.base import LLMAgent, SingleTurnDSAgent, ConversationalDSAgent
from ds_agent.context import Context


# ── Concrete implementation for testing ──


@dataclass
class _TestSingleTurnAgent(SingleTurnDSAgent):
    """Minimal concrete SingleTurnDSAgent for testing base class methods."""

    def _role(self) -> str:
        return "Test role"

    def _user(self) -> str:
        return "Test user message"


@dataclass
class _TestConversationalAgent(ConversationalDSAgent):
    """Minimal concrete ConversationalDSAgent for testing."""

    def _role(self) -> str:
        return "Test conversational role"


class TestCreateAgent:
    """Test _create_agent configuration."""

    @patch("ds_agent.agents.base.Agent")
    def test_creates_with_tools(self, mock_agent_cls):
        mock_agent_cls.return_value = MagicMock()
        model = MagicMock()
        tools = [MagicMock(), MagicMock()]
        agent = _TestSingleTurnAgent(model=model, tools=tools)
        created = agent._create_agent()
        call_kwargs = mock_agent_cls.call_args[1]
        assert "tools" in call_kwargs
        assert len(call_kwargs["tools"]) == 2

    @patch("ds_agent.agents.base.Agent")
    def test_creates_without_tools_when_empty(self, mock_agent_cls):
        mock_agent_cls.return_value = MagicMock()
        model = MagicMock()
        agent = _TestSingleTurnAgent(model=model, tools=[])
        agent._create_agent()
        call_kwargs = mock_agent_cls.call_args[1]
        assert "tools" not in call_kwargs

    @patch("ds_agent.agents.base.Agent")
    def test_creates_with_callback(self, mock_agent_cls):
        mock_agent_cls.return_value = MagicMock()
        model = MagicMock()
        callback = MagicMock()
        agent = _TestSingleTurnAgent(model=model, tools=[], response_callback=callback)
        agent._create_agent()
        call_kwargs = mock_agent_cls.call_args[1]
        assert call_kwargs["callback_handler"] == callback

    @patch("ds_agent.agents.base.Agent")
    def test_creates_with_structured_output(self, mock_agent_cls):
        mock_agent_cls.return_value = MagicMock()
        model = MagicMock()
        agent = _TestSingleTurnAgent(model=model, tools=[], structured_output_model=dict)
        agent._create_agent()
        call_kwargs = mock_agent_cls.call_args[1]
        assert call_kwargs["structured_output_model"] == dict


class TestInvoke:
    """Test _invoke with retry and temperature escalation."""

    @patch("ds_agent.agents.base.Agent")
    def test_successful_first_attempt(self, mock_agent_cls):
        model = MagicMock()
        agent_instance = MagicMock()
        agent_instance.return_value = "success"  # Agent.__call__
        mock_agent_cls.return_value = agent_instance

        test_agent = _TestSingleTurnAgent(model=model, tools=[])
        result = test_agent._invoke(agent_instance, "prompt")
        assert result == "success"

    @patch("ds_agent.agents.base.Agent")
    def test_retries_on_structured_output_error(self, mock_agent_cls):
        model = MagicMock()
        agent_instance = MagicMock()
        # Fail twice with "structured output" error, then succeed
        agent_instance.side_effect = [
            ValueError("structured output failed"),
            ValueError("structured output retry"),
            "success_on_third",
        ]
        mock_agent_cls.return_value = agent_instance

        test_agent = _TestSingleTurnAgent(model=model, tools=[])
        result = test_agent._invoke(agent_instance, "prompt")
        assert result == "success_on_third"
        # Temperature was updated for retries
        assert model.update_config.call_count == 2
        model.update_config.assert_any_call(temperature=0.3)
        model.update_config.assert_any_call(temperature=0.6)

    @patch("ds_agent.agents.base.Agent")
    def test_non_structured_error_raises_immediately(self, mock_agent_cls):
        model = MagicMock()
        agent_instance = MagicMock()
        agent_instance.side_effect = RuntimeError("network error")
        mock_agent_cls.return_value = agent_instance

        test_agent = _TestSingleTurnAgent(model=model, tools=[])
        with pytest.raises(RuntimeError, match="network error"):
            test_agent._invoke(agent_instance, "prompt")

    @patch("ds_agent.agents.base.Agent")
    def test_exhausts_all_retries(self, mock_agent_cls):
        model = MagicMock()
        agent_instance = MagicMock()
        agent_instance.side_effect = ValueError("structured output error every time")
        mock_agent_cls.return_value = agent_instance

        test_agent = _TestSingleTurnAgent(model=model, tools=[])
        with pytest.raises(ValueError, match="structured output"):
            test_agent._invoke(agent_instance, "prompt")
        # Should have tried all 4 temperatures
        assert agent_instance.call_count == 4


class TestSingleTurnRun:
    """Test SingleTurnDSAgent.run() lifecycle."""

    @patch("ds_agent.agents.base.Agent")
    def test_run_creates_and_discards_agent(self, mock_agent_cls):
        model = MagicMock()
        agent_instance = MagicMock()
        agent_instance.return_value = "result"
        mock_agent_cls.return_value = agent_instance

        test_agent = _TestSingleTurnAgent(model=model, tools=[])
        result = test_agent.run()
        assert result == "result"
        # Agent reference is cleared after run
        assert test_agent._agent is None


class TestConversationalAgent:
    """Test ConversationalDSAgent.converse() and reset()."""

    @patch("ds_agent.agents.base.Agent")
    def test_converse_retains_agent(self, mock_agent_cls):
        model = MagicMock()
        agent_instance = MagicMock()
        agent_instance.return_value = "response"
        mock_agent_cls.return_value = agent_instance

        test_agent = _TestConversationalAgent(model=model, tools=[])
        result = test_agent.converse("hello")
        assert result == "response"
        # Agent persists
        assert test_agent._agent is not None

    @patch("ds_agent.agents.base.Agent")
    def test_reset_creates_fresh_agent(self, mock_agent_cls):
        model = MagicMock()
        mock_agent_cls.return_value = MagicMock()

        test_agent = _TestConversationalAgent(model=model, tools=[])
        original_agent = test_agent._agent

        test_agent.reset()
        # New agent instance created
        assert mock_agent_cls.call_count == 2  # __post_init__ + reset


class TestSystemPromptAssembly:
    """Test system() assembles prompt correctly."""

    def test_system_includes_role_only(self):
        model = MagicMock()
        agent = _TestSingleTurnAgent(model=model, tools=[])
        system = agent.system()
        assert "## Role" in system
        assert "Test role" in system

    def test_system_includes_context_input(self):
        model = MagicMock()
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            task_description="Financial QA",
            best_validation_composite=0.72,
        )
        agent = _TestSingleTurnAgent(model=model, tools=[], ctx=ctx, extra_instructions="Focus on recall")
        system = agent.system()
        assert "## Input" in system
        assert "Financial QA" in system
        assert "Focus on recall" in system
