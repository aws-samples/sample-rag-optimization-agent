"""Unit tests for ds_agent.tools.optimization_tools — one-action-per-iteration enforcement."""

import json
from unittest.mock import MagicMock

import pytest

from ds_agent.tools.optimization_tools import build_optimization_tools


class TestProposeStripsPromptFields:
    """The propose tool must not let the optimizing agent set prompt_template/persona (D16)."""

    def _make_orchestrator(self):
        orchestrator = MagicMock()
        orchestrator.budget_used = 5
        orchestrator.budget_total = 30
        orchestrator.current_best_prompt = "You are a {persona} answering strictly from the context."
        orchestrator.base_persona = "financial analyst"
        orchestrator.prompt_template_version = "v1"
        orchestrator._validate_experiment_config = MagicMock(return_value=(True, ""))
        captured = {}

        def _run(cfg, rationale):
            captured["cfg"] = cfg
            return MagicMock(model_dump=lambda: {"status": "ok"})

        orchestrator._run_experiment = MagicMock(side_effect=_run)
        return orchestrator, captured

    def _propose(self, tools):
        for t in tools:
            if t.tool_name == "propose_experiment_tool":
                return t
        raise AssertionError("propose_experiment_tool not found")

    def test_agent_injected_prompt_is_dropped_and_carried_forward(self):
        """An agent config with prompt_template='DSPY' and a bad persona is overridden."""
        orchestrator, captured = self._make_orchestrator()
        tools, already_acted = build_optimization_tools(orchestrator)
        already_acted[0] = False

        self._propose(tools)(
            configs=[{
                "generator_model": "claude-sonnet-v4.5",
                "temperature": 0.1,
                "retriever_k": 12,
                "chunk_size_tokens": 512,
                "chunking_strategy": "FIXED_SIZE",
                "prompt_template": "DSPY",          # agent-injected junk — must be dropped
                "persona": "world-class DSPy expert",
            }],
            rationale="explore",
        )

        cfg = captured["cfg"]
        assert cfg.retriever_k == 12                       # tunable respected
        assert cfg.prompt_template == orchestrator.current_best_prompt  # carried forward, not "DSPY"
        assert cfg.persona == "financial analyst"          # carried forward, not the agent's value
        assert "DSPY" not in cfg.prompt_template

    def test_none_current_best_prompt_does_not_break_proposal(self):
        """end_only mode leaves current_best_prompt=None; the proposal must still construct.

        ExperimentConfig.prompt_template is a required str and rejects None, so an uncoerced None
        would fail every proposal and stall the loop. The tool coerces to "".
        """
        orchestrator, captured = self._make_orchestrator()
        orchestrator.current_best_prompt = None            # initial build emits optimized_prompt=None
        orchestrator.base_persona = None
        tools, already_acted = build_optimization_tools(orchestrator)
        already_acted[0] = False

        self._propose(tools)(
            configs=[{"generator_model": "claude-sonnet-v4.5", "temperature": 0.1, "retriever_k": 10}],
            rationale="explore",
        )
        # cfg is captured inside _run_experiment, reached only if ExperimentConfig construction did NOT
        # raise on None. Its presence proves the coercion worked; an uncoerced None would raise first.
        assert "cfg" in captured, "proposal raised before running the experiment (None not coerced)"
        assert captured["cfg"].prompt_template == ""        # coerced, not None
        assert captured["cfg"].persona == ""


class TestOneActionPerIteration:
    """Tests for the already_acted flag mechanism (Property 14)."""

    def _make_tools(self):
        """Build tools with a mock orchestrator."""
        orchestrator = MagicMock()
        orchestrator.budget_used = 5
        orchestrator.budget_total = 30
        orchestrator.experiment_history = [
            {"experiment_id": "exp-001", "failed": False},
            {"experiment_id": "exp-002", "failed": True},
            {"experiment_id": "exp-003", "failed": False},
            {"experiment_id": "exp-004", "failed": False},
            {"experiment_id": "exp-005", "failed": False},
        ]
        orchestrator.dspy_trigger_count = 0
        orchestrator.done = False
        orchestrator._validate_experiment_config = MagicMock(return_value=(True, ""))
        orchestrator._run_experiment = MagicMock(return_value=MagicMock(model_dump=lambda: {"status": "ok"}))
        orchestrator._build_state_payload = MagicMock(return_value=MagicMock(
            model_dump=lambda: {"budget": 5},
            experiment_history=[],
        ))
        return build_optimization_tools(orchestrator)

    def _get_tool(self, tools, name):
        """Look up a tool by its tool_name attribute."""
        for t in tools:
            if t.tool_name == name:
                return t
        raise ValueError(f"Tool '{name}' not found. Available: {[t.tool_name for t in tools]}")

    def test_first_action_succeeds(self):
        """First action tool call in an iteration should execute."""
        tools, already_acted = self._make_tools()
        stop_tool = self._get_tool(tools, "stop_optimization_tool")

        already_acted[0] = False
        result = json.loads(stop_tool(rationale="plateau", confidence="high"))
        assert result.get("accepted") is True

    def test_second_action_ignored(self):
        """Second action tool call in same iteration is a no-op."""
        tools, already_acted = self._make_tools()
        stop_tool = self._get_tool(tools, "stop_optimization_tool")

        already_acted[0] = True  # Simulate already acted
        result = json.loads(stop_tool(rationale="plateau", confidence="high"))
        assert result.get("ignored") is True
        assert "One action per turn" in result.get("reason", "")

    def test_get_state_always_works(self):
        """get_state is read-only and doesn't check already_acted."""
        tools, already_acted = self._make_tools()
        get_state = self._get_tool(tools, "get_state_tool")

        already_acted[0] = True  # Even if already acted
        result = json.loads(get_state(detail_level="summary"))
        # Should NOT be ignored — get_state is always allowed
        assert "ignored" not in result

    def test_flag_reset_between_iterations(self):
        """Resetting the flag allows the next iteration to act."""
        tools, already_acted = self._make_tools()
        stop_tool = self._get_tool(tools, "stop_optimization_tool")

        # Iteration 1: act
        already_acted[0] = False
        result1 = json.loads(stop_tool(rationale="test", confidence="high"))
        assert already_acted[0] is True  # Flag was set

        # Reset (orchestrator loop does this)
        already_acted[0] = False

        # Iteration 2: can act again
        result2 = json.loads(stop_tool(rationale="test2", confidence="high"))
        assert result2.get("accepted") is True

    def test_propose_sets_flag(self):
        """propose_experiment sets the already_acted flag."""
        tools, already_acted = self._make_tools()
        propose = self._get_tool(tools, "propose_experiment_tool")

        already_acted[0] = False
        from shared.models import ExperimentConfig
        # Call with a valid config
        propose(
            configs=[{"chunking_strategy": "FIXED_SIZE", "chunk_size_tokens": 512,
                      "chunk_overlap_percentage": 10, "retriever_k": 5,
                      "search_type": "SEMANTIC", "embedding_model": "amazon.titan-embed-text-v2:0",
                      "generator_model": "claude-sonnet-v4.5"}],
            rationale="test",
            expected_improvement="better recall",
        )
        assert already_acted[0] is True

    def test_stop_requires_minimum_experiments(self):
        """stop_optimization fails if < 5 experiments run."""
        orchestrator = MagicMock()
        orchestrator.experiment_history = [{"id": "1"}, {"id": "2"}]  # Only 2
        orchestrator.done = False
        tools, already_acted = build_optimization_tools(orchestrator)
        stop_tool = next(t for t in tools if t.tool_name == "stop_optimization_tool")

        already_acted[0] = False
        result = json.loads(stop_tool(rationale="done", confidence="high"))
        assert result.get("accepted") is False
        assert "insufficient_experiments" in result.get("error", "")
