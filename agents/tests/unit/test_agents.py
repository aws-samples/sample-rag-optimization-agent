"""Unit tests for ds_agent.agents — prompt generation methods (no LLM calls)."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.agents.eda_agent import EDAAgent, VALID_MODES
from ds_agent.agents.optimizing_agent import OptimizingAgent
from ds_agent.agents.orchestrator import RAGOrchestratorAgent
from ds_agent.context import Context


def _mock_model():
    """Create a mock BedrockModel."""
    return MagicMock()


# ═══════════════════════════════════════════════════════════════════════════════
# EDAAgent tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestEDAAgentPrompts:
    def _make_agent(self, mode="split_exploration", **ctx_kwargs):
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/data/",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
            task_description="Optimize RAG for financial Q&A",
            **ctx_kwargs,
        )
        return EDAAgent(model=_mock_model(), tools=[], ctx=ctx, mode=mode)

    def test_valid_modes(self):
        assert VALID_MODES == ("split_exploration", "initial_build")

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid mode"):
            EDAAgent(model=_mock_model(), tools=[], ctx=Context(), mode="invalid")

    def test_role_content(self):
        agent = self._make_agent()
        role = agent._role()
        assert "data scientist" in role
        assert "RAG" in role

    def test_task_split_exploration(self):
        agent = self._make_agent(mode="split_exploration")
        task = agent._task()
        assert "split" in task.lower()
        assert "sampling_tool" in task
        assert "bda_document_analyzer_tool" in task
        assert "qa_analyzer_tool" in task

    def test_task_initial_build(self):
        agent = self._make_agent(mode="initial_build")
        task = agent._task()
        assert "hyperparameter_recommender_tool" in task
        assert "ExperimentConfig" in task

    def test_output_split_exploration(self):
        agent = self._make_agent(mode="split_exploration")
        output = agent._output()
        assert "train_ratio" in output
        assert "val_ratio" in output

    def test_output_initial_build(self):
        agent = self._make_agent(mode="initial_build")
        output = agent._output()
        assert "generator_model" in output
        assert "chunk_size_tokens" in output

    def test_guidelines(self):
        agent = self._make_agent()
        guidelines = agent._guidelines()
        assert "Call tools" in guidelines

    def test_user_split_exploration(self):
        agent = self._make_agent(mode="split_exploration")
        user = agent._user()
        assert "s3://amzn-s3-demo-bucket/data/" in user
        assert "s3://amzn-s3-demo-bucket/qa.jsonl" in user
        assert "financial Q&A" in user

    def test_user_initial_build(self):
        agent = self._make_agent(
            mode="initial_build",
            split_results={"train_count": 100, "val_count": 20, "test_count": 20},
        )
        user = agent._user()
        assert "financial Q&A" in user
        assert "train_count" in user


class TestEDAAgentWriteObservations:
    def test_writes_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-bucket/d",
                ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
                project_dir=tmpdir,
            )
            agent = EDAAgent(model=_mock_model(), tools=[], ctx=ctx, mode="split_exploration")
            agent._write_observations("Found 47 PDF documents with tables.")

            obs_path = Path(tmpdir) / "eda_observations.md"
            assert obs_path.exists()
            content = obs_path.read_text()
            assert "47 PDF documents" in content
            assert "EDA Observations" in content

    def test_no_project_dir_no_crash(self):
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        agent = EDAAgent(model=_mock_model(), tools=[], ctx=ctx, mode="split_exploration")
        # Should not raise
        agent._write_observations("test")


class TestEDAAgentRun:
    @patch.object(EDAAgent, "_create_agent")
    @patch.object(EDAAgent, "_invoke")
    def test_run_calls_invoke(self, mock_invoke, mock_create):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-bucket/d",
                ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
                project_dir=tmpdir,
            )
            agent = EDAAgent(model=_mock_model(), tools=[], ctx=ctx, mode="split_exploration")
            mock_create.return_value = MagicMock()
            mock_invoke.return_value = "EDA results here"

            result = agent.run()
            assert result == "EDA results here"
            mock_invoke.assert_called_once()

    @patch.object(EDAAgent, "_create_agent")
    @patch.object(EDAAgent, "_invoke")
    def test_run_returns_none_on_failure(self, mock_invoke, mock_create):
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        agent = EDAAgent(model=_mock_model(), tools=[], ctx=ctx, mode="split_exploration")
        mock_create.return_value = MagicMock()
        mock_invoke.return_value = None

        result = agent.run()
        assert result is None

    @patch.object(EDAAgent, "run")
    @patch.object(EDAAgent, "_invoke")
    def test_run_with_typed_output(self, mock_invoke, mock_run):
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        agent = EDAAgent(model=_mock_model(), tools=[], ctx=ctx, mode="initial_build")
        mock_run.return_value = "raw tool output"
        mock_invoke.return_value = MagicMock()

        with patch("ds_agent.agents.eda_agent.Agent") as mock_agent_cls:
            mock_agent_cls.return_value = MagicMock()
            result = agent.run_with_typed_output()
            mock_run.assert_called_once()


# ═══════════════════════════════════════════════════════════════════════════════
# OptimizingAgent tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestOptimizingAgentPrompts:
    def _make_agent(self, **ctx_kwargs):
        ctx_defaults = {
            "data_source": "s3://amzn-s3-demo-bucket/d",
            "ground_truth_dataset": "s3://amzn-s3-demo-bucket/q.jsonl",
            "score_target": 0.85,
            "max_experiments": 30,
            "best_validation_composite": 0.72,
            "optimization_budget_used": 5,
            "experiment_history": [
                {"experiment_id": "exp-001", "validation_composite": 0.65, "config": {"chunking_strategy": "FIXED_SIZE", "chunk_size_tokens": 512, "retriever_k": 5}},
                {"experiment_id": "exp-002", "validation_composite": 0.72, "config": {"chunking_strategy": "HIERARCHICAL", "chunk_size_tokens": 1024, "retriever_k": 10}},
            ],
            "task_description": "Financial Q&A optimization",
        }
        ctx_defaults.update(ctx_kwargs)
        ctx = Context(**ctx_defaults)
        return OptimizingAgent(model=_mock_model(), tools=[], ctx=ctx)

    def test_role(self):
        agent = self._make_agent()
        role = agent._role()
        assert "optimization strategist" in role
        assert "RAG" in role

    def test_task(self):
        agent = self._make_agent()
        task = agent._task()
        assert "get_state_tool" in task
        assert "STOPPING CRITERIA" in task
        assert "RETRIGGER DSPy" in task

    def test_output_empty(self):
        agent = self._make_agent()
        assert agent._output() == ""

    def test_guidelines(self):
        agent = self._make_agent()
        guidelines = agent._guidelines()
        assert "exactly one action" in guidelines
        assert "FIXED_SIZE" in guidelines
        assert "chunk_size_tokens" in guidelines

    def test_user_includes_budget(self):
        agent = self._make_agent()
        user = agent._user()
        assert "5/30" in user
        assert "0.85" in user
        assert "0.72" in user.replace("0.7200", "0.72")

    def test_user_includes_recent_experiments(self):
        agent = self._make_agent()
        user = agent._user()
        assert "exp-001" in user
        assert "exp-002" in user
        assert "FIXED_SIZE" in user

    def test_user_includes_dspy_count(self):
        agent = self._make_agent(dspy_trigger_count=2)
        user = agent._user()
        assert "2/3" in user

    def test_user_includes_task_description(self):
        agent = self._make_agent()
        user = agent._user()
        assert "Financial Q&A" in user

    def test_user_shows_failed_experiments(self):
        agent = self._make_agent(
            experiment_history=[
                {"experiment_id": "exp-001", "validation_composite": 0, "failed": True, "config": {"chunking_strategy": "X", "chunk_size_tokens": 512, "retriever_k": 5}},
            ]
        )
        user = agent._user()
        assert "FAILED" in user


# ═══════════════════════════════════════════════════════════════════════════════
# RAGOrchestratorAgent tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestRAGOrchestratorAgentPrompts:
    def _make_agent(self, config_complete=True, **ctx_kwargs):
        ctx_defaults = {"data_source": "", "ground_truth_dataset": ""}
        if config_complete:
            ctx_defaults = {
                "data_source": "s3://amzn-s3-demo-bucket/d",
                "ground_truth_dataset": "s3://amzn-s3-demo-bucket/q.jsonl",
                "phase_summaries": {"initialization": "done"},
                "best_validation_composite": 0.75,
            }
        ctx_defaults.update(ctx_kwargs)
        ctx = Context(**ctx_defaults)

        with patch("ds_agent.agents.orchestrator.ConversationalDSAgent.__post_init__"):
            agent = RAGOrchestratorAgent(model=_mock_model(), tools=[], ctx=ctx)
        return agent

    def test_role(self):
        agent = self._make_agent()
        role = agent._role()
        assert "RAG optimization" in role
        assert "tools" in role

    def test_task(self):
        agent = self._make_agent()
        task = agent._task()
        assert "Guide the user" in task
        assert "data_source" in task

    def test_guidelines_config_incomplete(self):
        agent = self._make_agent(config_complete=False)
        guidelines = agent._guidelines()
        assert "CONFIGURATION INCOMPLETE" in guidelines
        assert "set_configuration" in guidelines

    def test_guidelines_config_complete(self):
        agent = self._make_agent(config_complete=True)
        guidelines = agent._guidelines()
        assert "Configuration is complete" in guidelines
        assert "run_initialization" in guidelines

    def test_build_state_prefix_complete(self):
        agent = self._make_agent(config_complete=True)
        prefix = agent._build_state_prefix()
        assert "initialization" in prefix
        assert "0.75" in prefix.replace("0.750", "0.75")
        assert "ready" in prefix

    def test_build_state_prefix_incomplete(self):
        agent = self._make_agent(config_complete=False)
        prefix = agent._build_state_prefix()
        assert "INCOMPLETE" in prefix

    def test_build_state_prefix_no_ctx(self):
        with patch("ds_agent.agents.orchestrator.ConversationalDSAgent.__post_init__"):
            agent = RAGOrchestratorAgent(model=_mock_model(), tools=[], ctx=None)
        assert agent._build_state_prefix() == ""


class TestRAGOrchestratorRunCommand:
    @patch("ds_agent.agents.orchestrator.ConversationalDSAgent.__post_init__")
    def test_run_command_injects_state(self, mock_init):
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            phase_summaries={"initialization": "done"},
            best_validation_composite=0.75,
        )
        agent = RAGOrchestratorAgent(model=_mock_model(), tools=[], ctx=ctx)

        # Mock converse to capture what's passed
        with patch.object(agent, "converse", return_value=None) as mock_converse:
            agent.run_command("Run optimization")
            call_arg = mock_converse.call_args[0][0]
            assert "User: Run optimization" in call_arg
            assert "initialization" in call_arg  # state prefix injected

    @patch("ds_agent.agents.orchestrator.ConversationalDSAgent.__post_init__")
    def test_run_command_handles_none(self, mock_init):
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        agent = RAGOrchestratorAgent(model=_mock_model(), tools=[], ctx=ctx)
        with patch.object(agent, "converse", return_value=None):
            result = agent.run_command("test")
            assert result == ""

    @patch("ds_agent.agents.orchestrator.ConversationalDSAgent.__post_init__")
    def test_run_command_extracts_text_from_result(self, mock_init):
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        agent = RAGOrchestratorAgent(model=_mock_model(), tools=[], ctx=ctx)

        # Simulate Strands AgentResult — str() is used to extract response text
        mock_result = MagicMock()
        mock_result.__str__ = MagicMock(return_value="Here is your answer.")

        with patch.object(agent, "converse", return_value=mock_result):
            result = agent.run_command("hello")
            assert result == "Here is your answer."
