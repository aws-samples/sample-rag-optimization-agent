"""Unit tests for ds_agent.agents.agent_factory — mocked factory methods."""

from unittest.mock import MagicMock, patch

import pytest

from ds_agent.context import Context


class TestDSAgentFactory:
    """Test DSAgentFactory methods with mocked Bedrock/Session."""

    @patch("ds_agent.agents.agent_factory.get_boto3_session")
    @patch("ds_agent.agents.agent_factory.get_bedrock_model_kwargs")
    @patch("ds_agent.agents.agent_factory.BedrockModel")
    def test_bedrock_model(self, mock_bedrock, mock_kwargs, mock_session):
        from ds_agent.agents.agent_factory import DSAgentFactory

        mock_kwargs.return_value = {"model_id": "anthropic.claude-v2", "temperature": 0.1}
        mock_session.return_value = MagicMock()
        mock_bedrock.return_value = MagicMock()

        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = DSAgentFactory(ctx=ctx)

        model = factory._bedrock_model("eda_agent")
        mock_kwargs.assert_called_once_with("eda_agent")
        mock_bedrock.assert_called_once()

    @patch("ds_agent.agents.agent_factory.get_boto3_session")
    @patch("ds_agent.agents.agent_factory.get_bedrock_model_kwargs")
    @patch("ds_agent.agents.agent_factory.BedrockModel")
    @patch("ds_agent.agents.agent_factory.build_eda_tools")
    def test_eda_agent(self, mock_build_tools, mock_bedrock, mock_kwargs, mock_session):
        from ds_agent.agents.agent_factory import DSAgentFactory

        mock_kwargs.return_value = {"model_id": "anthropic.claude-v2"}
        mock_session.return_value = MagicMock()
        mock_bedrock.return_value = MagicMock()
        mock_build_tools.return_value = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]

        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = DSAgentFactory(ctx=ctx)

        agent = factory.eda_agent(mode="split_exploration", extra_instructions="Use stratified")
        assert agent.mode == "split_exploration"
        assert agent.extra_instructions == "Use stratified"

    @patch("ds_agent.agents.agent_factory.get_boto3_session")
    @patch("ds_agent.agents.agent_factory.get_bedrock_model_kwargs")
    @patch("ds_agent.agents.agent_factory.BedrockModel")
    def test_optimizing_agent(self, mock_bedrock, mock_kwargs, mock_session):
        from ds_agent.agents.agent_factory import DSAgentFactory

        mock_kwargs.return_value = {"model_id": "anthropic.claude-v2"}
        mock_session.return_value = MagicMock()
        mock_bedrock.return_value = MagicMock()

        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = DSAgentFactory(ctx=ctx)

        tools = [MagicMock(), MagicMock()]
        agent = factory.optimizing_agent(tools=tools)
        assert len(agent.tools) == 2

    @patch("ds_agent.agents.agent_factory.get_boto3_session")
    @patch("ds_agent.agents.agent_factory.get_bedrock_model_kwargs")
    @patch("ds_agent.agents.agent_factory.BedrockModel")
    @patch("ds_agent.agents.agent_factory.build_results_tools")
    def test_results_agent(self, mock_build_tools, mock_bedrock, mock_kwargs, mock_session):
        from ds_agent.agents.agent_factory import DSAgentFactory

        mock_kwargs.return_value = {"model_id": "anthropic.claude-v2"}
        mock_session.return_value = MagicMock()
        mock_bedrock.return_value = MagicMock()
        mock_build_tools.return_value = [MagicMock(__name__="summary_generation_tool"), MagicMock(__name__="performance_analysis_tool"), MagicMock(__name__="report_generation_tool")]

        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = DSAgentFactory(ctx=ctx)

        agent = factory.results_agent(extra_instructions="Focus on cost")
        assert agent.extra_instructions == "Focus on cost"

    @patch("ds_agent.agents.agent_factory.get_boto3_session")
    @patch("ds_agent.agents.agent_factory.get_bedrock_model_kwargs")
    @patch("ds_agent.agents.agent_factory.BedrockModel")
    def test_orchestrator(self, mock_bedrock, mock_kwargs, mock_session):
        from ds_agent.agents.agent_factory import DSAgentFactory

        mock_kwargs.return_value = {"model_id": "anthropic.claude-v2"}
        mock_session.return_value = MagicMock()
        mock_bedrock.return_value = MagicMock()

        ctx = Context(data_source="s3://amzn-s3-demo-bucket/d", ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl")
        factory = DSAgentFactory(ctx=ctx)

        # Need to also mock Agent creation to avoid Strands validation errors
        with patch("ds_agent.tools.orchestrator_tools.OrchestratorTools") as mock_orch_cls, \
             patch("ds_agent.agents.base.Agent") as mock_agent:
            mock_orch_cls.return_value.get_tools.return_value = [MagicMock()]
            mock_agent.return_value = MagicMock()
            agent, tools = factory.orchestrator()
            assert agent is not None
            assert tools is not None

    @patch("ds_agent.agents.agent_factory.get_boto3_session")
    @patch("ds_agent.agents.agent_factory.get_bedrock_model_kwargs")
    @patch("ds_agent.agents.agent_factory.BedrockModel")
    def test_shutdown(self, mock_bedrock, mock_kwargs, mock_session):
        from ds_agent.agents.agent_factory import DSAgentFactory

        ctx = Context()
        factory = DSAgentFactory(ctx=ctx)
        # Should not raise
        factory.shutdown()
