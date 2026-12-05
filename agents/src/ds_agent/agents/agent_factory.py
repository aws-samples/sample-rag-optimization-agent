"""DSAgentFactory — creates all agents with consistent model configuration.

Dataclass with fields: ctx (Context), response_callback (Callable | None).
Resolves per-agent model config via ds_config.get_bedrock_model_kwargs(),
creates BedrockModel with the boto3 session from ds_agent.utils.aws.get_boto3_session().
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from strands.models import BedrockModel

from ds_agent.config.ds_config import get_bedrock_model_kwargs
from ds_agent.context import Context
from ds_agent.tools.eda_tools import build_eda_tools
from ds_agent.tools.results_tools import build_results_tools
from ds_agent.utils.aws import get_boto3_session, get_logger

logger = get_logger(__name__)


@dataclass
class DSAgentFactory:
    """Creates all pipeline agents with consistent configuration.

    The factory owns model creation (BedrockModel) and wires tools + context
    into each agent. Each factory method returns a ready-to-run agent instance.
    """

    ctx: Context
    response_callback: Callable | None = None
    job_runner: object | None = None  # AsyncJobRunner instance (MCP mode only)

    def _bedrock_model(self, agent_key: str) -> BedrockModel:
        """Create BedrockModel for a given agent key.

        Resolves agent_key -> model config via ds_config, then creates
        BedrockModel with the active boto3 session for credential resolution.

        Args:
            agent_key: Agent identifier in config.json (e.g., 'eda_agent').

        Returns:
            Configured BedrockModel instance.
        """
        kwargs = get_bedrock_model_kwargs(agent_key)
        session = get_boto3_session()
        kwargs["boto_session"] = session
        return BedrockModel(**kwargs)

    def eda_agent(self, mode: str, extra_instructions: str = ""):
        """Create EDAAgent for the given mode.

        Args:
            mode: 'split_exploration' or 'initial_build'.
            extra_instructions: Merged eda_observations + user_instructions content.

        Returns:
            Configured EDAAgent instance.
        """
        from ds_agent.agents.eda_agent import EDAAgent

        session = get_boto3_session()
        tools = build_eda_tools(ctx=self.ctx, boto3_session=session, config=None)
        return EDAAgent(
            model=self._bedrock_model("eda_agent"),
            tools=tools,
            ctx=self.ctx,
            mode=mode,
            extra_instructions=extra_instructions,
        )

    def optimizing_agent(self, tools: list):
        """Create OptimizingAgent with given optimization tools.

        Args:
            tools: List of @tool-decorated optimization closures
                   (built by build_optimization_tools).

        Returns:
            Configured OptimizingAgent instance.
        """
        from ds_agent.agents.optimizing_agent import OptimizingAgent

        return OptimizingAgent(
            model=self._bedrock_model("optimizing_agent"),
            tools=tools,
            ctx=self.ctx,
        )

    def results_agent(self, extra_instructions: str = ""):
        """Create ResultsAgent.

        Args:
            extra_instructions: Merged user_instructions ## reporting section.

        Returns:
            Configured ResultsAgent instance.
        """
        from ds_agent.agents.results_agent import ResultsAgent

        session = get_boto3_session()
        tools = build_results_tools(ctx=self.ctx, boto3_session=session, config=None)
        return ResultsAgent(
            model=self._bedrock_model("results_agent"),
            tools=tools,
            ctx=self.ctx,
            extra_instructions=extra_instructions,
        )

    def orchestrator(self):
        """Create RAGOrchestratorAgent with OrchestratorTools wired.

        Returns:
            Tuple of (RAGOrchestratorAgent, OrchestratorTools).
        """
        from ds_agent.agents.orchestrator import RAGOrchestratorAgent
        from ds_agent.tools.orchestrator_tools import OrchestratorTools

        orch_tools = OrchestratorTools(factory=self, job_runner=self.job_runner)
        # Only the orchestrator gets the streaming callback.
        # Sub-agents (EDA, Optimizing, Results) keep callback_handler=None
        # to avoid stdout contention with the threaded Q&A workers.
        agent = RAGOrchestratorAgent(
            model=self._bedrock_model("orchestrator_agent"),
            tools=orch_tools.get_tools(),
            ctx=self.ctx,
            response_callback=self.response_callback,
        )
        return agent, orch_tools

    def _get_shared_config(self):
        """Get a shared DSConfig instance for legacy orchestrators.

        Returns:
            DSConfig instance (from shared/config.py).
        """
        from shared.config import DSConfig
        return DSConfig()

    def shutdown(self) -> None:
        """Cleanup resources. No-op for now — no persistent connections."""
        logger.debug("Factory shutdown complete")
