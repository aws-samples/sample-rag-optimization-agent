"""DS Agent — agent hierarchy (LLMAgent -> SingleTurn/Conversational -> concrete).

Exports:
- Base classes: LLMAgent, SingleTurnDSAgent, ConversationalDSAgent
- Concrete agents: EDAAgent, OptimizingAgent, ResultsAgent
- Factory: DSAgentFactory
"""

from ds_agent.agents.agent_factory import DSAgentFactory
from ds_agent.agents.base import (
    ConversationalDSAgent,
    LLMAgent,
    SingleTurnDSAgent,
)
from ds_agent.agents.eda_agent import EDAAgent
from ds_agent.agents.optimizing_agent import OptimizingAgent
from ds_agent.agents.results_agent import ResultsAgent

__all__ = [
    "LLMAgent",
    "SingleTurnDSAgent",
    "ConversationalDSAgent",
    "EDAAgent",
    "OptimizingAgent",
    "ResultsAgent",
    "DSAgentFactory",
]
