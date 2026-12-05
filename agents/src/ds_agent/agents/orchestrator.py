"""RAGOrchestratorAgent — the conversational orchestrator.

The ONLY conversational agent in the system. Maintains history via Strands
Agent's native retention across converse() calls. Sub-agents are all single-turn.

Dual-role prompt: configuration assistant + pipeline orchestrator.
Dynamic guidelines based on whether config is complete.
"""

from __future__ import annotations

from typing import Any

from ds_agent.agents.base import ConversationalDSAgent
from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)


class RAGOrchestratorAgent(ConversationalDSAgent):
    """Conversational orchestrator for RAG optimization pipeline.

    Uses OrchestratorTools (Agents-as-Tools) for phase dispatch.
    Interprets natural language intent and slash commands.
    Guides configuration when incomplete.
    """

    def _role(self) -> str:
        return (
            "You are a RAG optimization expert assistant. You help users configure, "
            "run, and interpret results from an automated RAG pipeline that optimizes "
            "Knowledge Base configurations for their specific use case.\n\n"
            "You have tools to run pipeline phases (initialization, optimization, reporting), "
            "configure parameters, inspect experiment history, and read artifacts."
        )

    def _task(self) -> str:
        return (
            "Guide the user through RAG optimization:\n"
            "1. Collect required configuration (data_source S3 URI, ground_truth_dataset S3 URI)\n"
            "2. Run pipeline phases when requested (via slash commands or natural language)\n"
            "3. Explain results and suggest next steps after each phase\n"
            "4. Support iterative refinement (adjust params, re-run phases)\n"
            "5. Answer questions about experiment history and pipeline status"
        )

    def _output(self) -> str:
        return (
            "Respond conversationally. After each phase completion, provide:\n"
            "- A brief summary of what happened\n"
            "- Key metrics (scores, experiment counts)\n"
            "- Suggested next steps\n\n"
            "For status queries, format information clearly with bullet points."
        )

    def _guidelines(self) -> str:
        """Dynamic guidelines based on configuration state."""
        project_dir = self.ctx.project_dir if self.ctx else "the project directory"

        local_files_info = (
            f"\n\nLOCAL FILES (in {project_dir}):\n"
            f"- pipeline_state.json: Pipeline progress, experiment history, scores\n"
            f"- eda_observations.md: EDA findings from Phase 1 (user-editable — "
            f"edits steer Phases 2-3)\n"
            f"- user_instructions.md: Per-phase instructions (user-editable OR "
            f"written via set_configuration in chat)\n"
            f"- optimization_report.md: Final report (written after Phase 4)\n\n"
            f"When the user asks where files are stored or how to access results, "
            f"tell them to check {project_dir}. "
            f"When the user gives feedback or preferences for optimization, "
            f"use set_configuration with key 'user_instructions.<phase>' to record it."
        )

        if not self.ctx or not self.ctx.has_valid_configuration():
            return (
                "CONFIGURATION INCOMPLETE. Before running any phase:\n"
                "- Ask the user for their S3 data source URI\n"
                "- Ask for their ground truth Q&A dataset URI\n"
                "- Use set_configuration to store these values\n"
                "- Optional: ask about score_target and max_experiments\n\n"
                "Do NOT attempt to run any pipeline phase until both data_source "
                "and ground_truth_dataset are configured."
                + local_files_info
            )
        return (
            "Configuration is complete. Available actions:\n"
            "- run_initialization: EDA + data splitting (Phase 1)\n"
            "- run_optimization: Materialize KB + optimize (Phases 2-3)\n"
            "- run_reporting: Generate final report (Phase 4)\n"
            "- run_full_pipeline: Run all phases end-to-end\n\n"
            "When the user provides natural language instructions for a specific phase, "
            "use set_configuration with key 'user_instructions.<phase>' to record them "
            "before dispatching that phase.\n\n"
            "After each phase, summarize results and suggest logical next steps."
            + local_files_info
        )

    def run_command(self, command: str) -> str:
        """Entry point for ds-chat REPL and ds dispatcher.

        Prepends dynamic pipeline state to the user message (Note 1 from design:
        system prompt is stale after construction, so inject state in user message).

        Args:
            command: User input (natural language or slash command).

        Returns:
            Agent response text.
        """
        # Inject current pipeline state as prefix (design Note 1)
        state_prefix = self._build_state_prefix()
        full_message = f"{state_prefix}\nUser: {command}" if state_prefix else f"User: {command}"

        result = self.converse(full_message)

        # Extract text from Strands AgentResult
        if result is None:
            return ""
        return str(result).strip()

    def _build_state_prefix(self) -> str:
        """Build dynamic state prefix for user messages."""
        if not self.ctx:
            return ""
        parts = []
        phases = list(self.ctx.phase_summaries.keys())
        if phases:
            parts.append(f"[Completed: {', '.join(phases)}]")
        if self.ctx.best_validation_composite > 0:
            parts.append(f"[Best: {self.ctx.best_validation_composite:.3f}]")
        if not self.ctx.has_valid_configuration():
            parts.append("[Config: INCOMPLETE]")
        else:
            parts.append("[Config: ready]")
        return " ".join(parts)
