"""OptimizingAgent — SingleTurnDSAgent for Phase 3 optimization.

Called in a loop by OptimizationOrchestrator. Each iteration:
1. Orchestrator resets the already_acted flag
2. OptimizingAgent.run() creates a fresh Agent, invokes with current state
3. The Agent calls exactly one action tool (propose/retrigger/retry/stop)
4. Loop checks if done or budget exhausted

No structured_output_model — the agent communicates via tool calls.
No two-pass. No conversation history between iterations (single-turn).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ds_agent.agents.base import SingleTurnDSAgent
from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)


@dataclass
class OptimizingAgent(SingleTurnDSAgent):
    """Single-turn optimization agent called in a loop.

    Each invocation proposes exactly one action (propose experiment,
    retrigger DSPy, retry failed, or stop). The one-action-per-turn
    invariant is enforced structurally by the already_acted flag in
    optimization_tools.py — this agent's guidelines reinforce it but
    don't rely on LLM compliance alone.
    """

    metrics_role: str = "optimizing_agent"
    metrics_phase: str = "optimization"

    def _role(self) -> str:
        return (
            "You are an optimization strategist for RAG systems. You analyze "
            "experiment results, identify patterns in what improves performance, "
            "and propose the next experiment configuration to maximize the "
            "composite validation score."
        )

    def _task(self) -> str:
        from ds_agent.config.ds_config import get_agent_priors

        priors = get_agent_priors()
        prior_entries = priors.get("priors", [])

        # Build priors section from config
        if prior_entries:
            prior_lines = []
            for p in prior_entries:
                confidence = p.get("confidence", "medium")
                prior_lines.append(f"- [{confidence}] {p['insight']}")
            priors_section = "\n".join(prior_lines)
        else:
            priors_section = (
                "- [high] Retrieval quality (search type, k, chunk size) typically has more impact than generation model choice.\n"
                "- [high] HYBRID search outperforms SEMANTIC when documents contain domain-specific terms.\n"
                "- [high] DSPy prompt optimization is most effective after finding a good KB configuration."
            )

        return (
            "Analyze experiment results and propose the next experiment to run.\n\n"
            "STRATEGY:\n"
            "1. Start by reviewing current state (get_state_tool).\n"
            "2. Identify what parameters correlate with high scores.\n"
            "3. Propose ONE experiment configuration that explores a promising "
            "direction or exploits a known-good region.\n"
            "4. After proposing, STOP — do not call additional action tools.\n\n"
            "EXPLORATION GUIDANCE:\n"
            "- Early iterations: explore diverse chunking strategies and sizes.\n"
            "- Mid iterations: focus on top-performing strategy with varied params.\n"
            "- Late iterations: fine-tune around the best configuration.\n"
            "- Use parallel batches (multiple configs sharing same KB) for efficiency.\n\n"
            f"DOMAIN PRIORS:\n{priors_section}\n\n"
            "STOPPING CRITERIA:\n"
            "- Score target met on validation set.\n"
            "- Budget exhausted (no experiments remaining).\n"
            "- Diminishing returns (last 5 experiments < 0.5% improvement).\n\n"
            "RETRIGGER DSPy when:\n"
            "- A new KB shows promise but prompt may be stale.\n"
            "- Limited to 3 per session — use judiciously."
        )

    def _output(self) -> str:
        return ""

    def _guidelines(self) -> str:
        from ds_agent.config.ds_config import get_agent_priors

        priors = get_agent_priors()
        hyperparams = priors.get("hyperparameters", [])

        # Build parameter validation lines from config
        param_lines = []
        for p in hyperparams:
            name = p["name"]
            if p["type"] == "categorical":
                values = ", ".join(str(v) for v in p["values"])
                param_lines.append(f"- Valid {name}: {values}.")
            elif p["type"] in ("integer", "continuous"):
                lo, hi = p["range"]
                param_lines.append(f"- Valid {name}: {lo}-{hi}.")

        param_section = "\n".join(param_lines) if param_lines else (
            "- Valid chunking strategies: FIXED_SIZE, HIERARCHICAL, SEMANTIC, NONE.\n"
            "- Valid chunk_size_tokens: 128-2048.\n"
            "- Valid retriever_k: 1-50.\n"
            "- Valid search_type: SEMANTIC, HYBRID.\n"
            "- Valid chunk_overlap_pct: 0-50."
        )

        return (
            "- Propose exactly one action per turn. After calling an action tool, stop.\n"
            "- Always check state (get_state_tool) before proposing if context is unclear.\n"
            "- Never propose invalid configs — validate parameter ranges before calling.\n"
            f"{param_section}\n"
            "- Explain your reasoning for each proposal concisely.\n"
            "- When score target is met, call stop_optimization_tool.\n"
            "- When budget is exhausted, call stop_optimization_tool."
        )

    def _user(self) -> str:
        """Build user prompt from current optimization state."""
        ctx = self.ctx
        parts = []

        # Budget info
        budget_used = ctx.optimization_budget_used
        budget_total = ctx.max_experiments
        parts.append(f"Budget: {budget_used}/{budget_total} experiments used.")
        parts.append(f"Score target: {ctx.score_target}")

        # Best score so far
        if ctx.best_validation_composite > 0:
            parts.append(
                f"Best validation composite: {ctx.best_validation_composite:.4f}"
            )

        # Recent experiment history (last 10 for context window efficiency)
        if ctx.experiment_history:
            recent = ctx.experiment_history[-10:]
            parts.append(f"\nRecent experiments ({len(recent)} of {len(ctx.experiment_history)} total):")
            for exp in recent:
                exp_id = exp.get("experiment_id", "?")
                score = exp.get("validation_composite", 0)
                failed = exp.get("failed", False)
                config_summary = ""
                if "config" in exp:
                    cfg = exp["config"]
                    config_summary = (
                        f" [{cfg.get('chunking_strategy', '?')} "
                        f"sz={cfg.get('chunk_size_tokens', '?')} "
                        f"k={cfg.get('retriever_k', '?')}]"
                    )
                status = "FAILED" if failed else f"{score:.4f}"
                parts.append(f"  {exp_id}: {status}{config_summary}")

        # DSPy retrigger count
        if ctx.dspy_trigger_count > 0:
            parts.append(f"\nDSPy runs used: {ctx.dspy_trigger_count}/3")

        # Task description for domain context
        if ctx.task_description:
            parts.append(f"\nTask: {ctx.task_description[:200]}")

        return "\n".join(parts)
