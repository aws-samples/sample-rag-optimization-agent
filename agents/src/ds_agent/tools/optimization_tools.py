"""Optimization tools — @tool closures for Phase 3.

These tools capture a reference to the OptimizationOrchestrator instance
and enforce the one-action-per-iteration invariant via a mutable
"already_acted" flag (a list used as a closure-captured mutable).

The orchestrator loop resets already_acted[0] = False between iterations.
Action tools (propose/retrigger/retry/stop) check and set the flag.
get_state is read-only and does not check the flag.
"""

from __future__ import annotations

import json
import os

from strands import tool

from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)


def build_optimization_tools(orchestrator) -> tuple[list, list]:
    """Build optimization @tool closures capturing the orchestrator instance.

    Args:
        orchestrator: The OptimizationOrchestrator that runs experiments.

    Returns:
        Tuple of (tools_list, already_acted_flag).
        The already_acted flag is a single-element list [False] that the
        orchestrator loop resets between iterations.
    """
    from shared.circuit_breaker import StageOutcome, classify_exception

    # Mutable closure capture — the orchestrator loop resets this between iterations
    already_acted: list[bool] = [False]

    @tool
    def propose_experiment_tool(
        configs: list[dict],
        rationale: str,
        expected_improvement: str = "",
    ) -> str:
        """Propose 1+ RAG experiment configurations to run.

        Multiple configs sharing the same KB run in parallel.
        Each config is validated before execution — invalid configs return
        actionable errors with valid ranges without consuming budget.

        Args:
            configs: List of experiment config dicts with chunking_strategy, chunk_size_tokens, etc.
            rationale: Why these configs are expected to improve performance.
            expected_improvement: What improvement is expected.
        """
        if already_acted[0]:
            return json.dumps({"ignored": True, "reason": "One action per turn — ignored."})
        already_acted[0] = True

        try:
            from ds_agent.config.ds_config import get_agent_priors
            from shared.models import ExperimentConfig
            from shared.optimization_state import ProposeExperimentOutput

            # The agent may set ONLY the declared RAG hyperparameters (config.json agent_priors). Prompt
            # fields (prompt_template, persona, prompt_template_version) are owned by the EDA agent
            # (initial) and COPRO (optimization); they are stripped from any proposal and carried
            # forward from the in-force values, so a proposal can never inject a prompt.
            tunable_keys = {
                p["name"] for p in get_agent_priors().get("hyperparameters", [])
            }
            if not tunable_keys:
                logger.error(
                    "agent_priors hyperparameters empty — cannot build config whitelist"
                )
                return json.dumps(
                    {
                        "error": "priors_unavailable",
                        "detail": "agent_priors hyperparameters failed to load; "
                        "cannot validate proposed config",
                    }
                )

            from pydantic import ValidationError

            parsed_configs = []
            for c in configs:
                if isinstance(c, dict):
                    tunable = {k: v for k, v in c.items() if k in tunable_keys}
                    try:
                        parsed_configs.append(
                            ExperimentConfig(
                                **tunable,
                                # `or ""` guards a None current_best_prompt (initial build emits
                                # optimized_prompt=None); prompt_template is a required str.
                                prompt_template=orchestrator.current_best_prompt or "",
                                persona=orchestrator.base_persona or "",
                                prompt_template_version=(
                                    orchestrator.prompt_template_version or "v1"
                                ),
                            )
                        )
                    except ValidationError as exc:
                        # An actionable message (e.g. a missing required generator_model) so the
                        # agent can self-correct, instead of a generic internal_error.
                        return json.dumps({"error": "invalid_config", "detail": str(exc)})
                else:
                    parsed_configs.append(c)

            for cfg in parsed_configs:
                valid, error_msg = orchestrator._validate_experiment_config(cfg)
                if not valid:
                    return json.dumps({"error": "invalid_config", "detail": error_msg})

            if orchestrator.budget_used >= orchestrator.budget_total:
                return json.dumps({"error": "budget_exhausted", "detail": "No experiments remaining."})

            remaining = orchestrator.budget_total - orchestrator.budget_used
            if len(parsed_configs) > remaining:
                parsed_configs = parsed_configs[:remaining]

            if len(parsed_configs) == 1:
                result = orchestrator._run_experiment(parsed_configs[0], rationale)
                results = [result]
            else:
                results = orchestrator._run_parallel_batch(parsed_configs, rationale)

            output = ProposeExperimentOutput(results=results)
            return json.dumps(output.model_dump())

        except Exception as e:
            logger.error("propose_experiment failed: %s", e)
            _observability = getattr(orchestrator.ctx, "observability", None)
            if _observability is not None:
                _observability.record_degradation(
                    phase="optimization",
                    role="agent_tool",
                    reason=classify_exception(e).value,
                    step="propose_experiment",
                )
            return json.dumps({"error": "internal_error", "detail": str(e)})

    @tool
    def retrigger_dspy_tool(target_kb_id: str, rationale: str) -> str:
        """Re-optimize the system prompt via DSPy against a specific KB.

        Rate-limited to 3 per session. Does not consume experiment budget.

        Args:
            target_kb_id: Knowledge Base ID to optimize prompt against.
            rationale: Why prompt re-optimization is needed.
        """
        if already_acted[0]:
            return json.dumps({"ignored": True, "reason": "One action per turn — ignored."})
        already_acted[0] = True

        try:
            if orchestrator.dspy_trigger_count >= 3:
                return json.dumps({
                    "error": "rate_limit_exceeded",
                    "detail": "DSPy retrigger limited to 3 per session.",
                })
            result = orchestrator._retrigger_dspy(target_kb_id, rationale)
            return json.dumps(result.model_dump())
        except Exception as e:
            logger.error("retrigger_dspy failed: %s", e)
            orchestrator._record_outcome(
                StageOutcome(
                    stage="dspy",
                    status="failed",
                    error_class=classify_exception(e).value,
                    error_message=str(e),
                ),
                experiment_id=None,
            )
            return json.dumps({"error": "internal_error", "detail": str(e)})

    @tool
    def retry_failed_tool(experiment_id: str, rationale: str) -> str:
        """Retry a previously failed experiment.

        Limited to 2 retries per original experiment. Useful for transient
        failures (throttle, timeout).

        Args:
            experiment_id: ID of the failed experiment to retry.
            rationale: Why retrying is worthwhile.
        """
        if already_acted[0]:
            return json.dumps({"ignored": True, "reason": "One action per turn — ignored."})
        already_acted[0] = True

        try:
            failed_exp = None
            for exp in orchestrator.experiment_history:
                if exp.get("experiment_id") == experiment_id:
                    failed_exp = exp
                    break

            if failed_exp is None:
                return json.dumps({
                    "error": "not_found",
                    "detail": f"Experiment '{experiment_id}' not found in history.",
                })

            if not failed_exp.get("failed", False):
                return json.dumps({
                    "error": "not_failed",
                    "detail": f"Experiment '{experiment_id}' did not fail — cannot retry.",
                })

            retry_count = sum(
                1 for exp in orchestrator.experiment_history
                if exp.get("parent_id") == experiment_id
            )
            max_retries = int(os.environ.get("DS_RETRY_MAX_PER_EXPERIMENT", "2"))
            if retry_count >= max_retries:
                return json.dumps({
                    "error": "retry_limit_exceeded",
                    "detail": f"Experiment '{experiment_id}' already retried {retry_count} times (max {max_retries}).",
                })

            result = orchestrator._retry_failed(experiment_id, rationale)
            return json.dumps(result.model_dump())
        except Exception as e:
            logger.error("retry_failed failed: %s", e)
            _observability = getattr(orchestrator.ctx, "observability", None)
            if _observability is not None:
                _observability.record_degradation(
                    phase="optimization",
                    role="agent_tool",
                    reason=classify_exception(e).value,
                    step="retry_failed",
                )
            return json.dumps({"error": "internal_error", "detail": str(e)})

    @tool
    def stop_optimization_tool(rationale: str, confidence: str = "high") -> str:
        """Stop the optimization loop early.

        Must have run at least 5 experiments and met minimum exploration
        requirements (tested diverse configs) from config.json agent_priors.

        Args:
            rationale: Why stopping is the right decision.
            confidence: Confidence level in the decision — 'high', 'medium', or 'low'.
        """
        if already_acted[0]:
            return json.dumps({"ignored": True, "reason": "One action per turn — ignored."})
        already_acted[0] = True

        try:
            min_experiments = int(os.environ.get("DS_MIN_EXPERIMENTS_BEFORE_STOP", "5"))
            if len(orchestrator.experiment_history) < min_experiments:
                return json.dumps({
                    "accepted": False,
                    "error": "insufficient_experiments",
                    "detail": (
                        f"Must run at least {min_experiments} experiments before stopping. "
                        f"Current: {len(orchestrator.experiment_history)}."
                    ),
                })

            # Check exploration requirements from config
            from ds_agent.config.ds_config import get_agent_priors
            priors = get_agent_priors()
            min_coverage = priors.get("exploration_requirements", {}).get("minimum_coverage", {})

            if min_coverage:
                # Count distinct values tested for each required parameter
                configs = [
                    exp.get("config", {})
                    for exp in orchestrator.experiment_history
                    if not exp.get("failed", False) and exp.get("config")
                ]
                # Only enforce if we have configs to check against
                if configs:
                    unmet = []
                    for param, req in min_coverage.items():
                        min_distinct = req.get("min_distinct", 1)
                        distinct_values = set()
                        for cfg in configs:
                            val = cfg.get(param)
                            if val is not None:
                                distinct_values.add(str(val))
                        if len(distinct_values) < min_distinct:
                            unmet.append(
                                f"{param}: tested {len(distinct_values)} distinct "
                                f"(need {min_distinct})"
                            )

                    if unmet:
                        return json.dumps({
                            "accepted": False,
                            "error": "exploration_requirements_unmet",
                            "detail": (
                                "Must explore more before stopping. Unmet requirements: "
                                + "; ".join(unmet)
                            ),
                        })

            orchestrator.done = True
            logger.info(
                "Optimization stopped by agent — rationale: %s, confidence: %s",
                rationale,
                confidence,
            )
            return json.dumps({"accepted": True, "rationale": rationale})
        except Exception as e:
            logger.error("stop_optimization failed: %s", e)
            _observability = getattr(orchestrator.ctx, "observability", None)
            if _observability is not None:
                _observability.record_degradation(
                    phase="optimization",
                    role="agent_tool",
                    reason=classify_exception(e).value,
                    step="stop_optimization",
                )
            return json.dumps({"error": "internal_error", "detail": str(e)})

    @tool
    def get_state_tool(detail_level: str = "summary") -> str:
        """Get current optimization state (read-only, no budget cost).

        Use to re-ground if you lost track of the current situation.
        Does not count as an action and can be called freely.

        Args:
            detail_level: Level of detail — 'summary' or 'full'.
        """
        try:
            state = orchestrator._build_state_payload()
            if detail_level == "summary":
                summary = state.model_dump()
                summary["experiment_history"] = [
                    {
                        "experiment_id": e.experiment_id,
                        "validation_composite": e.validation_composite,
                        "failed": e.failed,
                    }
                    for e in state.experiment_history
                ]
                return json.dumps(summary, default=str)
            return json.dumps(state.model_dump(), default=str)
        except Exception as e:
            logger.error("get_state failed: %s", e)
            _observability = getattr(orchestrator.ctx, "observability", None)
            if _observability is not None:
                _observability.record_degradation(
                    phase="optimization",
                    role="agent_tool",
                    reason=classify_exception(e).value,
                    step="get_state",
                )
            return json.dumps({"error": "internal_error", "detail": str(e)})

    tools = [
        propose_experiment_tool,
        retry_failed_tool,
        stop_optimization_tool,
        get_state_tool,
    ]
    # Only expose DSPy tool to the agent in "strategic" mode.
    # In "end_only" mode, DSPy runs programmatically on the winning config
    # at the end of the optimization loop (orchestrator line ~204).
    if orchestrator.dspy_mode == "strategic":
        tools.insert(1, retrigger_dspy_tool)

    return (
        tools,
        already_acted,
    )
