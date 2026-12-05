"""ResultsAgent — SingleTurnDSAgent for Phase 4 reporting.

NOT a free tool-calling agent. Tools are invoked deterministically in Python
in fixed order (summary -> performance -> report), each with retry. The LLM
is used for ONE structured-output narrative pass that interprets the
already-computed numbers but does NOT recompute any metric.

A _validate_narrative guard rejects responses where numbers don't match
the deterministic tool outputs (hallucination guard).

SME feedback: extra_instructions merges the ## reporting section of
user_instructions.md so the narrative interpretation is grounded in
SME perspective while numbers stay deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from strands import Agent

from ds_agent.agents.base import SingleTurnDSAgent
from ds_agent.report_scores import (
    dspy_adopted,
    own_validation_metrics,
    own_validation_score,
)
from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)

MAX_TOOL_RETRIES = 3


@dataclass
class ResultsAgent(SingleTurnDSAgent):
    """Deterministic report generation with LLM narrative interpretation.

    Tools are NOT passed to the Strands Agent — they are called directly
    in Python. The Agent is used only for a final narrative pass.
    """

    metrics_role: str = "results_agent"
    metrics_phase: str = "reporting"
    # Override: don't pass tools to the Agent
    _results_tools: list = field(init=False, default_factory=list)

    def __post_init__(self):
        # Capture tools for deterministic invocation, but don't pass to Agent
        self._results_tools = list(self.tools)
        # Clear tools so _create_agent() won't give them to the LLM
        self.tools = []

    def _role(self) -> str:
        return (
            "You are a technical writer interpreting RAG optimization results. "
            "You produce clear, accurate narrative summaries of experiment outcomes "
            "grounded in the provided numerical data."
        )

    def _task(self) -> str:
        return (
            "Interpret the optimization results and produce a narrative summary.\n\n"
            "IMPORTANT CONSTRAINTS:\n"
            "- Do NOT recompute any metric — all numbers are provided to you.\n"
            "- Do NOT invent or estimate values not in the data.\n"
            "- Focus on interpreting WHAT the numbers mean for the use case.\n"
            "- Explain WHY certain configurations performed better.\n"
            "- Provide actionable deployment recommendations.\n"
            "- Highlight any caveats or limitations in the results."
        )

    def _output(self) -> str:
        return (
            "Return a JSON object with keys:\n"
            "- executive_summary (string, 2-3 sentences)\n"
            "- key_findings (list of strings)\n"
            "- best_config_explanation (string, why this config won)\n"
            "- deployment_recommendation (string)\n"
            "- caveats (list of strings, any limitations or concerns)\n"
            "- target_assessment (string, whether score target was met)"
        )

    def _guidelines(self) -> str:
        guidelines = (
            "- Every number you cite MUST appear in the provided tool outputs.\n"
            "- Do not round or estimate — use exact values from the data.\n"
            "- If the score target was not met, say so clearly.\n"
            "- Keep the executive summary under 100 words."
        )
        if self.extra_instructions:
            guidelines += f"\n\n## SME Feedback\n{self.extra_instructions}"
        return guidelines

    def _user(self) -> str:
        """Build user prompt with tool outputs for narrative interpretation."""
        # This is called during the narrative pass with tool_results injected
        ctx = self.ctx
        return (
            f"Score target: {ctx.score_target}\n"
            f"Best validation composite: {ctx.best_validation_composite}\n"
            f"Total experiments: {len(ctx.experiment_history)}\n"
            f"Winning KB: {ctx.winning_kb_id}\n"
            f"Best config: {json.dumps(ctx.best_config)}"
            f"{self._retrieval_resilience_note()}"
            f"{self._degradations_note()}"
            f"{self._dspy_adoption_note()}"
        )

    def _retrieval_resilience_note(self) -> str:
        """Summarize Aurora 1 MB fallback activity across experiments, or "" when none occurred.

        Aggregates each experiment_history entry's ``retrieval_resilience`` so the narrative can
        state that numberOfResults (K) was reduced on the fly to stay under the 1 MB Aurora Data
        API cap. Reports only what the data contains — returns "" when no reduction or skip was
        recorded, so nothing is fabricated.

        Returns:
            An instruction line to surface in the report, or "" when there is nothing to report.
        """
        total_reductions = 0
        total_skips = 0
        originals: list[int] = []
        reduced: list[int] = []
        for exp in self.ctx.experiment_history or []:
            resilience = exp.get("retrieval_resilience") or {}
            total_reductions += resilience.get("reduction_count", 0)
            total_skips += resilience.get("skip_count", 0)
            for reduction in resilience.get("reductions") or []:
                if reduction.get("original_number_of_results") is not None:
                    originals.append(reduction["original_number_of_results"])
                if reduction.get("reduced_to") is not None:
                    reduced.append(reduction["reduced_to"])

        if total_reductions == 0 and total_skips == 0:
            return ""

        note = (
            f"numberOfResults (K) was reduced on the fly on {total_reductions} question(s) to stay "
            "under the 1 MB Aurora Data API cap"
        )
        if originals and reduced:
            note += f" (from K={max(originals)} down to as low as K={min(reduced)})"
        note += f"; {total_skips} question(s) were skipped at the floor."
        return (
            "\n\nRETRIEVAL RESILIENCE (state this in the report; do not fabricate beyond it): "
            + note
        )

    def _degradations_note(self) -> str:
        """List recorded degradations for the report, or "" when there are none.

        Reads the observability substrate's rollup so dropped judge scores, COPRO
        judge failures, EDA document errors, and classified tool errors reach the
        narrative. Returns "" when no substrate is attached or nothing degraded.

        Returns:
            An instruction line to surface in the report, or "" when there is nothing.
        """
        observability = getattr(self.ctx, "observability", None)
        if observability is None:
            return ""
        degradations = observability.rollup().get("degradations") or []
        if not degradations:
            return ""
        lines = [
            f"- {d.get('phase', '?')} / {d.get('role', '?')}: "
            f"{d.get('reason', '?')} (count {d.get('count', 1)})"
            for d in degradations
        ]
        return (
            "\n\nDEGRADATIONS (state these in the report; do not fabricate beyond "
            "them):\n" + "\n".join(lines)
        )

    def _dspy_adoption_note(self) -> str:
        """State the DSPy/COPRO prompt-optimization outcome, computed deterministically.

        Reads the winning experiment's prompt-optimization fields and reports whether the
        DSPy-proposed prompt was adopted over the incumbent, with both composites. The adoption
        decision is computed here (not judged by the LLM) to prevent hallucinated metrics, mirroring
        the deterministic pattern of the rest of the report. Returns "" when DSPy did not run this
        session, so nothing is fabricated.

        Returns:
            An instruction line to surface in the report, or "" when DSPy did not run.
        """
        eh = self.ctx.experiment_history or []
        winner = max(
            (e for e in eh if not e.get("failed")),
            key=lambda e: e.get("validation_composite", 0),
            default=None,
        )
        if not winner:
            return ""
        dspy_score = winner.get("dspy_validation_composite")
        dspy_version = winner.get("dspy_prompt_version")
        if dspy_score is None or not dspy_version:
            return ""  # DSPy/COPRO did not run for the winning config this session.

        # The experiment's own score from before DSPy; adoption replaces
        # validation_composite with the DSPy score.
        incumbent = own_validation_score(
            winner, eh, self.ctx.initial_evaluation_scores
        )
        incumbent_text = "unknown" if incumbent is None else f"{incumbent:.4f}"
        served = winner.get("prompt_template") or "default"
        served_version = winner.get("prompt_version", "v1")
        adopted = dspy_adopted(winner)
        if adopted:
            outcome = (
                f"the DSPy-optimized prompt ({dspy_version}, composite {dspy_score:.4f}) was ADOPTED "
                f"over the incumbent (composite {incumbent_text})"
            )
        else:
            outcome = (
                f"the DSPy-optimized prompt ({dspy_version}, composite {dspy_score:.4f}) was REJECTED "
                f"because it did not beat the incumbent (composite {incumbent_text})"
            )
        return (
            "\n\nPROMPT OPTIMIZATION (state this factually in the report; do not fabricate beyond it): "
            f"DSPy/COPRO ran on the winning config and {outcome}. "
            f"The prompt serving the final config is '{served}' (version {served_version})."
        )

    def run(self) -> Any:
        """Deterministic tool invocation + LLM narrative pass.

        1. Call summary_generation_tool (with retry)
        2. Call performance_analysis_tool (with retry)
        3. Call report_generation_tool (with retry)
        4. One LLM narrative pass interpreting the numbers
        5. Validate narrative against tool outputs
        """
        ctx = self.ctx

        # Resolve tool references
        tools_by_name = {}
        for t in self._results_tools:
            name = getattr(t, "__name__", None) or getattr(t, "name", str(t))
            tools_by_name[name] = t

        summary_tool = tools_by_name.get("summary_generation_tool")
        performance_tool = tools_by_name.get("performance_analysis_tool")
        report_tool = tools_by_name.get("report_generation_tool")

        if not all([summary_tool, performance_tool, report_tool]):
            logger.error(
                "Missing results tools. Available: %s", list(tools_by_name.keys())
            )
            return None

        # Common args for tool invocations
        # The summary scores each experiment by its own result. An adopted DSPy
        # prompt's score is the pipeline's best, but it is not what that experiment's
        # configuration scored on its own.
        history = ctx.experiment_history or []
        initial = ctx.initial_evaluation_scores
        own_history = [
            {**e, "own_validation_composite": own_validation_score(e, history, initial)}
            for e in history
        ]
        tool_args = {
            "optimization_history": own_history,
            "final_test_results": ctx.test_scores or {},
            "target_accuracy": ctx.score_target,
        }

        # Step 1: summary_generation_tool
        summary_output = self._invoke_tool_with_retry(
            summary_tool, tool_args, "summary_generation"
        )
        if summary_output is None:
            return None

        # Step 2: performance_analysis_tool
        # The baseline is compared by its own validation scores, from before any
        # adopted DSPy prompt.
        first = history[0] if history else {}
        baseline_results = first and {
            **first,
            "validation_composite": own_validation_score(first, history, initial)
            or 0.0,
            "validation_metrics": own_validation_metrics(first, history, initial),
        }
        best_exp = max(
            ctx.experiment_history,
            key=lambda x: x.get("validation_composite", 0),
        ) if ctx.experiment_history else {}
        # If the DSPy prompt's dimension scores were not kept, the entry still holds the
        # pre-DSPy ones, which would show a false "no change"; leave them out.
        if dspy_adopted(best_exp) and not best_exp.get("dspy_validation_metrics"):
            best_exp = {k: v for k, v in best_exp.items() if k != "validation_metrics"}
        performance_args = {
            "final_test_results": ctx.test_scores or {},
            "baseline_results": baseline_results,
            "validation_results": best_exp,
        }
        performance_output = self._invoke_tool_with_retry(
            performance_tool, performance_args, "performance_analysis"
        )
        if performance_output is None:
            return None

        # Step 3: report_generation_tool
        # The target is judged on the test score. The summary and performance tools
        # refuse to run without test results, so one is always present here.
        final_accuracy = (ctx.test_scores or {}).get("test_composite", 0.0)
        report_args = {
            "optimization_summary": self._parse_json(summary_output),
            "performance_analysis": self._parse_json(performance_output),
            "deployment_recommendations": {
                "best_config": ctx.best_config,
                "winning_kb_id": ctx.winning_kb_id,
            },
            "target_assessment": {
                "final_accuracy": final_accuracy,
                "target_accuracy": ctx.score_target,
                "accuracy_gap": ctx.score_target - final_accuracy,
            },
        }
        report_output = self._invoke_tool_with_retry(
            report_tool, report_args, "report_generation"
        )
        if report_output is None:
            return None

        # Step 4: LLM narrative pass
        tool_results = {
            "summary": self._parse_json(summary_output),
            "performance": self._parse_json(performance_output),
            "report": self._parse_json(report_output),
        }

        narrative = self._narrative_pass(tool_results)

        # The time breakdown comes from the run log, not a model, so every report
        # carries it whether or not the narrative passes.
        from ds_agent.tools.results_tools import build_durations

        final = self._parse_json(report_output) or {}
        final["durations"] = build_durations(ctx.log, ctx.experiment_history or [])

        # Step 5: Validate narrative
        if narrative and not self._validate_narrative(narrative, tool_results):
            logger.warning("Narrative validation failed — returning raw tool output")
            return final

        # Combine deterministic report + narrative
        if narrative:
            final["narrative"] = narrative

        return final

    def _invoke_tool_with_retry(
        self, tool_fn: Any, kwargs: dict, step_name: str
    ) -> str | None:
        """Invoke a tool function with retry on failure.

        Args:
            tool_fn: The @tool-decorated function to call.
            kwargs: Keyword arguments for the tool.
            step_name: Name for logging.

        Returns:
            Tool output string, or None if all retries failed.
        """
        for attempt in range(MAX_TOOL_RETRIES):
            try:
                result = tool_fn(**kwargs)
                logger.debug(
                    "%s succeeded (attempt %d)", step_name, attempt + 1
                )
                return result
            except Exception as e:
                logger.warning(
                    "%s failed (attempt %d/%d): %s",
                    step_name,
                    attempt + 1,
                    MAX_TOOL_RETRIES,
                    e,
                )
                if attempt == MAX_TOOL_RETRIES - 1:
                    logger.error("%s exhausted retries", step_name)
                    return None
        return None

    def _narrative_pass(self, tool_results: dict) -> dict | None:
        """Run LLM narrative pass interpreting the deterministic tool outputs.

        Creates a fresh Agent (no tools) with the system prompt and asks it
        to interpret the numbers into a narrative summary.
        """
        narrative_prompt = (
            "Interpret the following optimization results and provide a narrative summary.\n\n"
            f"## Summary Data\n{json.dumps(tool_results.get('summary', {}), indent=2)}\n\n"
            f"## Performance Analysis\n{json.dumps(tool_results.get('performance', {}), indent=2)}\n\n"
            f"## Report\n{json.dumps(tool_results.get('report', {}), indent=2)}\n\n"
            f"## Context\n{self._user()}"
        )

        self._agent = self._create_agent()
        try:
            result = self._invoke(self._agent, narrative_prompt)
            if result is None:
                return None
            # Parse if string
            if isinstance(result, str):
                return self._parse_json(result)
            return result
        except Exception as e:
            logger.error("Narrative pass failed: %s", e)
            return None
        finally:
            self._agent = None

    def _validate_narrative(self, narrative: Any, tool_results: dict) -> bool:
        """Guard: reject narrative if cited numbers don't match tool outputs.

        Checks that key numerical values in the narrative match what the
        deterministic tools computed. Prevents hallucinated metrics.

        Args:
            narrative: Parsed narrative dict from LLM.
            tool_results: Dict of deterministic tool outputs.

        Returns:
            True if narrative is consistent with tool outputs.
        """
        if not isinstance(narrative, dict):
            return True  # Can't validate non-dict; pass through

        # Extract key numbers from tool results for comparison
        summary_data = tool_results.get("summary", {})
        best_score = self.ctx.best_validation_composite

        # Check if narrative mentions a best score that doesn't match
        narrative_str = json.dumps(narrative)
        if best_score > 0:
            # Look for score-like numbers in narrative
            # Simple heuristic: if a 0.XXX number appears that differs from
            # best_score by more than 0.01, flag it
            import re

            score_pattern = re.compile(r"0\.\d{2,4}")
            mentioned_scores = score_pattern.findall(narrative_str)
            for score_str in mentioned_scores:
                score_val = float(score_str)
                # Only flag if it looks like it's claiming to be THE best score
                # but differs significantly
                if 0.5 < score_val < 1.0 and abs(score_val - best_score) > 0.05:
                    # Check if this number exists in tool results
                    tool_str = json.dumps(tool_results)
                    if score_str not in tool_str:
                        logger.warning(
                            "Narrative cites %.4f but tool outputs don't contain it "
                            "(best_score=%.4f)",
                            score_val,
                            best_score,
                        )
                        return False

        return True

    @staticmethod
    def _parse_json(text: Any) -> dict:
        """Parse JSON from tool output, handling string or dict input."""
        if isinstance(text, dict):
            return text
        if isinstance(text, str):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"raw": text}
        return {"raw": str(text)}
