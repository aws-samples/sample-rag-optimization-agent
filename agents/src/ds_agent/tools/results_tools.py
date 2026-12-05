"""Results tools — @tool closures for Phase 4 (Reporting).

Builder function returns a list of @tool-decorated closures that capture
ctx, boto3_session, and config via closure scope.

Tools:
- summary_generation_tool: Compile experiment history into structured summary
- performance_analysis_tool: Detailed performance breakdown
- report_generation_tool: Generate final structured report
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from strands import tool

from ds_agent.utils.aws import get_boto3_client_config, get_iso_timestamp, get_logger

logger = get_logger(__name__)

# v2 metric set
V2_METRICS = ["recall_over_words", "correctness", "completeness", "faithfulness", "helpfulness"]


def build_results_tools(ctx: Any, boto3_session: Any, config: Any) -> list:
    """Build Results @tool closures capturing shared state.

    Args:
        ctx: Pipeline Context instance.
        boto3_session: Active boto3 session for AWS calls.
        config: DSConfig or config dict for service configuration.

    Returns:
        List of @tool-decorated functions for the Results Agent.
    """

    # ── Summary Generation Tool ──────────────────────────────────────────

    @tool
    def summary_generation_tool(
        optimization_history: list[dict],
        final_test_results: dict,
        target_accuracy: float,
    ) -> str:
        """Compile optimization experiment history into a structured summary.

        Aggregates experiment results, identifies the best configuration,
        computes improvement over baseline, analyzes parameter importance,
        and produces a structured summary of the optimization campaign.

        Args:
            optimization_history: Flat list of experiment dicts from v2 optimizer.
                Each dict should have: validation_composite, config, duration_seconds.
            final_test_results: Test scores dict with test_composite and test_metrics.
            target_accuracy: Target composite score threshold (0.0-1.0).

        Returns:
            JSON string with structured optimization summary including journey
            analysis, parameter importance, and best configuration.
        """
        logger.debug(
            "Generating summary for %d experiments, target=%s",
            len(optimization_history),
            target_accuracy,
        )

        if not optimization_history or not isinstance(optimization_history, list):
            raise ValueError("optimization_history must be a non-empty list")
        if not final_test_results or not isinstance(final_test_results, dict):
            raise ValueError("final_test_results must be a non-empty dictionary")
        if target_accuracy < 0.0 or target_accuracy > 1.0:
            raise ValueError("target_accuracy must be between 0.0 and 1.0")

        try:
            summary = _compile_optimization_summary(
                optimization_history, final_test_results, target_accuracy
            )
            return json.dumps(summary, indent=2)
        except Exception as e:
            logger.error("Summary generation failed: %s", str(e))
            raise RuntimeError(f"Summary generation failed: {str(e)}") from e

    # ── Performance Analysis Tool ────────────────────────────────────────

    @tool
    def performance_analysis_tool(
        final_test_results: dict,
        baseline_results: dict,
        validation_results: dict = None,
    ) -> str:
        """Compare the winning experiment with the baseline and report the test score.

        Analyzes per-metric performance, computes confidence intervals,
        checks validation consistency and overfitting risk, and produces
        actionable insights about the optimization results.

        Args:
            final_test_results: Test scores dict with test_composite and test_metrics.
            baseline_results: The baseline's own validation scores (before DSPy).
            validation_results: The winning experiment's validation scores (optional).

        Returns:
            JSON string with detailed performance analysis including metrics
            breakdown, confidence intervals, and validation consistency.
        """
        logger.debug("Analyzing performance vs baseline")

        if not final_test_results or not isinstance(final_test_results, dict):
            raise ValueError("final_test_results must be a non-empty dictionary")
        if not baseline_results or not isinstance(baseline_results, dict):
            raise ValueError("baseline_results must be a non-empty dictionary")

        try:
            analysis = _generate_performance_analysis(
                final_test_results, baseline_results, validation_results or {}
            )
            return json.dumps(analysis, indent=2)
        except Exception as e:
            logger.error("Performance analysis failed: %s", str(e))
            raise RuntimeError(f"Performance analysis failed: {str(e)}") from e

    # ── Report Generation Tool ───────────────────────────────────────────

    @tool
    def report_generation_tool(
        optimization_summary: dict,
        performance_analysis: dict,
        deployment_recommendations: dict,
        target_assessment: dict,
    ) -> str:
        """Generate structured report skeleton from optimization outputs.

        Combines the optimization summary, performance analysis, deployment
        recommendations, and target assessment into a comprehensive report
        suitable for stakeholder review and deployment decisions.

        Args:
            optimization_summary: Output dict from summary_generation_tool.
            performance_analysis: Output dict from performance_analysis_tool.
            deployment_recommendations: Best config + KB ID for deployment.
            target_assessment: Dict with final_accuracy, target_accuracy, accuracy_gap.

        Returns:
            JSON string with the complete final report including executive
            summary, detailed findings, recommendations, and deployment info.
        """
        logger.debug("Generating report skeleton")

        if not optimization_summary:
            raise ValueError("optimization_summary cannot be empty")
        if not performance_analysis:
            raise ValueError("performance_analysis cannot be empty")
        if not deployment_recommendations:
            raise ValueError("deployment_recommendations cannot be empty")
        if not target_assessment:
            raise ValueError("target_assessment cannot be empty")

        try:
            report = _generate_report(
                optimization_summary,
                performance_analysis,
                deployment_recommendations,
                target_assessment,
            )
            return json.dumps(report, indent=2)
        except ValueError:
            raise
        except Exception as e:
            logger.error("Report generation failed: %s", str(e))
            raise RuntimeError(f"Report generation failed: {str(e)}") from e

    return [
        summary_generation_tool,
        performance_analysis_tool,
        report_generation_tool,
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers — Summary Generation
# ══════════════════════════════════════════════════════════════════════════════

def _compile_optimization_summary(
    experiments: List[Dict[str, Any]],
    final_test_results: Dict[str, Any],
    target_accuracy: float,
) -> Dict[str, Any]:
    """Compile v2 experiment history into a structured optimization summary."""
    best_exp = max(experiments, key=lambda x: x.get("validation_composite", 0)) if experiments else {}
    total_experiments = len(experiments)

    # Each experiment's own score; the best score may include an adopted DSPy prompt.
    # An unknown own score (an old run lost it) is left out, not guessed.
    scores = [s for s in (_own_score(exp) for exp in experiments) if s is not None]

    test_composite = final_test_results.get("test_composite", 0)

    return {
        "optimization_summary": {
            "total_experiments": total_experiments,
            "best_validation_composite": best_exp.get("validation_composite", 0),
            "final_test_composite": test_composite,
            "target_accuracy": target_accuracy,
            "target_achieved": test_composite >= target_accuracy,
        },
        "optimization_journey": {
            "score_progression": scores,
            "convergence_point": _find_convergence_point(scores),
            # Position of the experiment the pipeline kept as best.
            "experiments_to_best": (experiments.index(best_exp) + 1) if best_exp else 0,
        },
        "parameter_analysis": _analyze_parameter_importance(experiments),
        "best_configuration": best_exp.get("config", {}),
        "final_metrics": final_test_results,
        "timestamp": get_iso_timestamp(),
    }


def _own_score(exp: Dict[str, Any]) -> Optional[float]:
    """Return the experiment's own validation score, before any adopted DSPy prompt.

    The results agent sets own_validation_composite (None when an old run lost it);
    without the key, validation_composite is the experiment's own score.
    """
    if "own_validation_composite" in exp:
        return exp["own_validation_composite"]
    return exp.get("validation_composite", 0)


def _analyze_parameter_importance(experiments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze which parameters have the most impact on scores."""
    parameter_impacts: Dict[str, List[Dict[str, Any]]] = {}
    for exp in experiments:
        config = exp.get("config", {})
        # A DSPy prompt's gain is not a configuration effect, so use the own score.
        score = _own_score(exp)
        if score is None:
            continue
        for param, value in config.items():
            if param not in parameter_impacts:
                parameter_impacts[param] = []
            parameter_impacts[param].append({"value": value, "score": score})

    importance_scores: Dict[str, float] = {}
    for param, values in parameter_impacts.items():
        if len(values) > 1:
            scores = [v["score"] for v in values]
            importance_scores[param] = max(scores) - min(scores)

    return {
        "parameter_importance_scores": importance_scores,
        "most_important_parameters": sorted(
            importance_scores.items(), key=lambda x: x[1], reverse=True
        )[:5],
    }


def _find_convergence_point(scores: List[float]) -> Optional[int]:
    """Find the point where scores converge (stop improving significantly)."""
    if len(scores) < 3:
        return None
    for i in range(len(scores) - 2):
        window = scores[i : i + 3]
        if max(window) - min(window) < 0.01:
            return i
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers — Performance Analysis
# ══════════════════════════════════════════════════════════════════════════════

def _generate_performance_analysis(
    final_results: Dict[str, Any],
    baseline_results: Dict[str, Any],
    validation_results: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare the winning experiment against the baseline, both on validation.

    The improvement uses validation scores on both sides: the baseline was never run
    on the test set, so subtracting its validation score from a test score would mix
    two question sets. The test score is reported on its own.

    Args:
        final_results: Test scores dict with test_composite and test_metrics.
        baseline_results: The baseline's own validation scores (before any DSPy prompt).
        validation_results: The winning experiment, with validation_composite and
            validation_metrics. Empty when unknown; the improvement is then None.
    """
    final_composite = final_results.get("test_composite", 0)
    baseline_composite = baseline_results.get("validation_composite", 0)
    winner_composite = (validation_results or {}).get("validation_composite")
    if winner_composite is None:
        improvement = None
        relative_improvement = None
    else:
        improvement = winner_composite - baseline_composite
        relative_improvement = (
            improvement / baseline_composite * 100 if baseline_composite > 0 else 0
        )

    metrics_breakdown = _breakdown_performance_metrics(
        validation_results or {}, baseline_results
    )

    # Validation consistency
    val_composite = validation_results.get("validation_composite", 0) if validation_results else 0
    val_test_gap = (val_composite - final_composite) if val_composite else None

    return {
        "performance_summary": {
            "final_test_composite": final_composite,
            "baseline_composite": baseline_composite,
            "winner_validation_composite": winner_composite,
            "absolute_improvement": improvement,
            "relative_improvement_percent": relative_improvement,
        },
        "metrics_breakdown": metrics_breakdown,
        "validation_consistency": {
            "validation_composite": val_composite,
            "val_test_gap": val_test_gap,
            "overfitting_risk": val_test_gap > 0.10 if val_test_gap is not None else False,
        },
        "confidence_intervals": _calculate_confidence_intervals(final_results),
        "timestamp": get_iso_timestamp(),
    }


def _breakdown_performance_metrics(
    winner_results: Dict[str, Any],
    baseline_results: Dict[str, Any],
) -> Dict[str, Any]:
    """Break down the winner-vs-baseline change by metric, both on validation.

    Returns an empty dict when either side has no per-metric scores, rather than
    reporting a change computed against zeros.
    """
    final_metrics = winner_results.get("validation_metrics", {})
    baseline_metrics = baseline_results.get("validation_metrics", {})
    if not final_metrics or not baseline_metrics:
        return {}

    breakdown: Dict[str, Any] = {}
    for metric in V2_METRICS:
        final_val = final_metrics.get(metric, 0)
        baseline_val = baseline_metrics.get(metric, 0)
        improvement = final_val - baseline_val
        breakdown[metric] = {
            "final_value": final_val,
            "baseline_value": baseline_val,
            "improvement": improvement,
            "relative_improvement_percent": (improvement / baseline_val * 100) if baseline_val > 0 else 0,
        }
    return breakdown


def _calculate_confidence_intervals(final_results: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate a 95% interval for the test composite from the number of questions.

    Uses p(1-p)/n, the largest variance a score between 0 and 1 can have, so the
    interval is conservative. Returns no interval when the question count was not
    recorded, rather than assuming one.
    """
    composite = final_results.get("test_composite", 0)
    sample_size = final_results.get("sample_size")
    if not sample_size:
        return {
            "composite_ci_lower": None,
            "composite_ci_upper": None,
            "confidence_level": 0.95,
            "sample_size": sample_size,
        }
    std_error = (composite * (1 - composite) / sample_size) ** 0.5
    margin = 1.96 * std_error
    return {
        "composite_ci_lower": max(0, composite - margin),
        "composite_ci_upper": min(1, composite + margin),
        "confidence_level": 0.95,
        "sample_size": sample_size,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers — Report Generation
# ══════════════════════════════════════════════════════════════════════════════

def _generate_report(
    optimization_summary: Dict[str, Any],
    performance_analysis: Dict[str, Any],
    deployment_recommendations: Dict[str, Any],
    target_assessment: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate the final structured report."""
    opt_sum = optimization_summary.get("optimization_summary", {})
    perf_sum = performance_analysis.get("performance_summary", {})

    final_composite = target_assessment.get("final_accuracy", 0)
    target_accuracy = target_assessment.get("target_accuracy", 0.90)
    target_achieved = final_composite >= target_accuracy

    return {
        "executive_summary": {
            "status": "SUCCESS" if target_achieved else "PARTIAL_SUCCESS",
            "final_test_composite": final_composite,
            "target_accuracy": target_accuracy,
            "accuracy_gap": target_assessment.get("accuracy_gap", 0),
            "total_experiments": opt_sum.get("total_experiments", 0),
            # Validation, winner vs baseline; not a change in the test score.
            "baseline_validation_composite": perf_sum.get("baseline_composite"),
            "winner_validation_composite": perf_sum.get("winner_validation_composite"),
            "absolute_improvement": perf_sum.get("absolute_improvement", 0),
            "relative_improvement_percent": perf_sum.get("relative_improvement_percent", 0),
        },
        "detailed_findings": {
            "optimization_journey": {
                "score_progression": optimization_summary.get("optimization_journey", {}).get("score_progression", []),
                "convergence_point": optimization_summary.get("optimization_journey", {}).get("convergence_point"),
                "experiments_to_best": optimization_summary.get("optimization_journey", {}).get("experiments_to_best", 0),
            },
            "parameter_importance": optimization_summary.get("parameter_analysis", {}).get("most_important_parameters", []),
            "metrics_breakdown": performance_analysis.get("metrics_breakdown", {}),
            "validation_consistency": performance_analysis.get("validation_consistency", {}),
        },
        "recommendations": {
            "future_enhancements": _build_recommendations(target_achieved, target_assessment),
            "data_quality_notes": [],
        },
        "deployment_info": {
            "winning_kb_id": deployment_recommendations.get(
                "winning_kb_id", deployment_recommendations.get("kb_id", "")
            ),
            "best_experiment_config": deployment_recommendations,
        },
        "metadata": {
            "report_generated": get_iso_timestamp(),
            "total_experiments": opt_sum.get("total_experiments", 0),
        },
    }


def _build_recommendations(target_achieved: bool, target_assessment: Dict[str, Any]) -> List[str]:
    """Build recommendations based on whether target was achieved."""
    if target_achieved:
        return [
            "Deploy winning configuration to production",
            "Set up monitoring with current composite as baseline",
            "Schedule periodic re-optimization as data grows",
        ]
    gap = target_assessment.get("accuracy_gap", 0)
    return [
        f"Address {gap:.3f} accuracy gap to reach target",
        "Consider expanding hyperparameter search space",
        "Review ground truth quality for potential improvements",
    ]


# ── Wall-clock breakdown from the run log ─────────────────────────

_TERMINAL_ACTIONS = ("phase_complete", "phase_error", "error", "phase_paused")


def _log_time(entry: Dict[str, Any]) -> Optional[datetime]:
    """Parse a log entry's timestamp as an aware datetime, or None."""
    try:
        parsed = datetime.fromisoformat(entry["ts"])
    except (KeyError, TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _seconds(start: Optional[datetime], end: Optional[datetime]) -> Optional[float]:
    """Seconds from start to end, clamped at 0 for small cross-host clock gaps."""
    if start is None or end is None:
        return None
    return round(max(0.0, (end - start).total_seconds()), 1)


def _json_detail(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Read an entry's JSON detail, or None when the detail is plain text."""
    try:
        detail = json.loads(entry.get("detail") or "")
    except (TypeError, ValueError):
        return None
    return detail if isinstance(detail, dict) else None


def _fargate_breakdown(
    log: List[Dict[str, Any]], span: Dict[str, Any]
) -> Tuple[Dict[str, Optional[float]], bool]:
    """Split one dispatched span into setup, materialization, waits, and sweep.

    Entries are found by position inside the span, whatever phase they are logged
    under. Returns the parts and whether every part could be measured.
    """
    inside = log[span["start_index"] : span["close_index"] + 1]

    def last(action: str) -> Optional[datetime]:
        times = [_log_time(e) for e in inside if e.get("action") == action]
        return times[-1] if times else None

    start, close = span["start_time"], span["close_time"]
    sub_start = last("materialization_subprocess_start")
    sub_end = last("materialization_subprocess_end")
    launched = last("fargate_launched")
    started = last("fargate_started")
    parts: Dict[str, Optional[float]] = {}
    if sub_start is not None and sub_end is not None:
        parts["setup"] = _seconds(start, sub_start)
        parts["materialization"] = _seconds(sub_start, sub_end)
    parts["dispatch_wait"] = _seconds(sub_end or start, launched)
    if launched is not None and started is None:
        # The log has the launch but not the task's start (older logs): the time
        # after the launch is known but cannot be split into start-up and sweep.
        parts["fargate_start_and_sweep"] = _seconds(launched, close)
        return parts, False
    parts["fargate_start"] = _seconds(launched, started)
    # Split the post-start work into experiments, DSPy, and the test-set evaluation
    # when the step brackets are present; otherwise the whole tail stays as one sweep.
    # These sum to started -> close exactly as sweep did, so the span total is unchanged.
    dspy_start = last("dspy_trigger_start")
    test_start = last("test_evaluation_start")
    if test_start is not None:
        first_tail = dspy_start or test_start
        parts["experiments"] = _seconds(started, first_tail)
        if dspy_start is not None:
            parts["dspy"] = _seconds(dspy_start, test_start)
        parts["test_eval"] = _seconds(test_start, close)
    else:
        parts["sweep"] = _seconds(started, close)
    return parts, all(v is not None for v in parts.values())


def build_durations(
    log: List[Dict[str, Any]], history: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Name a cause for every hour of the run, from its run log.

    Pairs each phase_start with the entry that ended it, keeps refusals and
    interrupted spans apart, breaks the last Fargate-dispatched span into its waits,
    and reports summed experiment compute separately from wall-clock time.

    Args:
        log: The run log (ctx.log): entries with ts, phase, action, detail.
        history: experiment_history, for the per-experiment compute total.

    Returns:
        The durations block the final report and optimization_report.md show.
    """
    entries = sorted(
        (e for e in log or [] if _log_time(e) is not None), key=lambda e: _log_time(e)
    )

    # Rule 1: refusals are listed, and a refusal names the start its command wrote.
    refusals: List[Dict[str, Any]] = []
    refused_starts: set[tuple[Any, str]] = set()
    for entry in entries:
        if entry.get("action") != "phase_refused":
            continue
        # A detail that is not JSON is listed as its own check and pairs with nothing.
        detail = _json_detail(entry) or {"check": entry.get("detail", "")}
        refusals.append(
            {
                "phase": entry.get("phase"),
                "check": detail.get("check"),
                "ts": entry["ts"],
            }
        )
        if detail.get("start_ts"):
            refused_starts.add((entry.get("phase"), detail["start_ts"]))

    spans: List[Dict[str, Any]] = []
    open_by_phase: Dict[str, Dict[str, Any]] = {}

    def close(span: Dict[str, Any], index: int, how: str) -> None:
        span["close_index"] = index
        span["close_time"] = _log_time(entries[index])
        span["closed_by"] = how
        spans.append(span)

    for index, entry in enumerate(entries):
        phase, action = entry.get("phase"), entry.get("action")
        if phase == "full_pipeline" or action == "phase_refused":
            continue  # rule 2; refusals were handled above
        if action == "phase_start":
            if (phase, entry["ts"]) in refused_starts:
                continue  # a refused attempt opens nothing
            if phase in open_by_phase:  # rule 3
                close(open_by_phase.pop(phase), index, "interrupted")
            open_by_phase[phase] = {
                "phase": phase,
                "start_index": index,
                "start_time": _log_time(entry),
                "dispatched": False,
            }
        elif action == "fargate_launched" and phase in open_by_phase:
            open_by_phase[phase]["launched"] = True
        elif (
            action == "phase_dispatched"
            or (
                # Logs written before phase_dispatched existed close the phase with
                # phase_complete right after the launch; that entry is the hand-off,
                # and the Fargate task's phase_complete is the real end.
                action == "phase_complete"
                and open_by_phase.get(phase, {}).get("launched")
                and not open_by_phase[phase]["dispatched"]
            )
        ) and phase in open_by_phase:
            span = open_by_phase.pop(phase)
            span["dispatched"] = True
            continues_in = (_json_detail(entry) or {}).get(
                "continues_in"
            ) or "optimization"
            if continues_in in open_by_phase:  # at most one span open per phase
                other = open_by_phase.pop(continues_in)
                older, newer = sorted((other, span), key=lambda s: s["start_index"])
                close(older, newer["start_index"], "interrupted")
                span = newer
            open_by_phase[continues_in] = span
        elif action in _TERMINAL_ACTIONS and phase in open_by_phase:  # rules 4, 5
            close(open_by_phase.pop(phase), index, action)

    # Rule 6: spans still open (the running /report, or a task that died) are listed.
    open_spans = [
        {"phase": s["phase"], "started": entries[s["start_index"]]["ts"]}
        for s in open_by_phase.values()
    ]
    spans.sort(key=lambda s: s["start_index"])

    # Rule 7: phases, interrupted time, and the gaps between spans add up to wall clock.
    by_phase: Dict[str, float] = {}
    interrupted = 0.0
    gaps: List[float] = []
    for i, span in enumerate(spans):
        seconds = _seconds(span["start_time"], span["close_time"]) or 0.0
        span["seconds"] = seconds
        if span["closed_by"] == "interrupted":
            interrupted += seconds
        else:
            by_phase[span["phase"]] = round(
                by_phase.get(span["phase"], 0.0) + seconds, 1
            )
        if i:
            gaps.append(_seconds(spans[i - 1]["close_time"], span["start_time"]) or 0.0)
    wall = (
        _seconds(spans[0]["start_time"], max(s["close_time"] for s in spans))
        if spans
        else None
    )

    # Rule 8: the last normally closed span that was handed to Fargate.
    dispatched = [
        s for s in spans if s["dispatched"] and s["closed_by"] != "interrupted"
    ]
    breakdown: Optional[Dict[str, Optional[float]]] = None
    complete: Optional[bool] = None
    breakdown_phase: Optional[str] = None
    if dispatched:
        breakdown, complete = _fargate_breakdown(entries, dispatched[-1])
        breakdown_phase = dispatched[-1]["phase"]

    # Rule 10: compute is summed per experiment and is not wall-clock time.
    compute = sum(
        e["duration_seconds"]
        for e in history or []
        if isinstance(e.get("duration_seconds"), (int, float))
    )
    reference = (
        dispatched[-1]
        if dispatched
        else next(
            (
                s
                for s in reversed(spans)
                if s["phase"] == "optimization" and s["closed_by"] != "interrupted"
            ),
            None,
        )
    )
    return {
        "wall_clock_hours": round(wall / 3600, 2) if wall is not None else None,
        "by_phase_seconds": by_phase,
        "interrupted_seconds": round(interrupted, 1),
        "between_phases_seconds": gaps,
        "spans": [
            {"phase": s["phase"], "seconds": s["seconds"], "closed_by": s["closed_by"]}
            for s in spans
        ],
        "fargate_breakdown_phase": breakdown_phase,
        "fargate_breakdown_seconds": breakdown,
        "breakdown_complete": complete,
        "open_spans": open_spans,
        "refusals": refusals,
        "compute_hours_sum": round(compute / 3600, 2),
        "compute_exceeds_phase": (
            compute > reference["seconds"] if reference is not None else None
        ),
    }

