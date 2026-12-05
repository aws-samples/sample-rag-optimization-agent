"""report_scores.py - Experiment scores from before any adopted DSPy prompt."""

from typing import Any


def dspy_adopted(exp: dict[str, Any]) -> bool:
    """Return whether a DSPy prompt replaced this experiment's own prompt.

    Runs saved before the adoption decision was recorded fall back to the prompt
    version: anything past "v1" came from an adopted DSPy prompt.
    """
    if "dspy_adopted" in exp:
        return bool(exp["dspy_adopted"])
    return (
        bool(exp.get("dspy_prompt_version")) and exp.get("prompt_version", "v1") != "v1"
    )


def own_validation_score(
    exp: dict[str, Any],
    history: list[dict[str, Any]],
    initial_scores: dict[str, Any] | None,
) -> float | None:
    """Return the experiment's validation score from before any adopted DSPy prompt.

    Adoption replaces validation_composite with the DSPy score and keeps the original
    as incumbent_validation_composite. For runs saved before that field existed, the
    baseline's original is still in initial_evaluation_scores; any other adopted
    experiment's original is gone, so this returns None rather than a wrong number.

    Args:
        exp: One experiment_history entry.
        history: The full experiment_history, to tell whether exp is the baseline.
        initial_scores: The session's initial_evaluation_scores (the baseline build).
    """
    if "incumbent_validation_composite" in exp:
        return exp["incumbent_validation_composite"]
    if not dspy_adopted(exp):
        return exp.get("validation_composite", 0.0)
    initial = (initial_scores or {}).get("validation_composite")
    if history and exp is history[0] and initial is not None:
        return initial
    return None


def own_validation_metrics(
    exp: dict[str, Any],
    history: list[dict[str, Any]],
    initial_scores: dict[str, Any] | None,
) -> dict[str, float]:
    """Return the experiment's per-dimension validation scores from before any DSPy prompt.

    Same rules as own_validation_score. Returns {} when the originals are gone.
    """
    if "incumbent_validation_metrics" in exp:
        return exp["incumbent_validation_metrics"]
    is_baseline = bool(history) and exp is history[0]
    if not dspy_adopted(exp) and exp.get("validation_metrics"):
        return exp["validation_metrics"]
    if is_baseline and initial_scores:
        return initial_scores.get("validation_metrics", {})
    return {}
