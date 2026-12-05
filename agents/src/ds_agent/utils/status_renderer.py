"""StatusRenderer — structured status display for pipeline progress.

render_status(ctx) produces a formatted ANSI-colored status panel showing:
- Phase completion status (done / pending)
- Best validation score
- Experiment count
- Winning KB ID
- Score target and gap

Used by the orchestrator to display status after phase transitions
and in response to /status commands.
"""

from __future__ import annotations

from ds_agent.context import PHASE_ORDER, Context
from ds_agent.utils.terminal import Color


def render_status(ctx: Context) -> str:
    """Render pipeline status as a formatted ANSI string.

    Shows completed phases, best score, experiment count, and key metrics
    in a structured panel suitable for terminal display.

    Args:
        ctx: Pipeline Context with current state.

    Returns:
        Multi-line formatted status string with ANSI colors.
    """
    lines = [
        f"{Color.BOLD}{'─' * 40}{Color.RESET}",
        f"{Color.BOLD}  Pipeline Status{Color.RESET}",
        f"{Color.BOLD}{'─' * 40}{Color.RESET}",
    ]

    # Phase status
    for phase in PHASE_ORDER:
        if phase in ctx.phase_summaries:
            lines.append(
                f"  {Color.GREEN}[done]{Color.RESET} {phase}"
            )
        else:
            lines.append(
                f"  {Color.GRAY}[    ]{Color.RESET} {phase}"
            )

    lines.append("")

    # Key metrics
    if ctx.best_validation_composite > 0:
        score = ctx.best_validation_composite
        target = ctx.score_target
        gap = target - score

        # Color the score based on target proximity
        if score >= target:
            score_str = f"{Color.GREEN}{score:.3f}{Color.RESET}"
        elif gap < 0.05:
            score_str = f"{Color.YELLOW}{score:.3f}{Color.RESET}"
        else:
            score_str = f"{Color.RED}{score:.3f}{Color.RESET}"

        lines.append(f"  Best score:  {score_str} (target: {target:.3f})")

    if ctx.experiment_history:
        total = len(ctx.experiment_history)
        failed = sum(1 for e in ctx.experiment_history if e.get("failed"))
        lines.append(f"  Experiments: {total} ({failed} failed)")

    if ctx.winning_kb_id:
        lines.append(f"  Winning KB:  {ctx.winning_kb_id}")

    if ctx.optimization_budget_used > 0:
        lines.append(
            f"  Budget:      {ctx.optimization_budget_used}/{ctx.max_experiments}"
        )

    lines.append(f"{Color.BOLD}{'─' * 40}{Color.RESET}")
    lines.append("")

    return "\n".join(lines)
