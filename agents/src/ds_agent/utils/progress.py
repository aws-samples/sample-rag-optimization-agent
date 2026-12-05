"""ProgressCallback — structured progress reporting during long-running phases.

Two implementations:
- ChatProgressCallback: ANSI-colored progress for ds-chat interactive mode
- SilentProgressCallback: No-op for ds one-shot batch mode

Both share the ProgressCallback interface. Used by OptimizationOrchestrator
and phase dispatch to report KB creations, experiment scores, and phase transitions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)


class ProgressCallback(ABC):
    """Interface for reporting phase-level progress.

    Implementors receive structured updates about pipeline progress:
    - Experiment completions with scores
    - Knowledge Base creations
    - Phase start/complete transitions
    """

    @abstractmethod
    def on_experiment_complete(
        self,
        exp_id: str,
        score: float,
        best_score: float,
        budget_used: int,
        budget_total: int,
    ) -> None:
        """Called when an experiment finishes evaluation.

        Args:
            exp_id: Experiment identifier (e.g., 'exp-001').
            score: Validation composite score for this experiment.
            best_score: Best score seen so far across all experiments.
            budget_used: Total experiments consumed so far.
            budget_total: Maximum experiment budget.
        """
        ...

    @abstractmethod
    def on_kb_created(self, kb_id: str, config_summary: str) -> None:
        """Called when a new Knowledge Base is created.

        Args:
            kb_id: Bedrock Knowledge Base ID.
            config_summary: Brief description of KB config (strategy, chunk size).
        """
        ...

    @abstractmethod
    def on_phase_start(self, phase: str) -> None:
        """Called when a pipeline phase begins.

        Args:
            phase: Phase name (initialization, materialization, optimization, reporting).
        """
        ...

    @abstractmethod
    def on_phase_complete(self, phase: str, summary: str) -> None:
        """Called when a pipeline phase finishes.

        Args:
            phase: Phase name.
            summary: Brief summary of phase outcome.
        """
        ...


class ChatProgressCallback(ProgressCallback):
    """ANSI-colored progress output for ds-chat interactive mode.

    Uses logger.info with ANSI escape codes for colored terminal output.
    Green (+) for new best scores, yellow (space) for non-improvements.
    """

    def on_experiment_complete(
        self,
        exp_id: str,
        score: float,
        best_score: float,
        budget_used: int,
        budget_total: int,
    ) -> None:
        is_new_best = score >= best_score
        indicator = "\033[32m+" if is_new_best else "\033[33m "
        logger.info(
            "%s Exp %s: %.3f (best: %.3f) [%d/%d]\033[0m",
            indicator,
            exp_id,
            score,
            best_score,
            budget_used,
            budget_total,
        )

    def on_kb_created(self, kb_id: str, config_summary: str) -> None:
        logger.info(
            "\033[36m  KB created: %s (%s)\033[0m", kb_id, config_summary
        )

    def on_phase_start(self, phase: str) -> None:
        logger.info("\033[1m--- Phase: %s ---\033[0m", phase)

    def on_phase_complete(self, phase: str, summary: str) -> None:
        logger.info("\033[32m--- %s complete ---\033[0m", phase)
        if summary:
            logger.info("  %s", summary[:200])


class SilentProgressCallback(ProgressCallback):
    """No-op progress callback for ds one-shot batch mode.

    All methods are no-ops — used when no interactive progress reporting
    is needed (batch execution, testing).
    """

    def on_experiment_complete(
        self,
        exp_id: str,
        score: float,
        best_score: float,
        budget_used: int,
        budget_total: int,
    ) -> None:
        pass

    def on_kb_created(self, kb_id: str, config_summary: str) -> None:
        pass

    def on_phase_start(self, phase: str) -> None:
        pass

    def on_phase_complete(self, phase: str, summary: str) -> None:
        pass
