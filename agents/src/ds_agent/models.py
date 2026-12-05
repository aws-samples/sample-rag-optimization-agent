"""Output models — typed results from pipeline phases.

These are the structured outputs returned by _run_and_record for each phase.
They are JSON-serialized into OrchestratorTools responses.
"""

from pydantic import BaseModel


class InitializationOutput(BaseModel):
    """Result of Phase 1: EDA exploration + data splitting + initial config."""

    summary: str
    split_recommendation: dict
    split_results: dict
    experiment_config: dict


class OptimizationOutput(BaseModel):
    """Result of Phases 2-3: materialization + agentic optimization."""

    summary: str
    best_config: dict
    winning_kb_id: str
    test_scores: dict
    experiment_count: int
    best_validation_composite: float


class ReportOutput(BaseModel):
    """Result of Phase 4: final report generation."""

    summary: str
    report_local_path: str
    status: str
