"""optimization_state.py - Pydantic models for the v2 agentic optimization orchestrator.

Defines the typed state payload passed to the OptimizingAgent each iteration,
plus tool input/output schemas for the 5 local BaseTool subclasses.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from shared.models import ExperimentConfig


# ── Core state models ─────────────────────────────────────────────


class ExperimentSummary(BaseModel):
    """Summary of a completed experiment for the agent's history view."""

    experiment_id: str
    config: ExperimentConfig
    validation_composite: float
    training_composite: float
    metrics: Dict[str, float]  # recall_over_words, correctness, completeness, faithfulness, helpfulness
    kb_id: str
    kb_reused: bool
    prompt_version: str
    agent_rationale: Optional[str] = None
    failed: bool = False
    error: Optional[str] = None
    # None when the duration was not measured (for example a baseline built before
    # durations were recorded); never a stand-in 0.
    duration_seconds: Optional[float] = None
    # Per-experiment retrieval-fallback/skip summary, so the optimizer sees that a
    # high-k/large-chunk config triggered reductions or skips. Empty when nothing fired.
    retrieval_resilience: Dict[str, Any] = Field(default_factory=dict)


class AgentDecision(BaseModel):
    """Record of a single agent decision (tool call + result)."""

    tool_call: str
    tool_args: Dict[str, Any]
    tool_result: Dict[str, Any]
    reasoning: Optional[str] = None


class EdaFindings(BaseModel):
    """Typed wrapper for EDA agent output carried as standing context."""

    document_structure: Dict[str, Any] = Field(default_factory=dict)
    qa_analysis: Dict[str, Any] = Field(default_factory=dict)
    stratification_reasoning: str = ""
    raw: Dict[str, Any] = Field(default_factory=dict)


class OptimizationState(BaseModel):
    """Full state payload sent to the agent each iteration."""

    iteration: int
    budget_used: int
    budget_total: int
    current_best: ExperimentSummary
    current_phase_hint: str  # "early" | "mid" | "late"
    experiment_history: List[ExperimentSummary]
    last_decision: Optional[AgentDecision] = None
    consecutive_failures: int = 0
    consecutive_no_improvement: int = 0
    noise_band_estimate: Optional[float] = None
    eda_findings: EdaFindings
    task_description: str
    available_actions: List[str]


# ── Tool input/output models ──────────────────────────────────────


class ExperimentResult(BaseModel):
    """Result of a single experiment execution."""

    experiment_id: str
    validation_composite: float = 0.0
    training_composite: float = 0.0
    metrics: Dict[str, float] = Field(default_factory=dict)
    duration_seconds: float = 0.0
    kb_reused: bool = False
    error: Optional[str] = None


# ── propose_experiment ────────────────────────────────────────────


class ProposeExperimentInput(BaseModel):
    """Input schema for propose_experiment tool."""

    configs: List[ExperimentConfig] = Field(
        description="1 or more experiment configurations to run. "
        "Multiple configs sharing the same KB run in parallel."
    )
    rationale: str = Field(description="1-3 sentences explaining why these configs.")
    expected_improvement: str = Field(
        description="What the agent predicts will change."
    )


class ProposeExperimentOutput(BaseModel):
    """Output schema for propose_experiment tool."""

    results: List[ExperimentResult]


# ── retrigger_dspy ────────────────────────────────────────────────


class RetriggerDspyInput(BaseModel):
    """Input schema for retrigger_dspy tool."""

    target_kb_id: str = Field(description="KB to optimize the prompt against.")
    rationale: str = Field(description="Why retrigger DSPy now.")


class RetriggerDspyOutput(BaseModel):
    """Output schema for retrigger_dspy tool."""

    new_prompt_version: str
    prompt_changed: bool
    candidates_tested: int = 0
    duration_seconds: float = 0.0
    best_so_far_updated: Optional[float] = None


# ── retry_failed ──────────────────────────────────────────────────


class RetryFailedInput(BaseModel):
    """Input schema for retry_failed tool."""

    experiment_id: str = Field(description="ID of the failed experiment to retry.")
    rationale: str = Field(description="Why retry this experiment.")


class RetryFailedOutput(BaseModel):
    """Output schema for retry_failed tool."""

    experiment_id: str
    classification: str  # "transient_recovered" | "structural_confirmed"
    validation_composite: Optional[float] = None
    error: Optional[str] = None


# ── stop_optimization ─────────────────────────────────────────────


class StopOptimizationInput(BaseModel):
    """Input schema for stop_optimization tool."""

    rationale: str = Field(description="Why stop now. Becomes part of the report.")
    confidence: str = Field(description="'high', 'medium', or 'low'")


class StopOptimizationOutput(BaseModel):
    """Output schema for stop_optimization tool."""

    accepted: bool


# ── get_state ─────────────────────────────────────────────────────


class GetStateInput(BaseModel):
    """Input schema for get_state tool."""

    detail_level: Literal["summary", "full"] = Field(
        default="summary",
        description="'summary' for compact view, 'full' for complete history.",
    )


class GetStateOutput(BaseModel):
    """Output schema for get_state tool — same shape as OptimizationState."""

    iteration: int
    budget_used: int
    budget_total: int
    current_best: ExperimentSummary
    current_phase_hint: str
    experiment_history: List[ExperimentSummary]
    last_decision: Optional[AgentDecision] = None
    consecutive_failures: int = 0
    consecutive_no_improvement: int = 0
    noise_band_estimate: Optional[float] = None
    eda_findings: EdaFindings
    task_description: str
    available_actions: List[str]
