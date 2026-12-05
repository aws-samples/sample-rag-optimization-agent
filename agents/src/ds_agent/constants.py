"""Centralized constants for DS Agent.

All magic strings, phase mappings, command keywords, and user-facing text
live here. Import from this module instead of defining inline.
"""

import re

# ── Session ID ─────────────────────────────────────────────────────────────

# Allowed session_id shape. Caller-supplied, so enforced wherever it becomes an S3
# key — blocks path traversal and cross-session key injection. One source of truth,
# imported by session_manager and session_store.
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# ── Phase Definitions ──────────────────────────────────────────────────────

PIPELINE_PHASES: list[str] = ["initialization", "optimization", "reporting"]
"""Ordered list of phases for full pipeline execution."""

PHASE_LABELS: dict[str, str] = {
    "initialization": "Initialization (EDA + splitting)",
    "materialization": "Materialization (KB build + baseline eval)",
    "optimization": "Materialization + Optimization (KB build, baseline eval, hyperparameter search)",
    "reporting": "Reporting (final report generation)",
}
"""Human-readable labels for pipeline phases (used in progress output)."""

# ── Command Parsing ────────────────────────────────────────────────────────

PHASE_KEYWORDS: dict[str, str] = {
    "materialize": "materialization",
    "materialization": "materialization",
    "initialize": "initialization",
    "init": "initialization",
    "optimize": "optimization",
    "optimization": "optimization",
    "report": "reporting",
}
"""Natural language keywords that map to pipeline phases.

Short imperative messages (<=8 words) containing these keywords
trigger deterministic phase dispatch instead of falling through to the LLM.
"""

QUESTION_PREFIXES: tuple[str, ...] = (
    "what", "how", "why", "when", "where", "is", "are", "can", "do", "does",
)
"""Words that indicate a question (not a command). Suppresses NL keyword dispatch."""

SKIP_WORDS: tuple[str, ...] = (
    "status", "progress", "check", "show", "tell", "explain", "describe",
)
"""Words that indicate an informational query. Suppresses NL keyword dispatch."""

CONFIG_KEYS: set[str] = {
    "data_source",
    "ground_truth_dataset",
    "score_target",
    "max_experiments",
    "dspy_copro_breadth",
    "dspy_copro_depth",
    "task_description",
}
"""Recognized keys for inline config parsing (key=value in slash commands)."""

# ── Artifact Filenames ─────────────────────────────────────────────────────

ARTIFACT_EDA_OBSERVATIONS = "eda_observations.md"
"""EDA findings written after Phase 1, injected into Phase 2-3 sub-agent prompts."""

ARTIFACT_USER_INSTRUCTIONS = "user_instructions.md"
"""Per-phase user instructions file. Sections parsed by ## <phase> headers."""

ARTIFACT_PIPELINE_STATE = "pipeline_state.json"
"""Serialized pipeline state (local + S3 mirror)."""

# ── Environment Variables ──────────────────────────────────────────────────

ENV_S3_BUCKET = "DS_S3_BUCKET"
"""S3 bucket for session data, artifacts, and pipeline state."""


def get_s3_bucket() -> str:
    """Resolve the S3 bucket name from env vars."""
    import os
    return os.getenv(ENV_S3_BUCKET, "")

# ── User-Facing Text ───────────────────────────────────────────────────────

HELP_TEXT = (
    "DS Agent — RAG Optimization Pipeline\n\n"
    "Getting started:\n"
    "  1. Configure your data:\n"
    "     /config data_source=s3://amzn-s3-demo-bucket/docs/ ground_truth_dataset=s3://amzn-s3-demo-bucket/qa.jsonl\n"
    "  2. Run /init to analyze and split data\n"
    "  3. Run /optimize to search for the best configuration\n\n"
    "Slash commands:\n"
    "  /config       — Set/view configuration (data_source, ground_truth_dataset, etc.)\n"
    "  /init         — Run Phase 1: EDA + data splitting\n"
    "  /materialize  — Run Phase 2: Build KB + baseline evaluation\n"
    "  /optimize     — Run Phases 2-3: Materialize + optimize (full search)\n"
    "  /report       — Run Phase 4: Generate final report\n"
    "  /run          — Run initialization and optimization; /report after the sweep\n"
    "  /status       — Check pipeline progress\n"
    "  /metrics      — Cost, token counts, response time, and circuit-breaker outcomes\n"
    "  /resume <id>  — Resume your own previous session by ID\n"
    "  /help         — Show this help\n\n"
    "Inline config: /init data_source=s3://... ground_truth_dataset=s3://...\n"
    "Or send natural language to describe your data and adjust parameters."
)
"""Response text for /help command."""
