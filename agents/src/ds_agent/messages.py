"""User-facing message templates for DS Agent MCP server.

Centralized here so wording changes don't require editing business logic.
Templates use str.format() placeholders for dynamic values.
"""

# ── Resume ─────────────────────────────────────────────────────────────────

RESUME_SUCCESS = (
    "✅ Resumed session '{session_id}' into current context.\n\n"
    "Loaded state:\n"
    "  Completed phases: {phases}\n"
    "  Experiments: {exp_count}\n"
    "  Best score: {best_score:.4f}\n\n"
    "You can now run /status, /optimize, /report, or send natural language commands.\n"
    "New data will be saved under your current session ID."
)

RESUME_USAGE = "Usage: /resume <session_id> — resume your own previous session by its id."

RESUME_SESSION_NOT_FOUND = "Session '{session_id}' not found. Check the session id and try again."

RESUME_LOAD_ERROR = "Cannot load session '{session_id}': {error}"

# ── Config ─────────────────────────────────────────────────────────────────

CONFIG_DISPLAY = (
    "Current configuration:\n"
    "  data_source: {data_source}\n"
    "  ground_truth_dataset: {ground_truth_dataset}\n"
    "  score_target: {score_target}\n"
    "  max_experiments: {max_experiments}\n"
    "  dspy_copro_breadth: {dspy_copro_breadth}\n"
    "  dspy_copro_depth: {dspy_copro_depth}\n"
    "  task_description: {task_description}\n\n"
    "Usage: /config data_source=s3://... ground_truth_dataset=s3://..."
)

CONFIG_UPDATED = (
    "✅ Configuration updated:\n"
    "  data_source: {data_source}\n"
    "  ground_truth_dataset: {ground_truth_dataset}\n"
    "  score_target: {score_target}\n"
    "  max_experiments: {max_experiments}\n"
    "  dspy_copro_breadth: {dspy_copro_breadth}\n"
    "  dspy_copro_depth: {dspy_copro_depth}"
)

CONFIG_UNRECOGNIZED_KEYS = (
    "⚠️ Unrecognized keys ignored: {remaining}\n\n"
    "Valid keys: data_source, ground_truth_dataset, score_target, max_experiments, "
    "dspy_copro_breadth, dspy_copro_depth, task_description"
)

# ── Metrics ────────────────────────────────────────────────────────────────

# Surfaced in /metrics so the LLM-judge (batch) token/cost figures are read as a
# lower bound. Bedrock Evaluations returns no token counts, and CloudWatch's Bedrock
# token metrics are aggregated per model only, so an evaluation job's output tokens
# cannot be attributed or measured.
METRICS_JUDGE_CAVEAT = (
    "LLM-judge (batch) output tokens show as 0. Amazon Bedrock Evaluations does not "
    "return token counts, and CloudWatch's Bedrock token metrics are aggregated per "
    "model with no per-evaluation-job attribution, so the judge's output tokens cannot "
    "be measured here. They are still billed at standard on-demand rates, so the judge "
    "token and cost figures are input-only lower bounds — the actual judge cost is "
    "higher. Pricing: https://aws.amazon.com/bedrock/pricing/ (Model evaluation)."
)

# ── Errors ─────────────────────────────────────────────────────────────────


NO_S3_BUCKET_SHORT = "No S3 bucket configured."
