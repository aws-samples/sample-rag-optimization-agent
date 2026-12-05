"""Command parser for DS Agent MCP server.

Extracts deterministic command dispatch from user messages,
separating string parsing logic from server execution code.
"""

import re
from dataclasses import dataclass

from ds_agent.constants import (
    CONFIG_KEYS,
    PHASE_KEYWORDS,
    QUESTION_PREFIXES,
    SKIP_WORDS,
)


@dataclass
class ParsedCommand:
    """Result of parsing a user message into a dispatchable command."""

    action: str
    """One of: phase dispatch name, 'config', 'status', 'help', 'sessions', 'resume'."""

    extra: str = ""
    """Remaining text after the command (may contain key=value pairs or free text)."""


def parse_message(message: str) -> ParsedCommand | None:
    """Parse a user message into a deterministic command, or None for LLM fallthrough.

    Handles two dispatch paths:
    1. Slash commands: /init, /optimize, /config, etc.
    2. Natural language keywords: short imperative messages (<=8 words)
       containing phase keywords like "materialize", "optimize", etc.

    Returns None if the message should be handled by the LLM orchestrator.
    """
    parts = message.split(None, 1)
    if not parts:
        return None

    msg_lower = message.lower().strip()

    # ── Natural language phase keywords ──
    # Short imperative messages dispatch deterministically instead of
    # falling through to the LLM (which may pick the wrong phase tool).
    if not parts[0].startswith("/"):
        return _try_natural_language_dispatch(msg_lower)

    # ── Slash commands ──
    command = parts[0].lower()
    extra = parts[1] if len(parts) > 1 else ""

    if command in ("/init", "/initialize"):
        return ParsedCommand(action="initialization", extra=extra)
    elif command in ("/optimize", "/search", "/opt"):
        return ParsedCommand(action="optimization", extra=extra)
    elif command in ("/materialize", "/mat"):
        return ParsedCommand(action="materialization", extra=extra)
    elif command in ("/report", "/reporting"):
        return ParsedCommand(action="reporting", extra=extra)
    elif command in ("/run", "/full", "/pipeline"):
        return ParsedCommand(action="full_pipeline", extra=extra)
    elif command in ("/config", "/set"):
        return ParsedCommand(action="config", extra=extra)
    elif command in ("/status",):
        return ParsedCommand(action="status", extra=extra)
    elif command in ("/metrics", "/stats"):
        return ParsedCommand(action="metrics", extra=extra)
    elif command in ("/help",):
        return ParsedCommand(action="help", extra=extra)
    elif command in ("/resume",):
        return ParsedCommand(action="resume", extra=extra)

    return None  # Unknown slash command — fall through to LLM


def apply_inline_config(extra: str, ctx) -> str:
    """Parse key=value pairs from extra text and apply to context.

    Recognized keys defined in constants.CONFIG_KEYS.
    Returns the remaining text (non key=value parts) for use as extra_instructions.
    """
    if not extra:
        return ""

    remaining_parts: list[str] = []
    applied: list[str] = []

    for token in re.split(r"\s+", extra):
        if "=" in token:
            key, _, value = token.partition("=")
            key = key.strip().lower()
            value = value.strip().strip("'\"")
            if key in CONFIG_KEYS and value:
                if key == "data_source":
                    if not value.startswith("s3://"):
                        remaining_parts.append(
                            f"⚠️ data_source must be an s3:// URI (got '{value}')"
                        )
                        continue
                    ctx.data_source = value
                    applied.append(f"data_source={value}")
                elif key == "ground_truth_dataset":
                    if not value.startswith("s3://"):
                        remaining_parts.append(
                            f"⚠️ ground_truth_dataset must be an s3:// URI (got '{value}')"
                        )
                        continue
                    ctx.ground_truth_dataset = value
                    applied.append(f"ground_truth_dataset={value}")
                elif key == "score_target":
                    try:
                        ctx.score_target = max(0.0, min(1.0, float(value)))
                        applied.append(f"score_target={value}")
                    except ValueError:
                        remaining_parts.append(f"⚠️ score_target must be a number 0.0-1.0 (got '{value}')")
                    continue
                elif key == "max_experiments":
                    try:
                        ctx.max_experiments = max(1, min(100, int(value)))
                        applied.append(f"max_experiments={value}")
                    except ValueError:
                        remaining_parts.append(f"⚠️ max_experiments must be an integer 1-100 (got '{value}')")
                    continue
                elif key in ("dspy_copro_breadth", "dspy_copro_depth"):
                    try:
                        n = max(1, min(19, int(value)))
                        setattr(ctx, key, n)
                        applied.append(f"{key}={n}")
                        b = ctx.dspy_copro_breadth or 6
                        d = ctx.dspy_copro_depth or 3
                        if b * d > 19:
                            remaining_parts.append(
                                f"⚠️ dspy_copro_breadth*depth={b * d} exceeds the 19 bound; "
                                f"the DSPy stage will reject it — lower breadth or depth"
                            )
                    except ValueError:
                        remaining_parts.append(f"⚠️ {key} must be an integer 1-19 (got '{value}')")
                    continue
                elif key == "task_description":
                    ctx.task_description = value
                    applied.append(f"task_description={value}")
                continue
        remaining_parts.append(token)

    if applied:
        import logging

        ctx.save_state()
        logging.getLogger(__name__).info("Inline config applied: %s", ", ".join(applied))

    return " ".join(remaining_parts)


def _try_natural_language_dispatch(msg_lower: str) -> ParsedCommand | None:
    """Check if a short imperative message matches a phase keyword.

    Only triggers on messages <=8 words that aren't questions or status checks.
    """
    word_count = len(msg_lower.split())
    first_word = msg_lower.split()[0] if msg_lower else ""

    if (
        word_count <= 8
        and first_word not in QUESTION_PREFIXES
        and not any(w in msg_lower for w in SKIP_WORDS)
    ):
        for keyword, phase in PHASE_KEYWORDS.items():
            if re.search(rf"\b{keyword}\b", msg_lower):
                return ParsedCommand(action=phase, extra="")

    return None
