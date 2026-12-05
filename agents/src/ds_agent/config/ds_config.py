"""DSConfig adapter — wraps shared/config.py for Strands model resolution.

Provides key lookups:
- agent_model_name(agent_key) -> model_name from per-agent config in config.json
- get_model_entry(model_name) -> full llm entry including model_id
- get_agent_priors() -> optimization priors, hyperparameters, exploration requirements

The config.json has // comments that are stripped when loading.
Reuses the comment-stripping logic from shared/config.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)

# Module-level caches — loaded once per process
_config_cache: dict[str, Any] | None = None
_priors_cache: dict[str, Any] | None = None


def get_agent_priors() -> dict[str, Any]:
    """Load the agent priors (optimization priors, hyperparameters, exploration requirements).

    Reads the `agent_priors` section of config.json via the JSONC-aware `_load_config()`
    (the former agent_priors.json was consolidated into config.json). A plain
    `json.loads` is NOT used because config.json carries `//` comments. Cached at module
    level — loaded once per process.

    Returns:
        Dict with keys: domain_context, exploration_requirements, hyperparameters, priors.
        Empty dict if the section is absent.
    """
    global _priors_cache
    if _priors_cache is not None:
        return _priors_cache

    _priors_cache = _load_config().get("agent_priors", {})
    if not _priors_cache:
        logger.warning("config.json has no non-empty 'agent_priors' section")
    else:
        logger.debug("Loaded agent_priors from config.json: %d top-level keys", len(_priors_cache))

    return _priors_cache


def _load_config() -> dict[str, Any]:
    """Load and parse config.json, stripping // comments outside strings.

    Uses singleton caching. Comment-stripping handles URLs in strings
    (e.g., model_id containing /) by tracking quote state.

    Returns:
        Parsed config dict. Empty dict on failure.
    """
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    config_path = Path(__file__).parent.parent.parent / "config.json"
    if not config_path.exists():
        # Fallback: look relative to the repo root (works when installed non-editable)
        repo_root = Path(__file__).parent.parent.parent.parent / "src" / "config.json"
        if repo_root.exists():
            config_path = repo_root
        else:
            # Last resort: DS_AGENT_CONFIG. What stood here was one developer's absolute home
            # directory, which resolves nowhere but that machine, and there would have silently
            # supplied a stale config instead of surfacing a missing one.
            import os
            env_path = os.environ.get("DS_AGENT_CONFIG")
            if env_path and Path(env_path).exists():
                config_path = Path(env_path)
            else:
                logger.warning("config.json not found at %s", config_path)
                _config_cache = {}
                return _config_cache

    try:
        lines = config_path.read_text(encoding="utf-8").splitlines()
        cleaned = []
        for line in lines:
            result: list[str] = []
            in_string = False
            i = 0
            while i < len(line):
                ch = line[i]
                if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                    in_string = not in_string
                    result.append(ch)
                elif (
                    ch == "/"
                    and not in_string
                    and i + 1 < len(line)
                    and line[i + 1] == "/"
                ):
                    break  # rest of line is comment
                else:
                    result.append(ch)
                i += 1
            cleaned.append("".join(result))
        _config_cache = json.loads("\n".join(cleaned))
    except (json.JSONDecodeError, OSError) as e:
        logger.error("Failed to load config.json: %s", e)
        _config_cache = {}

    return _config_cache


def agent_model_name(agent_key: str) -> str:
    """Look up model_name for a given agent from config.json.

    Args:
        agent_key: Agent identifier (e.g., 'eda_agent', 'orchestrator_agent').

    Returns:
        The model_name string. Falls back to 'claude-haiku-v4.5' if not found.
    """
    cfg = _load_config()
    agent_cfg = cfg.get(agent_key, {})
    name = agent_cfg.get("model_name", "claude-haiku-v4.5")
    logger.debug("agent_model_name(%s) -> %s", agent_key, name)
    return name


def get_model_entry(model_name: str) -> dict[str, Any]:
    """Resolve full llm entry from the config.json 'llm' array by model_name.

    Args:
        model_name: config.json model_name (e.g., 'claude-sonnet-v4.5').

    Returns:
        Dict with type, vendor_name, model_name, model_id, parameters, features.
        Empty dict if model_name not found.
    """
    cfg = _load_config()
    for entry in cfg.get("llm", []):
        if entry.get("model_name") == model_name:
            return entry
    logger.warning("Model '%s' not found in config.json llm array", model_name)
    return {}


def get_bedrock_model_kwargs(agent_key: str) -> dict[str, Any]:
    """Build kwargs dict for BedrockModel constructor for a given agent.

    Resolves agent_key -> model_name -> llm entry -> constructor kwargs.

    Args:
        agent_key: Agent identifier (e.g., 'eda_agent').

    Returns:
        Dict suitable for unpacking into BedrockModel(**kwargs).
    """
    name = agent_model_name(agent_key)
    entry = get_model_entry(name)
    if not entry:
        logger.warning(
            "No llm entry for model '%s', using default haiku model_id", name
        )
        return {"model_id": "us.anthropic.claude-haiku-4-5-20251001-v1:0"}

    params = entry.get("parameters", {})
    features = entry.get("features", {})
    return {
        "model_id": entry["model_id"],
        "max_tokens": params.get("max_tokens", 64000),
        "streaming": params.get("streaming", True),
        "cache_prompt": features.get("prompt_caching", False),
    }
