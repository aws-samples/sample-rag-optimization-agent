"""Unit tests for the /metrics command handler (cost, tokens, response time, breaker)."""

from __future__ import annotations

import json
from typing import Any

from ds_agent.command_parser import parse_message
from ds_agent.mcp_server import _handle_metrics_command


class _StubObs:
    """Minimal observability stub exposing the rollup() shape the handler reads."""

    def rollup(self) -> dict[str, Any]:
        return {
            "records": [
                {"metric": None, "role": "rag_generation", "input_tokens": 1000, "output_tokens": 200},
                {"metric": None, "role": "rag_generation", "input_tokens": 500, "output_tokens": 100},
                {"metric": None, "role": "llm_judge_sync", "input_tokens": 300, "output_tokens": 50},
                {"metric": "ExperimentDurationSeconds", "role": "rag_generation", "value": 42.0},
            ],
            "rollup": {
                "exact_total_usd": 1.25,
                "lower_bound_total_usd": 0.4,
                "combined_total_usd": 1.65,
                "judge_share_of_combined": 0.24,
                "by_role_usd": {"rag_generation": 1.25, "llm_judge_sync": 0.4},
                "by_phase_usd": {"materialize_0": 1.65},
            },
        }


class _Ctx:
    def __init__(self, breaker: dict | None = None, obs: Any = None):
        self.observability = obs
        self.log = []
        self.experiment_history = []
        self.circuit_breaker = breaker or {}


def test_metrics_parses_to_action():
    assert parse_message("/metrics").action == "metrics"
    assert parse_message("/stats").action == "metrics"


def test_metrics_aggregates_tokens_and_cost():
    out = json.loads(_handle_metrics_command("s1", _Ctx(obs=_StubObs())))
    # Token counts aggregated from records; the scalar record is excluded.
    assert out["tokens"]["input_tokens"] == 1800
    assert out["tokens"]["output_tokens"] == 350
    assert out["tokens"]["total_tokens"] == 2150
    assert out["tokens"]["by_role"]["rag_generation"] == {"input_tokens": 1500, "output_tokens": 300}
    # Cost mirrors the observability summary.
    assert out["cost"]["exact_total_usd"] == 1.25
    assert out["cost"]["by_role_usd"]["rag_generation"] == 1.25


def test_metrics_summarizes_a_tripped_breaker():
    breaker = {
        "tripped": True,
        "tripped_stage": "qa",
        "tripped_error_class": "iam_permission",
        "tripped_count": 1,
        "reason": "A stage was denied an AWS permission.",
        "consecutive_counts": {"qa": {"iam_permission": 1}},
        "outcomes": [
            {"stage": "ingest", "status": "applied", "error_class": ""},
            {"stage": "qa", "status": "failed", "error_class": "iam_permission",
             "error_message": "AccessDenied", "attempts": 1, "concurrency": {"qa_threads": 20}},
        ],
    }
    out = json.loads(_handle_metrics_command("s2", _Ctx(breaker=breaker)))
    cb = out["circuit_breaker"]
    assert cb["tripped"] is True and cb["tripped_error_class"] == "iam_permission"
    assert cb["outcomes_summary"]["by_status"] == {"applied": 1, "failed": 1}
    assert cb["outcomes_summary"]["by_error_class"] == {"iam_permission": 1}
    assert cb["outcomes_summary"]["recent_failures"][0]["stage"] == "qa"
    assert cb["outcomes_summary"]["recent_failures"][0]["concurrency"] == {"qa_threads": 20}


def test_metrics_is_safe_on_an_empty_session():
    out = json.loads(_handle_metrics_command("s3", _Ctx()))
    assert set(out) == {
        "session_id", "cost", "tokens", "response_time", "circuit_breaker", "prompt",
    }
    assert out["tokens"]["total_tokens"] == 0
    assert out["circuit_breaker"]["tripped"] is False


def test_metrics_tokens_carry_the_judge_lower_bound_caveat():
    out = json.loads(_handle_metrics_command("s6", _Ctx(obs=_StubObs())))
    caveats = out["tokens"]["caveats"]
    # The judge caveat states a lower bound AND that the unmeasured tokens are still billed.
    assert any("lower bound" in c and "billed" in c for c in caveats)


def test_metrics_surfaces_the_resolved_default_prompt():
    out = json.loads(_handle_metrics_command("s4", _Ctx()))
    body = out["prompt"]["default_system_prompt"]
    # The label "default" dereferences to the real text: persona filled, no leftover
    # placeholder, and the output-format contract appended.
    assert "{persona}" not in body
    assert "<persona>" in body
    assert "<final_answer>" in body
    # No experiment adopted a prompt, so no adopted_prompt key.
    assert "adopted_prompt" not in out["prompt"]


def test_metrics_surfaces_an_adopted_dspy_prompt():
    ctx = _Ctx()
    ctx.experiment_history = [
        {"prompt_template": "default"},
        {"prompt_template": "Answer concisely using only the retrieved passages."},
    ]
    out = json.loads(_handle_metrics_command("s5", ctx))
    assert out["prompt"]["adopted_prompt"].startswith("Answer concisely")
