"""Unit tests for the COPRO DSPy stage helpers (spec 7-dspy-improvement).

_extract_copro_scores is a pure function over a compiled COPRO module's attributes,
so it is tested here with a lightweight fake module (no Bedrock/COPRO run).
"""

from types import SimpleNamespace

from shared.kb_rag import DEFAULT_SYSTEM_PROMPT
from shared.materialization_orchestrator import (
    _extract_copro_scores,
    _is_throttling,
    _make_rag_metric,
    _resolve_copro_seed,
)


def test_resolve_seed_uses_real_prompt_with_persona():
    """A real in-force prompt is used verbatim with the persona substituted."""
    seed = _resolve_copro_seed("You are a {persona} answering strictly from the context.", "analyst")
    assert seed == "You are a analyst answering strictly from the context."


def test_resolve_seed_rejects_placeholder_token():
    """A stray token like 'DSPY' is too short to be a real instruction — fall back."""
    seed = _resolve_copro_seed("DSPY", "financial analyst")
    assert seed == DEFAULT_SYSTEM_PROMPT.replace("{persona}", "financial analyst")
    assert "DSPY" not in seed


def test_resolve_seed_empty_falls_back_to_default():
    """Empty prompt_template falls back to the same body the QA chain uses."""
    seed = _resolve_copro_seed("", "financial analyst")
    assert seed == DEFAULT_SYSTEM_PROMPT.replace("{persona}", "financial analyst")


class _RateLimitError(Exception):
    """Stand-in whose class name matches litellm.RateLimitError for detection tests."""


def test_is_throttling_detects_rate_limit_by_class_name():
    assert _is_throttling(_RateLimitError("slow down")) is True


def test_is_throttling_detects_by_message():
    assert _is_throttling(Exception("ThrottlingException: Too many requests")) is True
    assert _is_throttling(Exception("Rate limit exceeded for model")) is True


def test_is_throttling_generic_failure_is_not_throttling():
    assert _is_throttling(ValueError("bad config")) is False
    # A bare DSPy cancellation with no rate hint is a non-throttling failure.
    assert _is_throttling(Exception("Execution cancelled due to errors or interruption")) is False


def test_is_throttling_cancelled_with_rate_hint_is_throttling():
    assert _is_throttling(Exception("Execution cancelled due to errors ... rate limit")) is True


class _RaisingClient:
    """A judge client that fails the test if converse is ever called (recall path must not judge)."""

    def converse(self, **_kwargs):
        raise AssertionError("judge must not be called on the recall_over_words path")


class _MaxScoreClient:
    """A judge client returning the top Likert category for every dimension (all dims -> 1.0)."""

    _TOP = {
        "correct and accurate response": "correct",
        "necessary amount of information": "Yes",
        "faithful to the task": "all is faithful",
        "how helpful the completion is": "above and beyond",
    }

    def converse(self, **kwargs):
        prompt = kwargs["messages"][0]["content"][0]["text"]
        answer = next((v for sub, v in self._TOP.items() if sub in prompt), "")
        text = '{"reasoning": "r", "answer": "%s"}' % answer
        return {"output": {"message": {"content": [{"text": text}]}}}


def test_make_rag_metric_recall_path_skips_judge():
    metric = _make_rag_metric("recall_over_words", "haiku", _RaisingClient())
    example = SimpleNamespace(answer="the gold answer", question="q", context="c")
    prediction = SimpleNamespace(answer="the gold answer")
    assert metric(example, prediction) == 1.0  # exact overlap; judge never called


def test_make_rag_metric_composite_blends_recall_and_judge():
    metric = _make_rag_metric("composite", "haiku", _MaxScoreClient())
    example = SimpleNamespace(answer="the gold answer", question="q", context="c")
    prediction = SimpleNamespace(answer="the gold answer")
    # recall=1.0, all four judge dims=1.0 -> 0.5*1.0 + 0.125*4 = 1.0
    assert metric(example, prediction) == 1.0


def test_make_rag_metric_composite_penalizes_bad_answer():
    metric = _make_rag_metric("composite", "haiku", _MaxScoreClient())
    example = SimpleNamespace(answer="the gold answer", question="q", context="c")
    prediction = SimpleNamespace(answer="completely unrelated text")
    # recall=0.0; judge (fake) still returns max -> 0.5*0 + 0.125*4 = 0.5
    assert metric(example, prediction) == 0.5


def test_make_rag_metric_books_the_sync_judge_under_the_compile_phase():
    # The COPRO judge cost belongs to the retrigger that ran it, next to that
    # retrigger's generation and batch-judge records.
    from shared.observability import Observability

    class _UsageClient(_MaxScoreClient):
        def converse(self, **kwargs):
            out = super().converse(**kwargs)
            out["usage"] = {"inputTokens": 5, "outputTokens": 1}
            return out

    obs = Observability("sess-1")
    metric = _make_rag_metric(
        "composite", "haiku", _UsageClient(), observability=obs, phase="dspy_trigger_1"
    )
    metric(
        SimpleNamespace(answer="a", question="q", context="c"),
        SimpleNamespace(answer="a"),
    )
    judge = [r for r in obs.rollup()["records"] if r["role"] == "llm_judge_sync"]
    assert [r["phase"] for r in judge] == ["dspy_trigger_1"]


def _fake_module(candidate_programs, results_best=None):
    return SimpleNamespace(
        candidate_programs=candidate_programs,
        results_best=results_best or {},
    )


def test_extract_scores_matches_seed_and_winner():
    # COPRO sorts desc, so candidate_programs[0] is the winner; the seed entry is the incumbent.
    module = _fake_module(
        candidate_programs=[
            {"instruction": "an improved instruction", "prefix": "", "score": 0.90},
            {"instruction": "the seed prompt", "prefix": "", "score": 0.80},
        ],
        results_best={id(object()): {"max": [0.90], "average": [0.85], "min": [0.80], "std": [0.05]}},
    )
    incumbent, promoted, stats, candidates = _extract_copro_scores(module, "the seed prompt")
    assert promoted == 0.90
    assert incumbent == 0.80
    assert stats == [{"depth": 1, "max": 0.90, "avg": 0.85, "min": 0.80, "std": 0.05}]
    # Every candidate (instruction + score) is captured for S3 persistence.
    assert candidates == [
        {"instruction": "an improved instruction", "score": 0.90, "depth": None},
        {"instruction": "the seed prompt", "score": 0.80, "depth": None},
    ]


def test_extract_scores_normalizes_stored_instruction():
    # COPRO stores instructions via .strip('"').strip(); the match must account for a seed
    # that carries surrounding quotes (the realistic case the model/COPRO adds/strips).
    module = _fake_module(
        candidate_programs=[
            {"instruction": "winner", "prefix": "", "score": 0.7},
            {"instruction": "seed text", "prefix": "", "score": 0.6},
        ],
    )
    incumbent, promoted, _, _ = _extract_copro_scores(module, '"seed text"')
    assert promoted == 0.7
    assert incumbent == 0.6  # matched despite the surrounding quotes


def test_extract_scores_seed_not_found_yields_none_incumbent():
    module = _fake_module(
        candidate_programs=[{"instruction": "only-a-new-one", "prefix": "", "score": 0.5}],
    )
    incumbent, promoted, _, _ = _extract_copro_scores(module, "seed that was never scored")
    assert promoted == 0.5
    assert incumbent is None


def test_extract_scores_empty_module_is_safe():
    module = _fake_module(candidate_programs=[])
    incumbent, promoted, stats, _ = _extract_copro_scores(module, "anything")
    assert (incumbent, promoted, stats) == (None, None, [])
