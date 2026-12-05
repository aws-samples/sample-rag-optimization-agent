"""Unit tests for the synchronous LLM judge (published Claude Haiku 4.5 prompts).

compute_sync_judge_scores makes one Bedrock Converse call per dimension, so these tests drive it
with a small fake client (a real object, not a mock) that returns a canned category per metric
(detected from the prompt text) or raises. Covers category->normalized-score mapping and
fail-closed behavior.
"""

import pytest

from shared.evaluation import SYNC_JUDGE_DIMENSIONS, compute_sync_judge_scores


class _FakeClient:
    """Returns a canned judge verdict per metric, keyed by a substring of each published prompt."""

    # (substring unique to each published prompt) -> which metric it scores
    _MARKERS = {
        "correct and accurate response": "correctness",
        "necessary amount of information": "completeness",
        "faithful to the task": "faithfulness",
        "how helpful the completion is": "helpfulness",
    }

    def __init__(self, answers=None, error=None, raw_text=None):
        self._answers = answers or {}
        self._error = error
        self._raw_text = raw_text

    def converse(self, **kwargs):
        if self._error is not None:
            raise self._error
        prompt = kwargs["messages"][0]["content"][0]["text"]
        metric = next((m for sub, m in self._MARKERS.items() if sub in prompt), None)
        if self._raw_text is not None:
            text = self._raw_text
        else:
            text = '{"reasoning": "r", "answer": "%s"}' % self._answers.get(metric, "")
        return {"output": {"message": {"content": [{"text": text}]}}}


def _call(client):
    return compute_sync_judge_scores(
        question="Q?",
        context="some context",
        reference="the gold answer",
        answer="the model answer",
        judge_model_id="haiku-4-5",
        client=client,
    )


def test_top_categories_normalize_to_one():
    client = _FakeClient(
        answers={
            "correctness": "correct",
            "completeness": "Yes",
            "faithfulness": "all is faithful",
            "helpfulness": "above and beyond",
        }
    )
    assert _call(client) == {d: 1.0 for d in SYNC_JUDGE_DIMENSIONS}


def test_mixed_categories_map_and_normalize():
    client = _FakeClient(
        answers={
            "correctness": "partially correct",  # 1/2
            "completeness": "Neutral/Mixed",  # 2/4
            "faithfulness": "most is faithful",  # 3/4
            "helpfulness": "somewhat helpful",  # 4/6
        }
    )
    scores = _call(client)
    assert scores["correctness"] == 0.5
    assert scores["completeness"] == 0.5
    assert scores["faithfulness"] == 0.75
    assert round(scores["helpfulness"], 3) == 0.667


def test_case_insensitive_category_match():
    client = _FakeClient(
        answers={
            "correctness": "INCORRECT",
            "completeness": "not at all",
            "faithfulness": "NONE is faithful",
            "helpfulness": "not helpful at all",
        }
    )
    assert _call(client) == {d: 0.0 for d in SYNC_JUDGE_DIMENSIONS}


def test_unrecognized_category_scores_zero():
    client = _FakeClient(answers={"correctness": "mostly right-ish"})
    assert _call(client)["correctness"] == 0.0


def test_non_json_response_scores_zero():
    client = _FakeClient(raw_text="I cannot rate this.")
    assert _call(client) == {d: 0.0 for d in SYNC_JUDGE_DIMENSIONS}


def test_non_throttle_exception_propagates():
    # Infra/config errors must NOT be swallowed to a fake 0 — they propagate so the stage's
    # error budget fails fast instead of optimizing on silent zeros.
    client = _FakeClient(error=RuntimeError("AccessDeniedException"))
    with pytest.raises(RuntimeError):
        _call(client)


def test_throttle_retries_then_propagates():
    class _AlwaysThrottle:
        def __init__(self):
            self.calls = 0

        def converse(self, **_kwargs):
            self.calls += 1
            raise RuntimeError("ThrottlingException: slow down")

    client = _AlwaysThrottle()
    with pytest.raises(RuntimeError):
        compute_sync_judge_scores(
            question="Q?", context="c", reference="gold", answer="ans",
            judge_model_id="haiku-4-5", client=client,
        )
    assert client.calls >= 2  # retried before giving up (first dimension exhausts retries)


def test_truncated_answer_first_json_still_parses():
    # answer-first output whose trailing reasoning was truncated (no closing brace) still parses
    # via the "answer" regex fallback -> a real score, not a truncation-0.
    client = _FakeClient(raw_text='{"answer": "correct", "reasoning": "the model got cut off mid-sen')
    assert _call(client)["correctness"] == 1.0


def test_empty_answer_short_circuits_without_calling_bedrock():
    class _Exploding:
        def converse(self, **_kwargs):
            raise AssertionError("converse should not be called for empty answer")

    scores = compute_sync_judge_scores(
        question="Q?",
        context="ctx",
        reference="gold",
        answer="",
        judge_model_id="haiku-4-5",
        client=_Exploding(),
    )
    assert scores == {d: 0.0 for d in SYNC_JUDGE_DIMENSIONS}


class _UsageClient:
    """Fake judge client that returns a top-category verdict plus a Converse usage block."""

    def converse(self, **kwargs):
        return {
            "output": {"message": {"content": [{"text": '{"reasoning": "r", "answer": "correct"}'}]}},
            "usage": {"inputTokens": 100, "outputTokens": 20},
        }


def test_sync_judge_records_exact_usage_when_observability_is_wired():
    """Each dimension's Converse usage is captured under role llm_judge_sync (exact)."""
    from shared.observability import Observability

    obs = Observability("sess-1")
    compute_sync_judge_scores(
        question="Q?",
        context="ctx",
        reference="gold",
        answer="model answer",
        judge_model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        client=_UsageClient(),
        observability=obs,
        experiment_id=None,
    )
    records = [r for r in obs.rollup()["records"] if r["role"] == "llm_judge_sync"]
    assert len(records) == 1
    rec = records[0]
    assert rec["exactness"] == "exact"
    # One Converse call per dimension, summed under the single role key.
    assert rec["input_tokens"] == 100 * len(SYNC_JUDGE_DIMENSIONS)
    assert rec["output_tokens"] == 20 * len(SYNC_JUDGE_DIMENSIONS)
    assert rec["cost_usd"] > 0


def test_sync_judge_no_observability_is_backward_compatible():
    """Without observability the judge behaves exactly as before (no capture, no error)."""
    scores = compute_sync_judge_scores(
        question="Q?", context="ctx", reference="gold", answer="model answer",
        judge_model_id="haiku-4-5", client=_UsageClient(),
    )
    assert set(scores) == set(SYNC_JUDGE_DIMENSIONS)
