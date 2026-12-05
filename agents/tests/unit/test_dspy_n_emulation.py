"""Unit tests for the NEmulationLM wrapper (spec 7-dspy-improvement, Task 2 / R3).

The base dspy.LM.forward is mocked so these run without touching Bedrock: the
wrapper's contract is that n>1 becomes n single-completion calls with merged
choices (and summed usage), while n<=1 is an exact passthrough.
"""

from types import SimpleNamespace
from unittest.mock import patch

import dspy

from shared.dspy_optimizers import NEmulationLM


def _fake_response(text, ptoks=1, ctoks=2):
    return SimpleNamespace(
        choices=[SimpleNamespace(text=text)],
        usage={"prompt_tokens": ptoks, "completion_tokens": ctoks, "total_tokens": ptoks + ctoks},
    )


def test_n_emulation_loops_and_merges_choices():
    lm = NEmulationLM("bedrock/model", cache=False)
    seen_rollout_ids = []

    def fake_forward(self, prompt=None, messages=None, **kwargs):
        seen_rollout_ids.append(kwargs.get("rollout_id"))
        return _fake_response(f"c{kwargs.get('rollout_id')}")

    with patch.object(dspy.LM, "forward", fake_forward):
        resp = lm.forward(messages=[{"role": "user", "content": "hi"}], n=3)

    assert len(resp.choices) == 3                       # breadth preserved
    assert seen_rollout_ids == [0, 1, 2]                # 3 distinct sequential calls
    # (usage is not summed onto the merged response — dspy's usage tracker records each
    # super().forward() call independently, so the merged response's usage field is unused.)


def test_n_emulation_passthrough_n1():
    lm = NEmulationLM("bedrock/model", cache=False)
    captured_kwargs = []

    def fake_forward(self, prompt=None, messages=None, **kwargs):
        captured_kwargs.append(kwargs)
        return _fake_response("only")

    with patch.object(dspy.LM, "forward", fake_forward):
        resp = lm.forward(messages=[{"role": "user", "content": "hi"}], n=1)

    assert len(resp.choices) == 1
    assert len(captured_kwargs) == 1                    # exactly one call
    assert "n" not in captured_kwargs[0]                # n never forwarded to Bedrock
    assert "rollout_id" not in captured_kwargs[0]       # passthrough adds no rollout_id


def test_n_emulation_absent_n_is_passthrough():
    lm = NEmulationLM("bedrock/model", cache=False)
    calls = []

    def fake_forward(self, prompt=None, messages=None, **kwargs):
        calls.append(kwargs)
        return _fake_response("only")

    with patch.object(dspy.LM, "forward", fake_forward):
        resp = lm.forward(messages=[{"role": "user", "content": "hi"}])

    assert len(resp.choices) == 1
    assert len(calls) == 1
    assert "n" not in calls[0]
