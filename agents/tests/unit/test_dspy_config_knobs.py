"""Unit tests: DSPy breadth/depth are user-settable via inline /config."""

from __future__ import annotations

from types import SimpleNamespace

from ds_agent.command_parser import apply_inline_config
from ds_agent.constants import CONFIG_KEYS


def _ctx():
    return SimpleNamespace(
        data_source="", ground_truth_dataset="", score_target=0.9,
        max_experiments=30, task_description="",
        dspy_copro_breadth=None, dspy_copro_depth=None,
        save_state=lambda *a, **k: None,
    )


def test_keys_are_recognized():
    assert "dspy_copro_breadth" in CONFIG_KEYS
    assert "dspy_copro_depth" in CONFIG_KEYS


def test_config_sets_breadth_and_depth():
    ctx = _ctx()
    apply_inline_config("dspy_copro_breadth=6 dspy_copro_depth=3", ctx)
    assert ctx.dspy_copro_breadth == 6
    assert ctx.dspy_copro_depth == 3


def test_values_are_clamped_1_to_19():
    ctx = _ctx()
    apply_inline_config("dspy_copro_breadth=99 dspy_copro_depth=0", ctx)
    assert ctx.dspy_copro_breadth == 19
    assert ctx.dspy_copro_depth == 1


def test_product_over_19_warns_but_still_sets():
    ctx = _ctx()
    remaining = apply_inline_config("dspy_copro_breadth=10 dspy_copro_depth=5", ctx)
    assert ctx.dspy_copro_breadth == 10 and ctx.dspy_copro_depth == 5
    assert "exceeds" in remaining  # the product (50) > 19 warning is surfaced


def test_non_integer_is_rejected_without_setting():
    ctx = _ctx()
    remaining = apply_inline_config("dspy_copro_breadth=abc", ctx)
    assert ctx.dspy_copro_breadth is None
    assert "must be an integer" in remaining
