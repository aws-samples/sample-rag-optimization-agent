"""test_experiment_naming.py - Unit tests for the experiment-naming helper (spec 24)."""

from shared.experiment_naming import (
    MATERIALIZATION_PHASE,
    experiment_folder,
    experiment_id,
    judge_folder,
    legacy_experiment_folder,
)


def test_ids_count_from_one():
    """experiment_id counts from 1 with three digits; iteration 0 is exp-001."""
    assert experiment_id(0) == "exp-001"
    assert experiment_id(1) == "exp-002"
    assert experiment_id(9) == "exp-010"
    assert experiment_id(99) == "exp-100"


def test_folders_use_the_name_verbatim():
    """experiment_folder and judge_folder place the given name under the session."""
    assert (
        experiment_folder("sess1", "exp-001")
        == "sessions/sess1/experiments/exp-001"
    )
    assert judge_folder("sess1", "exp-001") == "sessions/sess1/evaluations/exp-001"
    # A step key (not an experiment id) is placed verbatim too.
    assert (
        experiment_folder("sess1", "dspy_trigger_1")
        == "sessions/sess1/experiments/dspy_trigger_1"
    )


def test_legacy_folder_counts_from_zero():
    """legacy_experiment_folder returns the old 0-based path for the fallback read."""
    assert (
        legacy_experiment_folder("sess1", 0) == "sessions/sess1/experiments/exp-0"
    )
    assert (
        legacy_experiment_folder("sess1", 12) == "sessions/sess1/experiments/exp-12"
    )


def test_materialization_phase_constant():
    """The materialization phase constant is the canonical phase name."""
    assert MATERIALIZATION_PHASE == "materialization"
