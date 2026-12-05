"""test_composite_standardization.py - Spec-18 composite standardization + ModelEvaluation parse."""

import logging

import pytest

from shared.evaluation import (
    COVERAGE_WARN_THRESHOLD,
    JUDGE_DIMENSION_WEIGHT,
    RECALL_WEIGHT,
    _extract_scores_from_records,
    _warn_low_coverage,
    aggregate_per_question_composite,
    composite_score,
)

# A complete per-question dimension set (lowercased keys, as _extract now emits).
_FULL_DIMS = {
    "correctness": 1.0,
    "completeness": 0.75,
    "faithfulness": 0.5,
    "helpfulness": 0.6667,
}


def _model_eval_record(dims):
    """Build one ModelEvaluation output record from a {dimension: score_or_None} dict."""
    return {
        "automatedEvaluationResult": {
            "scores": [
                {"metricName": f"Builtin.{name.capitalize()}", "result": value}
                for name, value in dims.items()
            ]
        }
    }


def test_complete_data_matches_legacy():
    """On complete data the per-question-then-mean composite equals the legacy formula."""
    per_question_scores = [dict(_FULL_DIMS), {**_FULL_DIMS, "correctness": 0.5}]
    per_question_recall = [0.8, 0.6]

    got = aggregate_per_question_composite(per_question_scores, per_question_recall)[
        "composite"
    ]

    # Legacy path: composite_score over the aggregate (subset) means. On complete data — every
    # dimension present on every question — the two aggregation orders are algebraically identical.
    n = len(per_question_recall)
    legacy_means = {"recall_over_words": sum(per_question_recall) / n}
    for dim in _FULL_DIMS:
        legacy_means[dim] = sum(q[dim] for q in per_question_scores) / n
    legacy = composite_score(legacy_means)

    assert got == legacy


def test_missing_dimension_scored_zero_and_degraded():
    """A missing/None dimension contributes 0 (no renormalize, no drop) and is recorded."""
    # composite_score: a missing key and an explicit None both contribute 0.0, weights unchanged.
    full = composite_score({"recall_over_words": 1.0, **_FULL_DIMS})
    missing = composite_score(
        {
            "recall_over_words": 1.0,
            **{k: v for k, v in _FULL_DIMS.items() if k != "helpfulness"},
        }
    )
    none_valued = composite_score(
        {"recall_over_words": 1.0, **_FULL_DIMS, "helpfulness": None}
    )

    assert missing == none_valued
    # Exactly the helpfulness weight * its value is lost — nothing is renormalized.
    assert full - missing == pytest.approx(
        JUDGE_DIMENSION_WEIGHT * _FULL_DIMS["helpfulness"]
    )

    # The evaluation path records the null: a per-dimension tally + coverage shortfall.
    out = _extract_scores_from_records(
        records=[_model_eval_record({**_FULL_DIMS, "helpfulness": None})]
    )
    assert out["dropped_scores"] == 1
    assert out["dropped_by_dimension"]["helpfulness"]["count"] == 1
    assert out["coverage"]["helpfulness"] == [0, 1]
    # The composite is still computed and the run proceeds (helpfulness scores 0 for that question).
    agg = aggregate_per_question_composite(out["per_question_scores"], [1.0])
    assert agg["n_scored"] == 1
    assert agg["composite"] == composite_score(
        {
            "recall_over_words": 1.0,
            **{k: v for k, v in _FULL_DIMS.items() if k != "helpfulness"},
        }
    )


def test_subset_mean_not_used():
    """The composite uses per-question scores, not subset-means, so a null cannot inflate it."""
    # Q0 complete; Q1 missing helpfulness. Subset-mean would average helpfulness over only Q0
    # (its one present value) and fold that into the composite — inflating it. The per-question
    # path scores Q1's helpfulness 0, so the two disagree.
    per_question_scores = [dict(_FULL_DIMS), {**_FULL_DIMS, "helpfulness": None}]
    per_question_recall = [0.8, 0.8]

    got = aggregate_per_question_composite(per_question_scores, per_question_recall)[
        "composite"
    ]

    # Explicit per-question expectation.
    expected = (
        composite_score({"recall_over_words": 0.8, **_FULL_DIMS})
        + composite_score(
            {
                "recall_over_words": 0.8,
                **{k: v for k, v in _FULL_DIMS.items() if k != "helpfulness"},
            }
        )
    ) / 2
    assert got == expected

    # The buggy subset-mean composite (helpfulness averaged over its 1 present value) is higher.
    subset_means = {"recall_over_words": 0.8}
    present = [q for q in per_question_scores]
    for dim in _FULL_DIMS:
        vals = [q[dim] for q in present if q.get(dim) is not None]
        subset_means[dim] = sum(vals) / len(vals)
    buggy = composite_score(subset_means)
    assert buggy > got  # the drop-and-average bug inflates the composite


def test_coverage_reported_and_warns(caplog):
    """Coverage counts are exact and a sub-threshold dimension logs a warning."""
    records = [
        _model_eval_record(_FULL_DIMS),
        _model_eval_record({**_FULL_DIMS, "helpfulness": None}),
    ]
    out = _extract_scores_from_records(records=records)
    assert out["coverage"]["correctness"] == [2, 2]
    assert out["coverage"]["helpfulness"] == [1, 2]  # one null

    with caplog.at_level(logging.WARNING):
        _warn_low_coverage(out["coverage"], "materialize_0", "val")
    # helpfulness at 50% is below the 80% default threshold.
    assert any(
        "helpfulness" in r.message and "coverage" in r.message for r in caplog.records
    )
    assert COVERAGE_WARN_THRESHOLD == 0.8


def test_modeleval_zero_null():
    """The ModelEvaluation output shape parses all four metrics at 0% null."""
    records = [_model_eval_record(_FULL_DIMS) for _ in range(3)]
    out = _extract_scores_from_records(records=records)

    assert out["dropped_scores"] == 0
    assert out["total_questions"] == 3
    for dim in _FULL_DIMS:
        assert out["coverage"][dim] == [3, 3]
        assert out["per_question_scores"][0][dim] == _FULL_DIMS[dim]


def test_length_mismatch_raises():
    """A per-question join over mismatched lengths raises rather than silently misaligning."""
    try:
        aggregate_per_question_composite([dict(_FULL_DIMS)], [0.8, 0.6])
    except ValueError as exc:
        assert "length mismatch" in str(exc)
    else:  # pragma: no cover - the call above must raise
        raise AssertionError("expected ValueError on length mismatch")


def test_recall_weight_dominates_composite():
    """The composite weights are the fixed spec constants (0.5 recall, 0.125 per judge dim)."""
    only_recall = composite_score({"recall_over_words": 1.0})
    assert only_recall == RECALL_WEIGHT
    only_one_dim = composite_score({"correctness": 1.0})
    assert only_one_dim == JUDGE_DIMENSION_WEIGHT
