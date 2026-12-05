"""Unit tests for the batch-judge token lower bound (via Bedrock CountTokens)."""

import json

from shared.evaluation import (
    BEDROCK_EVAL_METRICS,
    _count_batch_judge_tokens,
    _prepare_evaluation_dataset,
)
from shared.observability import Observability

JUDGE = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

# retrieved_contexts are dicts ({excerpt, score}) as kb_rag/source_documents produces them
# — the real shape, so the join bug (TypeError on dicts) is covered.
QA = [
    {
        "question": "q1",
        "ground_truth_answer": "g1",
        "generated_answer": "a1",
        "retrieved_contexts": [{"excerpt": "c1 text", "score": 0.9}],
    },
    {
        "question": "q2",
        "ground_truth_answer": "g2",
        "generated_answer": "a2",
        "retrieved_contexts": [
            {"excerpt": "c2 text", "score": 0.8},
            {"excerpt": "c3", "score": 0.7},
        ],
    },
]


class _CountClient:
    """Fake bedrock-runtime returning a fixed inputTokens per CountTokens call."""

    def __init__(self, per_call=50):
        self.per_call = per_call
        self.model_ids = []

    def count_tokens(self, modelId, input):  # noqa: N803 (boto3 kwarg name)
        self.model_ids.append(modelId)
        return {"inputTokens": self.per_call}


class _DenyClient:
    def count_tokens(self, modelId, input):  # noqa: N803
        raise RuntimeError("AccessDeniedException: bedrock:CountTokens")


class _PartialClient:
    """Succeeds on every call except the second (simulates a mid-batch throttle)."""

    def __init__(self, per_call=50):
        self.per_call = per_call
        self.n = 0

    def count_tokens(self, modelId, input):  # noqa: N803
        self.n += 1
        if self.n == 2:
            raise RuntimeError("ThrottlingException")
        return {"inputTokens": self.per_call}


def test_batch_judge_records_lower_bound_summed_over_questions():
    obs = Observability("sess-1")
    client = _CountClient(per_call=50)
    _count_batch_judge_tokens(QA, JUDGE, obs, "test_evaluation", None, client=client)

    records = [r for r in obs.rollup()["records"] if r["role"] == "llm_judge_batch"]
    assert len(records) == 1
    rec = records[0]
    assert rec["exactness"] == "lower_bound"
    # Summed per question, and each question is sent to the judge once per metric.
    assert rec["input_tokens"] == 50 * len(BEDROCK_EVAL_METRICS) * len(QA)
    assert rec["properties"]["judge_calls"] == len(BEDROCK_EVAL_METRICS) * len(QA)
    assert rec["cost_usd"] > 0
    # us. inference-profile prefix stripped before CountTokens (it rejects the prefix).
    assert all(not m.startswith("us.") for m in client.model_ids)


def test_count_tokens_denied_degrades_not_fails():
    obs = Observability("sess-1")
    _count_batch_judge_tokens(
        QA, JUDGE, obs, "test_evaluation", None, client=_DenyClient()
    )

    payload = obs.rollup()
    assert [r for r in payload["records"] if r["role"] == "llm_judge_batch"] == []
    degr = payload["degradations"][0]
    # reason is a stable slug (bounded, countable); the real exception rides in details.
    assert degr["reason"] == "count_tokens_failed"
    assert degr["step"] == "count_tokens"
    # Every question failed, so the counter reflects all of them (not a flat 1).
    assert degr["count"] == len(QA)
    # The per-error-class distribution is captured, keyed by the real exception string.
    errors = degr["details"]["errors"]
    assert errors["AccessDeniedException: bedrock:CountTokens"] == len(QA)
    summary = payload["rollup"]["degradation_summary"]
    assert summary["count_tokens_failed"] == len(QA)


def test_partial_failure_emits_partial_lower_bound_and_degrades():
    # One question's CountTokens throttles; the rest must still be counted and
    # emitted as a partial lower bound, with the failure surfaced as a degradation.
    obs = Observability("sess-1")
    _count_batch_judge_tokens(
        QA, JUDGE, obs, "test_evaluation", None, client=_PartialClient(per_call=50)
    )

    payload = obs.rollup()
    recs = [r for r in payload["records"] if r["role"] == "llm_judge_batch"]
    assert len(recs) == 1
    # Only the surviving question, counted once per judge call, not discarded.
    assert recs[0]["input_tokens"] == 50 * len(BEDROCK_EVAL_METRICS)
    assert recs[0]["properties"]["submitted_questions"] == len(QA) - 1
    degr = payload["degradations"][0]
    assert payload["rollup"]["degradation_summary"]["count_tokens_failed"] == 1
    assert degr["details"]["errors"]["ThrottlingException"] == 1


def test_no_observability_is_a_noop():
    # Must not raise when metrics are disabled/unwired.
    _count_batch_judge_tokens(
        QA, JUDGE, None, "test_evaluation", None, client=_CountClient()
    )


def test_extract_counts_dropped_none_scores():
    """None-valued judge results are counted as dropped, not silently ignored."""
    from shared.evaluation import _extract_scores_from_records

    records = [
        {
            "conversationTurns": [
                {
                    "results": [
                        {"metricName": "Builtin.Correctness", "result": 0.8},
                        {
                            "metricName": "Builtin.Helpfulness",
                            "result": None,
                            "errorMessages": [
                                "Unable to parse score from the LLM judge response."
                            ],
                        },
                        {"metricName": "Builtin.Faithfulness", "result": None},
                    ]
                }
            ]
        }
    ]
    out = _extract_scores_from_records(records=records)
    assert out["dropped_scores"] == 2
    assert out["total_questions"] == 1
    # Per-dimension null tally + the parse error are captured for the degradation. Dimension keys are
    # lowercased (standardized to join SYNC_JUDGE_DIMENSIONS and coverage).
    by_dim = out["dropped_by_dimension"]
    assert by_dim["helpfulness"]["count"] == 1
    assert by_dim["faithfulness"]["count"] == 1
    assert "Unable to parse" in by_dim["helpfulness"]["sample_error"]
    assert by_dim["faithfulness"]["sample_error"] is None  # no errorMessages given


class _RecordingClient(_CountClient):
    """Keeps the text of every CountTokens call."""

    def __init__(self):
        super().__init__()
        self.texts = []

    def count_tokens(self, modelId, input):  # noqa: N803
        self.texts.append(input["converse"]["messages"][0]["content"][0]["text"])
        return super().count_tokens(modelId, input)


def test_the_counted_text_is_what_the_evaluation_job_submits(tmp_path):
    # Only the passages the dataset actually folds into the prompt are counted,
    # together with the reference and the response it submits.
    qa = [
        {
            **QA[1],
            "retrieved_contexts": [{"excerpt": f"passage {i}"} for i in range(5)],
        }
    ]
    client = _RecordingClient()
    _count_batch_judge_tokens(
        qa, JUDGE, Observability("s"), "p", None, client=client, retriever_k=2
    )
    out = tmp_path / "ds.jsonl"
    _prepare_evaluation_dataset(
        qa_results=qa, rag_source_id="src", output_path=str(out), retriever_k=2
    )
    submitted = json.loads(out.read_text().splitlines()[0])
    expected = "\n".join(
        (
            submitted["prompt"],
            submitted["referenceResponse"],
            submitted["modelResponses"][0]["response"],
        )
    )
    assert client.texts == [expected]
    assert "passage 0" not in client.texts[0]  # dropped by the retriever_k cap


def test_question_counts_add_up_across_train_and_validation():
    # Both splits share one record per phase; its counts must be the total.
    obs = Observability("sess-1")
    _count_batch_judge_tokens(
        QA,
        JUDGE,
        obs,
        "materialize_0",
        "exp-001",
        client=_CountClient(),
        split_name="val",
    )
    _count_batch_judge_tokens(
        QA[:1],
        JUDGE,
        obs,
        "materialize_0",
        "exp-001",
        client=_CountClient(),
        split_name="train",
    )
    rec = [r for r in obs.rollup()["records"] if r["role"] == "llm_judge_batch"][0]
    assert rec["properties"]["submitted_questions"] == len(QA) + 1
    assert rec["properties"]["judge_calls"] == (len(QA) + 1) * len(BEDROCK_EVAL_METRICS)


def test_a_malformed_record_is_a_counted_failure_not_a_crash():
    # The count must never stop judge scoring.
    obs = Observability("sess-1")
    _count_batch_judge_tokens(
        [{"generated_answer": "a"}], JUDGE, obs, "p", None, client=_CountClient()
    )
    assert obs.rollup()["degradations"][0]["reason"] == "count_tokens_failed"
