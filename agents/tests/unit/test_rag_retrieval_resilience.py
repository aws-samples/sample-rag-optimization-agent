"""Unit tests for the RAG retrieval resilience fix.

Covers, against mocked boto3 clients (no network, no cost):
- The 1 MB SizeLimitError classification and the per-call number_of_results seam in kb_rag,
  and the adaptive fallback loop in the shared QA path.
- The guarded post-sweep tail — a raising test-set evaluation records raw facts, keeps the
  incumbent, and still runs cleanup.
- Loading persisted answers, with a graceful fallback to None when the file is absent.
- The single composite_score definition and its behavior-preserving equivalence.
- The per-call retrieval_resilience summary and the per-experiment split-namespaced merge.
"""

import logging
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from shared.circuit_breaker import CircuitBreakerState
from shared.evaluation import (
    JUDGE_DIMENSION_WEIGHT,
    RECALL_WEIGHT,
    SYNC_JUDGE_DIMENSIONS,
    composite_score,
)
from shared.kb_rag import KnowledgeBaseRag, SizeLimitError, _is_size_limit_error
from shared.models import ModelConfig

SONNET_MODEL_ID = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

_SIZE_LIMIT_CLIENT_ERROR = ClientError(
    {"Error": {"Code": "ValidationException", "Message": "The result exceeds the size limit 1 MB."}},
    "Retrieve",
)
_OTHER_CLIENT_ERROR = ClientError(
    {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}},
    "Retrieve",
)


def _retrieval_response(n=2):
    return {"retrievalResults": [{"content": {"text": f"chunk {i}"}, "score": 0.9 - i / 10} for i in range(n)]}


CONVERSE_OK = {
    "output": {"message": {"content": [{"text": "<final_answer>ok</final_answer>"}]}},
    "usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12},
}


def _make_chain(**overrides):
    """Build a chain whose two Bedrock clients are mocks. Returns (chain, retrieval, generation)."""
    kwargs = {
        "kb_id": "KB123",
        "model": ModelConfig(model_id=SONNET_MODEL_ID),
        "retriever_k": 35,
        "search_type": "SEMANTIC",
        "persona": "helpful",
    }
    kwargs.update(overrides)
    retrieval, generation = MagicMock(), MagicMock()
    session = MagicMock()
    session.client.side_effect = lambda name, config=None: retrieval if name == "bedrock-agent-runtime" else generation
    with patch("shared.kb_rag.get_boto3_session", return_value=session):
        chain = KnowledgeBaseRag(**kwargs)
    retrieval.retrieve.return_value = _retrieval_response()
    generation.converse.return_value = CONVERSE_OK
    return chain, retrieval, generation


class TestSizeLimitClassification:
    """Only the deterministic 1 MB ValidationException becomes a SizeLimitError."""

    def test_size_limit_client_error_is_classified(self):
        assert _is_size_limit_error(_SIZE_LIMIT_CLIENT_ERROR) is True

    def test_other_client_error_is_not_classified(self):
        assert _is_size_limit_error(_OTHER_CLIENT_ERROR) is False

    def test_non_client_error_is_not_classified(self):
        assert _is_size_limit_error(ValueError("boom")) is False


class TestNumberOfResultsSeam:
    """Retrieve accepts a per-call override and never mutates the shared instance."""

    def test_override_is_sent_and_instance_unchanged(self):
        chain, retrieval, _ = _make_chain(retriever_k=35)
        chain.retrieve("q", number_of_results=5)
        cfg = retrieval.retrieve.call_args.kwargs["retrievalConfiguration"]["vectorSearchConfiguration"]
        assert cfg["numberOfResults"] == 5
        # The shared chain keeps full breadth for other in-flight questions.
        assert chain.retriever_k == 35

    def test_default_uses_instance_retriever_k(self):
        chain, retrieval, _ = _make_chain(retriever_k=20)
        chain.retrieve("q")
        cfg = retrieval.retrieve.call_args.kwargs["retrievalConfiguration"]["vectorSearchConfiguration"]
        assert cfg["numberOfResults"] == 20

    def test_size_limit_raises_size_limit_error(self):
        chain, retrieval, _ = _make_chain()
        retrieval.retrieve.side_effect = _SIZE_LIMIT_CLIENT_ERROR
        with pytest.raises(SizeLimitError):
            chain.retrieve("q")

    def test_non_size_client_error_propagates_as_is(self):
        chain, retrieval, _ = _make_chain()
        retrieval.retrieve.side_effect = _OTHER_CLIENT_ERROR
        with pytest.raises(ClientError):
            chain.retrieve("q")


class TestCompositeScore:
    """One composite definition, behavior-preserving vs the legacy inline formula."""

    def test_matches_legacy_formula(self):
        metrics = {
            "recall_over_words": 0.8,
            "correctness": 0.7,
            "completeness": 0.6,
            "faithfulness": 0.9,
            "helpfulness": 0.5,
        }
        legacy = (
            0.5 * metrics["recall_over_words"]
            + 0.125 * metrics["correctness"]
            + 0.125 * metrics["completeness"]
            + 0.125 * metrics["faithfulness"]
            + 0.125 * metrics["helpfulness"]
        )
        assert composite_score(metrics) == pytest.approx(legacy)

    def test_missing_keys_default_to_zero(self):
        assert composite_score({"recall_over_words": 1.0}) == pytest.approx(RECALL_WEIGHT)

    def test_weights_sum_to_one_when_all_present(self):
        perfect = {"recall_over_words": 1.0, **{d: 1.0 for d in SYNC_JUDGE_DIMENSIONS}}
        assert composite_score(perfect) == pytest.approx(1.0)
        assert RECALL_WEIGHT + JUDGE_DIMENSION_WEIGHT * len(SYNC_JUDGE_DIMENSIONS) == pytest.approx(1.0)


class _FakeCtx:
    """Minimal ctx for run()'s tail: an append_log recorder."""

    def __init__(self):
        self.optimization_iteration = 1
        self.entries = []

    def append_log(self, phase, action, detail=""):
        self.entries.append((phase, action, detail))


def _bare_optimizer(monkeypatch):
    """An OptimizationOrchestrator with the loop already finished (mirrors the adoption-gate fixture)."""
    from shared import optimization_orchestrator as module
    from shared.models import ExperimentConfig

    inst = module.OptimizationOrchestrator.__new__(module.OptimizationOrchestrator)
    inst.circuit_breaker = CircuitBreakerState()
    inst.post_sweep_step = ""
    inst.logger = logging.getLogger("test.resilience")
    inst.ctx = _FakeCtx()
    inst.dspy_mode = "end_only"
    inst.session_id = "test-session"
    inst.iteration = 2
    inst.done = True
    inst.budget_used = 1
    inst.budget_total = 1
    inst.agent_decision_log = []
    inst.current_best_prompt = ""
    entry = {
        "experiment_id": "exp-005",
        "config": ExperimentConfig(generator_model="claude-sonnet-v4.5").model_dump(),
        "kb_id": "KB999",
        "validation_composite": 0.83,
        "training_composite": 0.82,
        "validation_metrics": {},
        "training_metrics": {},
        "failed": False,
    }
    inst.experiment_history = [entry]
    monkeypatch.setattr(inst, "_restore_from_checkpoint", lambda: None)
    monkeypatch.setattr(module, "build_optimization_tools", lambda _self: ([], [False]))
    monkeypatch.setattr(inst, "_save_experiment_history", lambda: None)
    monkeypatch.setattr(inst, "_persist_inner_loop_state", lambda: None)
    monkeypatch.setattr(inst, "_retrigger_dspy", lambda kb, rationale: _no_dspy())
    return inst, module


def _no_dspy():
    from shared.optimization_state import RetriggerDspyOutput

    return RetriggerDspyOutput(new_prompt_version="v1", prompt_changed=False, best_so_far_updated=None)


class TestRetriggerNoOpDoesNotAdopt:
    """H1 regression: a no-improvement COPRO retrigger must read as 'no change'.

    `run()` always emits the "optimized_prompt" key (None on a no-op), so the old
    `result.get("optimized_prompt", self.current_best_prompt)` returned None and
    `prompt_changed` was spuriously True — bumping the version, nulling current_best_prompt,
    and (if the re-eval score beat the incumbent) wiping the winning prompt to "".
    """

    def test_none_optimized_prompt_is_not_adopted(self, monkeypatch):
        from shared import optimization_orchestrator as module
        from shared.config import DSConfig
        from shared.models import ExperimentConfig

        inst = module.OptimizationOrchestrator.__new__(module.OptimizationOrchestrator)
        inst.circuit_breaker = CircuitBreakerState()
        inst.post_sweep_step = ""
        inst.logger = logging.getLogger("test.h1")
        inst.ctx = _FakeCtx()
        inst.config = DSConfig()
        inst.factory = None
        inst.session_id = "test-session"
        inst.current_best_prompt = ""
        inst.prompt_template_version = "v1"
        inst.dspy_trigger_count = 0
        inst.optimization_split_results = {}
        winning_config = ExperimentConfig(
            generator_model="claude-sonnet-v4.5", prompt_template="WINNING PROMPT"
        ).model_dump()
        inst.experiment_history = [{"experiment_id": "exp-001", "config": winning_config, "validation_composite": 0.83}]
        monkeypatch.setattr(inst, "_best_experiment_index", lambda: 0)
        monkeypatch.setattr(inst, "_load_persisted_answers", lambda _idx: None)
        # A no-op retrigger: run() emits optimized_prompt=None, with a re-eval score that WOULD
        # beat the incumbent (0.99 > 0.83) — proving the guard, not the score, prevents adoption.
        monkeypatch.setattr(
            module.MaterializationOrchestrator,
            "run",
            lambda self, **kwargs: {"optimized_prompt": None, "evaluation_scores": {"validation_composite": 0.99}},
        )

        out = inst._retrigger_dspy("KB999", "test")

        assert out.prompt_changed is False
        assert inst.prompt_template_version == "v1"  # not bumped
        assert inst.current_best_prompt == ""  # not set to None
        assert inst.experiment_history[0]["validation_composite"] == 0.83  # not overwritten
        assert inst.experiment_history[0]["config"]["prompt_template"] == "WINNING PROMPT"  # not wiped


class TestGuardedPostSweepTail:
    """A raising tail records raw facts, keeps the incumbent, and still cleans up."""

    def test_raising_test_eval_does_not_abort_and_cleans_up(self, monkeypatch):
        inst, _module = _bare_optimizer(monkeypatch)
        cleaned = {}
        monkeypatch.setattr(inst, "_cleanup_knowledge_bases", lambda kb: cleaned.setdefault("kb", kb))

        def _boom(best_config, winning_kb_id):
            raise RuntimeError("1 MB at floor")

        monkeypatch.setattr(inst, "_run_test_set_evaluation", _boom)

        # run() must not propagate the failure.
        inst.run()

        # Cleanup ran (finally), and the raw facts were recorded without a judgment label.
        assert cleaned["kb"] == "KB999"
        failures = [e for e in inst.ctx.entries if e[1] == "post_sweep_failure"]
        assert failures, "expected a post_sweep_failure log entry"
        detail = failures[0][2]
        assert "test_set_evaluation" in detail
        assert "degraded" not in detail.lower()

    def test_record_post_sweep_failure_shape(self, monkeypatch):
        import json

        inst, _module = _bare_optimizer(monkeypatch)
        inst._record_post_sweep_failure(step="dspy_trigger", error="ValueError('x')", action="kept incumbent")
        entry = inst.ctx.entries[-1]
        facts = json.loads(entry[2])
        assert facts == {
            "step": "dspy_trigger",
            "error": "ValueError('x')",
            "action": "kept incumbent",
        }


class TestLoadPersistedAnswers:
    """Load from the 0-based best_idx path; any miss falls back to None (re-run QA)."""

    def test_missing_bucket_returns_none(self, monkeypatch):
        inst, _module = _bare_optimizer(monkeypatch)
        monkeypatch.delenv("DS_S3_BUCKET", raising=False)
        assert inst._load_persisted_answers(14) is None

    def test_s3_error_returns_none(self, monkeypatch):
        inst, module = _bare_optimizer(monkeypatch)
        monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-bucket")
        s3 = MagicMock()
        s3.get_object.side_effect = _OTHER_CLIENT_ERROR
        session = MagicMock()
        session.client.return_value = s3
        monkeypatch.setattr(module, "get_boto3_session", lambda: session)
        assert inst._load_persisted_answers(14) is None

    def test_success_loads_both_files(self, monkeypatch):
        import io
        import json

        inst, module = _bare_optimizer(monkeypatch)
        monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-bucket")
        train = [{"question": "q", "retrieved_contexts": [], "ground_truth_answer": "a"}]
        val = [{"question": "qv", "retrieved_contexts": [], "ground_truth_answer": "av"}]

        def _get_object(Bucket, Key):
            payload = train if Key.endswith("training_answers.json") else val
            return {"Body": io.BytesIO(json.dumps(payload).encode("utf-8"))}

        s3 = MagicMock()
        s3.get_object.side_effect = _get_object
        session = MagicMock()
        session.client.return_value = s3
        monkeypatch.setattr(module, "get_boto3_session", lambda: session)

        loaded = inst._load_persisted_answers(14)
        assert loaded == {"training_answers": train, "validation_answers": val}
        # A new-run session reads the padded Experiment_Folder (index 14 -> exp-015) first.
        keys = [c.kwargs["Key"] for c in s3.get_object.call_args_list]
        assert all("experiments/exp-015/" in k for k in keys)

    def test_falls_back_to_legacy_folder(self, monkeypatch):
        import io
        import json

        inst, module = _bare_optimizer(monkeypatch)
        monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-bucket")
        train = [
            {"question": "q", "retrieved_contexts": [], "ground_truth_answer": "a"}
        ]
        val = [
            {"question": "qv", "retrieved_contexts": [], "ground_truth_answer": "av"}
        ]

        def _get_object(Bucket, Key):
            # Pre-rename session: the new exp-015 folder is empty; only legacy exp-14 has files.
            if "experiments/exp-015/" in Key:
                raise KeyError(Key)
            payload = train if Key.endswith("training_answers.json") else val
            return {"Body": io.BytesIO(json.dumps(payload).encode("utf-8"))}

        s3 = MagicMock()
        s3.get_object.side_effect = _get_object
        session = MagicMock()
        session.client.return_value = s3
        monkeypatch.setattr(module, "get_boto3_session", lambda: session)

        loaded = inst._load_persisted_answers(14)
        assert loaded == {"training_answers": train, "validation_answers": val}
        keys = [c.kwargs["Key"] for c in s3.get_object.call_args_list]
        assert any("experiments/exp-015/" in k for k in keys)  # tried new first
        assert any("experiments/exp-14/" in k for k in keys)  # fell back to legacy


class TestTransientRetryClassification:
    """Transient transport/5xx errors are retried; deterministic ones are not."""

    def test_throttling_is_transient(self):
        from shared.materialization_orchestrator import _is_transient

        assert _is_transient(Exception("ThrottlingException: Rate exceeded")) is True

    def test_read_timeout_is_transient(self):
        from shared.materialization_orchestrator import _is_transient

        class ReadTimeoutError(Exception):
            pass

        assert _is_transient(ReadTimeoutError("Read timed out")) is True

    def test_service_unavailable_clienterror_is_transient(self):
        from shared.materialization_orchestrator import _is_transient

        exc = ClientError({"Error": {"Code": "ServiceUnavailableException", "Message": "try again"}}, "Converse")
        assert _is_transient(exc) is True

    def test_size_limit_is_not_transient(self):
        from shared.materialization_orchestrator import _is_transient

        assert _is_transient(SizeLimitError("over 1 MB")) is False

    def test_plain_value_error_is_not_transient(self):
        from shared.materialization_orchestrator import _is_transient

        assert _is_transient(ValueError("bad config")) is False


class TestSizeLimitCaseInsensitive:
    """Logic hardening: the 1 MB marker matches regardless of message casing."""

    def test_mixed_case_size_limit_is_classified(self):
        exc = ClientError(
            {"Error": {"Code": "ValidationException", "Message": "Result exceeds the SIZE LIMIT of 1 MB"}},
            "Retrieve",
        )
        assert _is_size_limit_error(exc) is True


class TestRetrievalResilienceSummary:
    """The per-call summary and the per-experiment split-namespaced merge."""

    def test_summary_collapses_multistep_reduction_and_excludes_warmup(self):
        from shared.materialization_orchestrator import _summarize_retrieval_resilience

        # Q12 shrank 50 -> 40 -> 30 (two events); the warmup probe (index -1) must be excluded.
        fallback_events = [(-1, 50, 40), (1, 50, 40), (12, 50, 40), (12, 40, 30)]
        summary = _summarize_retrieval_resilience(fallback_events, skipped_questions=[])

        assert summary["reduction_count"] == 2  # Q1 and Q12, warmup dropped
        by_index = {r["q_index"]: r for r in summary["reductions"]}
        assert -1 not in by_index
        assert by_index[12]["original_number_of_results"] == 50
        assert by_index[12]["reduced_to"] == 30  # collapsed to the lowest breadth reached
        assert summary["skip_count"] == 0

    def test_summary_records_skips(self):
        from shared.materialization_orchestrator import _summarize_retrieval_resilience

        summary = _summarize_retrieval_resilience(
            fallback_events=[],
            skipped_questions=[{"index": 7, "reason": "1 MB overflow at floor 5"}],
        )
        assert summary["skip_count"] == 1
        assert summary["skips"][0]["q_index"] == 7
        assert summary["reduction_count"] == 0

    def test_merge_namespaces_by_split_and_sums(self):
        from shared.materialization_orchestrator import merge_retrieval_resilience

        train = {"reductions": [{"q_index": 3, "original_number_of_results": 50, "reduced_to": 40}], "skips": []}
        val = {"reductions": [], "skips": [{"q_index": 3, "reason": "floor"}]}
        merged = merge_retrieval_resilience([("train", train), ("val", val)])

        assert merged["reduction_count"] == 1
        assert merged["skip_count"] == 1
        # Same bare index 3 in both splits must not collide after namespacing.
        assert merged["reductions"][0]["q_index"] == "train:3"
        assert merged["skips"][0]["q_index"] == "val:3"

    def test_merge_with_none_label_leaves_indices_untouched(self):
        from shared.materialization_orchestrator import merge_retrieval_resilience

        # Combining already-namespaced node summaries (run()-level) must not double-prefix.
        node2 = {
            "reductions": [{"q_index": "train:3", "original_number_of_results": 50, "reduced_to": 40}],
            "skips": [],
        }
        merged = merge_retrieval_resilience([(None, node2), (None, {"reductions": [], "skips": []})])
        assert merged["reductions"][0]["q_index"] == "train:3"
        assert merged["reduction_count"] == 1

    def test_experiment_summary_defaults_empty_resilience(self):
        from shared.models import ExperimentConfig
        from shared.optimization_state import ExperimentSummary

        summary = ExperimentSummary(
            experiment_id="exp-002",
            config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            validation_composite=0.7,
            training_composite=0.7,
            metrics={},
            kb_id="KB",
            kb_reused=False,
            prompt_version="v1",
        )
        assert summary.retrieval_resilience == {}
