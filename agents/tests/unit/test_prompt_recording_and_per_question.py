"""Prompt-provenance display + per-question score relocation (A1, A2, B1).

These pin three seams:

- A1: an experiment recorded with an empty prompt_template serializes as "default" for readers,
  while the live config that feeds KnowledgeBaseRag stays byte-identical (empty → the seed prompt).
- A2: the winning experiment records the prompt that actually served it — the adopted DSPy string
  at "v2", or "default"/"v1" when the built-in seed served.
- B1: exp-001's per-question recall scores are read from the sibling per_question_scores.json S3
  artifact (in question order), and no longer ride pipeline_state's evaluation_scores.
"""

import io
import json
import logging

import pytest

from shared.config import DSConfig
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.models import ExperimentConfig


def _new_optimizer():
    """An OptimizationOrchestrator with only the attributes these unit paths touch."""
    from shared import optimization_orchestrator as module

    instance = module.OptimizationOrchestrator.__new__(module.OptimizationOrchestrator)
    instance.logger = logging.getLogger("test.prompt_recording")
    instance.session_id = "sess"
    return instance


def _entry(prompt_template="", prompt_version="v1"):
    """One experiment_history entry shaped as the loop records it."""
    config = ExperimentConfig(generator_model="claude-sonnet-v4.5").model_dump()
    config["prompt_template"] = prompt_template
    return {
        "experiment_id": "exp-001",
        "config": config,
        "kb_id": "KB0001",
        "validation_composite": 0.83,
        "prompt_version": prompt_version,
    }


# ── A1: empty prompt reads "default" for readers, live config unchanged ──────────


class TestEmptyPromptSerializesAsDefault:
    """_history_for_output maps "" → "default" on a copy without touching the live history."""

    def test_recorded_value_reads_default(self):
        from shared import optimization_orchestrator as module

        history = [_entry(prompt_template="")]
        display = module.OptimizationOrchestrator._history_for_output(history)
        assert display[0]["config"]["prompt_template"] == "default"

    def test_live_history_stays_empty(self):
        from shared import optimization_orchestrator as module

        history = [_entry(prompt_template="")]
        module.OptimizationOrchestrator._history_for_output(history)
        assert history[0]["config"]["prompt_template"] == ""

    def test_generation_path_is_byte_identical(self):
        """The config reconstructed for KnowledgeBaseRag keeps the empty template (→ seed prompt)."""
        from shared import optimization_orchestrator as module

        history = [_entry(prompt_template="")]
        module.OptimizationOrchestrator._history_for_output(history)
        live = ExperimentConfig(**history[0]["config"])
        assert live.prompt_template == ""

    def test_a_real_prompt_is_preserved(self):
        from shared import optimization_orchestrator as module

        history = [_entry(prompt_template="Answer only from the provided context.")]
        display = module.OptimizationOrchestrator._history_for_output(history)
        assert display[0]["config"]["prompt_template"] == "Answer only from the provided context."


# ── A2: the winning experiment records the prompt that served it ─────────────────


class TestServedPromptRecording:
    """_record_served_prompt writes the adopted DSPy string, or the "default"/"v1" seed."""

    def test_adopted_v2_records_the_string_and_version(self):
        instance = _new_optimizer()
        instance.current_best_prompt = "DSPy-optimized: answer precisely from context."
        instance.experiment_history = [_entry(prompt_version="v2")]

        instance._record_served_prompt(0)

        winning = instance.experiment_history[0]
        assert winning["prompt_template"] == "DSPy-optimized: answer precisely from context."
        assert winning["prompt_version"] == "v2"

    def test_built_in_seed_records_default_v1(self):
        instance = _new_optimizer()
        instance.current_best_prompt = ""
        instance.experiment_history = [_entry(prompt_version="v1")]

        instance._record_served_prompt(0)

        winning = instance.experiment_history[0]
        assert winning["prompt_template"] == "default"
        assert winning["prompt_version"] == "v1"

    def test_a_changed_but_unadopted_prompt_is_not_recorded_as_served(self):
        """DSPy text differed (current_best_prompt set) but did not beat the incumbent (still v1)."""
        instance = _new_optimizer()
        instance.current_best_prompt = "A prompt that scored worse and was rejected."
        instance.experiment_history = [_entry(prompt_version="v1")]

        instance._record_served_prompt(0)

        winning = instance.experiment_history[0]
        assert winning["prompt_template"] == "default"
        assert winning["prompt_version"] == "v1"


# ── B1: per-question scores move to the sibling S3 artifact ──────────────────────


class _FakeS3Client:
    """Records the keys read and serves canned per_question_scores.json bodies."""

    def __init__(self, objects):
        self._objects = objects
        self.requested = []

    def get_object(self, Bucket, Key):  # noqa: N803 — boto3 kwarg casing
        self.requested.append((Bucket, Key))
        return {"Body": io.BytesIO(json.dumps(self._objects[Key]).encode())}


class TestBuildScoredQaListReadsSiblingFile:
    """_build_scored_qa_list loads recall_scores from the baseline's sibling file, in order."""

    _PAYLOAD = {
        "training_per_question": {"recall_scores": [0.1, 0.2], "judge_scores": []},
        "validation_per_question": {"recall_scores": [0.9], "judge_scores": []},
    }

    def test_reads_exp001_per_question_scores_key(self, monkeypatch):
        """A new-run session reads the baseline from its exp-001 Experiment_Folder first."""
        instance = _new_optimizer()
        monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-test-bucket")
        key = "sessions/sess/experiments/exp-001/per_question_scores.json"
        fake = _FakeS3Client({key: self._PAYLOAD})
        monkeypatch.setattr(instance, "_get_s3_client", lambda: fake)

        loaded = instance._load_initial_per_question_scores()

        assert loaded == self._PAYLOAD
        assert fake.requested == [("amzn-s3-demo-test-bucket", key)]

    def test_falls_back_to_legacy_exp0_key(self, monkeypatch):
        """A pre-rename session (file only at exp-0) is found via the legacy fallback."""
        instance = _new_optimizer()
        monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-test-bucket")
        new_key = "sessions/sess/experiments/exp-001/per_question_scores.json"
        legacy_key = "sessions/sess/experiments/exp-0/per_question_scores.json"
        fake = _FakeS3Client({legacy_key: self._PAYLOAD})
        monkeypatch.setattr(instance, "_get_s3_client", lambda: fake)

        loaded = instance._load_initial_per_question_scores()

        assert loaded == self._PAYLOAD
        assert fake.requested == [
            ("amzn-s3-demo-test-bucket", new_key),
            ("amzn-s3-demo-test-bucket", legacy_key),
        ]

    def test_zips_recall_scores_in_question_order(self, monkeypatch):
        instance = _new_optimizer()
        instance.split_results = {
            "train_qa_path": "s3://amzn-s3-demo-bucket/train.jsonl",
            "val_qa_path": "s3://amzn-s3-demo-bucket/val.jsonl",
        }
        train_questions = [{"question": "q0"}, {"question": "q1"}, {"question": "q2"}]
        val_questions = [{"question": "v0"}, {"question": "v1"}]
        monkeypatch.setattr(
            instance,
            "_load_jsonl",
            lambda uri: train_questions if "train" in uri else val_questions,
        )
        monkeypatch.setattr(
            instance,
            "_load_initial_per_question_scores",
            lambda: {
                "training_per_question": {"recall_scores": [0.5, 0.6, 0.7]},
                "validation_per_question": {"recall_scores": [0.1, 0.2]},
            },
        )

        scored_train, scored_val = instance._build_scored_qa_list()

        assert [q["question"] for q in scored_train] == ["q0", "q1", "q2"]
        assert [q["recall_over_words"] for q in scored_train] == [0.5, 0.6, 0.7]
        assert [q["recall_over_words"] for q in scored_val] == [0.1, 0.2]

    def test_missing_bucket_raises(self, monkeypatch):
        instance = _new_optimizer()
        monkeypatch.delenv("DS_S3_BUCKET", raising=False)
        with pytest.raises(RuntimeError):
            instance._load_initial_per_question_scores()


class TestEvaluationScoresDropPerQuestion:
    """_compute_evaluation_node no longer puts *_per_question into the persisted evaluation_scores."""

    def test_per_question_is_absent_from_evaluation_scores(self, monkeypatch):
        from shared import materialization_orchestrator as module

        # Bucket unset → the sibling-file write is skipped (nothing to mock), leaving only the
        # evaluation_scores shape under test.
        monkeypatch.delenv("DS_S3_BUCKET", raising=False)
        instance = MaterializationOrchestrator(config=DSConfig(), session_id="sess")

        def _fake_judge(**_kwargs):
            return {
                "averages": {
                    "Correctness": 0.8,
                    "Completeness": 0.7,
                    "Faithfulness": 0.9,
                    "Helpfulness": 0.75,
                },
                "per_question_scores": [{"Correctness": 0.8}],
            }

        monkeypatch.setattr(module, "compute_llm_judge_scores", _fake_judge)

        answers = [
            {"generated_answer": "the sky is blue", "ground_truth_answer": "the sky is blue"},
        ]
        result = instance._compute_evaluation_node(
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase_key="materialize_0",
            training_answers=answers,
            validation_answers=answers,
        )

        scores = result["evaluation_scores"]
        assert "training_per_question" not in scores
        assert "validation_per_question" not in scores
        assert "training_composite" in scores
        assert "validation_metrics" in scores
