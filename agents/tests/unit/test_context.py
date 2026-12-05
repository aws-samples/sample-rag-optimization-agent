"""Unit tests for ds_agent.context — Context model, persistence, validation."""

import json
import tempfile
from pathlib import Path

import pytest

from ds_agent.context import Context, S3Paths, PHASE_ORDER


class TestS3Paths:
    """Tests for S3Paths dataclass."""

    def test_base_path(self):
        paths = S3Paths(bucket="amzn-s3-demo-bucket", session_id="sess-123")
        assert paths.base == "s3://amzn-s3-demo-bucket/sessions/sess-123"

    def test_splits_dir(self):
        paths = S3Paths(bucket="amzn-s3-demo-bucket", session_id="sess-123")
        assert paths.splits_dir == "s3://amzn-s3-demo-bucket/sessions/sess-123/splits"

    def test_split_path(self):
        paths = S3Paths(bucket="amzn-s3-demo-bucket", session_id="sess-123")
        assert paths.split_path("train_qa.jsonl") == "s3://amzn-s3-demo-bucket/sessions/sess-123/splits/train_qa.jsonl"

    def test_eval_dataset_path(self):
        paths = S3Paths(bucket="amzn-s3-demo-bucket", session_id="sess-123")
        assert paths.eval_dataset_path("exp-001") == "s3://amzn-s3-demo-bucket/sessions/sess-123/eval_datasets/exp-001_eval.jsonl"


class TestContextValidation:
    """Tests for Context field validation."""

    def test_score_target_clamp_high(self):
        ctx = Context(score_target=1.5)
        assert ctx.score_target == 1.0

    def test_score_target_clamp_low(self):
        ctx = Context(score_target=-0.5)
        assert ctx.score_target == 0.0

    def test_score_target_valid(self):
        ctx = Context(score_target=0.85)
        assert ctx.score_target == 0.85

    def test_max_experiments_clamp_high(self):
        ctx = Context(max_experiments=200)
        assert ctx.max_experiments == 100

    def test_max_experiments_clamp_low(self):
        ctx = Context(max_experiments=0)
        assert ctx.max_experiments == 1

    def test_max_experiments_valid(self):
        ctx = Context(max_experiments=50)
        assert ctx.max_experiments == 50

    def test_defaults(self):
        ctx = Context()
        assert ctx.score_target == 0.90
        assert ctx.max_experiments == 30
        assert ctx.data_source == ""
        assert ctx.ground_truth_dataset == ""
        assert ctx.phase_summaries == {}
        assert ctx.experiment_history == []
        assert ctx.log == []


class TestContextConfiguration:
    """Tests for has_valid_configuration()."""

    def test_invalid_when_empty(self):
        ctx = Context()
        assert ctx.has_valid_configuration() is False

    def test_invalid_with_only_data_source(self):
        ctx = Context(data_source="s3://amzn-s3-demo-bucket/docs/")
        assert ctx.has_valid_configuration() is False

    def test_invalid_with_only_ground_truth(self):
        ctx = Context(ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl")
        assert ctx.has_valid_configuration() is False

    def test_valid_with_both(self):
        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/docs/",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
        )
        assert ctx.has_valid_configuration() is True


class TestContextInvalidateDownstream:
    """Tests for invalidate_downstream()."""

    def setup_method(self):
        """Create a fully populated context."""
        self.ctx = Context(
            phase_summaries={
                "initialization": "done",
                "materialization": "done",
                "optimization": "done",
                "reporting": "done",
            },
            experiment_history=[{"id": "exp-001"}],
            best_config={"chunk_size": 512},
            winning_kb_id="kb-123",
            best_validation_composite=0.85,
            optimization_split_results={"train": []},
            optimization_iteration=5,
            optimization_budget_used=10,
            dspy_trigger_count=1,
            final_report={"summary": "test"},
            test_scores={"composite": 0.8},
        )

    def test_invalidate_from_initialization(self):
        """Invalidating from initialization clears everything downstream."""
        self.ctx.invalidate_downstream("initialization")
        assert "initialization" in self.ctx.phase_summaries
        assert "materialization" not in self.ctx.phase_summaries
        assert "optimization" not in self.ctx.phase_summaries
        assert "reporting" not in self.ctx.phase_summaries
        assert self.ctx.experiment_history == []
        assert self.ctx.best_config is None
        assert self.ctx.winning_kb_id == ""
        assert self.ctx.final_report is None
        assert self.ctx.test_scores is None

    def test_invalidate_from_optimization(self):
        """Invalidating from optimization clears optimization + reporting."""
        self.ctx.invalidate_downstream("optimization")
        assert "initialization" in self.ctx.phase_summaries
        assert "materialization" in self.ctx.phase_summaries
        assert "optimization" in self.ctx.phase_summaries
        assert "reporting" not in self.ctx.phase_summaries
        # Optimization fields cleared
        assert self.ctx.experiment_history == []
        assert self.ctx.best_config is None
        # Reporting cleared
        assert self.ctx.final_report is None

    def test_invalidate_from_reporting(self):
        """Invalidating from reporting clears reporting output (final_report) but preserves inputs (test_scores)."""
        self.ctx.invalidate_downstream("reporting")
        assert "reporting" in self.ctx.phase_summaries  # phase_summaries for reporting NOT cleared (it's at idx, not after)
        assert self.ctx.experiment_history == [{"id": "exp-001"}]  # preserved (optimization output)
        assert self.ctx.final_report is None  # reporting's own output — cleared
        assert self.ctx.test_scores == {"composite": 0.8}  # optimization output — preserved

    def test_invalidate_invalid_phase(self):
        """Invalid phase name does nothing."""
        self.ctx.invalidate_downstream("nonexistent")
        assert len(self.ctx.phase_summaries) == 4


class TestContextPersistence:
    """Tests for save_state() / load_state() round-trip."""

    def test_save_and_load_round_trip(self):
        """Property 5: save -> load produces equivalent fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                project_dir=tmpdir,
                data_source="s3://amzn-s3-demo-bucket/docs/",
                ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
                score_target=0.85,
                max_experiments=50,
                phase_summaries={"initialization": "split complete"},
                experiment_history=[{"id": "exp-001", "score": 0.7}],
                best_config={"chunk_size": 1024},
                winning_kb_id="kb-abc",
                best_validation_composite=0.82,
                optimization_iteration=3,
                optimization_budget_used=5,
            )
            ctx.append_log("initialization", "phase_complete", "done")
            ctx.save_state()

            # Load into fresh context
            ctx2 = Context(project_dir=tmpdir)
            loaded = ctx2.load_state()

            assert loaded is True
            assert ctx2.data_source == "s3://amzn-s3-demo-bucket/docs/"
            assert ctx2.ground_truth_dataset == "s3://amzn-s3-demo-bucket/qa.jsonl"
            assert ctx2.score_target == 0.85
            assert ctx2.max_experiments == 50
            assert ctx2.phase_summaries == {"initialization": "split complete"}
            assert ctx2.experiment_history == [{"id": "exp-001", "score": 0.7}]
            assert ctx2.best_config == {"chunk_size": 1024}
            assert ctx2.winning_kb_id == "kb-abc"
            assert ctx2.best_validation_composite == 0.82
            assert ctx2.optimization_iteration == 3
            assert ctx2.optimization_budget_used == 5
            assert len(ctx2.log) == 1
            assert ctx2.log[0]["phase"] == "initialization"

    def test_load_missing_file(self):
        """Missing pipeline_state.json starts fresh without crashing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            loaded = ctx.load_state()
            assert loaded is False
            assert ctx.data_source == ""

    def test_load_corrupt_json(self):
        """Corrupt JSON starts fresh without crashing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "pipeline_state.json"
            path.write_text("{{not valid json!!")
            ctx = Context(project_dir=tmpdir)
            loaded = ctx.load_state()
            assert loaded is False

    def test_save_keeps_empty_experiment_config_prompt_empty(self):
        """An empty experiment_config prompt_template is persisted as "" (its real value).

        experiment_config is a generation input, so the "default" display label must not leak into
        it: a reloaded config carrying the literal word would send it as the system prompt body.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                project_dir=tmpdir,
                session_id="sess-1",
                experiment_config={"chunk_size_tokens": 896, "prompt_template": ""},
            )
            ctx.save_state()

            data = json.loads((Path(tmpdir) / "pipeline_state.json").read_text())
            assert data["experiment_config"]["prompt_template"] == ""
            assert ctx.experiment_config["prompt_template"] == ""

    def test_save_preserves_non_empty_experiment_config_prompt(self):
        """A real experiment_config prompt is left as-is (only empty maps to "default")."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                project_dir=tmpdir,
                session_id="sess-2",
                experiment_config={"prompt_template": "You are a financial analyst..."},
            )
            ctx.save_state()

            data = json.loads((Path(tmpdir) / "pipeline_state.json").read_text())
            assert (
                data["experiment_config"]["prompt_template"]
                == "You are a financial analyst..."
            )

    def test_save_excludes_runtime_fields(self):
        """Runtime-only fields (except session_id) are not persisted.

        session_id IS persisted intentionally for resume support.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                project_dir=tmpdir,
                session_id="sess-xyz",
                user_command="/init",
            )
            ctx.save_state()

            data = json.loads((Path(tmpdir) / "pipeline_state.json").read_text())
            assert "project_dir" not in data
            assert "user_command" not in data
            assert "s3_paths" not in data
            # session_id IS persisted (for resume across restarts)
            assert data["session_id"] == "sess-xyz"


class TestContextAuditLog:
    """Tests for append_log()."""

    def test_append_log_shape(self):
        ctx = Context()
        ctx.append_log("initialization", "phase_start", "starting")
        assert len(ctx.log) == 1
        entry = ctx.log[0]
        assert entry["phase"] == "initialization"
        assert entry["action"] == "phase_start"
        assert entry["detail"] == "starting"
        assert "ts" in entry  # timestamp present

    def test_append_log_accumulates(self):
        ctx = Context()
        ctx.append_log("init", "start")
        ctx.append_log("init", "complete")
        ctx.append_log("opt", "start")
        assert len(ctx.log) == 3


class TestContextPriorPrompt:
    """Tests for prior_context_prompt()."""

    def test_empty_context(self):
        ctx = Context()
        assert ctx.prior_context_prompt() == ""

    def test_with_phases_and_score(self):
        ctx = Context(
            task_description="HR chatbot optimization",
            phase_summaries={"initialization": "47 docs split"},
            best_validation_composite=0.85,
            experiment_history=[{"id": "1"}, {"id": "2"}],
            winning_kb_id="kb-best",
        )
        prompt = ctx.prior_context_prompt()
        assert "HR chatbot" in prompt
        assert "initialization" in prompt
        assert "0.850" in prompt
        assert "Experiments run: 2" in prompt
        assert "kb-best" in prompt


class TestDspyCountRename:
    """State saved before the rename keeps its DSPy run count when loaded."""

    def test_old_field_name_is_read(self, tmp_path):
        ctx = Context(project_dir=str(tmp_path), session_id="s")
        ctx._apply_state_data({"dspy_retrigger_count": 2}, "s")
        assert ctx.dspy_trigger_count == 2

    def test_new_field_name_wins_when_both_are_present(self, tmp_path):
        ctx = Context(project_dir=str(tmp_path), session_id="s")
        ctx._apply_state_data({"dspy_trigger_count": 1, "dspy_retrigger_count": 3}, "s")
        assert ctx.dspy_trigger_count == 1

    def test_saved_state_uses_the_new_name(self, tmp_path):
        ctx = Context(project_dir=str(tmp_path), session_id="s")
        ctx.dspy_trigger_count = 1
        dumped = ctx.model_dump()
        assert dumped["dspy_trigger_count"] == 1
        assert "dspy_retrigger_count" not in dumped


class TestBuiltinPromptLabelDoesNotLeak:
    """The "default" display label must never reach the model as the prompt body.

    A reload used to turn an empty prompt_template into the literal word "default", which
    KnowledgeBaseRag then sent as the system prompt instead of DEFAULT_SYSTEM_PROMPT.
    """

    def test_saved_experiment_config_keeps_empty_prompt(self, tmp_path):
        ctx = Context(project_dir=str(tmp_path), session_id="s")
        ctx.experiment_config = {"generator_model": "claude-sonnet-v4.5", "prompt_template": ""}
        ctx.save_state()
        reloaded = Context(project_dir=str(tmp_path), session_id="s")
        reloaded.load_state()
        assert reloaded.experiment_config["prompt_template"] == ""

    def test_config_rebuilt_from_reloaded_state_serves_builtin_prompt(self, tmp_path):
        from unittest import mock

        from shared.kb_rag import DEFAULT_SYSTEM_PROMPT, OUTPUT_FORMAT_CONTRACT, KnowledgeBaseRag
        from shared.models import ExperimentConfig, ModelConfig

        ctx = Context(project_dir=str(tmp_path), session_id="s")
        ctx.experiment_config = {"generator_model": "claude-sonnet-v4.5", "prompt_template": ""}
        ctx.save_state()
        reloaded = Context(project_dir=str(tmp_path), session_id="s")
        reloaded.load_state()

        config = ExperimentConfig(**reloaded.experiment_config)
        with mock.patch("shared.kb_rag.get_boto3_session"):
            chain = KnowledgeBaseRag(
                kb_id="kb",
                model=ModelConfig(model_id="m"),
                retriever_k=config.retriever_k,
                search_type="HYBRID",
                persona="financial analyst assistant",
                system_prompt=config.prompt_template,
            )
        expected = (
            DEFAULT_SYSTEM_PROMPT.replace("{persona}", "financial analyst assistant")
            + OUTPUT_FORMAT_CONTRACT
        )
        assert chain.system_message == expected
        assert "default" not in chain.system_message.split("<output_format>")[0]

    def test_label_in_config_maps_to_empty(self):
        from shared.models import ExperimentConfig

        config = ExperimentConfig(generator_model="claude-sonnet-v4.5", prompt_template="default")
        assert config.prompt_template == ""

    def test_none_prompt_maps_to_empty(self):
        from shared.models import ExperimentConfig

        config = ExperimentConfig(generator_model="claude-sonnet-v4.5", prompt_template=None)
        assert config.prompt_template == ""

    def test_real_prompt_is_preserved(self):
        from shared.models import ExperimentConfig

        config = ExperimentConfig(
            generator_model="claude-sonnet-v4.5", prompt_template="Answer only in French."
        )
        assert config.prompt_template == "Answer only in French."
