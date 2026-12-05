"""What MaterializationOrchestrator.run passes to its nodes and hands back.

run() used to take a plain dict and each of the four nodes re-ran ExperimentConfig(**...) on it,
so one experiment was validated four times and the type annotation could not say the dict had to
be a valid config. Validation now happens once, at the caller. These tests pin both halves of
that seam: the nodes receive the model itself, and the return value is still the JSON-ready dict
that pipeline_state.json and the experiment history are built from.

The four nodes are stubbed. Their internals are covered by test_materialization_qa_wiring; what
is under test here is the plumbing between them.
"""

import json

import pytest

from shared.config import DSConfig
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.models import ExperimentConfig

KB_ID = "TESTKB00001"


@pytest.fixture
def config():
    """The experiment under test, carrying a value per node to assert against."""
    return ExperimentConfig(
        generator_model="claude-sonnet-v4.5",
        retriever_k=7,
        prompt_template="original prompt",
        persona="IT support assistant",
    )


@pytest.fixture
def orchestrator(monkeypatch):
    """An orchestrator whose four nodes record the experiment_config they were handed."""
    instance = MaterializationOrchestrator(config=DSConfig(), session_id="test-session")
    seen = {}

    def record(name, result):
        def node(*, experiment_config, **_kwargs):
            seen[name] = experiment_config
            return result

        return node

    monkeypatch.setattr(instance, "_ingest_kb_node", record("ingest", {"kb_id": KB_ID}))
    monkeypatch.setattr(
        instance,
        "_execute_experiment_node",
        record("execute", {"training_answers": [{"a": 1}], "validation_answers": [{"a": 2}]}),
    )
    monkeypatch.setattr(instance, "_dspy_optimization_node", record("dspy", {}))
    monkeypatch.setattr(
        instance,
        "_compute_evaluation_node",
        record("evaluate", {"evaluation_scores": {"validation_composite": 0.86}}),
    )
    instance.seen = seen
    return instance


def _run(orchestrator, config, **overrides):
    """Drive one full run with the stubbed nodes."""
    kwargs = {
        "experiment_config": config,
        "split_results": {"train_qa_path": "s3://amzn-s3-demo-bucket/train.jsonl"},
        "phase_key": "materialize_1",
        "run_dspy": False,
    }
    kwargs.update(overrides)
    return orchestrator.run(**kwargs)


class TestNodesReceiveTheModel:
    """Each node gets the parsed model, so none of them has to parse it again."""

    def test_every_node_is_handed_an_experiment_config(self, orchestrator, config):
        _run(orchestrator, config, run_dspy=True)
        assert set(orchestrator.seen) == {"ingest", "execute", "dspy", "evaluate"}
        for name, received in orchestrator.seen.items():
            assert isinstance(received, ExperimentConfig), f"{name} was handed {type(received)}"

    def test_it_is_the_same_object_not_a_reparse(self, orchestrator, config):
        """A re-parse would produce an equal but distinct object, and could silently drop keys."""
        _run(orchestrator, config)
        for name in ("ingest", "execute", "evaluate"):
            assert orchestrator.seen[name] is config, f"{name} received a copy, not the original"

    def test_the_dspy_node_is_skipped_when_not_requested(self, orchestrator, config):
        _run(orchestrator, config, run_dspy=False)
        assert "dspy" not in orchestrator.seen


class TestTheReturnValueStaysJson:
    """Callers persist this into pipeline_state.json and the experiment history."""

    def test_experiment_config_comes_back_as_a_dict(self, orchestrator, config):
        result = _run(orchestrator, config)
        assert isinstance(result["experiment_config"], dict)

    def test_the_whole_result_is_json_serialisable(self, orchestrator, config):
        """run_single_experiment prints this to stdout with json.dumps."""
        result = _run(orchestrator, config)
        assert json.loads(json.dumps(result))["experiment_config"]["retriever_k"] == 7

    def test_the_dump_round_trips_back_into_the_model(self, orchestrator, config):
        result = _run(orchestrator, config)
        assert ExperimentConfig(**result["experiment_config"]) == config

    def test_the_scores_and_kb_id_are_carried_through(self, orchestrator, config):
        result = _run(orchestrator, config)
        assert result["evaluation_scores"] == {"validation_composite": 0.86}
        assert result["kb_id"] == KB_ID


class TestDspyReplacesTheConfig:
    """When DSPy improves the prompt, the evaluation node must score the new one."""

    def test_the_updated_config_reaches_the_evaluation_node(self, orchestrator, config):
        updated = config.model_copy(update={"prompt_template": "optimized prompt"})
        orchestrator._dspy_optimization_node = lambda **_kwargs: {
            "optimized_prompt": "optimized prompt",
            "experiment_config": updated,
        }

        result = _run(orchestrator, config, run_dspy=True)

        assert orchestrator.seen["evaluate"].prompt_template == "optimized prompt"
        assert result["experiment_config"]["prompt_template"] == "optimized prompt"
        assert result["optimized_prompt"] == "optimized prompt"

    def test_no_improvement_leaves_the_original_config(self, orchestrator, config):
        """An empty dspy result means the prompt did not change."""
        result = _run(orchestrator, config, run_dspy=True)
        assert orchestrator.seen["evaluate"] is config
        assert result["experiment_config"]["prompt_template"] == "original prompt"
