"""The gate that decides whether an end-of-optimization DSPy prompt reaches the winning config.

The gate used to read ``prompt_changed``, which only reports that the text differs. Every recorded
run carries an empty ``prompt_template``, so any non-empty DSPy output satisfied that condition and
the winner's config was overwritten regardless of score. Step 5 then evaluated the test set under a
prompt that had measured worse than the one the reported best_validation_composite came from, and
the final report paired the two.

The gate now reads ``best_so_far_updated``, which ``_retrigger_dspy`` sets only when the DSPy
re-evaluation beat the incumbent. These tests pin both directions.
"""

import json
import logging

import pytest

from shared.circuit_breaker import CircuitBreakerState
from shared.models import ExperimentConfig
from shared.optimization_state import RetriggerDspyOutput


class FakeCtx:
    """Only the two members the tail of run() touches."""

    def __init__(self):
        self.optimization_iteration = 1  # non-zero so run() takes the resume branch
        self.entries = []

    def append_log(self, phase, action, detail=""):
        self.entries.append((phase, action, detail))


INCUMBENT = 0.8331188604689082
DSPY_WORSE = 0.8089827056006874
DSPY_BETTER = 0.8500000000000000

DSPY_PROMPT = "Answer the question accurately using only the provided context."


def _history(dspy_score=None):
    """One winning experiment, shaped as the loop records it, with an empty prompt_template."""
    entry = {
        "experiment_id": "exp-005",
        "config": ExperimentConfig(generator_model="claude-sonnet-v4.5").model_dump(),
        "kb_id": "PNNLQGTGQH",
        "training_composite": 0.8292,
        "validation_composite": INCUMBENT,
        "validation_metrics": {},
        "training_metrics": {},
        "kb_reused": False,
        "prompt_version": "v1",
        "failed": False,
        "error": None,
    }
    entry["config"]["prompt_template"] = ""
    if dspy_score is not None:
        entry["dspy_validation_composite"] = dspy_score
        entry["dspy_prompt_version"] = "v2"
    return [entry]


@pytest.fixture
def orchestrator(monkeypatch):
    """An orchestrator whose loop is already finished, so run() falls straight into step 4.

    Everything after the gate is stubbed: the test set evaluation records the config it was
    handed, which is the observable this gate controls.
    """
    from shared import optimization_orchestrator as module

    instance = module.OptimizationOrchestrator.__new__(module.OptimizationOrchestrator)
    instance.circuit_breaker = CircuitBreakerState()
    instance.post_sweep_step = ""
    instance.logger = logging.getLogger("test.dspy_gate")
    instance.ctx = FakeCtx()
    instance.dspy_mode = "end_only"
    instance.session_id = "test-session"
    instance.iteration = 6
    instance.done = True
    instance.budget_used = 13
    instance.budget_total = 13
    instance.agent_decision_log = []
    instance.experiment_history = _history()
    instance.current_best_prompt = ""

    monkeypatch.setattr(instance, "_restore_from_checkpoint", lambda: None)
    monkeypatch.setattr(module, "build_optimization_tools", lambda _self: ([], [False]))
    monkeypatch.setattr(instance, "_cleanup_knowledge_bases", lambda kb_id: None)
    monkeypatch.setattr(instance, "_save_experiment_history", lambda: None)
    monkeypatch.setattr(instance, "_persist_inner_loop_state", lambda: None)

    seen = {}

    def _fake_test_eval(best_config, winning_kb_id):
        seen["config"] = best_config
        seen["kb_id"] = winning_kb_id
        return {"test_composite": 0.8183}

    monkeypatch.setattr(instance, "_run_test_set_evaluation", _fake_test_eval)
    instance.seen = seen
    return instance


def _stub_retrigger(instance, monkeypatch, *, prompt_changed, best_so_far_updated, dspy_score):
    """Stand in for _retrigger_dspy, reproducing the state it leaves behind."""

    def _fake(target_kb_id, rationale):
        if prompt_changed:
            instance.current_best_prompt = DSPY_PROMPT
            instance.experiment_history[0]["dspy_validation_composite"] = dspy_score
            instance.experiment_history[0]["dspy_prompt_version"] = "v2"
            if best_so_far_updated is not None:
                instance.experiment_history[0]["validation_composite"] = best_so_far_updated
                instance.experiment_history[0]["prompt_version"] = "v2"
        return RetriggerDspyOutput(
            new_prompt_version="v2" if prompt_changed else "v1",
            prompt_changed=prompt_changed,
            best_so_far_updated=best_so_far_updated,
        )

    monkeypatch.setattr(instance, "_retrigger_dspy", _fake)


class TestAWorsePromptIsNotAdopted:
    """The regression: DSPy's text differed, scored 0.0241 lower, and was adopted anyway."""

    @pytest.fixture(autouse=True)
    def _arrange(self, orchestrator, monkeypatch):
        _stub_retrigger(
            orchestrator, monkeypatch,
            prompt_changed=True, best_so_far_updated=None, dspy_score=DSPY_WORSE,
        )
        self.result = orchestrator.run()
        self.instance = orchestrator

    def test_the_winning_config_keeps_its_own_prompt(self):
        assert self.instance.experiment_history[0]["config"]["prompt_template"] == ""

    def test_the_test_evaluation_runs_on_the_unmodified_prompt(self):
        """The prompt the headline score was measured under is the one the test set sees."""
        assert self.instance.seen["config"].prompt_template == ""

    def test_the_reported_best_config_matches_the_reported_score(self):
        assert self.result["best_config"]["prompt_template"] == ""
        assert self.instance.experiment_history[0]["validation_composite"] == INCUMBENT

    def test_the_dspy_score_is_still_recorded_for_audit(self):
        """Rejecting the prompt must not hide what DSPy measured."""
        assert self.instance.experiment_history[0]["dspy_validation_composite"] == DSPY_WORSE
        assert self.instance.experiment_history[0]["dspy_prompt_version"] == "v2"

    def test_the_attribution_stays_consistent(self):
        """prompt_version and the config's prompt describe the same thing."""
        assert self.instance.experiment_history[0]["prompt_version"] == "v1"


class TestABetterPromptIsAdopted:
    """The gate must not become a blanket refusal."""

    @pytest.fixture(autouse=True)
    def _arrange(self, orchestrator, monkeypatch):
        _stub_retrigger(
            orchestrator, monkeypatch,
            prompt_changed=True, best_so_far_updated=DSPY_BETTER, dspy_score=DSPY_BETTER,
        )
        self.result = orchestrator.run()
        self.instance = orchestrator

    def test_the_winning_config_takes_the_new_prompt(self):
        assert self.instance.experiment_history[0]["config"]["prompt_template"] == DSPY_PROMPT

    def test_the_test_evaluation_runs_on_the_new_prompt(self):
        assert self.instance.seen["config"].prompt_template == DSPY_PROMPT

    def test_the_returned_best_config_carries_it(self):
        assert self.result["best_config"]["prompt_template"] == DSPY_PROMPT

    def test_the_test_evaluation_names_the_adopted_version(self):
        # The test result reads the version from this config; the seed's "v1" would
        # name the wrong prompt.
        assert self.instance.seen["config"].prompt_template_version == "v2"


class TestAnUnchangedPromptIsNotAdopted:
    """DSPy returning nothing usable leaves prompt_changed False and no score to compare."""

    @pytest.fixture(autouse=True)
    def _arrange(self, orchestrator, monkeypatch):
        _stub_retrigger(
            orchestrator, monkeypatch,
            prompt_changed=False, best_so_far_updated=None, dspy_score=None,
        )
        self.result = orchestrator.run()
        self.instance = orchestrator

    def test_nothing_is_written(self):
        assert self.instance.experiment_history[0]["config"]["prompt_template"] == ""
        assert "dspy_validation_composite" not in self.instance.experiment_history[0]

    def test_the_rejection_log_survives_a_missing_dspy_score(self):
        """The else branch reads dspy_validation_composite with .get for exactly this case."""
        assert self.instance.seen["config"].prompt_template == ""


class TestTheRestOfTheTailIsUnaffected:
    """The gate change must not disturb what step 5 onward receive or report."""

    @pytest.fixture(autouse=True)
    def _arrange(self, orchestrator, monkeypatch):
        _stub_retrigger(
            orchestrator, monkeypatch,
            prompt_changed=True, best_so_far_updated=None, dspy_score=DSPY_WORSE,
        )
        self.result = orchestrator.run()
        self.instance = orchestrator

    def test_the_winning_kb_reaches_the_test_evaluation(self):
        assert self.instance.seen["kb_id"] == "PNNLQGTGQH"
        assert self.result["winning_kb_id"] == "PNNLQGTGQH"

    def test_the_completion_log_reports_the_incumbent_score(self):
        detail = json.loads(
            next(d for _, action, d in self.instance.ctx.entries if action == "optimization_complete")
        )
        assert detail["best_validation_composite"] == INCUMBENT
        assert detail["test_composite"] == 0.8183


class TestTheSavedTestResultNamesTheAdoptedPrompt:
    """End to end through run(): the test result that gets saved says which prompt ran.

    Only the model calls are stubbed; the adoption step, the real test-set evaluation
    and run()'s returned test_scores are the production code.
    """

    def test_served_prompt_version_is_the_adopted_one(self, orchestrator, monkeypatch):
        from shared import optimization_orchestrator as module

        _stub_retrigger(
            orchestrator, monkeypatch,
            prompt_changed=True, best_so_far_updated=DSPY_BETTER, dspy_score=DSPY_BETTER,
        )
        # Put the real test-set evaluation back, stubbing only what calls models.
        monkeypatch.setattr(
            orchestrator,
            "_run_test_set_evaluation",
            module.OptimizationOrchestrator._run_test_set_evaluation.__get__(orchestrator),
        )
        from shared.config import DSConfig

        orchestrator.config = DSConfig()
        orchestrator.factory = None
        orchestrator._s3_bucket = "b"
        orchestrator.split_results = {"test_qa_path": "s3://amzn-s3-demo-bucket/test.jsonl"}
        questions = [{"question": "q", "ground_truth_answer": "a"}]
        monkeypatch.setattr(orchestrator, "_load_jsonl", lambda _p: questions)
        monkeypatch.setattr(
            module.MaterializationOrchestrator, "__init__", lambda self, **k: None
        )
        monkeypatch.setattr(
            module.MaterializationOrchestrator,
            "_run_qa_against_kb",
            lambda self, **k: ([{**questions[0], "generated_answer": "a"}], {}),
        )
        monkeypatch.setattr(
            module, "compute_llm_judge_scores",
            lambda **k: {"per_question_scores": [], "averages": {}},
        )
        monkeypatch.setattr(
            module, "aggregate_per_question_composite", lambda *a, **k: {"composite": 0.8}
        )

        result = orchestrator.run()

        assert result["test_scores"]["served_prompt"] == DSPY_PROMPT
        assert result["test_scores"]["served_prompt_version"] == "v2"
