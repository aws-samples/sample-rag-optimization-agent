"""Unit tests that the report states the pipeline's results as they were measured.

A DSPy adoption replaces the winning experiment's validation scores with the DSPy
prompt's scores. The report must still show the experiment's own score, the DSPy
score, and a before-and-after that uses the same kind of score on both sides.
"""

import logging
from unittest.mock import MagicMock

from ds_agent.agents.results_agent import ResultsAgent
from ds_agent.context import Context
from ds_agent.tools.orchestrator_tools import OrchestratorTools
from shared.circuit_breaker import CircuitBreakerState

BASELINE_VAL = 0.8258
DSPY_VAL = 0.8309
TEST = 0.8156
BASE_METRICS = {
    "recall_over_words": 0.88,
    "correctness": 0.74,
    "completeness": 0.78,
    "faithfulness": 0.86,
    "helpfulness": 0.70,
}
DSPY_METRICS = {**BASE_METRICS, "correctness": 0.80}
TEST_METRICS = {
    "recall_over_words": 0.853,
    "correctness": 0.7917,
    "completeness": 0.798,
    "faithfulness": 0.8306,
    "helpfulness": 0.6926,
}


class _FakeCtx:
    def __init__(self):
        self.entries = []

    def append_log(self, phase, action, detail=""):
        self.entries.append((phase, action, detail))


def _retrigger(monkeypatch, dspy_score, dspy_metrics):
    """Run the real _retrigger_dspy against a stubbed DSPy run and return the orchestrator."""
    from shared import optimization_orchestrator as module
    from shared.config import DSConfig
    from shared.models import ExperimentConfig

    inst = module.OptimizationOrchestrator.__new__(module.OptimizationOrchestrator)
    inst.circuit_breaker = CircuitBreakerState()
    inst.post_sweep_step = ""
    inst.logger = logging.getLogger("test.report_accuracy")
    inst.ctx = _FakeCtx()
    inst.config = DSConfig()
    inst.factory = None
    inst.session_id = "test-session"
    inst.current_best_prompt = ""
    inst.prompt_template_version = "v1"
    inst.dspy_trigger_count = 0
    inst.optimization_split_results = {}
    inst.experiment_history = [
        {
            "experiment_id": "exp-001",
            "config": ExperimentConfig(
                generator_model="claude-sonnet-v4.5"
            ).model_dump(),
            "validation_composite": BASELINE_VAL,
            "validation_metrics": dict(BASE_METRICS),
        }
    ]
    monkeypatch.setattr(inst, "_best_experiment_index", lambda: 0)
    monkeypatch.setattr(inst, "_load_persisted_answers", lambda _idx: None)
    monkeypatch.setattr(
        module.MaterializationOrchestrator,
        "run",
        lambda self, **kwargs: {
            "optimized_prompt": "A NEW PROMPT",
            "evaluation_scores": {
                "validation_composite": dspy_score,
                "validation_metrics": dspy_metrics,
            },
        },
    )
    inst._retrigger_dspy("KB1", "test")
    return inst


class TestAdoptionKeepsTheOriginalScores:
    def test_an_adopted_prompt_keeps_the_experiment_s_own_scores(self, monkeypatch):
        entry = _retrigger(monkeypatch, DSPY_VAL, DSPY_METRICS).experiment_history[0]
        assert entry["dspy_adopted"] is True
        assert entry["incumbent_validation_composite"] == BASELINE_VAL
        assert entry["incumbent_validation_metrics"] == BASE_METRICS
        # The authoritative scores now describe the adopted prompt, composite and
        # dimensions together.
        assert entry["validation_composite"] == DSPY_VAL
        assert entry["validation_metrics"] == DSPY_METRICS
        assert entry["dspy_validation_metrics"] == DSPY_METRICS

    def test_a_rejected_prompt_leaves_the_scores_alone(self, monkeypatch):
        entry = _retrigger(monkeypatch, 0.80, DSPY_METRICS).experiment_history[0]
        assert entry["dspy_adopted"] is False
        assert entry["validation_composite"] == BASELINE_VAL
        assert entry["validation_metrics"] == BASE_METRICS
        assert entry["incumbent_validation_composite"] == BASELINE_VAL


def _adopted_ctx(tmp_path, *, with_incumbent_field=True) -> Context:
    """A finished session whose baseline won and took a DSPy prompt."""
    winner = {
        "experiment_id": "exp-001",
        "config": {"chunking_strategy": "FIXED_SIZE", "chunk_size_tokens": 1024},
        "validation_composite": DSPY_VAL,
        "validation_metrics": DSPY_METRICS,
        "dspy_validation_composite": DSPY_VAL,
        "dspy_prompt_version": "v2",
        "dspy_adopted": True,
        "prompt_version": "v2",
        "prompt_template": "A NEW PROMPT",
    }
    if with_incumbent_field:
        winner["incumbent_validation_composite"] = BASELINE_VAL
        winner["incumbent_validation_metrics"] = BASE_METRICS
        winner["dspy_validation_metrics"] = DSPY_METRICS
    loser = {
        "experiment_id": "exp-002",
        "config": {"chunking_strategy": "FIXED_SIZE", "chunk_size_tokens": 768},
        "validation_composite": 0.7699,
    }
    return Context(
        data_source="s3://amzn-s3-demo-bucket/d",
        ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
        project_dir=str(tmp_path),
        session_id="test-session",
        score_target=0.9,
        best_validation_composite=DSPY_VAL,
        experiment_history=[winner, loser],
        initial_evaluation_scores={
            "validation_composite": BASELINE_VAL,
            "validation_metrics": BASE_METRICS,
        },
        test_scores={"test_composite": TEST, "test_metrics": TEST_METRICS},
    )


def _markdown(ctx: Context) -> str:
    tools = OrchestratorTools(factory=type("Factory", (), {"ctx": ctx})())
    return tools._build_report_from_state(ctx, {})


class TestTheMarkdownReport:
    def test_the_incumbent_is_the_score_before_dspy(self, tmp_path):
        md = _markdown(_adopted_ctx(tmp_path))
        assert f"| Incumbent composite | {BASELINE_VAL:.4f} |" in md
        assert f"| DSPy re-eval composite | {DSPY_VAL:.4f} |" in md

    def test_the_history_row_shows_both_scores(self, tmp_path):
        md = _markdown(_adopted_ctx(tmp_path))
        assert f"| exp-001 | {BASELINE_VAL:.4f} → {DSPY_VAL:.4f} (DSPy v2) |" in md

    def test_progression_runs_from_the_baseline_to_the_best(self, tmp_path):
        md = _markdown(_adopted_ctx(tmp_path))
        assert f"**Starting score** (baseline, validation): {BASELINE_VAL:.4f}" in md
        assert f"**Best score** (validation): {DSPY_VAL:.4f}" in md
        assert f"**Improvement**: {DSPY_VAL - BASELINE_VAL:+.4f}" in md
        assert "Final score" not in md  # the last experiment's score is not a result

    def test_the_test_section_lists_every_dimension(self, tmp_path):
        md = _markdown(_adopted_ctx(tmp_path))
        assert f"| **Composite** | **{TEST:.4f}** |" in md
        assert "| Correctness | 0.7917 |" in md
        assert "| Helpfulness | 0.6926 |" in md

    def test_runs_saved_before_the_field_existed_recover_the_baseline(self, tmp_path):
        md = _markdown(_adopted_ctx(tmp_path, with_incumbent_field=False))
        assert f"| Incumbent composite | {BASELINE_VAL:.4f} |" in md
        assert f"**Starting score** (baseline, validation): {BASELINE_VAL:.4f}" in md


def _agent_calls(ctx: Context):
    """Run the results agent's tool sequence and return what each tool was called with."""
    summary = MagicMock(__name__="summary_generation_tool", return_value="{}")
    perf = MagicMock(__name__="performance_analysis_tool", return_value="{}")
    report = MagicMock(__name__="report_generation_tool", return_value="{}")
    agent = ResultsAgent(model=MagicMock(), tools=[summary, perf, report], ctx=ctx)
    agent._narrative_pass = lambda *a, **k: None
    agent.run()
    return perf.call_args.kwargs, report.call_args.kwargs


class TestTheResultsAgentInputs:
    def test_the_target_is_judged_on_the_test_score(self, tmp_path):
        _perf, report = _agent_calls(_adopted_ctx(tmp_path))
        target = report["target_assessment"]
        assert target["final_accuracy"] == TEST
        assert target["accuracy_gap"] == 0.9 - TEST

    def test_the_baseline_is_its_own_score_before_dspy(self, tmp_path):
        perf, _report = _agent_calls(_adopted_ctx(tmp_path))
        assert perf["baseline_results"]["validation_composite"] == BASELINE_VAL
        assert perf["baseline_results"]["validation_metrics"] == BASE_METRICS
        assert perf["validation_results"]["validation_composite"] == DSPY_VAL

    def test_older_runs_leave_out_dimension_scores_they_never_stored(self, tmp_path):
        perf, _report = _agent_calls(_adopted_ctx(tmp_path, with_incumbent_field=False))
        assert perf["baseline_results"]["validation_composite"] == BASELINE_VAL
        assert "validation_metrics" not in perf["validation_results"]

    def test_the_dspy_note_for_the_narrative_uses_the_score_before_dspy(self, tmp_path):
        agent = ResultsAgent(model=MagicMock(), tools=[], ctx=_adopted_ctx(tmp_path))
        note = agent._dspy_adoption_note()
        assert f"ADOPTED over the incumbent (composite {BASELINE_VAL:.4f})" in note

    def test_the_summary_scores_each_experiment_by_its_own_result(self, tmp_path):
        summary = MagicMock(__name__="summary_generation_tool", return_value="{}")
        perf = MagicMock(__name__="performance_analysis_tool", return_value="{}")
        report = MagicMock(__name__="report_generation_tool", return_value="{}")
        ctx = _adopted_ctx(tmp_path)
        agent = ResultsAgent(model=MagicMock(), tools=[summary, perf, report], ctx=ctx)
        agent._narrative_pass = lambda *a, **k: None
        agent.run()
        sent = summary.call_args.kwargs["optimization_history"]
        assert sent[0]["own_validation_composite"] == BASELINE_VAL
        # The pipeline's best is unchanged.
        assert sent[0]["validation_composite"] == DSPY_VAL


class TestTheSummaryAndReportTools:
    def test_score_progression_uses_own_scores(self):
        from ds_agent.tools.results_tools import _compile_optimization_summary

        history = [
            {
                "validation_composite": DSPY_VAL,
                "own_validation_composite": BASELINE_VAL,
            },
            {"validation_composite": 0.7699},
        ]
        out = _compile_optimization_summary(history, {"test_composite": TEST}, 0.9)
        assert out["optimization_journey"]["score_progression"] == [
            BASELINE_VAL,
            0.7699,
        ]
        assert out["optimization_summary"]["best_validation_composite"] == DSPY_VAL

    def test_the_winning_kb_id_reaches_the_report(self):
        from ds_agent.tools.results_tools import _generate_report

        out = _generate_report(
            {},
            {},
            {"winning_kb_id": "KB123", "best_config": {}},
            {"final_accuracy": TEST},
        )
        assert out["deployment_info"]["winning_kb_id"] == "KB123"


class TestOlderRunsShowWhatIsKnown:
    def test_an_adopted_non_baseline_winner_shows_n_a_not_a_wrong_score(self, tmp_path):
        ctx = _adopted_ctx(tmp_path, with_incumbent_field=False)
        # Make the adopted winner the second experiment; its original is lost.
        base, win = ctx.experiment_history[1], ctx.experiment_history[0]
        base["validation_composite"] = 0.70
        win["experiment_id"] = "exp-002"
        ctx.experiment_history = [base, win]
        md = _markdown(ctx)
        assert "| Incumbent composite | n/a |" in md
        assert f"| exp-002 | n/a → {DSPY_VAL:.4f} (DSPy v2) |" in md


class TestRepeatedRetriggers:
    def test_a_later_rejected_attempt_keeps_the_adopted_record(self, monkeypatch):
        from shared import optimization_orchestrator as module

        inst = _retrigger(monkeypatch, DSPY_VAL, DSPY_METRICS)  # v2 adopted
        monkeypatch.setattr(
            module.MaterializationOrchestrator,
            "run",
            lambda self, **kwargs: {
                "optimized_prompt": "A THIRD PROMPT",
                "evaluation_scores": {
                    "validation_composite": 0.8290,
                    "validation_metrics": BASE_METRICS,
                },
            },
        )
        inst._retrigger_dspy("KB1", "again")  # v3 rejected: 0.8290 < 0.8309
        entry = inst.experiment_history[0]
        assert entry["dspy_adopted"] is True
        assert entry["dspy_validation_composite"] == DSPY_VAL
        assert entry["dspy_prompt_version"] == "v2"
        assert entry["validation_composite"] == DSPY_VAL
        assert entry["incumbent_validation_composite"] == BASELINE_VAL

    def test_missing_dspy_dimension_scores_are_not_mixed_with_old_ones(
        self, monkeypatch
    ):
        entry = _retrigger(monkeypatch, DSPY_VAL, {}).experiment_history[0]
        assert entry["validation_composite"] == DSPY_VAL
        assert entry["validation_metrics"] == {}  # not the pre-DSPy dimensions


def test_the_test_result_records_how_many_questions_it_scored(monkeypatch):
    # The report's confidence interval needs the real question count.
    from shared import optimization_orchestrator as module
    from shared.config import DSConfig
    from shared.models import ExperimentConfig

    inst = module.OptimizationOrchestrator.__new__(module.OptimizationOrchestrator)
    inst.circuit_breaker = CircuitBreakerState()
    inst.post_sweep_step = ""
    inst.logger = logging.getLogger("test.report_accuracy")
    inst.ctx = _FakeCtx()
    inst.config = DSConfig()
    inst.factory = None
    inst.session_id = "test-session"
    inst.split_results = {"test_qa_path": "s3://amzn-s3-demo-bucket/test.jsonl"}
    inst._s3_bucket = "b"
    inst.experiment_history = [
        {"experiment_id": "exp-001", "validation_composite": 0.8}
    ]
    questions = [{"question": f"q{i}", "ground_truth_answer": "a"} for i in range(7)]
    answers = [{**q, "generated_answer": "a"} for q in questions]
    monkeypatch.setattr(inst, "_load_jsonl", lambda _path: questions)
    monkeypatch.setattr(
        module.MaterializationOrchestrator,
        "_run_qa_against_kb",
        lambda self, **kwargs: (answers, {}),
    )
    monkeypatch.setattr(
        module,
        "compute_llm_judge_scores",
        lambda **kwargs: {"per_question_scores": [], "averages": {}},
    )
    monkeypatch.setattr(
        module,
        "aggregate_per_question_composite",
        lambda *a, **k: {"composite": 0.8},
    )
    out = inst._run_test_set_evaluation(
        ExperimentConfig(generator_model="claude-sonnet-v4.5"), "KB1"
    )
    assert out["sample_size"] == 7


class TestEdgeCasesFromReview:
    def test_a_lost_baseline_score_does_not_stop_the_report(self, tmp_path):
        # An adopted baseline with no kept original and no initial scores must still
        # produce a report rather than a TypeError in the analysis.
        from ds_agent.tools.results_tools import _generate_performance_analysis

        ctx = _adopted_ctx(tmp_path, with_incumbent_field=False)
        ctx.initial_evaluation_scores = {}
        perf, _report = _agent_calls(ctx)
        _generate_performance_analysis(
            perf["final_test_results"],
            perf["baseline_results"],
            perf["validation_results"],
        )

    def test_baseline_dimensions_come_from_the_initial_scores_when_missing(
        self, tmp_path
    ):
        ctx = _adopted_ctx(tmp_path)
        first = ctx.experiment_history[0]
        for key in ("incumbent_validation_metrics", "validation_metrics"):
            first.pop(key, None)
        first["dspy_adopted"] = False
        perf, _report = _agent_calls(ctx)
        assert perf["baseline_results"]["validation_metrics"] == BASE_METRICS

    def test_an_unknown_own_score_is_left_out_of_the_journey(self):
        from ds_agent.tools.results_tools import _compile_optimization_summary

        history = [
            {"validation_composite": 0.70},
            {"validation_composite": DSPY_VAL, "own_validation_composite": None},
        ]
        out = _compile_optimization_summary(history, {"test_composite": TEST}, 0.9)
        assert out["optimization_journey"]["score_progression"] == [0.70]
        # The best experiment is still the one the pipeline kept.
        assert out["optimization_journey"]["experiments_to_best"] == 2

    def test_the_executive_summary_names_what_the_improvement_compares(self, tmp_path):
        from ds_agent.tools.results_tools import (
            _generate_performance_analysis,
            _generate_report,
        )

        perf_args, _ = _agent_calls(_adopted_ctx(tmp_path))
        perf = _generate_performance_analysis(
            perf_args["final_test_results"],
            perf_args["baseline_results"],
            perf_args["validation_results"],
        )
        summary = _generate_report({}, perf, {}, {"final_accuracy": TEST})[
            "executive_summary"
        ]
        assert summary["baseline_validation_composite"] == BASELINE_VAL
        assert summary["winner_validation_composite"] == DSPY_VAL
