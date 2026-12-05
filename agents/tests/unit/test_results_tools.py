"""Unit tests for ds_agent.tools.results_tools — deterministic reporting logic."""

import json
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.tools.results_tools import (
    build_results_tools,
    _compile_optimization_summary,
    _analyze_parameter_importance,
    _find_convergence_point,
    _generate_performance_analysis,
    _breakdown_performance_metrics,
    _calculate_confidence_intervals,
    _generate_report,
    _build_recommendations,
    V2_METRICS,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Test data fixtures
# ═══════════════════════════════════════════════════════════════════════════════

SAMPLE_EXPERIMENTS = [
    {
        "experiment_id": "exp-001",
        "validation_composite": 0.65,
        "config": {"chunk_size_tokens": 512, "retriever_k": 5, "chunking_strategy": "FIXED_SIZE"},
        "duration_seconds": 120,
    },
    {
        "experiment_id": "exp-002",
        "validation_composite": 0.72,
        "config": {"chunk_size_tokens": 1024, "retriever_k": 10, "chunking_strategy": "HIERARCHICAL"},
        "duration_seconds": 180,
    },
    {
        "experiment_id": "exp-003",
        "validation_composite": 0.78,
        "config": {"chunk_size_tokens": 1024, "retriever_k": 15, "chunking_strategy": "HIERARCHICAL"},
        "duration_seconds": 150,
    },
    {
        "experiment_id": "exp-004",
        "validation_composite": 0.76,
        "config": {"chunk_size_tokens": 2048, "retriever_k": 10, "chunking_strategy": "SEMANTIC"},
        "duration_seconds": 200,
    },
]

SAMPLE_TEST_RESULTS = {
    "test_composite": 0.75,
    "test_metrics": {
        "recall_over_words": 0.80,
        "correctness": 0.72,
        "completeness": 0.68,
        "faithfulness": 0.85,
        "helpfulness": 0.70,
    },
    "sample_size": 50,
}

SAMPLE_WINNER = {
    "experiment_id": "exp-003",
    "validation_composite": 0.78,
    "validation_metrics": {
        "recall_over_words": 0.80,
        "correctness": 0.72,
        "completeness": 0.68,
        "faithfulness": 0.85,
        "helpfulness": 0.70,
    },
}

SAMPLE_BASELINE = {
    "experiment_id": "exp-001",
    "validation_composite": 0.65,
    "validation_metrics": {
        "recall_over_words": 0.60,
        "correctness": 0.55,
        "completeness": 0.50,
        "faithfulness": 0.70,
        "helpfulness": 0.55,
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# Private helper tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestCompileOptimizationSummary:
    def test_basic_summary(self):
        result = _compile_optimization_summary(SAMPLE_EXPERIMENTS, SAMPLE_TEST_RESULTS, 0.80)
        summary = result["optimization_summary"]
        assert summary["total_experiments"] == 4
        assert summary["best_validation_composite"] == 0.78
        assert summary["final_test_composite"] == 0.75
        assert summary["target_achieved"] is False
        # Summed experiment time is not elapsed time; the report shows durations.
        assert "total_duration_hours" not in summary

    def test_target_achieved(self):
        result = _compile_optimization_summary(SAMPLE_EXPERIMENTS, SAMPLE_TEST_RESULTS, 0.70)
        assert result["optimization_summary"]["target_achieved"] is True

    def test_journey_progression(self):
        result = _compile_optimization_summary(SAMPLE_EXPERIMENTS, SAMPLE_TEST_RESULTS, 0.90)
        journey = result["optimization_journey"]
        assert journey["score_progression"] == [0.65, 0.72, 0.78, 0.76]
        assert journey["experiments_to_best"] == 3

    def test_parameter_analysis_included(self):
        result = _compile_optimization_summary(SAMPLE_EXPERIMENTS, SAMPLE_TEST_RESULTS, 0.90)
        assert "parameter_analysis" in result
        assert "parameter_importance_scores" in result["parameter_analysis"]


class TestAnalyzeParameterImportance:
    def test_identifies_impactful_params(self):
        result = _analyze_parameter_importance(SAMPLE_EXPERIMENTS)
        scores = result["parameter_importance_scores"]
        # chunk_size_tokens varies (512, 1024, 2048) with different scores
        assert "chunk_size_tokens" in scores
        assert "retriever_k" in scores

    def test_most_important_limited(self):
        result = _analyze_parameter_importance(SAMPLE_EXPERIMENTS)
        assert len(result["most_important_parameters"]) <= 5

    def test_single_experiment(self):
        result = _analyze_parameter_importance([SAMPLE_EXPERIMENTS[0]])
        assert result["parameter_importance_scores"] == {}


class TestFindConvergencePoint:
    def test_converging_scores(self):
        scores = [0.5, 0.6, 0.7, 0.75, 0.755, 0.758, 0.756]
        point = _find_convergence_point(scores)
        assert point is not None
        assert point >= 3  # converges around indices 3-5

    def test_no_convergence(self):
        scores = [0.1, 0.3, 0.5, 0.7, 0.9]
        point = _find_convergence_point(scores)
        assert point is None

    def test_too_few_scores(self):
        assert _find_convergence_point([0.5, 0.6]) is None


class TestGeneratePerformanceAnalysis:
    def test_basic_analysis(self):
        result = _generate_performance_analysis(
            SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, SAMPLE_WINNER
        )
        perf = result["performance_summary"]
        assert perf["final_test_composite"] == 0.75
        assert perf["baseline_composite"] == 0.65
        assert perf["winner_validation_composite"] == 0.78
        # Winner vs baseline, both on validation: 0.78 - 0.65.
        assert perf["absolute_improvement"] == pytest.approx(0.13, abs=0.001)
        assert perf["relative_improvement_percent"] == pytest.approx(20.0, abs=0.01)

    def test_improvement_never_mixes_the_test_score_in(self):
        # The baseline has no test score, so test minus baseline validation would
        # compare two question sets. Changing the test score must not move it.
        higher_test = {**SAMPLE_TEST_RESULTS, "test_composite": 0.99}
        a = _generate_performance_analysis(
            SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, SAMPLE_WINNER
        )
        b = _generate_performance_analysis(higher_test, SAMPLE_BASELINE, SAMPLE_WINNER)
        assert (
            a["performance_summary"]["absolute_improvement"]
            == b["performance_summary"]["absolute_improvement"]
        )

    def test_no_winner_means_no_improvement_figure(self):
        result = _generate_performance_analysis(SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, {})
        assert result["performance_summary"]["absolute_improvement"] is None
        assert result["performance_summary"]["relative_improvement_percent"] is None

    def test_metrics_breakdown(self):
        result = _generate_performance_analysis(
            SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, SAMPLE_WINNER
        )
        breakdown = result["metrics_breakdown"]
        for metric in V2_METRICS:
            assert metric in breakdown
            assert "final_value" in breakdown[metric]
            assert "baseline_value" in breakdown[metric]
            assert "improvement" in breakdown[metric]

    def test_validation_consistency(self):
        val = {"validation_composite": 0.80}
        result = _generate_performance_analysis(SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, val)
        consistency = result["validation_consistency"]
        assert consistency["validation_composite"] == 0.80
        assert consistency["val_test_gap"] == pytest.approx(0.05, abs=0.001)
        assert consistency["overfitting_risk"] is False

    def test_overfitting_detected(self):
        val = {"validation_composite": 0.90}
        result = _generate_performance_analysis(SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, val)
        assert result["validation_consistency"]["overfitting_risk"] is True

    def test_confidence_intervals(self):
        result = _generate_performance_analysis(SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, {})
        ci = result["confidence_intervals"]
        assert ci["composite_ci_lower"] < SAMPLE_TEST_RESULTS["test_composite"]
        assert ci["composite_ci_upper"] > SAMPLE_TEST_RESULTS["test_composite"]
        assert ci["confidence_level"] == 0.95


class TestBreakdownPerformanceMetrics:
    def test_correct_improvement(self):
        breakdown = _breakdown_performance_metrics(SAMPLE_WINNER, SAMPLE_BASELINE)
        recall = breakdown["recall_over_words"]
        assert recall["final_value"] == 0.80
        assert recall["baseline_value"] == 0.60
        assert recall["improvement"] == pytest.approx(0.20, abs=0.001)


    def test_missing_scores_on_either_side_give_no_breakdown(self):
        # A change computed against zeros would be a false claim.
        assert _breakdown_performance_metrics({}, SAMPLE_BASELINE) == {}
        assert _breakdown_performance_metrics(SAMPLE_WINNER, {}) == {}


class TestCalculateConfidenceIntervals:
    def test_basic(self):
        ci = _calculate_confidence_intervals(SAMPLE_TEST_RESULTS)
        assert 0 <= ci["composite_ci_lower"] <= ci["composite_ci_upper"] <= 1
        assert ci["sample_size"] == 50

    def test_an_unrecorded_sample_size_gives_no_interval(self):
        # Without the question count there is no honest interval to report.
        no_count = [{"test_composite": 0.5, "sample_size": 0}, {"test_composite": 0.5}]
        for results in no_count:
            ci = _calculate_confidence_intervals(results)
            assert ci["composite_ci_lower"] is None
            assert ci["composite_ci_upper"] is None


class TestGenerateReport:
    def test_report_structure(self):
        opt_summary = _compile_optimization_summary(SAMPLE_EXPERIMENTS, SAMPLE_TEST_RESULTS, 0.80)
        perf_analysis = _generate_performance_analysis(SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, {})
        deploy = {"best_config": {"chunk_size_tokens": 1024}, "kb_id": "kb-123"}
        target = {"final_accuracy": 0.75, "target_accuracy": 0.80, "accuracy_gap": 0.05}

        report = _generate_report(opt_summary, perf_analysis, deploy, target)

        assert report["executive_summary"]["status"] == "PARTIAL_SUCCESS"
        assert report["executive_summary"]["final_test_composite"] == 0.75
        assert "detailed_findings" in report
        assert "recommendations" in report
        assert "deployment_info" in report
        # winning_kb_id comes from deploy["kb_id"]
        assert report["deployment_info"]["winning_kb_id"] == "kb-123"

    def test_target_achieved_report(self):
        opt_summary = _compile_optimization_summary(SAMPLE_EXPERIMENTS, SAMPLE_TEST_RESULTS, 0.70)
        perf_analysis = _generate_performance_analysis(SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, {})
        deploy = {"best_config": {}, "winning_kb_id": "kb-456"}
        target = {"final_accuracy": 0.75, "target_accuracy": 0.70, "accuracy_gap": -0.05}

        report = _generate_report(opt_summary, perf_analysis, deploy, target)
        assert report["executive_summary"]["status"] == "SUCCESS"


class TestBuildRecommendations:
    def test_target_achieved(self):
        recs = _build_recommendations(True, {"accuracy_gap": -0.05})
        assert any("deploy" in r.lower() for r in recs)

    def test_target_not_achieved(self):
        recs = _build_recommendations(False, {"accuracy_gap": 0.05})
        assert any("gap" in r.lower() for r in recs)


# ═══════════════════════════════════════════════════════════════════════════════
# Tool closure tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestBuildResultsTools:
    def setup_method(self):
        self.ctx = MagicMock()
        self.session = MagicMock()
        self.config = MagicMock()

    @patch("ds_agent.tools.results_tools.get_boto3_client_config")
    def test_returns_three_tools(self, mock_config):
        tools = build_results_tools(self.ctx, self.session, self.config)
        assert len(tools) == 3
        names = [getattr(t, "__name__", str(t)) for t in tools]
        assert "summary_generation_tool" in names
        assert "performance_analysis_tool" in names
        assert "report_generation_tool" in names

    @patch("ds_agent.tools.results_tools.get_boto3_client_config")
    def test_summary_generation_tool_success(self, mock_config):
        tools = build_results_tools(self.ctx, self.session, self.config)
        summary_tool = tools[0]

        result_json = summary_tool(
            optimization_history=SAMPLE_EXPERIMENTS,
            final_test_results=SAMPLE_TEST_RESULTS,
            target_accuracy=0.80,
        )
        result = json.loads(result_json)
        assert "optimization_summary" in result
        assert result["optimization_summary"]["total_experiments"] == 4

    @patch("ds_agent.tools.results_tools.get_boto3_client_config")
    def test_summary_generation_tool_validation(self, mock_config):
        tools = build_results_tools(self.ctx, self.session, self.config)
        summary_tool = tools[0]

        with pytest.raises(ValueError, match="non-empty list"):
            summary_tool(optimization_history=[], final_test_results=SAMPLE_TEST_RESULTS, target_accuracy=0.8)

        with pytest.raises(ValueError, match="non-empty dictionary"):
            summary_tool(optimization_history=SAMPLE_EXPERIMENTS, final_test_results={}, target_accuracy=0.8)

        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            summary_tool(optimization_history=SAMPLE_EXPERIMENTS, final_test_results=SAMPLE_TEST_RESULTS, target_accuracy=1.5)

    @patch("ds_agent.tools.results_tools.get_boto3_client_config")
    def test_performance_analysis_tool_success(self, mock_config):
        tools = build_results_tools(self.ctx, self.session, self.config)
        perf_tool = tools[1]

        result_json = perf_tool(
            final_test_results=SAMPLE_TEST_RESULTS,
            baseline_results=SAMPLE_BASELINE,
            validation_results=SAMPLE_WINNER,
        )
        result = json.loads(result_json)
        assert "performance_summary" in result
        assert result["performance_summary"]["absolute_improvement"] > 0

    @patch("ds_agent.tools.results_tools.get_boto3_client_config")
    def test_performance_analysis_tool_validation(self, mock_config):
        tools = build_results_tools(self.ctx, self.session, self.config)
        perf_tool = tools[1]

        with pytest.raises(ValueError, match="non-empty dictionary"):
            perf_tool(final_test_results={}, baseline_results=SAMPLE_BASELINE)

        with pytest.raises(ValueError, match="non-empty dictionary"):
            perf_tool(final_test_results=SAMPLE_TEST_RESULTS, baseline_results={})

    @patch("ds_agent.tools.results_tools.get_boto3_client_config")
    def test_report_generation_tool_success(self, mock_config):
        tools = build_results_tools(self.ctx, self.session, self.config)
        report_tool = tools[2]

        opt_summary = _compile_optimization_summary(SAMPLE_EXPERIMENTS, SAMPLE_TEST_RESULTS, 0.80)
        perf_analysis = _generate_performance_analysis(SAMPLE_TEST_RESULTS, SAMPLE_BASELINE, {})

        result_json = report_tool(
            optimization_summary=opt_summary,
            performance_analysis=perf_analysis,
            deployment_recommendations={"best_config": {}, "kb_id": "kb-123"},
            target_assessment={"final_accuracy": 0.75, "target_accuracy": 0.80, "accuracy_gap": 0.05},
        )
        result = json.loads(result_json)
        assert "executive_summary" in result
        assert result["executive_summary"]["status"] == "PARTIAL_SUCCESS"

    @patch("ds_agent.tools.results_tools.get_boto3_client_config")
    def test_report_generation_tool_validation(self, mock_config):
        tools = build_results_tools(self.ctx, self.session, self.config)
        report_tool = tools[2]

        with pytest.raises(ValueError, match="cannot be empty"):
            report_tool(optimization_summary={}, performance_analysis={"a": 1},
                        deployment_recommendations={"a": 1}, target_assessment={"a": 1})
