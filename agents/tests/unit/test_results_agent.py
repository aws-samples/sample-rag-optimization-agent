"""Unit tests for ds_agent.agents.results_agent — deterministic tool + narrative."""

import json
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from ds_agent.agents.results_agent import ResultsAgent, MAX_TOOL_RETRIES
from ds_agent.context import Context


def _make_ctx(**overrides):
    """Build a Context with realistic optimization state."""
    defaults = {
        "data_source": "s3://amzn-s3-demo-bucket/data/",
        "ground_truth_dataset": "s3://amzn-s3-demo-bucket/qa.jsonl",
        "score_target": 0.80,
        "best_validation_composite": 0.78,
        "winning_kb_id": "kb-test-123",
        "experiment_history": [
            {"experiment_id": "exp-001", "validation_composite": 0.65, "config": {"k": 5}, "duration_seconds": 100},
            {"experiment_id": "exp-002", "validation_composite": 0.72, "config": {"k": 10}, "duration_seconds": 120},
            {"experiment_id": "exp-003", "validation_composite": 0.78, "config": {"k": 15}, "duration_seconds": 150},
        ],
        "test_scores": {
            "test_composite": 0.75,
            "test_metrics": {"recall_over_words": 0.80, "correctness": 0.72},
            "sample_size": 50,
        },
        "best_config": {"chunk_size_tokens": 1024, "retriever_k": 15},
    }
    defaults.update(overrides)
    return Context(**defaults)


def _make_results_agent(ctx=None, tools=None):
    """Build a ResultsAgent with mocked model and tools."""
    if ctx is None:
        ctx = _make_ctx()
    model = MagicMock()
    if tools is None:
        # Create 3 mock tools with correct names
        summary_tool = MagicMock(__name__="summary_generation_tool")
        summary_tool.return_value = json.dumps({"optimization_summary": {"total_experiments": 3}})
        perf_tool = MagicMock(__name__="performance_analysis_tool")
        perf_tool.return_value = json.dumps({"performance_summary": {"final_test_composite": 0.75}})
        report_tool = MagicMock(__name__="report_generation_tool")
        report_tool.return_value = json.dumps({"executive_summary": {"status": "PARTIAL_SUCCESS"}})
        tools = [summary_tool, perf_tool, report_tool]

    agent = ResultsAgent(model=model, tools=tools, ctx=ctx)
    return agent


class TestResultsAgentPostInit:
    def test_tools_moved_to_results_tools(self):
        agent = _make_results_agent()
        # After __post_init__, self.tools should be empty, _results_tools has them
        assert agent.tools == []
        assert len(agent._results_tools) == 3

    def test_prompt_methods(self):
        agent = _make_results_agent()
        assert "technical writer" in agent._role()
        assert "IMPORTANT CONSTRAINTS" in agent._task()
        assert "executive_summary" in agent._output()
        assert "MUST appear" in agent._guidelines()

    def test_guidelines_with_extra_instructions(self):
        ctx = _make_ctx()
        model = MagicMock()
        agent = ResultsAgent(model=model, tools=[], ctx=ctx, extra_instructions="Focus on cost analysis")
        assert "Focus on cost analysis" in agent._guidelines()

    def test_user_prompt(self):
        agent = _make_results_agent()
        user = agent._user()
        assert "0.8" in user  # score target (may be 0.8 or 0.80)
        assert "0.78" in user  # best composite
        assert "kb-test-123" in user


class TestInvokeToolWithRetry:
    def test_success_first_attempt(self):
        agent = _make_results_agent()
        tool_fn = MagicMock(return_value="result")
        result = agent._invoke_tool_with_retry(tool_fn, {"a": 1}, "test_step")
        assert result == "result"
        assert tool_fn.call_count == 1

    def test_retry_on_failure(self):
        agent = _make_results_agent()
        tool_fn = MagicMock(side_effect=[ValueError("fail"), ValueError("fail"), "success"])
        result = agent._invoke_tool_with_retry(tool_fn, {}, "test_step")
        assert result == "success"
        assert tool_fn.call_count == 3

    def test_exhausts_retries(self):
        agent = _make_results_agent()
        tool_fn = MagicMock(side_effect=ValueError("always fails"))
        result = agent._invoke_tool_with_retry(tool_fn, {}, "test_step")
        assert result is None
        assert tool_fn.call_count == MAX_TOOL_RETRIES


class TestValidateNarrative:
    def test_valid_narrative_passes(self):
        agent = _make_results_agent()
        narrative = {"executive_summary": "Score of 0.78 achieved.", "key_findings": []}
        tool_results = {"summary": {"optimization_summary": {"best_validation_composite": 0.78}}}
        assert agent._validate_narrative(narrative, tool_results) is True

    def test_hallucinated_score_rejected(self):
        ctx = _make_ctx(best_validation_composite=0.78)
        agent = _make_results_agent(ctx=ctx)
        # Narrative cites 0.92 which is nowhere in tool results and differs from best (0.78)
        narrative = {"executive_summary": "We achieved 0.92 composite score."}
        tool_results = {"summary": {"best": 0.78}}
        assert agent._validate_narrative(narrative, tool_results) is False

    def test_matching_score_passes(self):
        ctx = _make_ctx(best_validation_composite=0.78)
        agent = _make_results_agent(ctx=ctx)
        # Narrative cites a score that IS in tool results
        narrative = {"executive_summary": "Best score was 0.78."}
        tool_results = {"summary": {"best_validation_composite": 0.78}}
        assert agent._validate_narrative(narrative, tool_results) is True

    def test_non_dict_narrative_passes(self):
        agent = _make_results_agent()
        assert agent._validate_narrative("just a string", {}) is True

    def test_low_score_not_flagged(self):
        """Scores below 0.5 are not checked (unlikely to be 'the best score')."""
        ctx = _make_ctx(best_validation_composite=0.78)
        agent = _make_results_agent(ctx=ctx)
        narrative = {"note": "The baseline was 0.35 which is low."}
        tool_results = {}
        assert agent._validate_narrative(narrative, tool_results) is True


class TestNarrativePass:
    @patch.object(ResultsAgent, "_create_agent")
    @patch.object(ResultsAgent, "_invoke")
    def test_produces_narrative(self, mock_invoke, mock_create):
        agent = _make_results_agent()
        mock_invoke.return_value = json.dumps({
            "executive_summary": "Good results.",
            "key_findings": ["Score improved by 20%"],
        })
        mock_create.return_value = MagicMock()

        result = agent._narrative_pass({"summary": {}, "performance": {}, "report": {}})
        assert result is not None
        assert "executive_summary" in result

    @patch.object(ResultsAgent, "_create_agent")
    @patch.object(ResultsAgent, "_invoke")
    def test_handles_invoke_failure(self, mock_invoke, mock_create):
        agent = _make_results_agent()
        mock_invoke.side_effect = Exception("LLM error")
        mock_create.return_value = MagicMock()

        result = agent._narrative_pass({"summary": {}, "performance": {}, "report": {}})
        assert result is None


class TestResultsAgentRun:
    @patch.object(ResultsAgent, "_narrative_pass")
    def test_successful_run(self, mock_narrative):
        """All tools succeed, narrative is valid."""
        mock_narrative.return_value = {"executive_summary": "All good.", "key_findings": []}

        agent = _make_results_agent()
        result = agent.run()

        assert result is not None
        assert "executive_summary" in result
        assert "narrative" in result

    def test_missing_tools_returns_none(self):
        """If tools can't be resolved, returns None."""
        model = MagicMock()
        # Pass tools without proper __name__
        bad_tool = MagicMock(spec=[])
        del bad_tool.__name__
        bad_tool.name = "wrong_name"
        agent = ResultsAgent(model=model, tools=[bad_tool], ctx=_make_ctx())
        result = agent.run()
        assert result is None

    @patch.object(ResultsAgent, "_narrative_pass")
    def test_tool_failure_returns_none(self, mock_narrative):
        """If a tool exhausts retries, run returns None."""
        ctx = _make_ctx()
        model = MagicMock()
        summary_tool = MagicMock(__name__="summary_generation_tool")
        summary_tool.side_effect = RuntimeError("always fails")
        perf_tool = MagicMock(__name__="performance_analysis_tool")
        report_tool = MagicMock(__name__="report_generation_tool")

        agent = ResultsAgent(model=model, tools=[summary_tool, perf_tool, report_tool], ctx=ctx)
        result = agent.run()
        assert result is None

    @patch.object(ResultsAgent, "_narrative_pass")
    def test_failed_narrative_returns_raw_report(self, mock_narrative):
        """If narrative validation fails, returns raw report output."""
        mock_narrative.return_value = {"executive_summary": "Hallucinated 0.99 score."}

        ctx = _make_ctx(best_validation_composite=0.78)
        model = MagicMock()

        summary_tool = MagicMock(__name__="summary_generation_tool")
        summary_tool.return_value = json.dumps({"optimization_summary": {}})
        perf_tool = MagicMock(__name__="performance_analysis_tool")
        perf_tool.return_value = json.dumps({"performance_summary": {}})
        report_tool = MagicMock(__name__="report_generation_tool")
        report_tool.return_value = json.dumps({"executive_summary": {"status": "OK"}})

        agent = ResultsAgent(model=model, tools=[summary_tool, perf_tool, report_tool], ctx=ctx)

        # Override validate to fail
        with patch.object(agent, "_validate_narrative", return_value=False):
            result = agent.run()
            # Should return the raw report JSON string (from report_tool) when validation fails
            assert result is not None


class TestParseJson:
    def test_dict_passthrough(self):
        assert ResultsAgent._parse_json({"a": 1}) == {"a": 1}

    def test_valid_json_string(self):
        assert ResultsAgent._parse_json('{"a": 1}') == {"a": 1}

    def test_invalid_json_string(self):
        result = ResultsAgent._parse_json("not json")
        assert result == {"raw": "not json"}

    def test_other_types(self):
        result = ResultsAgent._parse_json(42)
        assert result == {"raw": "42"}


class TestRetrievalResilienceNote:
    """The report surfaces Aurora 1 MB fallback activity only when the data records it."""

    def test_note_absent_when_no_reductions_or_skips(self):
        agent = _make_results_agent()
        assert agent._retrieval_resilience_note() == ""
        assert "Aurora" not in agent._user()

    def test_note_absent_when_resilience_all_zero(self):
        ctx = _make_ctx(
            experiment_history=[
                {
                    "experiment_id": "exp-001",
                    "validation_composite": 0.7,
                    "config": {"k": 5},
                    "retrieval_resilience": {
                        "reductions": [],
                        "skips": [],
                        "reduction_count": 0,
                        "skip_count": 0,
                    },
                }
            ],
        )
        agent = _make_results_agent(ctx=ctx)
        assert agent._retrieval_resilience_note() == ""

    def test_note_reports_reductions_and_skips(self):
        ctx = _make_ctx(
            experiment_history=[
                {
                    "experiment_id": "exp-001",
                    "validation_composite": 0.7,
                    "config": {"k": 25},
                    "retrieval_resilience": {
                        "reductions": [
                            {"q_index": 3, "original_number_of_results": 25, "reduced_to": 15,
                             "reason": "size_limit"},
                            {"q_index": 8, "original_number_of_results": 25, "reduced_to": 5,
                             "reason": "size_limit"},
                        ],
                        "skips": [{"q_index": 12, "reason": "size_limit_at_floor"}],
                        "reduction_count": 2,
                        "skip_count": 1,
                    },
                },
                {
                    "experiment_id": "exp-002",
                    "validation_composite": 0.75,
                    "config": {"k": 10},
                    "retrieval_resilience": {
                        "reductions": [],
                        "skips": [],
                        "reduction_count": 0,
                        "skip_count": 0,
                    },
                },
            ],
        )
        agent = _make_results_agent(ctx=ctx)
        note = agent._retrieval_resilience_note()

        assert "1 MB Aurora Data API cap" in note
        assert "2 question(s)" in note  # aggregated reduction_count
        assert "1 question(s) were skipped" in note  # aggregated skip_count
        assert "K=25" in note and "K=5" in note  # observed original → reduced range
        # And it is surfaced through the narrative context.
        assert note in agent._user()


class TestDspyAdoptionNote:
    """The report states the DSPy/COPRO prompt-optimization outcome, computed deterministically."""

    def test_note_absent_when_dspy_did_not_run(self):
        # The default fixture has no dspy_* fields on any experiment.
        agent = _make_results_agent()
        assert agent._dspy_adoption_note() == ""
        assert "PROMPT OPTIMIZATION" not in agent._user()

    def test_rejected_when_dspy_loses_to_incumbent(self):
        ctx = _make_ctx(
            best_validation_composite=0.8338,
            experiment_history=[
                {
                    "experiment_id": "exp-013",
                    "validation_composite": 0.8338,
                    "config": {"k": 20},
                    "prompt_version": "v1",
                    "prompt_template": "default",
                    "dspy_validation_composite": 0.8190,
                    "dspy_prompt_version": "v2",
                }
            ],
        )
        agent = _make_results_agent(ctx=ctx)
        note = agent._dspy_adoption_note()
        assert "REJECTED" in note
        assert "0.8190" in note and "0.8338" in note
        assert "'default'" in note and "version v1" in note
        assert note in agent._user()

    def test_adopted_when_prompt_version_matches_dspy(self):
        ctx = _make_ctx(
            best_validation_composite=0.90,
            experiment_history=[
                {
                    "experiment_id": "exp-013",
                    "validation_composite": 0.90,
                    "config": {"k": 20},
                    "prompt_version": "v2",
                    "prompt_template": "You are a financial analyst...",
                    "dspy_validation_composite": 0.90,
                    "dspy_prompt_version": "v2",
                }
            ],
        )
        agent = _make_results_agent(ctx=ctx)
        note = agent._dspy_adoption_note()
        assert "ADOPTED" in note
        assert "version v2" in note

    def test_explicit_dspy_adopted_flag_wins_over_version_inference(self):
        # Multi-retrigger: prompt_version is v2 (an earlier retrigger adopted), but the LATEST
        # retrigger (v3) was rejected. The explicit dspy_adopted=False must win over "!= v1".
        ctx = _make_ctx(
            best_validation_composite=0.85,
            experiment_history=[{
                "experiment_id": "exp-013", "validation_composite": 0.85, "config": {"k": 20},
                "prompt_version": "v2", "prompt_template": "You are...",
                "dspy_validation_composite": 0.80, "dspy_prompt_version": "v3", "dspy_adopted": False,
            }],
        )
        agent = _make_results_agent(ctx=ctx)
        assert "REJECTED" in agent._dspy_adoption_note()
