"""Unit tests for ds_agent.tools.optimization_tools — action tools and state."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.tools.optimization_tools import build_optimization_tools


class TestBuildOptimizationTools:
    def test_returns_tools_and_flag(self):
        orch = MagicMock()
        tools, already_acted = build_optimization_tools(orch)
        assert len(tools) == 4
        assert already_acted == [False]

    def test_tool_names(self):
        orch = MagicMock()
        tools, _ = build_optimization_tools(orch)
        names = [t.tool_name for t in tools]
        assert "propose_experiment_tool" in names
        assert "retry_failed_tool" in names
        assert "stop_optimization_tool" in names
        assert "get_state_tool" in names


class TestAlreadyActedGuard:
    """Test that action tools respect the one-action-per-turn invariant."""

    def _get(self, tools, name):
        return next(t for t in tools if t.tool_name == name)

    def test_propose_blocked_after_act(self):
        orch = MagicMock()
        tools, already_acted = build_optimization_tools(orch)
        propose = self._get(tools, "propose_experiment_tool")

        already_acted[0] = True
        result = json.loads(propose(configs=[{}], rationale="test"))
        assert result["ignored"] is True

    def test_retrigger_blocked_after_act(self):
        orch = MagicMock()
        tools, already_acted = build_optimization_tools(orch)
        retrigger = next((t for t in tools if t.tool_name == "retrigger_dspy_tool"), None)
        if retrigger is None:
            pytest.skip("retrigger_dspy_tool not in default tool set")

        already_acted[0] = True
        result = json.loads(retrigger(target_kb_id="kb-123", rationale="test"))
        assert result["ignored"] is True

    def test_retry_blocked_after_act(self):
        orch = MagicMock()
        tools, already_acted = build_optimization_tools(orch)
        retry = self._get(tools, "retry_failed_tool")

        already_acted[0] = True
        result = json.loads(retry(experiment_id="exp-001", rationale="test"))
        assert result["ignored"] is True

    def test_stop_blocked_after_act(self):
        orch = MagicMock()
        tools, already_acted = build_optimization_tools(orch)
        stop = self._get(tools, "stop_optimization_tool")

        already_acted[0] = True
        result = json.loads(stop(rationale="test"))
        assert result["ignored"] is True


class TestProposeExperimentTool:
    def test_budget_exhausted(self):
        orch = MagicMock()
        orch.budget_used = 30
        orch.budget_total = 30
        orch._validate_experiment_config.return_value = (True, "")
        tools, _ = build_optimization_tools(orch)
        propose = next(t for t in tools if t.tool_name == "propose_experiment_tool")

        with patch("shared.models.ExperimentConfig") as mock_ec:
            mock_ec.side_effect = lambda **kw: MagicMock()
            result = json.loads(propose(configs=[{"chunking_strategy": "FIXED_SIZE"}], rationale="test"))
        assert result["error"] == "budget_exhausted"

    def test_invalid_config_returns_error(self):
        orch = MagicMock()
        orch.budget_used = 0
        orch.budget_total = 30
        orch._validate_experiment_config.return_value = (False, "chunk_size_tokens must be one of [256, 512, 1024, 2048]")
        tools, _ = build_optimization_tools(orch)
        propose = next(t for t in tools if t.tool_name == "propose_experiment_tool")

        with patch("shared.models.ExperimentConfig") as mock_ec:
            mock_ec.side_effect = lambda **kw: MagicMock()
            result = json.loads(propose(configs=[{"chunk_size_tokens": 999}], rationale="test"))
        assert result["error"] == "invalid_config"

    def test_single_config_runs_experiment(self):
        orch = MagicMock()
        orch.budget_used = 5
        orch.budget_total = 30
        orch._validate_experiment_config.return_value = (True, "")
        run_result = MagicMock()
        run_result.model_dump.return_value = {"experiment_id": "exp-006", "validation_composite": 0.80}
        orch._run_experiment.return_value = run_result
        tools, _ = build_optimization_tools(orch)
        propose = next(t for t in tools if t.tool_name == "propose_experiment_tool")

        with patch("shared.models.ExperimentConfig") as mock_ec, \
             patch("shared.optimization_state.ProposeExperimentOutput") as mock_output:
            mock_ec.side_effect = lambda **kw: MagicMock()
            mock_output.return_value.model_dump.return_value = {"results": [{"experiment_id": "exp-006"}]}
            result = json.loads(propose(configs=[{"chunking_strategy": "FIXED_SIZE"}], rationale="test"))
        assert "results" in result

    def test_multiple_configs_runs_parallel(self):
        orch = MagicMock()
        orch.budget_used = 5
        orch.budget_total = 30
        orch._validate_experiment_config.return_value = (True, "")
        batch_results = [MagicMock(), MagicMock()]
        orch._run_parallel_batch.return_value = batch_results
        tools, _ = build_optimization_tools(orch)
        propose = next(t for t in tools if t.tool_name == "propose_experiment_tool")

        with patch("shared.models.ExperimentConfig") as mock_ec, \
             patch("shared.optimization_state.ProposeExperimentOutput") as mock_output:
            mock_ec.side_effect = lambda **kw: MagicMock()
            mock_output.return_value.model_dump.return_value = {"results": [{}, {}]}
            result = json.loads(propose(configs=[{}, {}], rationale="test"))
        assert len(result["results"]) == 2


class TestRetriggerDspyTool:
    def _get_retrigger(self, orch):
        tools, _ = build_optimization_tools(orch)
        matches = [t for t in tools if t.tool_name == "retrigger_dspy_tool"]
        if not matches:
            pytest.skip("retrigger_dspy_tool not in default tool set (hidden in end_only mode)")
        return matches[0]

    def test_rate_limit_exceeded(self):
        orch = MagicMock()
        orch.dspy_trigger_count = 3
        retrigger = self._get_retrigger(orch)

        result = json.loads(retrigger(target_kb_id="kb-123", rationale="test"))
        assert result["error"] == "rate_limit_exceeded"

    def test_successful_retrigger(self):
        orch = MagicMock()
        orch.dspy_trigger_count = 1
        retrigger_result = MagicMock()
        retrigger_result.model_dump.return_value = {"new_prompt": "optimized prompt", "score_improvement": 0.05}
        orch._retrigger_dspy.return_value = retrigger_result
        retrigger = self._get_retrigger(orch)

        result = json.loads(retrigger(target_kb_id="kb-123", rationale="test"))
        assert "new_prompt" in result


class TestRetryFailedTool:
    def test_not_found(self):
        orch = MagicMock()
        orch.experiment_history = []
        tools, _ = build_optimization_tools(orch)
        retry = next(t for t in tools if t.tool_name == "retry_failed_tool")

        result = json.loads(retry(experiment_id="exp-999", rationale="test"))
        assert result["error"] == "not_found"

    def test_not_failed(self):
        orch = MagicMock()
        orch.experiment_history = [{"experiment_id": "exp-001", "failed": False}]
        tools, _ = build_optimization_tools(orch)
        retry = next(t for t in tools if t.tool_name == "retry_failed_tool")

        result = json.loads(retry(experiment_id="exp-001", rationale="test"))
        assert result["error"] == "not_failed"

    @patch.dict(os.environ, {"DS_RETRY_MAX_PER_EXPERIMENT": "2"})
    def test_retry_limit_exceeded(self):
        orch = MagicMock()
        orch.experiment_history = [
            {"experiment_id": "exp-001", "failed": True},
            {"experiment_id": "exp-001-retry-1", "parent_id": "exp-001"},
            {"experiment_id": "exp-001-retry-2", "parent_id": "exp-001"},
        ]
        tools, _ = build_optimization_tools(orch)
        retry = next(t for t in tools if t.tool_name == "retry_failed_tool")

        result = json.loads(retry(experiment_id="exp-001", rationale="test"))
        assert result["error"] == "retry_limit_exceeded"

    def test_successful_retry(self):
        orch = MagicMock()
        orch.experiment_history = [{"experiment_id": "exp-001", "failed": True}]
        retry_result = MagicMock()
        retry_result.model_dump.return_value = {"experiment_id": "exp-001-retry", "validation_composite": 0.72}
        orch._retry_failed.return_value = retry_result
        tools, _ = build_optimization_tools(orch)
        retry = next(t for t in tools if t.tool_name == "retry_failed_tool")

        result = json.loads(retry(experiment_id="exp-001", rationale="transient failure"))
        assert "experiment_id" in result


class TestStopOptimizationTool:
    @patch.dict(os.environ, {"DS_MIN_EXPERIMENTS_BEFORE_STOP": "5"})
    def test_insufficient_experiments(self):
        orch = MagicMock()
        orch.experiment_history = [{"id": f"exp-{i}"} for i in range(3)]
        tools, _ = build_optimization_tools(orch)
        stop = next(t for t in tools if t.tool_name == "stop_optimization_tool")

        result = json.loads(stop(rationale="no more improvements"))
        assert result["accepted"] is False
        assert "insufficient" in result["error"]

    @patch.dict(os.environ, {"DS_MIN_EXPERIMENTS_BEFORE_STOP": "5"})
    def test_successful_stop(self):
        orch = MagicMock()
        orch.experiment_history = [{"id": f"exp-{i}"} for i in range(10)]
        orch.done = False
        tools, _ = build_optimization_tools(orch)
        stop = next(t for t in tools if t.tool_name == "stop_optimization_tool")

        result = json.loads(stop(rationale="score target met", confidence="high"))
        assert result["accepted"] is True
        assert orch.done is True


class TestGetStateTool:
    def test_summary_mode(self):
        orch = MagicMock()
        state = MagicMock()
        state.model_dump.return_value = {
            "budget_used": 10,
            "budget_total": 30,
            "best_score": 0.78,
            "experiment_history": [],
        }
        exp = MagicMock()
        exp.experiment_id = "exp-001"
        exp.validation_composite = 0.75
        exp.failed = False
        state.experiment_history = [exp]
        orch._build_state_payload.return_value = state
        tools, _ = build_optimization_tools(orch)
        get_state = next(t for t in tools if t.tool_name == "get_state_tool")

        result = json.loads(get_state(detail_level="summary"))
        assert "budget_used" in result
        assert result["experiment_history"][0]["experiment_id"] == "exp-001"

    def test_full_mode(self):
        orch = MagicMock()
        state = MagicMock()
        state.model_dump.return_value = {"budget_used": 10, "full_details": True}
        orch._build_state_payload.return_value = state
        tools, _ = build_optimization_tools(orch)
        get_state = next(t for t in tools if t.tool_name == "get_state_tool")

        result = json.loads(get_state(detail_level="full"))
        assert "full_details" in result
