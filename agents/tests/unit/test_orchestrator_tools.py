"""Unit tests for ds_agent.tools.orchestrator_tools — validation and configuration logic."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.context import Context
from ds_agent.tools.orchestrator_tools import OrchestratorTools


class TestValidatePredecessor:
    """Tests for _validate_predecessor() cross-phase validation."""

    def _make_tools(self, **ctx_kwargs) -> OrchestratorTools:
        """Helper to create OrchestratorTools with a mock factory."""
        ctx = Context(**ctx_kwargs)
        factory = MagicMock()
        factory.ctx = ctx
        return OrchestratorTools(factory=factory)

    def test_materialization_needs_split_results(self):
        tools = self._make_tools()
        error = tools._validate_predecessor("materialization")
        assert error is not None
        assert "/init" in error

    def test_materialization_passes_with_split_results(self):
        tools = self._make_tools(split_results={"train_qa_path": "s3://..."})
        error = tools._validate_predecessor("materialization")
        assert error is None

    def test_optimization_needs_split_results(self):
        """Optimization requires split_results (built by initialization)."""
        tools = self._make_tools()  # No split_results
        error = tools._validate_predecessor("optimization")
        assert error is not None
        assert "/init" in error

    def test_optimization_passes_with_split_results(self):
        """Optimization passes with split_results — builds KB internally if needed."""
        tools = self._make_tools(split_results={"train_qa_path": "s3://..."})
        error = tools._validate_predecessor("optimization")
        assert error is None

    def test_reporting_needs_experiment_history(self):
        tools = self._make_tools(initial_kb_id="kb-123")
        error = tools._validate_predecessor("reporting")
        assert error is not None
        assert "/search" in error

    def test_reporting_passes_with_history(self):
        tools = self._make_tools(experiment_history=[{"id": "exp-001"}])
        error = tools._validate_predecessor("reporting")
        assert error is None

    def test_initialization_always_passes(self):
        tools = self._make_tools()
        error = tools._validate_predecessor("initialization")
        assert error is None


class TestBuildExtraInstructions:
    """Tests for _build_extra_instructions() file merging."""

    def test_no_files_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)
            result = tools._build_extra_instructions("optimization")
            assert result == ""

    def test_reads_eda_observations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "eda_observations.md").write_text(
                "Use HIERARCHICAL chunking", encoding="utf-8"
            )
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)
            result = tools._build_extra_instructions("optimization")
            assert "HIERARCHICAL" in result
            assert "EDA Observations" in result

    def test_skips_eda_observations_for_initialization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "eda_observations.md").write_text(
                "Use HIERARCHICAL chunking", encoding="utf-8"
            )
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)
            result = tools._build_extra_instructions("initialization")
            assert "HIERARCHICAL" not in result

    def test_reads_user_instructions_section(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "user_instructions.md").write_text(
                "## initialization\nUse stratified splits\n\n## optimization\nPrefer FIXED_SIZE\n",
                encoding="utf-8",
            )
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            result = tools._build_extra_instructions("optimization")
            assert "FIXED_SIZE" in result
            assert "stratified" not in result

    def test_merges_both_sources(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "eda_observations.md").write_text(
                "47 documents found", encoding="utf-8"
            )
            (Path(tmpdir) / "user_instructions.md").write_text(
                "## optimization\nKeep chunk size under 1024\n", encoding="utf-8"
            )
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            result = tools._build_extra_instructions("optimization")
            assert "47 documents" in result
            assert "chunk size under 1024" in result


class TestReadPhaseSection:
    """Tests for _read_phase_section() markdown parsing."""

    def test_extracts_correct_section(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "instructions.md").write_text(
                "## initialization\nLine 1\nLine 2\n\n## optimization\nOpt line\n",
                encoding="utf-8",
            )
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            result = tools._read_phase_section("instructions.md", "initialization")
            assert "Line 1" in result
            assert "Line 2" in result
            assert "Opt line" not in result

    def test_missing_section_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "instructions.md").write_text(
                "## optimization\nSome content\n", encoding="utf-8"
            )
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            result = tools._read_phase_section("instructions.md", "reporting")
            assert result == ""

    def test_missing_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            result = tools._read_phase_section("nonexistent.md", "optimization")
            assert result == ""


class TestReportPromptOptimizationSection:
    """_build_report_from_state surfaces the DSPy/COPRO adoption outcome deterministically."""

    def _tools(self) -> OrchestratorTools:
        factory = MagicMock()
        return OrchestratorTools(factory=factory)

    def _ctx(self, winner_extra):
        return Context(
            data_source="s3://amzn-s3-demo-bucket/d/",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
            score_target=0.9,
            best_validation_composite=winner_extra.get("validation_composite", 0.0),
            winning_kb_id="kb-1",
            best_config={"generator_model": "claude-sonnet-v4.5", "retriever_k": 20},
            experiment_history=[{"experiment_id": "exp-013", "config": {"retriever_k": 20}, **winner_extra}],
        )

    def test_rejected_outcome_rendered(self):
        ctx = self._ctx({
            "validation_composite": 0.8338, "prompt_version": "v1", "prompt_template": "default",
            "dspy_validation_composite": 0.8190, "dspy_prompt_version": "v2",
        })
        md = self._tools()._build_report_from_state(ctx, {})
        assert "## Prompt Optimization (DSPy/COPRO)" in md
        assert "REJECTED (incumbent kept)" in md
        assert "0.8190" in md and "0.8338" in md
        assert "default (version v1)" in md

    def test_adopted_outcome_rendered(self):
        ctx = self._ctx({
            "validation_composite": 0.90, "prompt_version": "v2", "prompt_template": "You are...",
            "dspy_validation_composite": 0.90, "dspy_prompt_version": "v2",
        })
        md = self._tools()._build_report_from_state(ctx, {})
        assert "## Prompt Optimization (DSPy/COPRO)" in md
        assert "ADOPTED" in md

    def test_absent_when_dspy_did_not_run(self):
        ctx = self._ctx({"validation_composite": 0.8, "prompt_version": "v1", "prompt_template": "default"})
        md = self._tools()._build_report_from_state(ctx, {})
        assert "Prompt Optimization" not in md

    def test_explicit_dspy_adopted_flag_wins_over_version_inference(self):
        # prompt_version=v2 (earlier retrigger adopted) but latest was rejected → explicit flag wins.
        ctx = self._ctx({
            "validation_composite": 0.85, "prompt_version": "v2", "prompt_template": "You are...",
            "dspy_validation_composite": 0.80, "dspy_prompt_version": "v3", "dspy_adopted": False,
        })
        md = self._tools()._build_report_from_state(ctx, {})
        assert "REJECTED (incumbent kept)" in md
