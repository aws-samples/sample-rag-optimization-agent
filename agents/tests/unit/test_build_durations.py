"""Unit tests that the report names a cause for every hour, on real log shapes.

Each case is a run log the pipeline really writes. The design's worked example is
checked number for number.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from ds_agent.tools.results_tools import build_durations


def _e(ts: str, phase: str, action: str, detail: Any = "") -> Dict[str, Any]:
    if isinstance(detail, dict):
        detail = json.dumps(detail)
    return {"ts": ts, "phase": phase, "action": action, "detail": detail}


DISPATCHED = {"continues_in": "optimization"}

# /init (312 s), a 1200 s wait, then a cold /optimize on Fargate, then /report running.
DESIGN_EXAMPLE: List[Dict[str, Any]] = [
    _e("2026-10-05T12:34:49.1-04:00", "initialization", "phase_start"),
    _e("2026-10-05T12:40:01.1-04:00", "initialization", "phase_complete"),
    _e("2026-10-05T13:00:01.1-04:00", "optimization", "phase_start"),
    _e(
        "2026-10-05T13:00:02.3-04:00",
        "optimization",
        "materialization_subprocess_start",
    ),
    _e(
        "2026-10-05T13:41:10.0-04:00",
        "optimization",
        "materialization_subprocess_end",
        "exit 0",
    ),
    _e("2026-10-05T13:41:15.2-04:00", "optimization", "fargate_launched", "arn:t"),
    _e("2026-10-05T13:41:15.3-04:00", "optimization", "phase_dispatched", DISPATCHED),
    _e("2026-10-05T17:42:01.0+00:00", "optimization", "fargate_started"),
    _e("2026-10-05T18:00:00.0+00:00", "optimization", "experiment_complete", "exp-002"),
    _e("2026-10-05T20:10:44.9+00:00", "optimization", "phase_complete", "Fargate — 10"),
    _e("2026-10-05T16:30:02.0-04:00", "reporting", "phase_start"),
]


class TestTheDesignExample:
    def test_every_number_matches(self):
        d = build_durations(DESIGN_EXAMPLE, [{"duration_seconds": 3600 * 4.9}])
        assert d["by_phase_seconds"] == {
            "initialization": 312.0,
            "optimization": 11443.8,
        }
        assert d["between_phases_seconds"] == [1200.0]
        assert d["wall_clock_hours"] == 3.6
        assert d["fargate_breakdown_phase"] == "optimization"
        assert d["fargate_breakdown_seconds"] == {
            "setup": 1.2,
            "materialization": 2467.7,
            "dispatch_wait": 5.2,
            "fargate_start": 45.8,
            "sweep": 8923.9,
        }
        assert d["breakdown_complete"] is True
        assert d["open_spans"] == [
            {"phase": "reporting", "started": "2026-10-05T16:30:02.0-04:00"}
        ]
        assert d["compute_hours_sum"] == 4.9
        assert d["compute_exceeds_phase"] is True

    def test_the_parts_add_up_to_the_phase_and_wall_clock(self):
        d = build_durations(DESIGN_EXAMPLE, [])
        parts = d["fargate_breakdown_seconds"]
        assert round(sum(parts.values()), 1) == d["by_phase_seconds"]["optimization"]
        total = (
            sum(d["by_phase_seconds"].values())
            + d["interrupted_seconds"]
            + sum(d["between_phases_seconds"])
        )
        assert abs(total / 3600 - d["wall_clock_hours"]) < 0.01


def test_a_warm_optimize_is_complete_without_materialization():
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:05+00:00", "optimization", "fargate_launched", "arn"),
        _e(
            "2026-10-05T10:00:05.1+00:00",
            "optimization",
            "phase_dispatched",
            DISPATCHED,
        ),
        _e("2026-10-05T10:01:00+00:00", "optimization", "fargate_started"),
        _e("2026-10-05T12:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert set(d["fargate_breakdown_seconds"]) == {
        "dispatch_wait",
        "fargate_start",
        "sweep",
    }
    assert d["breakdown_complete"] is True


def test_materialize_closes_at_the_fargate_end_entry():
    log = [
        _e("2026-10-05T10:00:00+00:00", "materialization", "phase_start"),
        _e("2026-10-05T10:00:05+00:00", "materialization", "fargate_launched", "arn"),
        _e(
            "2026-10-05T10:00:06+00:00",
            "materialization",
            "phase_dispatched",
            DISPATCHED,
        ),
        _e("2026-10-05T10:01:00+00:00", "optimization", "fargate_started"),
        _e("2026-10-05T11:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert d["by_phase_seconds"] == {"materialization": 3600.0}
    assert d["fargate_breakdown_phase"] == "materialization"
    assert d["open_spans"] == []


def test_a_refused_optimize_during_a_sweep_does_not_cut_it_short():
    start = "2026-10-05T11:00:00+00:00"
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:05+00:00", "optimization", "phase_dispatched", DISPATCHED),
        # A second /optimize: its start and refusal sort around a Fargate entry.
        _e(start, "optimization", "phase_start"),
        _e("2026-10-05T11:00:00.5+00:00", "optimization", "experiment_complete"),
        _e(
            "2026-10-05T11:00:01+00:00",
            "optimization",
            "phase_refused",
            {"check": "job_already_running", "start_ts": start},
        ),
        _e("2026-10-05T12:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert d["by_phase_seconds"] == {"optimization": 7200.0}
    assert d["interrupted_seconds"] == 0.0
    assert [r["check"] for r in d["refusals"]] == ["job_already_running"]


def test_a_refusal_without_a_start_closes_nothing():
    log = [
        _e("2026-10-05T10:00:00+00:00", "initialization", "phase_start"),
        _e(
            "2026-10-05T10:01:00+00:00",
            "initialization",
            "phase_refused",
            {"check": "job_already_running", "start_ts": None},
        ),
        _e("2026-10-05T10:05:00+00:00", "initialization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert d["by_phase_seconds"] == {"initialization": 300.0}
    assert len(d["refusals"]) == 1


def test_a_task_that_died_then_a_new_start_is_interrupted():
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:05+00:00", "optimization", "phase_dispatched", DISPATCHED),
        # The task was killed; nothing ended the span. Hours later, a new /optimize.
        _e("2026-10-05T15:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T15:00:05+00:00", "optimization", "phase_dispatched", DISPATCHED),
        _e("2026-10-05T16:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert d["interrupted_seconds"] == 5 * 3600.0
    assert d["by_phase_seconds"] == {"optimization": 3600.0}
    assert [s["closed_by"] for s in d["spans"]] == ["interrupted", "phase_complete"]


def test_a_dead_task_with_no_later_start_stays_open():
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:05+00:00", "optimization", "phase_dispatched", DISPATCHED),
    ]
    d = build_durations(log, [])
    assert d["open_spans"][0]["phase"] == "optimization"
    assert d["wall_clock_hours"] is None
    assert d["fargate_breakdown_seconds"] is None
    assert d["compute_exceeds_phase"] is None


def test_an_error_ends_the_phase_and_the_wall_clock():
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:30:00+00:00", "optimization", "phase_error", "boom"),
    ]
    d = build_durations(log, [])
    assert d["spans"] == [
        {"phase": "optimization", "seconds": 1800.0, "closed_by": "phase_error"}
    ]
    assert d["wall_clock_hours"] == 0.5


def test_run_entries_carry_no_span_and_a_job_error_ends_its_phase():
    log = [
        _e("2026-10-05T10:00:00+00:00", "initialization", "phase_start"),
        _e("2026-10-05T10:10:00+00:00", "initialization", "error", "crash"),
        _e("2026-10-05T10:10:01+00:00", "full_pipeline", "error", "crash"),
    ]
    d = build_durations(log, [])
    assert d["by_phase_seconds"] == {"initialization": 600.0}


def test_an_in_container_run_has_no_fargate_breakdown():
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e(
            "2026-10-05T10:00:01+00:00",
            "optimization",
            "materialization_subprocess_start",
        ),
        _e(
            "2026-10-05T11:00:00+00:00",
            "optimization",
            "materialization_subprocess_end",
        ),
        _e("2026-10-05T14:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [{"duration_seconds": 100.0}])
    assert d["fargate_breakdown_seconds"] is None
    assert d["by_phase_seconds"] == {"optimization": 14400.0}
    assert d["compute_exceeds_phase"] is False


def test_a_log_from_before_this_change_counts_the_sweep():
    # The old shape: phase_complete right after the launch, Fargate's real end later.
    # The launch-time entry is the hand-off; the sweep is not idle time.
    log = [
        _e("2026-08-28T15:19:00+00:00", "optimization", "phase_start"),
        _e("2026-08-28T16:10:00+00:00", "optimization", "fargate_launched", "arn"),
        _e("2026-08-28T16:10:00.1+00:00", "optimization", "phase_complete", "launched"),
        _e("2026-08-29T01:00:00+00:00", "optimization", "phase_complete", "Fargate"),
    ]
    d = build_durations(log, [])
    assert d["by_phase_seconds"] == {"optimization": 9.0 * 3600 + 41 * 60}
    assert d["between_phases_seconds"] == []
    assert d["fargate_breakdown_seconds"] == {
        "dispatch_wait": 51 * 60.0,
        "fargate_start_and_sweep": 8 * 3600 + 50 * 60.0,
    }
    assert d["breakdown_complete"] is False


def test_a_plain_text_refusal_is_listed_and_pairs_with_nothing():
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:01+00:00", "optimization", "phase_refused", "old style"),
        _e("2026-10-05T10:10:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert d["refusals"][0]["check"] == "old style"
    assert d["by_phase_seconds"] == {"optimization": 600.0}


def test_a_missing_fargate_start_marks_the_breakdown_incomplete():
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:05+00:00", "optimization", "fargate_launched", "arn"),
        _e("2026-10-05T10:00:06+00:00", "optimization", "phase_dispatched", DISPATCHED),
        _e("2026-10-05T12:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert d["breakdown_complete"] is False
    # The time after the launch is kept whole rather than dropped.
    assert d["fargate_breakdown_seconds"] == {
        "dispatch_wait": 5.0,
        "fargate_start_and_sweep": 7195.0,
    }


def test_a_second_dispatched_span_interrupts_the_first():
    log = [
        _e("2026-10-05T10:00:00+00:00", "materialization", "phase_start"),
        _e(
            "2026-10-05T10:00:06+00:00",
            "materialization",
            "phase_dispatched",
            DISPATCHED,
        ),
        _e("2026-10-05T13:00:00+00:00", "materialization", "phase_start"),
        _e(
            "2026-10-05T13:00:06+00:00",
            "materialization",
            "phase_dispatched",
            DISPATCHED,
        ),
        _e("2026-10-05T14:00:00+00:00", "optimization", "phase_complete"),
    ]
    d = build_durations(log, [])
    assert [s["closed_by"] for s in d["spans"]] == ["interrupted", "phase_complete"]
    assert d["interrupted_seconds"] == 3 * 3600.0


def test_no_residual_fields():
    d = build_durations(DESIGN_EXAMPLE, [])
    assert not {"total_duration_hours", "unattributed", "unmeasured"} & set(d)


class TestTheReportCarriesTheBreakdown:
    def _ctx(self, tmp_path):
        from ds_agent.context import Context

        ctx = Context(
            data_source="s3://amzn-s3-demo-bucket/d",
            ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
            project_dir=str(tmp_path),
            session_id="time-session",
        )
        ctx.log = list(DESIGN_EXAMPLE)
        ctx.experiment_history = [
            {
                "experiment_id": "exp-001",
                "validation_composite": 0.8,
                "duration_seconds": 3600,
            }
        ]
        return ctx

    def test_final_report_has_durations_whether_or_not_the_narrative_passes(
        self, tmp_path, monkeypatch
    ):
        from unittest.mock import MagicMock

        from ds_agent.agents.results_agent import ResultsAgent

        ctx = self._ctx(tmp_path)
        tools = [
            MagicMock(__name__=name, return_value="{}")
            for name in (
                "summary_generation_tool",
                "performance_analysis_tool",
                "report_generation_tool",
            )
        ]
        for passes in (True, False):
            agent = ResultsAgent(model=MagicMock(), tools=tools, ctx=ctx)
            agent._narrative_pass = lambda *_a, **_k: {"executive_summary": "x"}
            agent._validate_narrative = lambda *_a, passes=passes: passes
            final = agent.run()
            assert final["durations"]["wall_clock_hours"] == 3.6

    def test_the_markdown_report_has_a_time_section(self, tmp_path, monkeypatch):
        from ds_agent.tools.orchestrator_tools import OrchestratorTools

        monkeypatch.delenv("DS_S3_BUCKET", raising=False)
        ctx = self._ctx(tmp_path)
        tools = OrchestratorTools(factory=type("Factory", (), {"ctx": ctx})())
        for report in (None, {"executive_summary": "Done.", "key_findings": []}):
            tools._write_local_report(ctx, report)
            text = (tmp_path / "optimization_report.md").read_text()
            assert "## Time" in text
            assert "**Wall clock**: 3 h 36 min" in text
            assert "| optimization | 3 h 11 min |" in text
            assert "baseline materialization: 41 min" in text
            assert "Fargate task start-up: 46 s" in text
            assert "wait before the Fargate launch: 5 s" in text
            assert "more than the wall-clock time" not in text  # 1 h of compute


def test_the_sweep_splits_into_experiments_dspy_and_test_eval():
    """With the step brackets, the sweep is reported as its three named parts."""
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:01+00:00", "optimization", "fargate_launched", "arn"),
        _e("2026-10-05T10:00:02+00:00", "optimization", "phase_dispatched", DISPATCHED),
        _e("2026-10-05T10:00:10+00:00", "optimization", "fargate_started"),
        _e("2026-10-05T10:25:10+00:00", "optimization", "dspy_trigger_start"),
        _e("2026-10-05T10:53:10+00:00", "optimization", "test_evaluation_start"),
        _e("2026-10-05T11:34:10+00:00", "optimization", "phase_complete", "Fargate — 2"),
    ]
    b = build_durations(log, [])["fargate_breakdown_seconds"]
    assert b["experiments"] == 1500.0  # fargate_started -> dspy_trigger_start
    assert b["dspy"] == 1680.0  # dspy_trigger_start -> test_evaluation_start
    assert b["test_eval"] == 2460.0  # test_evaluation_start -> close
    assert "sweep" not in b
    # The three parts still sum to the old single-sweep window (fargate_started -> close).
    assert b["experiments"] + b["dspy"] + b["test_eval"] == 5640.0
    assert build_durations(log, [])["breakdown_complete"] is True


def test_test_eval_is_split_even_when_dspy_did_not_run():
    """A run with no DSPy step still breaks the test-set evaluation out of the sweep."""
    log = [
        _e("2026-10-05T10:00:00+00:00", "optimization", "phase_start"),
        _e("2026-10-05T10:00:01+00:00", "optimization", "fargate_launched", "arn"),
        _e("2026-10-05T10:00:02+00:00", "optimization", "phase_dispatched", DISPATCHED),
        _e("2026-10-05T10:00:10+00:00", "optimization", "fargate_started"),
        _e("2026-10-05T10:25:10+00:00", "optimization", "test_evaluation_start"),
        _e("2026-10-05T11:06:10+00:00", "optimization", "phase_complete", "Fargate — 2"),
    ]
    b = build_durations(log, [])["fargate_breakdown_seconds"]
    assert b["experiments"] == 1500.0
    assert "dspy" not in b
    assert b["test_eval"] == 2460.0
    assert "sweep" not in b
