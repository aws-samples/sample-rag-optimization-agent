"""Unit tests for the DSPy token drain (GLOBAL_HISTORY -> observability)."""

import dspy.clients.base_lm as base_lm

from shared.config import DSConfig
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.observability import Observability

PRICED = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


def _orchestrator(obs):
    return MaterializationOrchestrator(
        config=DSConfig(), session_id="sess-1", observability=obs, experiment_id=None
    )


def _seed_history(entries):
    base_lm.GLOBAL_HISTORY.clear()
    base_lm.GLOBAL_HISTORY.extend(entries)


class TestDspyDrain:
    def teardown_method(self):
        base_lm.GLOBAL_HISTORY.clear()

    def test_drain_sums_usage_records_cost_and_clears_history(self):
        _seed_history([
            {"usage": {"prompt_tokens": 1000, "completion_tokens": 500}},
            {"usage": {"prompt_tokens": 300, "completion_tokens": 100}},
        ])
        obs = Observability("sess-1")
        _orchestrator(obs)._drain_dspy_usage(PRICED, phase="dspy_trigger_1")

        records = obs.rollup()["records"]
        assert len(records) == 1
        rec = records[0]
        assert rec["role"] == "dspy_optimizer"
        assert rec["phase"] == "dspy_trigger_1"  # the compile's phase, not "optimization"
        assert rec["input_tokens"] == 1300
        assert rec["output_tokens"] == 600
        assert rec["exactness"] == "exact"
        assert rec["cost_usd"] > 0
        # History is cleared so the next compile does not re-count these calls.
        assert len(base_lm.GLOBAL_HISTORY) == 0

    def test_empty_history_records_nothing(self):
        _seed_history([])
        obs = Observability("sess-1")
        _orchestrator(obs)._drain_dspy_usage(PRICED, phase="dspy_trigger_1")
        assert obs.rollup()["records"] == []

    def test_usage_as_object_is_read_too(self):
        class _Usage:
            prompt_tokens = 200
            completion_tokens = 80

        _seed_history([{"usage": _Usage()}])
        obs = Observability("sess-1")
        _orchestrator(obs)._drain_dspy_usage(PRICED, phase="dspy_trigger_1")
        rec = obs.rollup()["records"][0]
        assert rec["input_tokens"] == 200
        assert rec["output_tokens"] == 80

    def test_recording_failure_is_swallowed_not_raised(self):
        # The drain runs inside the compile path whose exceptions are caught upstream
        # and mark the run failed. A recording glitch must degrade to "no drain
        # recorded", never propagate — otherwise observability fails the run.
        class _RaisingObs(Observability):
            def record(self, record):  # noqa: A002 - matches base signature
                raise RuntimeError("observability is down")

        _seed_history([{"usage": {"prompt_tokens": 10, "completion_tokens": 5}}])
        obs = _RaisingObs("sess-1")
        # Must not raise even though record() blows up mid-drain.
        _orchestrator(obs)._drain_dspy_usage(PRICED, phase="dspy_trigger_1")
        assert obs.rollup()["records"] == []


def test_history_at_cap_emits_degradation():
    """At MAX_HISTORY_SIZE the drain flags a lower_bound + history_cap_hit degradation."""
    import dspy.clients.base_lm as base_lm
    _seed_history([{"usage": {"prompt_tokens": 1, "completion_tokens": 1}}] * base_lm.MAX_HISTORY_SIZE)
    obs = Observability("sess-1")
    _orchestrator(obs)._drain_dspy_usage(PRICED, phase="dspy_trigger_1")
    r = obs.rollup()
    assert r["records"][0]["exactness"] == "lower_bound"
    # reason is a stable slug; the descriptive condition rides in details.note.
    degr = r["degradations"][0]
    assert degr["reason"] == "history_cap_hit"
    assert degr["step"] == "optimizer_token_accounting"
    assert "lower bound" in degr["details"]["note"]
    assert r["rollup"]["degradation_summary"]["history_cap_hit"] == 1
    base_lm.GLOBAL_HISTORY.clear()
