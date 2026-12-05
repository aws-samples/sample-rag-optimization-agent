"""Unit tests for the agent token-capture seam (base._record_usage)."""

from dataclasses import dataclass

import pytest

from ds_agent.agents.base import SingleTurnDSAgent
from shared.observability import MetricSink, Observability


class CollectingSink(MetricSink):
    """Records every payload written, so a checkpoint can be inspected."""

    def __init__(self) -> None:
        self.payloads: list = []

    def write(self, payload: dict) -> None:
        self.payloads.append(payload)


class _FakeModel:
    """Stands in for a Strands BedrockModel — only get_config() is read."""

    def __init__(self, model_id: str) -> None:
        self._model_id = model_id

    def get_config(self) -> dict:
        return {"model_id": self._model_id}


class _FakeMetrics:
    def __init__(self, usage: dict) -> None:
        self.accumulated_usage = usage


class _FakeResult:
    """Stands in for a Strands AgentResult carrying accumulated usage."""

    def __init__(self, usage: dict) -> None:
        self.metrics = _FakeMetrics(usage)


class _FakeCtx:
    def __init__(self, obs: Observability) -> None:
        self.observability = obs
        self.running_phase = ""


@dataclass
class _StubAgent(SingleTurnDSAgent):
    """Minimal concrete SingleTurn agent for exercising _record_usage."""

    def _role(self) -> str:
        return "stub"

    def _user(self) -> str:
        return "hi"


PRICED = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


def _agent(obs, **kwargs):
    return _StubAgent(model=_FakeModel(PRICED), tools=[], ctx=_FakeCtx(obs), **kwargs)


class TestAgentUsageCapture:
    def test_labeled_agent_records_usage_and_cost(self):
        obs = Observability("sess-1")
        agent = _agent(obs, metrics_role="eda_agent", metrics_phase="initialization")
        agent._record_usage(_FakeResult({"inputTokens": 1000, "outputTokens": 500}))
        records = obs.rollup()["records"]
        assert len(records) == 1
        assert records[0]["role"] == "eda_agent"
        assert records[0]["phase"] == "initialization"
        assert records[0]["input_tokens"] == 1000
        assert records[0]["output_tokens"] == 500
        assert records[0]["cost_usd"] > 0
        assert records[0]["exactness"] == "exact"

    def test_unlabeled_agent_records_nothing(self):
        # A conversational agent leaves metrics_role empty to avoid double-counting.
        obs = Observability("sess-1")
        agent = _agent(obs, metrics_role="")
        agent._record_usage(_FakeResult({"inputTokens": 1000, "outputTokens": 500}))
        assert obs.rollup()["records"] == []

    def test_missing_observability_is_a_noop(self):
        agent = _StubAgent(
            model=_FakeModel(PRICED), tools=[], ctx=None, metrics_role="eda_agent"
        )
        # Must not raise when ctx/observability is absent.
        agent._record_usage(_FakeResult({"inputTokens": 10, "outputTokens": 5}))

    def test_result_without_metrics_is_a_noop(self):
        obs = Observability("sess-1")
        agent = _agent(obs, metrics_role="eda_agent")
        agent._record_usage(object())  # no .metrics attribute
        assert obs.rollup()["records"] == []

    def test_recording_failure_is_swallowed_not_propagated(self):
        # Observability is a side-channel: a metrics error must never escape
        # _record_usage into the agent retry path.
        class _BoomObs:
            def record_converse_usage(self, *args, **kwargs):
                raise RuntimeError("metrics backend down")

        agent = _StubAgent(
            model=_FakeModel(PRICED),
            tools=[],
            ctx=_FakeCtx(_BoomObs()),
            metrics_role="eda_agent",
        )
        # Must not raise despite the observability call blowing up.
        agent._record_usage(_FakeResult({"inputTokens": 10, "outputTokens": 5}))

    def test_two_passes_same_role_merge(self):
        # EDA's two-pass coercion flows through _invoke twice under one role.
        obs = Observability("sess-1")
        agent = _agent(obs, metrics_role="eda_agent", metrics_phase="initialization")
        agent._record_usage(_FakeResult({"inputTokens": 100, "outputTokens": 40}))
        agent._record_usage(_FakeResult({"inputTokens": 30, "outputTokens": 10}))
        records = obs.rollup()["records"]
        assert len(records) == 1
        assert records[0]["input_tokens"] == 130
        assert records[0]["output_tokens"] == 50


class _RetryingAgent:
    """Fails with a structured-output error `failures` times, then returns a result."""

    def __init__(self, failures: int, usage: dict) -> None:
        self.failures = failures
        self.usage = usage
        self.calls = 0

    def __call__(self, prompt: str):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("structured output validation failed")
        return _FakeResult(self.usage)


class _ConfigurableModel(_FakeModel):
    """Adds the update_config() that temperature escalation calls between attempts."""

    def __init__(self, model_id: str) -> None:
        super().__init__(model_id)
        self.temperatures: list = []

    def update_config(self, **kwargs) -> None:
        self.temperatures.append(kwargs.get("temperature"))


class TestRetriesAndTrimming:
    def test_one_record_per_invocation_not_per_retry_attempt(self):
        # Temperature escalation retries the call; only the attempt that returned a
        # result spent countable tokens, so the ledger must show one invocation.
        obs = Observability("sess-1")
        model = _ConfigurableModel(PRICED)
        agent = _StubAgent(
            model=model,
            tools=[],
            ctx=_FakeCtx(obs),
            metrics_role="eda_agent",
            metrics_phase="initialization",
        )
        inner = _RetryingAgent(failures=2, usage={"inputTokens": 900, "outputTokens": 100})
        result = agent._invoke(inner, "prompt")
        assert inner.calls == 3  # two failures, then success
        assert model.temperatures == [0.3, 0.6]
        assert result is not None
        records = obs.rollup()["records"]
        assert len(records) == 1
        assert records[0]["input_tokens"] == 900
        assert records[0]["output_tokens"] == 100

    def test_failed_invocation_keeps_what_was_already_recorded(self):
        # A non-structured error propagates out of _invoke. Tokens recorded before it
        # must still reach the sink — a crash cannot erase the run's spend.
        obs = Observability("sess-1", sinks=[CollectingSink()])
        agent = _StubAgent(
            model=_ConfigurableModel(PRICED),
            tools=[],
            ctx=_FakeCtx(obs),
            metrics_role="eda_agent",
            metrics_phase="initialization",
        )
        agent._record_usage(_FakeResult({"inputTokens": 500, "outputTokens": 50}))

        def _boom(_prompt):
            raise ValueError("bedrock is down")

        with pytest.raises(ValueError):
            agent._invoke(_boom, "prompt")
        obs.checkpoint()
        payload = obs._sinks[0].payloads[-1]
        assert payload["records"][0]["input_tokens"] == 500
        assert payload["rollup"]["exact_total_usd"] > 0

    def test_conversation_trimming_never_lowers_the_total(self):
        # The sliding window drops old turns, so a later result can report a SMALLER
        # accumulated usage. Records add, so the ledger total only ever grows.
        obs = Observability("sess-1")
        agent = _agent(obs, metrics_role="eda_agent", metrics_phase="initialization")
        agent._record_usage(_FakeResult({"inputTokens": 5000, "outputTokens": 400}))
        first = obs.rollup()["records"][0]["input_tokens"]
        agent._record_usage(_FakeResult({"inputTokens": 200, "outputTokens": 20}))
        second = obs.rollup()["records"][0]["input_tokens"]
        assert first == 5000
        assert second == 5200
        assert second > first
