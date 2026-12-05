"""Unit tests for the circuit breaker: the classifier, the latching state, and the quota check.

The classifier names a cause from the exception itself (type name, then botocore error
code, then message text, in that order). The breaker trips on three consecutive
same-class failures in a stage, on one non-recoverable failure, or on one failure in a
once-per-run stage, and the first trip's fields hold until reset.
"""

from __future__ import annotations

import subprocess
import threading
from typing import Any, Dict, List

from shared.circuit_breaker import (
    CONSECUTIVE_FAILURE_THRESHOLD,
    KB_QUOTA_CEILING,
    NON_RECOVERABLE,
    CircuitBreakerState,
    ErrorClass,
    StageOutcome,
    check_kb_quota,
    classify_exception,
    error_code_of,
)


class _ClientError(Exception):
    """A botocore-shaped error: it carries response['Error']['Code']."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.response = {"Error": {"Code": code}}


class RateLimitError(Exception):
    """Stands in for litellm.RateLimitError (matched by type name)."""


class PermissionDeniedError(Exception):
    """Stands in for litellm.PermissionDeniedError."""


class ServiceUnavailableError(Exception):
    """Stands in for litellm.ServiceUnavailableError."""


class ContextWindowExceededError(Exception):
    """Stands in for litellm.ContextWindowExceededError."""


class IngestionError(RuntimeError):
    """Stands in for the KB-creation wrapper raised `from` a ClientError."""


class TestClassifier:
    """Every row of the design's classifier table."""

    def test_litellm_rate_limit_message_is_throttling(self):
        exc = RateLimitError(
            'BedrockException - {"message":"Too many tokens, please wait before trying again."}'
        )
        assert classify_exception(exc) is ErrorClass.THROTTLING

    def test_dspy_cancellation_message(self):
        exc = Exception("Execution cancelled due to errors or interruption.")
        assert classify_exception(exc) is ErrorClass.CANCELLED

    def test_service_quota_code(self):
        assert classify_exception(_ClientError("ServiceQuotaExceededException")) is (
            ErrorClass.QUOTA_EXCEEDED
        )

    def test_quota_message_without_a_code(self):
        exc = RuntimeError(
            "KB creation failed: The maximum number of knowledge bases has been reached"
        )
        assert classify_exception(exc) is ErrorClass.QUOTA_EXCEEDED

    def test_a_chunking_validation_error_is_unknown(self):
        exc = _ClientError(
            "ValidationException", "chunking config maxTokens 500 invalid"
        )
        assert classify_exception(exc) is ErrorClass.UNKNOWN

    def test_iam_not_authorized_message(self):
        exc = Exception(
            "User: arn:aws:sts::1:assumed-role/x is not authorized to perform: "
            "bedrock:CreateEvaluationJob"
        )
        assert classify_exception(exc) is ErrorClass.IAM_PERMISSION

    def test_expired_token_code_is_credential_expired(self):
        assert classify_exception(_ClientError("ExpiredToken")) is (
            ErrorClass.CREDENTIAL_EXPIRED
        )
        assert classify_exception(_ClientError("ExpiredTokenException")) is (
            ErrorClass.CREDENTIAL_EXPIRED
        )

    def test_expired_token_message_without_a_code(self):
        exc = Exception("The security token included in the request is expired")
        assert classify_exception(exc) is ErrorClass.CREDENTIAL_EXPIRED

    def test_credential_expired_is_non_recoverable(self):
        # A mid-job credential expiry must trip the breaker once, not retry.
        assert ErrorClass.CREDENTIAL_EXPIRED in NON_RECOVERABLE

    def test_code_beats_message(self):
        # Code says throttling; message mentions "service quota". Code wins.
        exc = _ClientError("ThrottlingException", "hit a service quota somewhere")
        assert classify_exception(exc) is ErrorClass.THROTTLING

    def test_context_window_message(self):
        exc = Exception("ValidationException: input is too long for requested model")
        assert classify_exception(exc) is ErrorClass.CONTEXT_WINDOW

    def test_one_mb_result_limit_is_unknown_not_context_window(self):
        exc = _ClientError(
            "ValidationException", "The result exceeds the size limit 1 MB."
        )
        assert classify_exception(exc) is ErrorClass.UNKNOWN

    def test_subprocess_timeout_expired(self):
        exc = subprocess.TimeoutExpired(cmd="run_single_experiment", timeout=7200)
        assert classify_exception(exc) is ErrorClass.TIMEOUT

    def test_quota_code_through_the_cause_chain(self):
        try:
            try:
                raise _ClientError("ServiceQuotaExceededException")
            except _ClientError as original:
                raise IngestionError("KB creation failed: ...") from original
        except IngestionError as wrapped:
            assert classify_exception(wrapped) is ErrorClass.QUOTA_EXCEEDED
            assert error_code_of(wrapped) == "ServiceQuotaExceededException"

    def test_litellm_permission_denied_type(self):
        assert (
            classify_exception(PermissionDeniedError("denied"))
            is ErrorClass.IAM_PERMISSION
        )

    def test_litellm_service_unavailable_type(self):
        assert (
            classify_exception(ServiceUnavailableError("down"))
            is ErrorClass.SERVICE_ERROR
        )

    def test_classification_is_deterministic(self):
        exc = _ClientError("ThrottlingException")
        assert classify_exception(exc) is classify_exception(exc)

    def test_an_unmatched_error_is_unknown(self):
        assert classify_exception(ValueError("something odd")) is ErrorClass.UNKNOWN


def _fail(stage: str, error_class: ErrorClass, message: str = "boom") -> StageOutcome:
    return StageOutcome(
        stage=stage,
        status="failed",
        error_class=error_class.value,
        error_message=message,
    )


def _ok(stage: str) -> StageOutcome:
    return StageOutcome(stage=stage, status="applied")


class TestTripRules:
    """Property 3: trip at three in a row, at one non-recoverable, at one once-per-run."""

    def test_three_consecutive_same_class_trips_the_third(self):
        state = CircuitBreakerState()
        assert state.record(_fail("qa", ErrorClass.THROTTLING)) == 1
        assert state.tripped is False
        assert state.record(_fail("qa", ErrorClass.THROTTLING)) == 2
        assert state.tripped is False
        assert (
            state.record(_fail("qa", ErrorClass.THROTTLING))
            == CONSECUTIVE_FAILURE_THRESHOLD
        )
        assert state.tripped is True
        assert (state.tripped_stage, state.tripped_error_class) == ("qa", "throttling")

    def test_a_success_in_between_clears_the_count(self):
        state = CircuitBreakerState()
        state.record(_fail("qa", ErrorClass.THROTTLING))
        state.record(_fail("qa", ErrorClass.THROTTLING))
        state.record(_ok("qa"))
        state.record(_fail("qa", ErrorClass.THROTTLING))
        assert state.tripped is False

    def test_one_non_recoverable_failure_trips_at_once(self):
        state = CircuitBreakerState()
        state.record(_fail("judge", ErrorClass.IAM_PERMISSION))
        assert state.tripped is True
        assert state.tripped_error_class == "iam_permission"

    def test_one_failure_in_a_once_per_run_stage_trips_at_once(self):
        state = CircuitBreakerState()
        state.record(_fail("dspy", ErrorClass.CANCELLED))
        assert state.tripped is True
        assert state.tripped_stage == "dspy"


class TestCountsStayInTheirStageAndClass:
    """Property 4: a failure of one class or stage does not move another's count."""

    def test_different_classes_in_one_stage_count_separately(self):
        state = CircuitBreakerState()
        state.record(_fail("qa", ErrorClass.THROTTLING))
        state.record(_fail("qa", ErrorClass.THROTTLING))
        state.record(_fail("qa", ErrorClass.TIMEOUT))  # different class
        assert state.tripped is False
        assert state.consecutive_counts["qa"] == {"throttling": 2, "timeout": 1}

    def test_a_success_clears_only_its_own_stage(self):
        state = CircuitBreakerState()
        state.record(_fail("qa", ErrorClass.THROTTLING))
        state.record(_fail("ingest", ErrorClass.THROTTLING))
        state.record(_ok("qa"))
        assert "qa" not in state.consecutive_counts
        assert state.consecutive_counts["ingest"] == {"throttling": 1}


class TestFirstTripWins:
    """Property 9: once tripped, the first trip's fields hold; counts still accrue."""

    def test_a_later_failure_does_not_overwrite_the_trip(self):
        state = CircuitBreakerState()
        state.record(_fail("dspy", ErrorClass.CANCELLED, "first"))
        state.record(_fail("test", ErrorClass.IAM_PERMISSION, "second"))
        assert state.tripped_stage == "dspy"
        assert state.tripped_error_class == "cancelled"
        assert state.last_error_message == "first"

    def test_reset_clears_the_trip_and_keeps_outcomes(self):
        state = CircuitBreakerState()
        state.record(_fail("dspy", ErrorClass.CANCELLED))
        assert len(state.outcomes) == 1
        state.reset()
        assert state.tripped is False
        assert state.consecutive_counts == {}
        assert len(state.outcomes) == 1  # kept

    def test_outcomes_are_capped(self):
        state = CircuitBreakerState()
        for _ in range(60):
            state.record(_ok("qa"))
        assert len(state.outcomes) == 50

    def test_to_dict_is_a_copy(self):
        state = CircuitBreakerState()
        state.record(_fail("qa", ErrorClass.THROTTLING))
        snapshot = state.to_dict()
        snapshot["consecutive_counts"]["qa"]["throttling"] = 999
        snapshot["outcomes"].clear()
        assert state.consecutive_counts["qa"]["throttling"] == 1
        assert len(state.outcomes) == 1

    def test_from_dict_round_trips_and_builds_a_fresh_lock(self):
        state = CircuitBreakerState()
        state.record(_fail("dspy", ErrorClass.CANCELLED))
        rebuilt = CircuitBreakerState.from_dict(state.to_dict())
        assert rebuilt.tripped is True
        assert rebuilt.tripped_stage == "dspy"
        rebuilt.record(_ok("qa"))  # the fresh lock works

    def test_from_dict_of_empty_is_untripped(self):
        assert CircuitBreakerState.from_dict({}).tripped is False


class TestConcurrentRecords:
    """Property 9: parallel records never lose a count, and one trip wins."""

    def test_many_threads_recording_lose_no_count(self):
        state = CircuitBreakerState()
        barrier = threading.Barrier(20)

        def worker() -> None:
            barrier.wait()
            state.record(_ok("qa"))
            state.record(_fail("ingest", ErrorClass.TIMEOUT))

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # 20 successes + 20 failures recorded, capped at 50.
        assert len(state.outcomes) == 40
        assert state.consecutive_counts["ingest"]["timeout"] == 20


class TestKbQuota:
    """The quota check reads one page and refuses within the headroom."""

    class _Client:
        def __init__(self, count: int, next_token: bool = False) -> None:
            self._count = count
            self._next_token = next_token
            self.calls = 0

        def list_knowledge_bases(self, **kwargs: Any) -> Dict[str, Any]:
            assert kwargs == {"maxResults": 1000}
            self.calls += 1
            summaries: List[Dict[str, Any]] = [
                {"id": str(i)} for i in range(self._count)
            ]
            out: Dict[str, Any] = {"knowledgeBaseSummaries": summaries}
            if self._next_token:
                out["nextToken"] = "more"
            return out

    def test_below_headroom_returns_none_with_one_call(self):
        client = self._Client(count=90)
        assert check_kb_quota(client, headroom=5) is None
        assert client.calls == 1

    def test_within_headroom_refuses_with_a_cleanup_message(self):
        client = self._Client(count=KB_QUOTA_CEILING - 5)
        message = check_kb_quota(client, headroom=5)
        assert message is not None
        assert "Delete orphaned knowledge bases" in message
        assert "cannot be raised" in message
        # Never suggests asking for a bigger quota (L-60DA3E0D is not adjustable).
        assert "increase" not in message.lower()
        assert "request a" not in message.lower()

    def test_a_second_page_counts_as_at_the_cap(self):
        client = self._Client(count=1000, next_token=True)
        message = check_kb_quota(client, headroom=5)
        assert message is not None
        assert f"of {KB_QUOTA_CEILING}" in message
