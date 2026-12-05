"""circuit_breaker.py - Stage outcomes, error classification, and the latching breaker."""

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Optional


class ErrorClass(StrEnum):
    """The cause of a failed stage attempt."""

    IAM_PERMISSION = "iam_permission"
    QUOTA_EXCEEDED = "quota_exceeded"
    CREDENTIAL_EXPIRED = "credential_expired"
    THROTTLING = "throttling"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    CONTEXT_WINDOW = "context_window"
    SERVICE_ERROR = "service_error"
    RESOURCE_NOT_FOUND = "resource_not_found"
    UNKNOWN = "unknown"


NON_RECOVERABLE: frozenset[ErrorClass] = frozenset(
    {ErrorClass.IAM_PERMISSION, ErrorClass.QUOTA_EXCEEDED, ErrorClass.CREDENTIAL_EXPIRED}
)
ONCE_PER_RUN_STAGES: frozenset[str] = frozenset({"dspy", "test"})
CONSECUTIVE_FAILURE_THRESHOLD: int = 3
_MAX_OUTCOMES: int = 50
KB_QUOTA_CEILING: int = 100  # L-60DA3E0D, not adjustable


@dataclass(frozen=True)
class _Rule:
    """One classification rule; rules are tried in order within each pass."""

    error_class: ErrorClass
    type_names: frozenset[str] = frozenset()
    error_codes: frozenset[str] = frozenset()
    substrings: tuple[str, ...] = ()


_RULES: tuple[_Rule, ...] = (
    _Rule(
        ErrorClass.CREDENTIAL_EXPIRED,
        error_codes=frozenset(
            {"ExpiredToken", "ExpiredTokenException", "RequestExpired"}
        ),
        substrings=("security token included in the request is expired",),
    ),
    _Rule(
        ErrorClass.IAM_PERMISSION,
        type_names=frozenset({"PermissionDeniedError", "AuthenticationError"}),
        error_codes=frozenset(
            {"AccessDeniedException", "AccessDenied", "UnauthorizedOperation"}
        ),
        substrings=("not authorized to perform",),
    ),
    _Rule(
        ErrorClass.QUOTA_EXCEEDED,
        error_codes=frozenset(
            {
                "ServiceQuotaExceededException",
                "LimitExceededException",
                "ResourceLimitExceeded",
            }
        ),
        substrings=("maximum number of knowledge bases", "service quota"),
    ),
    _Rule(
        ErrorClass.THROTTLING,
        type_names=frozenset({"RateLimitError"}),
        error_codes=frozenset({"ThrottlingException", "TooManyRequestsException"}),
        substrings=("throttling", "rate exceeded", "too many tokens"),
    ),
    _Rule(
        ErrorClass.TIMEOUT,
        type_names=frozenset(
            {
                "Timeout",
                "ReadTimeoutError",
                "ConnectTimeoutError",
                "TimeoutError",
                "TimeoutExpired",
            }
        ),
        error_codes=frozenset({"RequestTimeout"}),
        substrings=("timed out",),
    ),
    _Rule(ErrorClass.CANCELLED, substrings=("execution cancelled due to errors",)),
    _Rule(
        ErrorClass.CONTEXT_WINDOW,
        type_names=frozenset({"ContextWindowExceededError"}),
        substrings=("input is too long", "exceeds the maximum"),
    ),
    _Rule(
        ErrorClass.SERVICE_ERROR,
        type_names=frozenset(
            {
                "APIError",
                "InternalServerError",
                "ServiceUnavailableError",
                "BadGatewayError",
            }
        ),
        error_codes=frozenset(
            {
                "InternalServerException",
                "InternalServerError",
                "ServiceUnavailableException",
            }
        ),
        substrings=("500 internal",),
    ),
    _Rule(
        ErrorClass.RESOURCE_NOT_FOUND,
        error_codes=frozenset({"ResourceNotFoundException", "NoSuchKey"}),
    ),
)


def error_code_of(exc: BaseException) -> str:
    """Return the botocore error code of the exception or what it wraps, else an empty string."""
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while (
        current is not None and id(current) not in seen
    ):  # IngestionError from ClientError
        seen.add(id(current))
        response = getattr(current, "response", None)
        if isinstance(response, dict):
            code = response.get("Error", {}).get("Code", "")
            if isinstance(code, str) and code:
                return code
        current = current.__cause__ or current.__context__
    return ""


def classify_exception(exc: BaseException) -> ErrorClass:
    """Classify by type name across all rules, then error code, then message text."""
    type_name = type(exc).__name__
    for rule in _RULES:
        if type_name in rule.type_names:
            return rule.error_class
    code = error_code_of(exc)
    if code:
        for rule in _RULES:
            if code in rule.error_codes:
                return rule.error_class
    message = str(exc).lower()
    for rule in _RULES:
        if any(sub in message for sub in rule.substrings):
            return rule.error_class
    return ErrorClass.UNKNOWN


REASON_BY_CLASS: dict[ErrorClass, str] = {
    ErrorClass.IAM_PERMISSION: (
        "A stage was denied an AWS permission. Fix the IAM policy named in last_error, "
        "then start a fresh /optimize."
    ),
    ErrorClass.QUOTA_EXCEEDED: (
        "An AWS quota that cannot be raised was hit. Delete orphaned knowledge bases, "
        "then start a fresh /optimize."
    ),
    ErrorClass.THROTTLING: (
        "Bedrock kept throttling the stage after its retries. Lower concurrency, then "
        "start a fresh /optimize."
    ),
    ErrorClass.TIMEOUT: (
        "A stage ran past its time limit. Check the network and task size, then start a "
        "fresh /optimize."
    ),
    ErrorClass.CANCELLED: (
        "The stage's parallel executor stopped after too many worker errors; the "
        "underlying cause, often throttling, is in the logs. Lower DSPy concurrency, "
        "then start a fresh /optimize."
    ),
    ErrorClass.CONTEXT_WINDOW: (
        "An input was longer than the model accepts. Reduce chunk size or retriever_k, "
        "then start a fresh /optimize."
    ),
    ErrorClass.SERVICE_ERROR: "Bedrock returned a server error. Wait, then start a fresh /optimize.",
    ErrorClass.RESOURCE_NOT_FOUND: (
        "A knowledge base or S3 object was missing. Re-run /init or /materialize."
    ),
    ErrorClass.UNKNOWN: (
        "The stage failed with an unrecognized error; read last_error for the message."
    ),
}


@dataclass
class StageOutcome:
    """One stage attempt's result."""

    stage: str
    status: str  # "applied" | "no_change" | "failed"
    error_class: str = ""
    error_message: str = ""
    attempts: int = 1
    duration_seconds: float = 0.0
    concurrency: dict[str, int] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict, with the message cut to 2000 characters."""
        return {
            "stage": self.stage,
            "status": self.status,
            "error_class": self.error_class,
            "error_message": self.error_message[:2000],
            "attempts": self.attempts,
            "duration_seconds": round(self.duration_seconds, 1),
            "concurrency": self.concurrency,
            "timestamp": self.timestamp,
        }


@dataclass
class CircuitBreakerState:
    """Per-stage, per-class failure counts and the trip, which holds until reset."""

    consecutive_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    tripped: bool = False
    tripped_stage: str = ""
    tripped_error_class: str = ""
    tripped_count: int = 0
    reason: str = ""
    last_error_message: str = ""
    trip_timestamp: str = ""
    # Guards record() and reset() across parallel experiment threads; never saved or copied.
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def record(
        self, outcome: StageOutcome, threshold: int = CONSECUTIVE_FAILURE_THRESHOLD
    ) -> int:
        """Record one stage outcome and trip when a rule is met.

        Args:
            outcome: The stage attempt's outcome.
            threshold: Consecutive same-class failures that trip a multi-run stage.

        Returns:
            The failed class's new count in this stage, or 0 for a success.
        """
        with self._lock:
            self.outcomes.append(outcome.to_dict())
            del self.outcomes[:-_MAX_OUTCOMES]
            if outcome.status != "failed":
                self.consecutive_counts.pop(outcome.stage, None)
                return 0
            error_class = ErrorClass(outcome.error_class or ErrorClass.UNKNOWN)
            stage_counts = self.consecutive_counts.setdefault(outcome.stage, {})
            count = stage_counts.get(error_class.value, 0) + 1
            stage_counts[error_class.value] = count
            if self.tripped:
                return count  # the first trip's fields stay as they are
            self.last_error_message = outcome.error_message
            at_once = (
                error_class in NON_RECOVERABLE or outcome.stage in ONCE_PER_RUN_STAGES
            )
            if count >= (1 if at_once else threshold):
                self.tripped = True
                self.tripped_stage = outcome.stage
                self.tripped_error_class = error_class.value
                self.tripped_count = count
                self.reason = REASON_BY_CLASS[error_class]
                self.trip_timestamp = datetime.now(timezone.utc).isoformat()
            return count

    def reset(self) -> None:
        """Clear the trip and all counts; keep the recorded outcomes."""
        with self._lock:
            self.consecutive_counts = {}
            self.tripped = False
            self.tripped_stage = ""
            self.tripped_error_class = ""
            self.tripped_count = 0
            self.reason = ""
            self.last_error_message = ""
            self.trip_timestamp = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a copy of every field except the lock; the heartbeat may save state meanwhile."""
        with self._lock:
            return self._snapshot()

    def _snapshot(self) -> dict[str, Any]:
        """Copy the fields while the caller holds the lock (asdict cannot copy a lock)."""
        return {
            "consecutive_counts": {
                stage: dict(c) for stage, c in self.consecutive_counts.items()
            },
            "outcomes": list(self.outcomes),
            "tripped": self.tripped,
            "tripped_stage": self.tripped_stage,
            "tripped_error_class": self.tripped_error_class,
            "tripped_count": self.tripped_count,
            "reason": self.reason,
            "last_error_message": self.last_error_message,
            "trip_timestamp": self.trip_timestamp,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CircuitBreakerState":
        """Rebuild the state from pipeline_state.json with a fresh lock."""
        fields = cls.__dataclass_fields__
        return cls(
            **{k: v for k, v in (payload or {}).items() if k in fields and k != "_lock"}
        )


def check_kb_quota(bedrock_agent_client: Any, headroom: int) -> Optional[str]:
    """Return a refusal message when the account is near the knowledge-base cap.

    Args:
        bedrock_agent_client: A bedrock-agent client.
        headroom: How many knowledge bases below the cap to refuse at (DS_KB_QUOTA_HEADROOM).

    Returns:
        The refusal message, or None when the dispatch may proceed.
    """
    response = bedrock_agent_client.list_knowledge_bases(maxResults=1000)
    existing = len(response.get("knowledgeBaseSummaries", []))
    if response.get("nextToken"):
        existing = max(
            existing, KB_QUOTA_CEILING
        )  # more than one page means at or over the cap
    if existing < KB_QUOTA_CEILING - headroom:
        return None
    return (
        f"The account holds {existing} of {KB_QUOTA_CEILING} knowledge bases "
        f"(headroom {headroom}). Quota L-60DA3E0D cannot be raised. Delete orphaned "
        "knowledge bases, then start /optimize again."
    )
