"""Session document reads from S3, and the heartbeat rules that read from them.

Every "is a phase still running" decision in the server comes down to one S3 object,
`sessions/{session_id}/pipeline_state.json`, and the heartbeat timestamp inside it.
That read used to be copied three times (SessionManager status, SessionManager error
fallback, Context restart recovery), each wrapping its whole body in
``except Exception: return None`` with no logging. Callers read None as "nothing is
running", so a read that failed was indistinguishable from a session that had never
saved: a live optimization reported itself idle, and a restarted container silently
started from scratch instead of resuming. This module is the single reader, and it
tells the two cases apart.

The heartbeat helpers live here rather than in async_runner so that the runner can
use this reader without the two modules importing each other.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from logging import Logger
from typing import Any

from ds_agent.utils.aws import get_logger

logger: Logger = get_logger(__name__)

# How often a running job writes its heartbeat to S3.
HEARTBEAT_INTERVAL_SEC = 60

# A heartbeat older than this means the worker writing it is gone. Three missed
# writes, so one slow save does not make a healthy job look interrupted.
HEARTBEAT_STALE_THRESHOLD_SEC = 180

# A fresh heartbeat whose progress has not moved for longer than this is reported as
# stalled. Provisional: above the 2334 s longest of 20 recorded experiments. The
# verdict only reports; nothing stops or restarts a run because of it.
PROGRESS_STALL_THRESHOLD_SEC = 3600

STATE_DOCUMENT = "pipeline_state.json"
ERROR_DOCUMENT = "last_error.json"


def load_session_document(
    session_id: str, filename: str, raise_on_error: bool = False
) -> dict | None:
    """Read one JSON document from ``sessions/{session_id}/{filename}`` on S3.

    Returns None when the bucket is unconfigured or the object is absent. A read that
    raises returns None by default, but re-raises when ``raise_on_error`` is set so a
    status caller can report "unknown" rather than silently reading a failed fetch as
    no saved state. An absent object always returns None — the normal state of a
    session that has not saved yet — and never raises.

    Args:
        session_id: The session whose document to read.
        filename: The document name under the session prefix.
        raise_on_error: When True, re-raise a read failure (not a missing object)
            instead of returning None.

    Returns:
        The parsed document, or None when the bucket is unset or the object is absent.

    Raises:
        Exception: The underlying read error when ``raise_on_error`` is set and the
            read fails for a reason other than a missing object.
    """
    from ds_agent.constants import SESSION_ID_PATTERN, get_s3_bucket

    # Reject a malformed session_id before it becomes an S3 key. This is the single S3
    # read choke point (the uncached /status path reaches S3 only through here), so one
    # guard closes the gap SessionManager.get_or_create leaves on that path.
    if not SESSION_ID_PATTERN.match(session_id):
        logger.warning(
            "Rejected malformed session_id in load_session_document: %r", session_id[:50]
        )
        if raise_on_error:
            raise ValueError("invalid session_id")
        return None

    bucket = get_s3_bucket()
    if not bucket:
        logger.debug(
            "S3 bucket is unset, so %s for session=%s cannot be read", filename, session_id
        )
        return None

    s3_key = f"sessions/{session_id}/{filename}"
    try:
        from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session

        s3_client = get_boto3_session().client("s3", config=get_boto3_client_config())
        response = s3_client.get_object(Bucket=bucket, Key=s3_key)
        return json.loads(response["Body"].read().decode("utf-8"))
    except Exception as e:
        if _is_missing_object(e):
            logger.debug("No object at s3://%s/%s", bucket, s3_key)
            return None
        logger.warning(
            "Could not read s3://%s/%s (%s: %s).",
            bucket,
            s3_key,
            type(e).__name__,
            e,
        )
        if raise_on_error:
            raise
        return None


def _is_missing_object(exc: Exception) -> bool:
    """True when the exception is S3 saying the key does not exist.

    Matched on the error code rather than the exception class: botocore builds
    NoSuchKey per client, so naming that type in an ``except`` clause requires a
    client instance to hand.
    """
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    code = response.get("Error", {}).get("Code", "")
    return code in ("NoSuchKey", "404")


def heartbeat_age_seconds(heartbeat_ts: str) -> float | None:
    """Age of a heartbeat in seconds, or None if it is absent or unparseable.

    A timestamp that will not parse is reported rather than ignored. Silently
    treating it as absent hides a serialization bug behind a job that merely looks
    interrupted.
    """
    if not heartbeat_ts:
        return None
    try:
        hb_time = datetime.fromisoformat(str(heartbeat_ts).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        logger.warning(
            "Heartbeat timestamp %r will not parse, so the job is treated as interrupted",
            heartbeat_ts,
        )
        return None
    # A naive timestamp means whoever wrote it dropped the offset. Assume UTC, which
    # is what every writer here uses, rather than raising on the subtraction.
    if hb_time.tzinfo is None:
        hb_time = hb_time.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - hb_time).total_seconds()


def is_heartbeat_fresh(heartbeat_ts: str) -> bool:
    """True when the heartbeat is recent enough that its writer is still alive."""
    age = heartbeat_age_seconds(heartbeat_ts)
    return age is not None and age <= HEARTBEAT_STALE_THRESHOLD_SEC


def running_state_from_state_data(state_data: dict[str, Any]) -> tuple[str, str] | None:
    """Classify persisted state as a running, stalled, or interrupted phase.

    Returns ``(status, phase)`` with status ``"running"``, ``"stalled"`` (the worker
    is alive but its progress has not moved for PROGRESS_STALL_THRESHOLD_SEC), or
    ``"interrupted"`` (the worker is gone), or None when nothing is in flight. This
    is the only cross-worker answer available: an in-memory thread check sees only
    jobs the answering container started, so a phase running on another container
    or on the Fargate task looks idle without it.
    """
    running_phase = state_data.get("running_phase") or ""
    if not running_phase:
        return None
    if not is_heartbeat_fresh(state_data.get("heartbeat_ts") or ""):
        return "interrupted", running_phase
    if state_data.get("materialization_active"):
        return "running", running_phase
    # State saved before progress was tracked has no progress time: it stays running.
    age = heartbeat_age_seconds(state_data.get("heartbeat_progress_ts") or "")
    if age is not None and age > PROGRESS_STALL_THRESHOLD_SEC:
        return "stalled", running_phase
    return "running", running_phase


def stalled_message(phase: str) -> str:
    """Explain a stalled verdict without inviting a second start."""
    return (
        f"Phase '{phase}' is running but has not advanced for over "
        f"{PROGRESS_STALL_THRESHOLD_SEC // 60} minutes. This is reported only; "
        f"the run is not stopped."
    )


def apply_run_verdict(
    status: dict[str, Any], state: dict[str, Any], phase: str
) -> None:
    """Set a running phase's status to running or stalled from its liveness fields.

    Args:
        status: The status dict to update.
        state: Saved state, or a context's liveness_state().
        phase: The phase to name when the state does not.
    """
    verdict = running_state_from_state_data({"running_phase": phase, **state})
    if verdict and verdict[0] == "stalled":
        status["status"] = "stalled"
        status["message"] = stalled_message(verdict[1])
    else:
        status["status"] = "running"


# ECS statuses that mean the Fargate task is still alive.
_LIVE_TASK_STATUSES = ("PROVISIONING", "PENDING", "ACTIVATING", "RUNNING")


def fargate_task_state(ctx: Any) -> str | None:
    """Ask ECS about the tracked Fargate task.

    Returns:
        "running" for a live task, "stopped" for any other status, "not_found" when
        ECS no longer knows the task, or None when the query itself failed.
    """
    import os

    from ds_agent.utils.aws import get_boto3_session

    try:
        ecs = get_boto3_session().client(
            "ecs", region_name=os.environ.get("AWS_REGION", "us-east-1")
        )
        response = ecs.describe_tasks(
            cluster=ctx.fargate_cluster_arn, tasks=[ctx.fargate_task_arn]
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Failed to check Fargate task status: %s", exc)
        return None
    tasks = response.get("tasks", [])
    if not tasks:
        return "not_found"
    status = tasks[0].get("lastStatus", "STOPPED")
    return "running" if status in _LIVE_TASK_STATUSES else "stopped"


def _launch_age_seconds(log: list[dict[str, Any]], task_arn: str) -> float | None:
    """Seconds since this task's fargate_launched entry, or None without one."""
    for entry in reversed(log or []):
        if (
            entry.get("action") == "fargate_launched"
            and entry.get("detail") == task_arn
        ):
            return heartbeat_age_seconds(entry.get("ts", ""))
    return None


def task_needs_release(ctx: Any, task_state: str | None) -> bool:
    """True when the tracked Fargate task has stopped and its fields should be cleared.

    A task ECS cannot find counts as stopped only when it was launched more than
    HEARTBEAT_STALE_THRESHOLD_SEC ago, because ECS can briefly not find a task it has
    just started.

    Args:
        ctx: The session context.
        task_state: The result of fargate_task_state for the tracked task.
    """
    if not ctx.fargate_task_arn:
        return False
    if task_state == "stopped":
        return True
    if task_state != "not_found":
        return False
    age = _launch_age_seconds(ctx.log, ctx.fargate_task_arn)
    return age is None or age > HEARTBEAT_STALE_THRESHOLD_SEC


def release_stopped_fargate_task(ctx: Any, reason: str) -> str | None:
    """Fold a stopped Fargate task's saved state into ctx and clear the task fields.

    Writes no log entry: a span the task never closed stays open in the log, and the
    next start of its phase closes it as interrupted.

    Args:
        ctx: The session context holding the stopped task's ARN.
        reason: Why the task is being released, kept as last_error when the task
            saved none.

    Returns:
        The error text to report, or None when nothing was released (the saved state
        could not be read, or it names a newer task).
    """
    closing_arn = ctx.fargate_task_arn
    saved = load_session_document(ctx.session_id, STATE_DOCUMENT)
    if saved is None:
        return None
    ctx.adopt_saved_state(saved)
    if ctx.fargate_task_arn and ctx.fargate_task_arn != closing_arn:
        logger.info("Saved state names a newer Fargate task; leaving it alone")
        return None
    if ctx.fargate_task_arn:  # the task died without clearing itself
        if not ctx.last_error:
            ctx.last_error = f"[optimization/fargate] {reason}"
        ctx.fargate_task_arn = ""
        ctx.fargate_cluster_arn = ""
        ctx.running_phase = ""
        ctx.save_state()
    return ctx.last_error


def release_if_stopped(ctx: Any, reason: str = "task stopped") -> None:
    """Release the tracked Fargate task when ECS says it is no longer running."""
    if ctx.fargate_task_arn and task_needs_release(ctx, fargate_task_state(ctx)):
        release_stopped_fargate_task(ctx, reason)
