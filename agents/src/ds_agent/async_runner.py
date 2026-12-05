"""AsyncJobRunner — background thread manager for long-running pipeline phases.

Handles the fire-and-forget pattern for Phase 2 (materialization) and
Phase 3 (optimization) which run 2-5 hours. The MCP chat() tool returns
immediately ("Optimization started"), and get_status() polls progress
via pipeline_state.json on S3.

Design decisions (from architecture review):
- Daemon threads: die cleanly on container shutdown (no orphaned processes)
- Single job per session: prevents duplicate optimization runs
- Heartbeat: background thread writes `heartbeat_ts` to S3 every 60s so ANY
  container instance can determine running vs interrupted from S3 alone
  (eliminates multi-container routing ambiguity)
- SIGTERM handler: best-effort graceful shutdown
- save_state() called on completion AND failure
- Container lifetime: AgentCore lifecycle_configuration (idle_runtime_session_timeout=6h,
  max_lifetime=8h) guarantees the container stays alive.
"""

from __future__ import annotations

import signal
import threading
from datetime import datetime, timezone
from logging import Logger
from typing import Any, Callable

from ds_agent.session_store import (
    HEARTBEAT_INTERVAL_SEC as _HEARTBEAT_INTERVAL_SEC,
)
from ds_agent.session_store import (
    HEARTBEAT_STALE_THRESHOLD_SEC,
    STATE_DOCUMENT,
    load_session_document,
    running_state_from_state_data,
)
from ds_agent.utils.aws import get_logger

logger: Logger = get_logger(__name__)

# Both heartbeat constants are defined in session_store, which owns the rules that
# read them. They are re-exported here because callers import the staleness
# threshold from this module.
__all__ = ["AsyncJobRunner", "HEARTBEAT_STALE_THRESHOLD_SEC"]


class AsyncJobRunner:
    """Manages one background job per session.

    Thread-safe: multiple MCP requests can check status concurrently.
    Only one job runs per session at a time.
    """

    def __init__(self) -> None:
        self._threads: dict[str, threading.Thread] = {}
        self._status: dict[str, str] = {}  # "running" | "completed" | "failed: reason"
        self._running_phase: dict[str, str] = {}  # session_id → phase name
        self._lock = threading.Lock()

        # Register SIGTERM handler for graceful shutdown
        signal.signal(signal.SIGTERM, self._handle_sigterm)

    def start(
        self,
        session_id: str,
        phase: str,
        target_fn: Callable[[], None],
        ctx: Any,
    ) -> bool:
        """Start a background job for a session.

        Args:
            session_id: Session owning this job.
            phase: Phase name ("materialization", "optimization", "full_pipeline").
            target_fn: Callable that runs the phase (blocks until complete).
            ctx: Context object — the background thread is the SOLE writer
                while the job is running (save_state() ownership transfers here).

        Returns:
            True if started, False if a job is already running for this session.
        """
        with self._lock:
            if self.is_running(session_id):
                logger.warning(
                    "Job already running for session=%s, phase=%s",
                    session_id,
                    self._running_phase.get(session_id, "unknown"),
                )
                return False

            # is_running() only sees threads this container started. Requests for one
            # session can land on any container, and the optimization phase runs on a
            # Fargate task that is not this process at all, so on its own that check
            # lets a second worker start a duplicate job that writes the same S3
            # state. The persisted heartbeat is the one signal every worker shares.
            phase_elsewhere = self._running_on_another_worker(session_id)
            if phase_elsewhere:
                logger.warning(
                    "Refusing to start %s for session=%s: a fresh heartbeat shows "
                    "phase=%s already running on another worker",
                    phase,
                    session_id,
                    phase_elsewhere,
                )
                return False

            thread = threading.Thread(
                target=self._run_job,
                args=(session_id, phase, target_fn, ctx),
                name=f"ds-agent-{session_id[:12]}-{phase}",
                daemon=True,
            )
            self._threads[session_id] = thread
            self._status[session_id] = "running"
            self._running_phase[session_id] = phase

            # Write running_phase + initial heartbeat to S3
            ctx.running_phase = phase
            ctx.mark_progress()  # a new job is progress the counters cannot see
            ctx.publish_heartbeat()
            ctx.save_state()

            thread.start()
            logger.info("Background job started: session=%s, phase=%s", session_id, phase)
            return True

    def is_running(self, session_id: str) -> bool:
        """Check if a job is currently running for this session."""
        if session_id not in self._threads:
            return False
        return self._threads[session_id].is_alive()

    def get_status(self, session_id: str) -> str:
        """Get job status: 'running', 'completed', 'failed: reason', or 'idle'."""
        if session_id not in self._status:
            return "idle"
        # Update status if thread finished but status not yet updated
        if self._status[session_id] == "running" and not self.is_running(session_id):
            self._status[session_id] = "completed"
        return self._status[session_id]

    def get_running_phase(self, session_id: str) -> str:
        """Get the currently running phase name (or empty string)."""
        if self.is_running(session_id):
            return self._running_phase.get(session_id, "")
        return ""

    @staticmethod
    def _running_on_another_worker(session_id: str) -> str:
        """Phase another worker is running for this session, or "" if none is.

        Decided from the persisted heartbeat, so it holds across containers. A job
        that died without clearing ``running_phase`` goes stale within the threshold
        and reads as interrupted rather than running, which keeps resume working:
        this refuses duplicates, not retries.
        """
        state = load_session_document(session_id, STATE_DOCUMENT)
        if not state:
            return ""
        verdict = running_state_from_state_data(state)
        # A stalled worker is still a worker: starting a second job would clear its
        # history.
        if verdict and verdict[0] in ("running", "stalled"):
            return verdict[1]
        return ""

    # ─── Private Methods ──────────────────────────────────────────────────

    def _run_job(
        self,
        session_id: str,
        phase: str,
        target_fn: Callable[[], None],
        ctx: Any,
    ) -> None:
        """Execute the job in a background thread with periodic heartbeat.

        The heartbeat writes `heartbeat_ts` to S3 every _HEARTBEAT_INTERVAL_SEC
        so that get_status() on ANY container instance can determine if the job
        is still alive (running) or dead (interrupted).
        """
        # Start heartbeat thread
        heartbeat_stop = threading.Event()
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(session_id, ctx, heartbeat_stop),
            name=f"ds-agent-{session_id[:12]}-heartbeat",
            daemon=True,
        )
        heartbeat_thread.start()

        try:
            logger.info("Job executing: session=%s, phase=%s", session_id, phase)
            target_fn()

            # Success: stop heartbeat, wait for it to finish, then clear and save
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=5)

            with self._lock:
                self._status[session_id] = "completed"
                self._running_phase.pop(session_id, None)

            ctx.running_phase = ""
            ctx.heartbeat_ts = ""
            ctx.save_state()
            logger.info("Job completed: session=%s, phase=%s", session_id, phase)

        except Exception as e:
            import traceback
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=5)

            error_msg = str(e)
            error_trace = traceback.format_exc()[-1000:]
            logger.error(
                "Job failed: session=%s, phase=%s, error=%s\n%s",
                session_id, phase, error_msg, error_trace,
            )

            with self._lock:
                self._status[session_id] = f"failed: {error_msg[:200]}"
                self._running_phase.pop(session_id, None)

            # Persist failure state so get_status shows the error
            try:
                ctx.running_phase = ""
                ctx.heartbeat_ts = ""
                ctx.last_error = f"[{phase}] {error_msg[:300]}\n{error_trace[-500:]}"
                ctx.append_log(phase, "error", error_msg[:500])
                ctx.save_state()
            except Exception as save_err:
                # Last resort: write error directly to S3 if ctx.save_state fails
                logger.error("Failed to save error state: %s", save_err)
                try:
                    import json as _json
                    import os as _os
                    import boto3
                    bucket = _os.getenv("DS_S3_BUCKET", "")
                    if bucket:
                        s3 = boto3.client("s3")
                        error_data = {
                            "session_id": session_id,
                            "phase": phase,
                            "error": error_msg[:500],
                            "traceback": error_trace[-500:],
                            "ts": datetime.now(timezone.utc).isoformat(),
                        }
                        s3.put_object(
                            Bucket=bucket,
                            Key=f"sessions/{session_id}/last_error.json",
                            Body=_json.dumps(error_data, indent=2),
                        )
                        logger.info("Wrote error to S3: sessions/%s/last_error.json", session_id)
                except Exception:
                    logger.error("All error persistence failed for session=%s", session_id)

    def _heartbeat_loop(
        self, session_id: str, ctx: Any, stop_event: threading.Event
    ) -> None:
        """Write heartbeat_ts to S3 every _HEARTBEAT_INTERVAL_SEC.

        Any container can read heartbeat_ts from S3 and determine:
        - Fresh (< HEARTBEAT_STALE_THRESHOLD_SEC old) → job is running
        - Stale (> HEARTBEAT_STALE_THRESHOLD_SEC old) → job interrupted
        """
        logger.info("Heartbeat started: session=%s, interval=%ds", session_id, _HEARTBEAT_INTERVAL_SEC)
        while not stop_event.wait(timeout=_HEARTBEAT_INTERVAL_SEC):
            try:
                ctx.publish_heartbeat()
                ctx.save_state()
                logger.debug("Heartbeat written: session=%s", session_id)
            except Exception as e:
                logger.warning("Heartbeat save failed: session=%s, error=%s", session_id, e)
        logger.info("Heartbeat stopped: session=%s", session_id)

    def _handle_sigterm(self, signum: int, frame: Any) -> None:
        """Handle SIGTERM for graceful shutdown.

        AgentCore sends SIGTERM before SIGKILL (10-30s grace period).
        Log which sessions have active jobs so the interrupt is detectable.
        """
        active = [
            f"{sid}({self._running_phase.get(sid, '?')})"
            for sid, t in self._threads.items()
            if t.is_alive()
        ]
        if active:
            logger.warning(
                "SIGTERM received — %d active job(s) will be interrupted: %s",
                len(active),
                ", ".join(active),
            )
        else:
            logger.info("SIGTERM received — no active jobs, clean shutdown")
