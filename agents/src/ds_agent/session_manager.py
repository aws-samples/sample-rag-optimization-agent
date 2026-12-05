"""SessionManager — server-side session-to-orchestrator cache.

Maps session_id → (Context, RAGOrchestratorAgent) for the container's lifetime.
On first access: loads pipeline_state.json from S3 (or starts fresh).
On subsequent access: returns the cached instance (conversation history preserved).
On container restart: recreates from S3 (pipeline progress preserved, chat history lost).

Thread-safety: uses per-session locks to prevent duplicate orchestrator creation
on concurrent requests for the same session_id (review finding #1 fix).
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from logging import Logger
from typing import Any

from ds_agent.constants import SESSION_ID_PATTERN
from ds_agent.session_store import (
    ERROR_DOCUMENT,
    STATE_DOCUMENT,
    load_session_document,
    running_state_from_state_data,
    stalled_message,
)
from ds_agent.utils.aws import get_logger
from shared.experiment_naming import experiment_id

logger: Logger = get_logger(__name__)

# Session ID validation — one source of truth in constants.py (also used by
# session_store.load_session_document) — prevents path traversal / cross-session key injection.
_SESSION_ID_PATTERN = SESSION_ID_PATTERN


class SessionManager:
    """Manages session instances for the MCP server.

    Each session_id maps to a (Context, RAGOrchestratorAgent) tuple.
    The cache lives in-memory for the container's lifetime.
    """

    def __init__(self, job_runner: object | None = None) -> None:
        self._sessions: dict[str, tuple[Any, Any]] = {}  # session_id → (ctx, orchestrator)
        self._orch_tools: dict[str, Any] = {}  # session_id → OrchestratorTools
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._global_lock = threading.Lock()  # Protects _locks dict creation
        self._job_runner = job_runner  # AsyncJobRunner instance (passed to factory)

    def get_or_create(self, session_id: str) -> tuple[Any, Any]:
        """Get existing session or create a new one.

        Thread-safe: uses per-session lock to prevent duplicate creation
        when concurrent requests arrive for the same session_id.

        Args:
            session_id: Unique session identifier (from Quick Suite).

        Returns:
            Tuple of (Context, RAGOrchestratorAgent).

        Raises:
            ValueError: If session_id contains invalid characters.
        """
        # Validate session_id to prevent path traversal / S3 key injection
        if not _SESSION_ID_PATTERN.match(session_id):
            raise ValueError(
                f"Invalid session_id: must be 1-128 alphanumeric/dash/underscore characters. "
                f"Got: {session_id[:50]!r}"
            )
        # Fast path: already cached
        if session_id in self._sessions:
            return self._sessions[session_id]

        # Get or create the per-session lock (thread-safe)
        with self._global_lock:
            lock = self._locks[session_id]

        # Slow path: create under per-session lock
        with lock:
            # Double-check after acquiring lock (another thread may have created it)
            if session_id in self._sessions:
                return self._sessions[session_id]

            ctx, orchestrator = self._create_session(session_id)
            self._sessions[session_id] = (ctx, orchestrator)
            logger.info("Session created: %s", session_id)
            return ctx, orchestrator

    def save_session(self, session_id: str) -> None:
        """Persist session state to S3.

        Called after chat() tool completes (when no background job is running).
        """
        if session_id in self._sessions:
            ctx, _ = self._sessions[session_id]
            ctx.save_state()

    def get_orchestrator_tools(self, session_id: str) -> Any | None:
        """Get the OrchestratorTools instance for direct phase dispatch.

        Returns None if the session hasn't been created yet.
        """
        return self._orch_tools.get(session_id)

    def get_status_dict(self, session_id: str) -> dict[str, Any]:
        """Get pipeline status as a dict.

        Reads from the in-memory Context if cached, otherwise loads from S3 directly.
        This avoids creating a full orchestrator just to check status.

        Detects interrupted jobs: if S3 shows running_phase but no in-memory
        thread is active, the container was restarted mid-job.

        Also surfaces async job failure reasons from the in-memory AsyncJobRunner.

        Args:
            session_id: Session to check.

        Returns:
            Dict with status fields (completed_phases, experiments, best_score, etc.)
        """
        # If we have the session cached, read from in-memory Context
        if session_id in self._sessions:
            ctx, _ = self._sessions[session_id]
            status = self._build_status_from_context(ctx, session_id)

            # Surface job runner status (running / failed / completed)
            job_status = self._job_runner.get_status(session_id) if self._job_runner else "idle"
            if job_status.startswith("failed:"):
                status["status"] = "failed"
                status["error"] = job_status[len("failed:"):].strip()
            elif self._job_runner and self._job_runner.is_running(session_id):
                from ds_agent.session_store import apply_run_verdict

                phase = self._job_runner.get_running_phase(session_id)
                apply_run_verdict(status, ctx.liveness_state(), phase)
                status["running_phase"] = phase
            else:
                # No thread running here, which is not the same as no job running: the
                # in-memory check cannot see a phase running on another container or on
                # the Fargate task. Fall back to the shared heartbeat, which is the
                # only signal every worker can read. Without this a live phase reports
                # itself idle to whichever container happens to answer.
                self._overlay_persisted_run_state(status, session_id)

            if ctx.materialization_active:
                self._overlay_materialization_progress(status, session_id)
            # Last: an exit-0 reconcile above has already reloaded any trip into ctx.
            self._overlay_circuit_breaker(
                status, getattr(ctx, "circuit_breaker", None)
            )
            return status

        # Otherwise, read pipeline_state.json from S3 directly. A read that raises is
        # reported as "unknown" rather than read as a fresh session; a missing object
        # still means no saved state.
        try:
            state_data = self._load_state_from_s3(session_id, raise_on_error=True)
        except Exception as read_exc:  # pylint: disable=broad-exception-caught
            return {
                "session_id": session_id,
                "status": "unknown",
                "error": f"Could not read saved state: {read_exc}",
            }
        if state_data:
            status = self._build_status_from_state_data(state_data, session_id)

            # Detect running vs interrupted from heartbeat_ts. A running job writes it
            # every HEARTBEAT_INTERVAL_SEC, so any container can read it: fresh means
            # running, stale means the worker died mid-phase. Same rule as the cached
            # path above, and the state is already in hand so it is not re-read.
            self._overlay_persisted_run_state(status, session_id, state_data)

            # Surface last error from pipeline_state (if the job saved one)
            last_error = state_data.get("last_error", "")
            if last_error:
                status["last_error"] = last_error

            # Fallback: check for last_error.json (written when ctx.save_state fails)
            if not last_error:
                error_data = self._load_error_from_s3(session_id)
                if error_data:
                    status["last_error"] = error_data.get("error", "")
                    status["error_traceback"] = error_data.get("traceback", "")
                    if not status.get("status") or status["status"] == "idle":
                        status["status"] = "failed"

            if state_data.get("materialization_active"):
                self._overlay_materialization_progress(status, session_id)

            # Surface log entries
            log_entries = state_data.get("log", [])
            if log_entries:
                # Show last 5 log entries
                status["recent_log"] = log_entries[-5:]

            # Last: paused outranks the failed/idle this path may have set.
            self._overlay_circuit_breaker(status, state_data.get("circuit_breaker"))

            return status

        # No state found — fresh/unknown session
        return {
            "session_id": session_id,
            "status": "idle",
            "completed_phases": [],
            "experiments": {"completed": 0, "total_budget": 30},
            "best_score": 0.0,
            "best_config": None,
            "has_configuration": False,
        }

    # ─── Private Methods ──────────────────────────────────────────────────

    def _create_session(self, session_id: str) -> tuple[Any, Any]:
        """Create a new session: CLIParams → Context → Factory → Orchestrator.

        Loads existing state from S3 if available (container restart recovery).
        """
        from ds_agent.config.params import CLIParams

        project_dir = self._get_project_dir(session_id)

        # Get default configuration from environment (injected by Terraform)
        data_source = os.getenv("DS_DATA_SOURCE", "")
        ground_truth = os.getenv("DS_GROUND_TRUTH", "")
        task_description = os.getenv("DS_TASK_DESCRIPTION", "")
        score_target = float(os.getenv("DS_SCORE_TARGET", "0.90"))
        max_experiments = int(os.getenv("DS_MAX_EXPERIMENTS", "30"))

        params = CLIParams(
            project_dir=project_dir,
            data_source=data_source,
            ground_truth_dataset=ground_truth,
            task_description=task_description,
            score_target=score_target,
            max_experiments=max_experiments,
            session_id=session_id,
        )

        ctx, factory = params.build_context_and_factory()

        # Create orchestrator (no streaming callback for MCP — responses are returned, not streamed)
        factory.response_callback = None
        factory.job_runner = self._job_runner
        orchestrator, orch_tools = factory.orchestrator()

        # Store OrchestratorTools for direct slash command dispatch
        self._orch_tools[session_id] = orch_tools

        logger.info(
            "Session initialized: session=%s, config_valid=%s, phases=%s",
            session_id,
            ctx.has_valid_configuration(),
            list(ctx.phase_summaries.keys()),
        )

        return ctx, orchestrator

    def _get_project_dir(self, session_id: str) -> str:
        """Get or create a local project directory for the session."""
        base_dir = os.getenv("DS_AGENT_PROJECTS_DIR", "/tmp/ds_agent_projects")
        project_dir = os.path.join(base_dir, session_id)
        os.makedirs(project_dir, exist_ok=True)
        return project_dir

    def _load_state_from_s3(
        self, session_id: str, raise_on_error: bool = False
    ) -> dict | None:
        """Load pipeline_state.json from S3 directly (without creating orchestrator).

        The status read passes ``raise_on_error`` so a failed fetch surfaces as
        "unknown"; the overlay fallbacks call it without the flag and keep today's
        None-on-error behavior.
        """
        return load_session_document(
            session_id, STATE_DOCUMENT, raise_on_error=raise_on_error
        )

    def _load_error_from_s3(self, session_id: str) -> dict | None:
        """Load last_error.json fallback (written when ctx.save_state fails)."""
        return load_session_document(session_id, ERROR_DOCUMENT)

    def _overlay_persisted_run_state(
        self,
        status: dict[str, Any],
        session_id: str,
        state_data: dict[str, Any] | None = None,
    ) -> None:
        """Overlay running or interrupted onto a status dict from the persisted heartbeat.

        Only applied when the answering container has not already decided the status,
        because the heartbeat is a fallback for what this container cannot see, not an
        override of what it can. A failed Fargate task, for instance, is a more useful
        answer than the "interrupted" its uncleared running_phase would produce.

        Args:
            status: Status dict to mutate in place.
            session_id: Session being reported.
            state_data: Already-loaded pipeline state, to avoid a second S3 read.
        """
        if status.get("status") != "idle":
            return

        if state_data is None:
            state_data = self._load_state_from_s3(session_id)
        if not state_data:
            return

        verdict = running_state_from_state_data(state_data)
        if not verdict:
            return

        run_status, phase = verdict
        if run_status == "running":
            status["status"] = "running"
            status["running_phase"] = phase
            status["message"] = (
                f"Phase '{phase}' is running in background. "
                f"Use get_status() to poll progress."
            )
        elif run_status == "stalled":
            status["status"] = "stalled"
            status["running_phase"] = phase
            status["message"] = stalled_message(phase)
        else:
            status["status"] = "interrupted"
            status["interrupted_phase"] = phase
            status["message"] = (
                f"Phase '{phase}' was interrupted (no heartbeat). "
                f"Resume by sending the command again (e.g. /{phase})."
            )

    @staticmethod
    def _summarize_experiments(
        experiment_history: list | None, total_budget: int
    ) -> dict[str, Any]:
        """Summarize experiment_history into status counts.

        A run reserves an ID slot before dispatching work, so the newest entry
        is often a `_placeholder` for an experiment still in flight. Counting
        raw length reports experiments that have not happened yet, and lumping
        failures in with successes hides that an experiment produced no score.

        Args:
            experiment_history: Raw experiment_history list (may be None).
            total_budget: Configured max_experiments for the session.

        Returns:
            Dict with completed/succeeded/failed/in_flight counts and total_budget.
        """
        history = experiment_history or []
        placeholders = [e for e in history if isinstance(e, dict) and e.get("_placeholder")]
        real = [e for e in history if isinstance(e, dict) and not e.get("_placeholder")]
        failed = [e for e in real if e.get("failed")]

        return {
            # "completed" counts experiments that finished, successfully or not —
            # this is what consumed budget.
            "completed": len(real),
            "succeeded": len(real) - len(failed),
            "failed": len(failed),
            "in_flight": len(placeholders),
            "total_budget": total_budget,
        }

    def _cost_summary(self, session_id: str) -> dict[str, Any] | None:
        """Read the observability rollup summary from S3 for /status and /report.

        Best-effort: a missing or unreadable ledger yields None (no cost block) rather
        than failing status. It is a plain read of sessions/{sid}/observability.json.
        """
        try:
            from ds_agent.session_store import load_session_document
            doc = load_session_document(session_id, "observability.json")
            return (doc or {}).get("rollup") or None
        except Exception:  # pylint: disable=broad-exception-caught
            return None

    def _overlay_circuit_breaker(
        self, status: dict[str, Any], circuit_breaker: Any
    ) -> None:
        """Overlay paused onto a status dict when the saved breaker is tripped.

        Paused outranks failed, idle, and interrupted, but never overrides a live
        run: a tripped breaker only takes effect once the run that tripped it has
        stopped. Requires a real dict with ``tripped is True``, so a MagicMock ctx or
        a pre-breaker saved state is left alone.

        Args:
            status: Status dict to mutate in place.
            circuit_breaker: The saved breaker dict (ctx.circuit_breaker or the
                state_data entry).
        """
        if status.get("status") in ("running", "stalled"):
            return
        if not isinstance(circuit_breaker, dict):
            return
        if circuit_breaker.get("tripped") is not True:
            return
        status["status"] = "paused"
        reason = circuit_breaker.get("reason")
        if reason:
            status["message"] = reason

    def _build_status_from_context(self, ctx: Any, session_id: str) -> dict[str, Any]:
        """Build status dict from an in-memory Context object."""
        completed_phases = list(ctx.phase_summaries.keys())

        status = {
            "session_id": session_id,
            "status": "idle",  # Caller overlays "running" from AsyncJobRunner
            "completed_phases": completed_phases,
            "experiments": self._summarize_experiments(
                ctx.experiment_history, ctx.max_experiments
            ),
            "best_score": ctx.best_validation_composite,
            "best_config": ctx.best_config,
            "has_configuration": ctx.has_valid_configuration(),
            "data_source": ctx.data_source,
            "task_description": ctx.task_description[:100] if ctx.task_description else "",
        }

        # After materialization completes, include baseline results so the user
        # can review scores before triggering /optimize
        if "materialization" in completed_phases and ctx.initial_evaluation_scores:
            status["baseline_results"] = {
                "training_composite": ctx.initial_evaluation_scores.get("training_composite", 0),
                "validation_composite": ctx.initial_evaluation_scores.get("validation_composite", 0),
                "training_metrics": ctx.initial_evaluation_scores.get("training_metrics", {}),
                "validation_metrics": ctx.initial_evaluation_scores.get("validation_metrics", {}),
                "experiment_config": ctx.experiment_config or {},
                "kb_id": ctx.initial_kb_id or "",
            }

        # Fargate task status overlay
        if ctx.fargate_task_arn:
            fargate_status = self._get_fargate_task_status(ctx)
            if fargate_status:
                status["fargate"] = fargate_status
                # Map Fargate status to top-level status
                fargate_state = fargate_status.get("state", "")
                if fargate_state in ("PROVISIONING", "PENDING", "ACTIVATING", "RUNNING"):
                    # ECS says the task is alive; its saved progress says whether it is
                    # advancing. Before its first save there is no verdict: running.
                    status["status"] = "running"
                    status["running_phase"] = "optimization (Fargate)"
                    if fargate_status.get("verdict") == "stalled":
                        status["status"] = "stalled"
                        status["message"] = stalled_message("optimization")
                elif fargate_state == "STOPPED":
                    exit_code = fargate_status.get("exit_code")
                    if exit_code == 0:
                        # Reconcile: reload results from S3 and clear tracking
                        self._reconcile_fargate_completion(ctx, fargate_status)
                        status["status"] = "idle"
                    else:
                        # The task failed or was killed, maybe before it could save
                        # or clear its own fields: release it so saves resume.
                        reason = fargate_status.get("reason") or (
                            f"exit {fargate_status.get('exit_code')}"
                        )
                        self._report_released_task(ctx, status, reason)
                elif fargate_state == "UNKNOWN" and self._forgotten_task_is_dead(ctx):
                    self._report_released_task(ctx, status, "task not found in ECS")

        cost = self._cost_summary(session_id)
        if cost:
            status["cost"] = cost

        return status

    def _build_status_from_state_data(self, data: dict, session_id: str) -> dict[str, Any]:
        """Build status dict from raw pipeline_state.json data (S3 read).

        Mirrors _build_status_from_context so a caller gets the same shape
        regardless of which container answers.
        """
        phase_summaries = data.get("phase_summaries", {})

        status = {
            "session_id": session_id,
            "status": "idle",
            "completed_phases": list(phase_summaries.keys()),
            "experiments": self._summarize_experiments(
                data.get("experiment_history"), data.get("max_experiments", 30)
            ),
            "best_score": data.get("best_validation_composite", 0.0),
            "best_config": data.get("best_config"),
            "has_configuration": bool(
                data.get("data_source") and data.get("ground_truth_dataset")
            ),
            "data_source": data.get("data_source", ""),
            "task_description": (data.get("task_description", "") or "")[:100],
        }
        cost = self._cost_summary(session_id)
        if cost:
            status["cost"] = cost
        return status

    def _get_fargate_task_status(self, ctx) -> dict[str, Any] | None:
        """Query ECS DescribeTasks for the Fargate optimization task.

        Returns a dict with state, exit_code, reason, or None if query fails.
        NOTE: This is a pure read — no state mutation. The caller handles transitions.
        """
        import os as _os

        if not ctx.fargate_task_arn or not ctx.fargate_cluster_arn:
            return None

        try:
            from ds_agent.utils.aws import get_boto3_session

            session = get_boto3_session()
            ecs = session.client("ecs", region_name=_os.environ.get("AWS_REGION", "us-east-1"))
            response = ecs.describe_tasks(
                cluster=ctx.fargate_cluster_arn,
                tasks=[ctx.fargate_task_arn],
            )
            tasks = response.get("tasks", [])
            if not tasks:
                return {"state": "UNKNOWN", "reason": "Task not found in ECS"}

            task = tasks[0]
            last_status = task.get("lastStatus", "UNKNOWN")
            result: dict[str, Any] = {
                "state": last_status,
                "task_arn": ctx.fargate_task_arn,
            }

            # Add timing info
            if task.get("createdAt"):
                result["created_at"] = task["createdAt"].isoformat()
            if task.get("startedAt"):
                result["started_at"] = task["startedAt"].isoformat()

            # If stopped, include exit code and reason
            if last_status == "STOPPED":
                containers = task.get("containers", [])
                if containers:
                    container = containers[0]
                    result["exit_code"] = container.get("exitCode")
                    result["reason"] = container.get("reason", task.get("stoppedReason", ""))
                else:
                    result["reason"] = task.get("stoppedReason", "")

            # If running, include experiment progress from S3 state
            elif last_status == "RUNNING":
                s3_state = self._load_state_from_s3(ctx.session_id)
                if s3_state:
                    run_verdict = running_state_from_state_data(s3_state)
                    if run_verdict:
                        result["verdict"] = run_verdict[0]
                    exp_history = s3_state.get("experiment_history", [])
                    result["experiments_completed"] = len(exp_history)
                    result["total_budget"] = s3_state.get("max_experiments", 30)
                    best = s3_state.get("best_validation_composite", 0.0)
                    if best > 0:
                        result["best_score_so_far"] = best

            return result

        except Exception as e:
            logger.warning("Failed to get Fargate task status: %s", e)
            return {"state": "QUERY_FAILED", "error": str(e)}

    @staticmethod
    def _overlay_materialization_progress(
        status: dict[str, Any], session_id: str
    ) -> None:
        """Show which node the inline baseline materialization is running.

        The subprocess saves its shard as each node starts, so this is the only live
        progress during the hours it runs. A missing or unreadable shard adds nothing.
        """
        try:
            from ds_agent.constants import get_s3_bucket
            from ds_agent.session_store import (
                HEARTBEAT_STALE_THRESHOLD_SEC,
                heartbeat_age_seconds,
            )
            from shared.config import DSConfig
            from shared.observability import read_shard

            bucket = get_s3_bucket()
            shard = (
                read_shard(bucket, session_id, experiment_id(0), DSConfig().metrics_s3_prefix)
                if bucket
                else None
            )
        except Exception:  # pylint: disable=broad-exception-caught
            return
        if not shard or not shard.get("current_node"):
            return
        age = heartbeat_age_seconds(shard.get("updated_at") or "")
        status["materialization"] = {
            "current_node": shard["current_node"],
            "updated_at": shard.get("updated_at"),
            # One node can run for tens of minutes, so stale means "no new node in
            # this long", not that the work stopped.
            "stale": age is None or age > HEARTBEAT_STALE_THRESHOLD_SEC,
        }

    @staticmethod
    def _report_released_task(ctx: Any, status: dict[str, Any], reason: str) -> None:
        """Release a stopped Fargate task and report the outcome on the status dict."""
        from ds_agent.session_store import release_stopped_fargate_task

        error = release_stopped_fargate_task(ctx, reason)
        if error is None:
            status["status"] = "unknown"
            status["error"] = (
                "Could not read the saved state of the stopped Fargate task."
            )
            return
        status["status"] = "failed"
        status["error"] = error or reason

    def _forgotten_task_is_dead(self, ctx: Any) -> bool:
        """True when ECS no longer knows the task and nothing shows it still running.

        ECS can briefly not find a task it has just started, so the task must have
        been launched more than the heartbeat threshold ago, and its saved heartbeat
        must not show it running.
        """
        from ds_agent.session_store import (
            running_state_from_state_data,
            task_needs_release,
        )

        if not task_needs_release(ctx, "not_found"):
            return False
        saved = self._load_state_from_s3(ctx.session_id) or {}
        verdict = running_state_from_state_data(saved)
        return not (verdict and verdict[0] in ("running", "stalled"))

    def _reconcile_fargate_completion(self, ctx, fargate_status: dict) -> None:
        """Handle Fargate task completion — reload results from S3, clear tracking.

        Called ONLY when fargate_status["state"] == "STOPPED" and exit_code == 0.
        Separated from the query to maintain CQS (query doesn't mutate).
        """
        # Reload results from S3 (Fargate CLI wrote them)
        closing_arn = ctx.fargate_task_arn
        s3_state = self._load_state_from_s3(ctx.session_id)
        if s3_state:
            ctx.adopt_saved_state(s3_state)
            if ctx.fargate_task_arn and ctx.fargate_task_arn != closing_arn:
                return  # another container launched a newer task; it owns the state

        # Re-clear Fargate fields AFTER reload (reload may have re-applied stale values
        # if the CLI didn't clear them — but the fixed CLI does clear them)
        ctx.fargate_task_arn = ""
        ctx.fargate_cluster_arn = ""
        ctx.running_phase = ""
        ctx.save_state()
