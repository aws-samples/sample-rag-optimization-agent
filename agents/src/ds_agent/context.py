"""Context model — pipeline state + local/S3 JSON persistence + audit log.

Single pipeline_state.json file (local + S3 mirror, JSON, human-readable) replaces
the prior checkpoint.pkl + trace.json + in-memory-only Context with one auditable file.

Persistence hierarchy:
  - save_state() writes to local project_dir AND S3 (if bucket configured)
  - load_state() tries local first, falls back to S3 (container restart recovery)

Strands conversation history is separate (in-memory + summary); it is NOT
serialized here. Only `conversation_summary` bridges the two layers.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from ds_agent.utils.aws import get_iso_timestamp, get_logger

logger = get_logger(__name__)

PHASE_ORDER = ["initialization", "materialization", "optimization", "reporting"]

_EARLIEST = datetime.min.replace(tzinfo=timezone.utc)


def _entry_time(entry: dict[str, Any]) -> datetime:
    """Parse a log entry's timestamp; entries without a readable one sort first."""
    try:
        parsed = datetime.fromisoformat(entry["ts"])
    except (KeyError, TypeError, ValueError):
        return _EARLIEST
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def merge_logs(*logs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return the entries of every log once each, in time order.

    The AgentCore agent and the Fargate task both save the run log; merging keeps
    every entry either one wrote. Two entries are the same when ts, phase, action,
    and detail all match.
    """
    seen: set[tuple[Any, ...]] = set()
    merged: list[dict[str, Any]] = []
    for log in logs:
        for entry in log or []:
            key = (
                entry.get("ts"),
                entry.get("phase"),
                entry.get("action"),
                str(entry.get("detail", "")),
            )
            if key not in seen:
                seen.add(key)
                merged.append(entry)
    return sorted(merged, key=_entry_time)  # stable: equal times keep arrival order


@dataclass
class S3Paths:
    """S3 URI templates for AWS-consumed artifacts only.

    Only data consumed by AWS services (splits for Bedrock Evaluations,
    eval datasets) lives on S3. Everything else is local in project_dir.
    """

    bucket: str
    session_id: str

    @property
    def base(self) -> str:
        return f"s3://{self.bucket}/sessions/{self.session_id}"

    @property
    def splits_dir(self) -> str:
        return f"{self.base}/splits"

    @property
    def eval_datasets_dir(self) -> str:
        return f"{self.base}/eval_datasets"

    def split_path(self, name: str) -> str:
        return f"{self.splits_dir}/{name}"

    def eval_dataset_path(self, experiment_id: str) -> str:
        return f"{self.eval_datasets_dir}/{experiment_id}_eval.jsonl"


class Context(BaseModel):
    """Pipeline state — persisted as pipeline_state.json in local project_dir.

    Two layers of context in the system:
    1. Pipeline state (this file) — structured data shared between ALL agents.
    2. Orchestrator conversation history — Strands-owned, in-memory, ephemeral.
       Summarized into conversation_summary on save for crash recovery.
    """

    # ── Runtime-only (excluded from persistence) ──
    s3_paths: S3Paths | None = Field(default=None, exclude=True)
    project_dir: str = Field(default=".", exclude=True)
    user_command: str = Field(default="", exclude=True)
    session_id: str = Field(default="", exclude=True)
    # Observability substrate instance. Typed Any (not the
    # concrete Observability class) to avoid a context->shared.observability import
    # cycle; exclude=True keeps the non-serializable client out of model_dump/save_state.
    observability: Any = Field(default=None, exclude=True)
    # Guards the run log: the heartbeat thread saves while other threads append.
    _log_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    # ── Persisted in pipeline_state.json ──

    # Configuration
    data_source: str = ""
    ground_truth_dataset: str = ""
    task_description: str = ""
    score_target: float = 0.90
    max_experiments: int = 30
    # DSPy COPRO size, per-session override. None → fall back to config.json/env
    # (DS_DSPY_COPRO_BREADTH/DEPTH). The breadth*depth<=19 bound is enforced at resolve time.
    dspy_copro_breadth: int | None = None
    dspy_copro_depth: int | None = None

    # Conversation recovery
    conversation_summary: str = ""

    # Phase results
    phase_summaries: dict[str, str] = Field(default_factory=dict)
    split_results: dict | None = None
    experiment_config: dict | None = None
    initial_evaluation_scores: dict | None = None
    initial_kb_id: str = ""
    optimized_prompt: str = ""

    # Experiment history
    experiment_history: list = Field(default_factory=list)

    # Optimization inner-loop resume state
    # (was in the separate S3 pickle; now unified here)
    optimization_split_results: dict | None = None
    optimization_iteration: int = 0
    optimization_budget_used: int = 0
    dspy_trigger_count: int = 0
    # The circuit breaker's persisted state (shared.circuit_breaker.CircuitBreakerState).
    circuit_breaker: dict = Field(default_factory=dict)
    # Which end-of-run step a resume should start at: "" (none), "dspy_trigger",
    # or "test_set_evaluation". Set only when the loop ends without a trip.
    post_sweep_step: str = ""

    # Best results
    best_config: dict | None = None
    winning_kb_id: str = ""
    best_validation_composite: float = 0.0

    # Reporting
    final_report: dict | None = None
    test_scores: dict | None = None

    # Audit log — append-only array of timestamped events
    log: list[dict] = Field(default_factory=list)

    # Async job tracking — set by AsyncJobRunner, cleared on completion/failure
    # Enables get_status() to detect "running" from a cold S3 read
    running_phase: str = ""
    heartbeat_ts: str = ""  # ISO 8601 UTC — updated every 60s by heartbeat thread
    # The run's progress counters as last seen by a heartbeat, and when they last
    # moved (UTC). A fresh heartbeat with an old progress time reads as stalled.
    heartbeat_progress: str = ""
    heartbeat_progress_ts: str = ""
    # True while the inline materialization subprocess runs; its counters stay
    # frozen for hours, which must not read as stalled.
    materialization_active: bool = False
    last_error: str = ""  # Last error message from failed phase dispatch

    # Fargate offload tracking — set when /optimize launches a Fargate task
    fargate_task_arn: str = ""  # Full ECS task ARN (empty = no Fargate task)
    fargate_cluster_arn: str = ""  # ECS cluster ARN for DescribeTasks calls

    # ── Validators ──

    @field_validator("score_target")
    @classmethod
    def clamp_score_target(cls, v: float) -> float:
        """Clamp score_target to [0.0, 1.0]."""
        return max(0.0, min(1.0, v))

    @field_validator("max_experiments")
    @classmethod
    def clamp_max_experiments(cls, v: int) -> int:
        """Clamp max_experiments to [1, 100]."""
        return max(1, min(100, v))

    # ── Configuration gate ──

    def has_valid_configuration(self) -> bool:
        """Check if minimum config is set to dispatch phases."""
        return bool(self.data_source and self.ground_truth_dataset)

    # ── Context injection for sub-agent prompts ──

    def prior_context_prompt(self) -> str:
        """Build context string injected into sub-agent _input()."""
        parts = []
        if self.task_description:
            parts.append(f"Task: {self.task_description[:200]}")
        if self.phase_summaries:
            parts.append(
                "Completed phases: "
                + ", ".join(
                    f"{k}: {v[:100]}" for k, v in self.phase_summaries.items()
                )
            )
        if self.best_validation_composite > 0:
            parts.append(
                f"Best validation score: {self.best_validation_composite:.3f}"
            )
        if self.experiment_history:
            parts.append(f"Experiments run: {len(self.experiment_history)}")
        if self.winning_kb_id:
            parts.append(f"Winning KB: {self.winning_kb_id}")
        return "\n".join(parts)

    def user_inputs_dict(self) -> dict[str, Any]:
        """Return user-configured values as a dict for display/logging.

        Includes legacy key aliases (ground_truth_qa_dataset) for compatibility
        with preserved orchestrator code that reads these keys.
        """
        return {
            "data_source": self.data_source,
            "ground_truth_dataset": self.ground_truth_dataset,
            "ground_truth_qa_dataset": self.ground_truth_dataset,  # Legacy alias
            "task_description": self.task_description,
            "score_target": self.score_target,
            "max_experiments": self.max_experiments,
        }

    # ── Downstream invalidation ──

    def invalidate_downstream(self, phase: str) -> None:
        """Clear all state for phases after the given phase, plus the phase's own outputs.

        Re-running a phase overwrites its own artifacts and clears everything downstream.
        A phase's INPUTS (produced by earlier phases) are preserved.
        """
        if phase not in PHASE_ORDER:
            return
        idx = PHASE_ORDER.index(phase)

        # Clear phase_summaries for all downstream phases (not self — re-run replaces it)
        for downstream in PHASE_ORDER[idx + 1:]:
            self.phase_summaries.pop(downstream, None)

        # Clear optimization outputs if re-running optimization or earlier
        if idx <= PHASE_ORDER.index("optimization"):
            self.experiment_history = []
            self.best_config = None
            self.winning_kb_id = ""
            self.best_validation_composite = 0.0
            self.optimization_split_results = None
            self.optimization_iteration = 0
            self.optimization_budget_used = 0
            self.dspy_trigger_count = 0
            self.post_sweep_step = ""
            # test_scores is an optimization output (computed at end of Phase 3)
            self.test_scores = None

        # Clear reporting outputs if re-running reporting or earlier
        if idx <= PHASE_ORDER.index("reporting"):
            self.final_report = None

    # ── Persistence: pipeline_state.json (local + S3) ──

    @property
    def _s3_persistence_enabled(self) -> bool:
        """True when S3 bucket is configured for durable persistence."""
        from ds_agent.constants import get_s3_bucket
        bucket = get_s3_bucket()
        return bool(bucket and self.session_id)

    def save_state(self, merge_log: bool = True) -> None:
        """Serialize persisted fields to pipeline_state.json (local + S3).

        Writes to local project_dir for fast access, then mirrors to S3 for
        durability across container recycling on AgentCore.

        Thread ownership: during async optimization, ONLY the background thread
        calls save_state(). The MCP request thread skips it when a job is running.

        Args:
            merge_log: Keep every run-log entry already saved for this session, in the
                local file and on S3, alongside the ones in memory. Pass False only
                when the log is being replaced on purpose (/resume).
        """
        path = Path(self.project_dir) / "pipeline_state.json"
        path.parent.mkdir(parents=True, exist_ok=True)

        existing: dict[str, Any] | None = None
        # Protect against overwriting with less data (e.g., after a failed resume)
        if path.exists():
            try:
                existing = json.loads(path.read_text())
                existing_exps = len(existing.get("experiment_history", []))
                current_exps = len(self.experiment_history) if self.experiment_history else 0
                if existing_exps > 0 and current_exps == 0:
                    logger.warning(
                        "Skipping save_state: would overwrite %d experiments with 0",
                        existing_exps,
                    )
                    return
            except (json.JSONDecodeError, Exception):
                pass

        if merge_log:
            saved_s3 = self._load_state_from_s3() or {}
            with self._log_lock:
                self.log = merge_logs(
                    (existing or {}).get("log"), saved_s3.get("log"), self.log
                )

        data = self.model_dump(
            exclude={"s3_paths", "project_dir", "user_command"}
        )
        # Always include session_id for resume
        data["session_id"] = self.session_id

        # experiment_config is a generation input, so it is persisted with its real value (an empty
        # prompt_template stays empty). Readers that want the "default" label apply it on display;
        # writing it here would make a reloaded config send the literal word as the prompt body.

        # Write locally
        path.write_text(json.dumps(data, indent=2, default=str))
        logger.debug("State saved to %s", path)

        # Mirror to S3 for durability across container recycling
        self._save_state_to_s3(data)

    def load_state(self) -> bool:
        """Load persisted fields from pipeline_state.json.

        Tries local file first (fast path), falls back to S3 (container restart).
        Returns True if loaded successfully from either source.
        Missing file or invalid JSON -> start fresh without crashing.
        """
        # Preserve session_id — don't let loaded empty value overwrite it
        original_session_id = self.session_id

        path = Path(self.project_dir) / "pipeline_state.json"

        # Try local first
        if path.exists():
            try:
                data = json.loads(path.read_text())
                self._apply_state_data(data, original_session_id)
                logger.info("State loaded from %s", path)
                return True
            except (json.JSONDecodeError, Exception) as e:
                logger.warning("Failed to load local state: %s", e)

        # Fall back to S3 (container restart recovery)
        data = self._load_state_from_s3()
        if data:
            self._apply_state_data(data, original_session_id)
            # Write locally for subsequent fast access
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2, default=str))
            logger.info("State loaded from S3 (container recovery)")
            return True

        logger.debug("No state file at %s or S3, starting fresh", path)
        return False

    def publish_heartbeat(self) -> None:
        """Stamp the heartbeat, and the progress time when the run's counters moved.

        Progress is optimization_iteration and the experiment count only: the log
        grows on refusals and other entries that are not progress.
        """
        now = datetime.now(timezone.utc).isoformat()
        token = f"{self.optimization_iteration}:{len(self.experiment_history or [])}"
        if token != self.heartbeat_progress or not self.heartbeat_progress_ts:
            self.heartbeat_progress = token
            self.heartbeat_progress_ts = now
        self.heartbeat_ts = now

    def mark_progress(self) -> None:
        """Restart the progress time at a step the counters cannot see."""
        self.heartbeat_progress_ts = datetime.now(timezone.utc).isoformat()

    def liveness_state(self) -> dict[str, Any]:
        """Return the fields the status verdict reads, from this in-memory context."""
        return {
            "running_phase": self.running_phase,
            "heartbeat_ts": self.heartbeat_ts,
            "heartbeat_progress_ts": self.heartbeat_progress_ts,
            "materialization_active": self.materialization_active,
        }

    def adopt_saved_state(self, saved: dict[str, Any]) -> None:
        """Replace this context with saved state, keeping log entries only in memory."""
        with self._log_lock:  # _apply_state_data never calls append_log
            in_memory = list(self.log)
            self._apply_state_data(saved, self.session_id)
            self.log = merge_logs(self.log, in_memory)

    def _apply_state_data(self, data: dict, original_session_id: str) -> None:
        """Apply loaded state data to this Context instance."""
        for k, v in data.items():
            if hasattr(self, k):
                setattr(self, k, v)
        # Sessions saved before the rename store the DSPy run count under its old
        # name; read it so a resumed sweep keeps its count and its cap of 3.
        if "dspy_trigger_count" not in data and "dspy_retrigger_count" in data:
            self.dspy_trigger_count = data["dspy_retrigger_count"]
        # Re-apply validators that setattr bypasses
        self.score_target = max(0.0, min(1.0, self.score_target))
        self.max_experiments = max(1, min(100, self.max_experiments))
        # Restore session_id if it was set before load
        if original_session_id:
            self.session_id = original_session_id
        # Clear running_phase on load — if it was set, the job is dead (container restarted)
        # EXCEPTION: if fargate_task_arn is set, the job is running on Fargate (separate container)
        # and running_phase should NOT be cleared — Fargate owns it.
        if self.running_phase and not self.fargate_task_arn:
            logger.warning(
                "Cleared stale running_phase='%s' — container restarted mid-job",
                self.running_phase,
            )
            self.running_phase = ""

    def _save_state_to_s3(self, data: dict) -> None:
        """Best-effort persist pipeline_state.json to S3 for durability."""
        if not self._s3_persistence_enabled:
            return
        try:
            from ds_agent.constants import get_s3_bucket
            from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session
            bucket = get_s3_bucket()
            session = get_boto3_session()
            s3_client = session.client("s3", config=get_boto3_client_config())
            s3_key = f"sessions/{self.session_id}/pipeline_state.json"
            s3_client.put_object(
                Bucket=bucket,
                Key=s3_key,
                Body=json.dumps(data, indent=2, default=str),
                ContentType="application/json",
            )
            logger.debug("State persisted to s3://%s/%s", bucket, s3_key)
        except Exception as e:
            logger.warning("Failed to persist state to S3: %s", e)

    def _load_state_from_s3(self) -> dict | None:
        """Try to load pipeline_state.json from S3 (container restart recovery).

        A None here means the session starts over, so the read has to say out loud
        whether it found nothing or failed to look. See ds_agent.session_store.
        """
        if not self._s3_persistence_enabled:
            return None

        from ds_agent.session_store import STATE_DOCUMENT, load_session_document

        return load_session_document(self.session_id, STATE_DOCUMENT)

    # ── Audit log ──

    def append_log(self, phase: str, action: str, detail: str = "") -> str:
        """Append an event to the audit log and return its timestamp.

        The log is persisted as part of pipeline_state.json (no separate file).
        """
        ts = get_iso_timestamp()
        with self._log_lock:
            self.log.append(
                {"ts": ts, "phase": phase, "action": action, "detail": detail}
            )
        return ts

    def save_artifact(self, filename: str, content: str) -> None:
        """Save a markdown artifact to both local project_dir and S3.

        Artifacts are stored at:
          Local: {project_dir}/{filename}
          S3:    sessions/{session_id}/artifacts/{filename}

        Args:
            filename: The artifact filename (e.g. "eda_observations.md")
            content: The markdown content to write
        """
        from pathlib import Path

        # Write locally
        if self.project_dir:
            local_path = Path(self.project_dir) / filename
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_text(content, encoding="utf-8")
            logger.debug("Artifact saved locally: %s", local_path)

        # Write to S3
        if not self._s3_persistence_enabled:
            return
        try:
            from ds_agent.constants import get_s3_bucket
            from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session
            bucket = get_s3_bucket()
            session = get_boto3_session()
            s3_client = session.client("s3", config=get_boto3_client_config())
            s3_key = f"sessions/{self.session_id}/artifacts/{filename}"
            s3_client.put_object(
                Bucket=bucket,
                Key=s3_key,
                Body=content.encode("utf-8"),
                ContentType="text/markdown",
            )
            logger.info("Artifact saved to s3://%s/%s", bucket, s3_key)
        except Exception as e:
            logger.warning("Failed to save artifact to S3: %s", e)
