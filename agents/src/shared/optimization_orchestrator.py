"""optimization_orchestrator.py - Phase 3 agentic optimization orchestrator.

The deterministic experiment-execution infrastructure (subprocess parallelism,
KB reuse, DSPy, evaluation, checkpoint/resume, KB cleanup) is reused from the
original implementation. The Optimizing Agent decides which experiment to run next.
"""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from logging import Logger
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ds_agent.context import Context
from ds_agent.tools.optimization_tools import build_optimization_tools
from ds_agent.utils.aws import (
    get_boto3_client_config,
    get_boto3_session,
    get_iso_timestamp,
    get_logger,
)
from shared.circuit_breaker import (
    CircuitBreakerState,
    StageOutcome,
    classify_exception,
)
from shared.config import DSConfig
from shared.evaluation import (
    aggregate_per_question_composite,
    compute_llm_judge_scores,
    compute_recall_over_words,
    require_judge_coverage,
)
from shared.experiment_naming import (
    MATERIALIZATION_PHASE,
    experiment_folder,
    experiment_id,
    legacy_experiment_folder,
)
from shared.materialization_orchestrator import (
    PER_QUESTION_SCORES_FILE,
    TRAINING_ANSWERS_FILE,
    VALIDATION_ANSWERS_FILE,
    MaterializationOrchestrator,
    merge_retrieval_resilience,
)
from shared.models import DEFAULT_PROMPT_LABEL, ExperimentConfig
from shared.optimization_state import (
    EdaFindings,
    ExperimentResult,
    ExperimentSummary,
    OptimizationState,
    RetriggerDspyOutput,
    RetryFailedOutput,
)


class ChildExperimentError(RuntimeError):
    """A child experiment exited non-zero; carries the parsed stdout payload."""

    def __init__(self, message: str, payload: Dict[str, Any]) -> None:
        """Store the message and the child's parsed stdout payload."""
        super().__init__(message)
        self.payload = payload


class OptimizationOrchestrator:
    """Phase 3 agentic orchestrator — agent decides, workflow enforces."""

    logger: Logger = get_logger(f"{__name__}.OptimizationOrchestrator")

    def __init__(
        self,
        config: DSConfig,
        session_id: str,
        split_results: Dict[str, Any],
        initial_results: Dict[str, Any],
        factory: "DSAgentFactory",
        ctx: Context,
        save_state: Callable[[], None],
        eda_findings: Dict[str, Any],
        task_description: str,
    ) -> None:
        self.config = config
        self.session_id = session_id
        self.split_results = split_results
        self.initial_results = initial_results
        self.factory = factory
        self.ctx = ctx
        self.save_state = save_state
        self.eda_findings = eda_findings
        self.task_description = task_description

        # S3 bucket name (client created fresh per-call to avoid credential expiry)
        self._s3_bucket = os.environ.get("DS_S3_BUCKET", "")

        # Budget — from ctx.max_experiments
        self.budget_total = ctx.max_experiments
        self.budget_used = 1  # Phase 2 initial build counts as exp-001

        # Prompt state. prompt_template and persona are owned by the EDA agent (initial) and COPRO
        # (optimization), never the optimizing agent; the propose tool carries them forward so a
        # proposal cannot inject a prompt. `or ""` (not a .get default): the initial build emits
        # optimized_prompt=None (present-but-null), and ExperimentConfig.prompt_template is a
        # required str that rejects None.
        self.current_best_prompt: str = initial_results.get("optimized_prompt") or ""
        self.base_persona: str = (initial_results.get("experiment_config") or {}).get(
            "persona"
        ) or ""
        self.prompt_template_version: str = "v1"
        self.dspy_trigger_count: int = 0
        # DS_DSPY_MODE: "end_only" (run DSPy once on winning KB after optimization)
        #               "strategic" (agent can retrigger DSPy mid-loop, up to 3 times)
        self.dspy_mode: str = os.environ.get("DS_DSPY_MODE", "end_only")

        # Plateau detection — stop if no new best in N consecutive experiments
        self.plateau_window: int = int(os.environ.get("DS_PLATEAU_WINDOW", "8"))

        # The latching circuit breaker, restored from the saved state.
        self.circuit_breaker = CircuitBreakerState.from_dict(
            getattr(ctx, "circuit_breaker", None) or {}
        )
        # Where a resumed run restarts the end-of-run steps; "" means run the loop.
        self.post_sweep_step: str = getattr(ctx, "post_sweep_step", "") or ""

        # Loop control
        self.done: bool = False
        self.iteration: int = 1
        self.consecutive_failures: int = 0
        self.agent_decision_log: List[Dict[str, Any]] = []
        self._experiment_lock = threading.Lock()
        self._already_acted: List[bool] = [False]
        # Observability shards merged from experiment subprocesses;
        # deleted only after the session ledger is checkpointed.
        self._merged_shard_eids: set = set()

        # Subset state
        self.train_subset: List[Dict[str, Any]] = []
        self.val_subset: List[Dict[str, Any]] = []
        self.optimization_split_results: Dict[str, Any] = {}

        # Experiment history — seed with Phase 2 initial build
        self.experiment_history: List[Dict[str, Any]] = [
            {
                "experiment_id": experiment_id(0),
                "config": initial_results["experiment_config"],
                "kb_id": initial_results["kb_id"],
                "training_composite": initial_results["evaluation_scores"][
                    "training_composite"
                ],
                "validation_composite": initial_results["evaluation_scores"][
                    "validation_composite"
                ],
                "training_metrics": initial_results["evaluation_scores"][
                    "training_metrics"
                ],
                "validation_metrics": initial_results["evaluation_scores"][
                    "validation_metrics"
                ],
                "kb_reused": False,
                "prompt_version": "v1",
                "agent_rationale": "Initial Phase 2 build (baseline)",
                "failed": False,
                "error": None,
                "duration_seconds": self._baseline_duration(ctx),
                "timestamp": get_iso_timestamp(),
                "user_initiated": False,
            }
        ]

        # Track ALL KB IDs created during optimization (not just those in experiment_history).
        # Parallel batches can create intermediate KBs that don't end up as the recorded
        # kb_id for an experiment — those would be orphaned without this tracker.
        self._all_created_kb_ids: set = {initial_results["kb_id"]}

        self.logger.info(
            "OptimizationOrchestrator initialized — session: %s, budget: %d, initial val_composite: %.4f",
            session_id,
            self.budget_total,
            self.experiment_history[0]["validation_composite"],
        )

    # ── S3 Client (fresh per-call for credential refresh) ────────

    def _get_s3_client(self):
        """Create a fresh S3 client per call.

        Not for credential freshness (botocore's RefreshableCredentials resolve at signing time, so
        a cached client would rotate too). It removes shared mutable client state between the main
        loop and the parallel-batch threads over this multi-hour run. Creation is ~1ms, negligible
        against an S3 round-trip.
        """
        session = get_boto3_session()
        client_config = get_boto3_client_config()
        return session.client("s3", config=client_config)

    # ── Main Entry Point ──────────────────────────────────────────

    def run(self) -> Dict[str, Any]:
        """Execute the agentic optimization loop.

        Returns:
            Dict with best_config, test_scores, experiment_history,
            winning_kb_id, agent_decision_log.
        """
        self.logger.info("Starting Phase 3: Agentic Optimization")
        start_time = time.time()

        # 0. Check for resume state (already loaded by CLIParams into ctx)
        if self.ctx.optimization_iteration > 0:
            self._restore_from_checkpoint()
            self.logger.info("Resumed from checkpoint at iteration %d", self.iteration)
        else:
            # 1. Setup optimization subsets
            self._setup_optimization_subsets()

        # A restored run that is already tripped (resumed without a fresh /optimize to
        # clear it) ends paused at once.
        if self.circuit_breaker.tripped:
            return self._paused_result()

        # 2. Create optimization tools (captures self)
        tools, self._already_acted = build_optimization_tools(self)

        # 3. Agentic loop — fresh agent each iteration. Skipped entirely when a resume
        # point is set, so a resumed run goes straight to the end-of-run steps.
        while (
            not self.post_sweep_step
            and not self.done
            and self.budget_used < self.budget_total
        ):
            self._already_acted[0] = False  # Reset for this iteration
            self.iteration += 1
            iter_start = time.time()

            state = self._build_state_payload()
            state_json = json.dumps(state.model_dump(), default=str)

            self.logger.info(
                "Iteration %d — budget: %d/%d, best: %.4f",
                self.iteration,
                self.budget_used,
                self.budget_total,
                state.current_best.validation_composite,
            )

            # Create fresh agent each iteration (single-turn)
            agent = self.factory.optimizing_agent(tools=tools)
            agent.extra_instructions = state_json
            response = agent.run()

            # Record iteration
            iter_duration = time.time() - iter_start
            self._record_iteration(response, iter_duration)

            # Persist inner-loop state after each iteration
            self._persist_inner_loop_state()

            # A trip ends the loop paused. It does NOT set post_sweep_step, so a resume
            # re-enters the loop rather than skipping to the end-of-run steps.
            if self.circuit_breaker.tripped:
                self.done = True
                self.ctx.append_log(
                    "optimization",
                    "circuit_breaker_tripped",
                    json.dumps(self.circuit_breaker.to_dict()),
                )
                self._persist_inner_loop_state()
                break

            # Orchestrator-level plateau detection (overrides exploration requirements)
            if not self.done:
                self._check_plateau()

        if self.circuit_breaker.tripped:
            return self._paused_result()

        # The loop ended without a trip: mark the end-of-run steps as the resume point,
        # so a crash during them resumes there instead of re-running the loop.
        if not self.post_sweep_step:
            self.post_sweep_step = "dspy_trigger"
            self._persist_inner_loop_state()

        # 4. End-of-optimization DSPy (if end_only mode)
        best_idx = self._best_experiment_index()
        best_config = ExperimentConfig(**self.experiment_history[best_idx]["config"])
        winning_kb_id = self.experiment_history[best_idx]["kb_id"]

        # Steps 4-6: the guarded post-sweep tail (retrigger + test-set eval, cleanup in finally).
        best_config, best_idx, test_scores = self._run_post_sweep_tail(
            best_idx, best_config, winning_kb_id
        )

        if self.circuit_breaker.tripped:
            return self._paused_result()

        # Record the prompt that actually served the winning experiment (display fields).
        self._record_served_prompt(best_idx)

        # 7. Save final state — the run finished without a trip, so clear the resume point.
        self.post_sweep_step = ""
        self._save_experiment_history()
        self._persist_inner_loop_state()

        total_duration = time.time() - start_time
        self.ctx.append_log(
            "optimization",
            "optimization_complete",
            json.dumps(
                {
                    "total_experiments": len(self.experiment_history),
                    "best_validation_composite": self.experiment_history[best_idx][
                        "validation_composite"
                    ],
                    "test_composite": test_scores.get("test_composite", 0),
                    "duration_seconds": round(total_duration, 1),
                }
            ),
        )
        self.logger.info(
            "Optimization complete — %d experiments, best val: %.4f, test: %.4f, duration: %.0fs",
            len(self.experiment_history),
            self.experiment_history[best_idx]["validation_composite"],
            test_scores.get("test_composite", 0),
            total_duration,
        )

        return {
            "best_config": best_config.model_dump(),
            "test_scores": test_scores,
            "experiment_history": self._history_for_output(self.experiment_history),
            "winning_kb_id": winning_kb_id,
            "agent_decision_log": self.agent_decision_log,
        }

    # ── State & Recording ─────────────────────────────────────────

    def _build_state_payload(self) -> OptimizationState:
        """Build the structured state payload for the agent."""
        history_summaries = [
            self._to_experiment_summary(e) for e in self.experiment_history
        ]
        best_idx = self._best_experiment_index()

        # Available actions
        available = ["propose_experiment", "get_state", "stop_optimization"]
        if self.consecutive_failures > 0:
            available.append("retry_failed")
        if self.dspy_mode == "strategic" and self.dspy_trigger_count < 3:
            available.append("retrigger_dspy")

        # Phase hint
        ratio = self.budget_used / self.budget_total
        if ratio < 0.3:
            phase_hint = "early"
        elif ratio < 0.7:
            phase_hint = "mid"
        else:
            phase_hint = "late"

        # Consecutive no-improvement
        consecutive_no_improvement = 0
        best_score = self.experiment_history[best_idx]["validation_composite"]
        for entry in reversed(self.experiment_history[1:]):
            if entry.get("failed"):
                continue
            if entry["validation_composite"] >= best_score:
                break
            consecutive_no_improvement += 1

        return OptimizationState(
            iteration=self.iteration,
            budget_used=self.budget_used,
            budget_total=self.budget_total,
            current_best=history_summaries[best_idx],
            current_phase_hint=phase_hint,
            experiment_history=history_summaries,
            last_decision=None,
            consecutive_failures=self.consecutive_failures,
            consecutive_no_improvement=consecutive_no_improvement,
            noise_band_estimate=self._compute_noise_band(),
            eda_findings=EdaFindings(raw=self.eda_findings),
            task_description=self.task_description,
            available_actions=available,
        )

    def _to_experiment_summary(self, entry: Dict[str, Any]) -> ExperimentSummary:
        """Convert an experiment_history entry to ExperimentSummary."""
        config = entry["config"]
        if isinstance(config, dict):
            config = ExperimentConfig(**config)
        metrics = entry.get("validation_metrics", {})
        return ExperimentSummary(
            experiment_id=entry["experiment_id"],
            config=config,
            validation_composite=entry.get("validation_composite", 0.0),
            training_composite=entry.get("training_composite", 0.0),
            metrics=metrics,
            kb_id=entry.get("kb_id", ""),
            kb_reused=entry.get("kb_reused", False),
            prompt_version=entry.get("prompt_version", "v1"),
            agent_rationale=entry.get("agent_rationale"),
            failed=entry.get("failed", False),
            error=entry.get("error"),
            duration_seconds=entry.get("duration_seconds"),
            retrieval_resilience=entry.get("retrieval_resilience", {}),
        )

    def _record_iteration(self, response: Any, duration: float) -> None:
        """Record an agent iteration in the decision log and ctx audit log."""
        best_idx = self._best_experiment_index()
        best_entry = self.experiment_history[best_idx]

        # Extract tool calls and result text from Strands agent response
        result_text = str(response) if response else ""
        tool_calls = []
        if hasattr(response, "tool_calls"):
            tool_calls = response.tool_calls

        entry = {
            "step": "agent_decision",
            "iteration": self.iteration,
            "state_summary": {
                "budget_used": self.budget_used,
                "budget_total": self.budget_total,
                "noise_band_estimate": self._compute_noise_band(),
                "consecutive_failures": self.consecutive_failures,
            },
            "agent_response": result_text,
            "agent_tool_calls": tool_calls,
            "best_so_far": {
                "experiment_id": best_entry["experiment_id"],
                "validation_composite": best_entry["validation_composite"],
                "config": best_entry["config"],
                "kb_id": best_entry["kb_id"],
                "prompt_version": best_entry.get("prompt_version", "v1"),
            },
            "duration_seconds": duration,
            "timestamp": get_iso_timestamp(),
        }

        self.agent_decision_log.append(entry)
        self.ctx.append_log(
            "optimization",
            "agent_iteration",
            json.dumps(
                {
                    "iteration": self.iteration,
                    "budget_used": self.budget_used,
                    "best_validation_composite": best_entry["validation_composite"],
                    "duration_seconds": round(duration, 2),
                }
            ),
        )

    def _best_experiment_index(self) -> int:
        """Return index of best non-failed experiment by validation_composite."""
        best_idx = 0
        best_score = -1.0
        for i, entry in enumerate(self.experiment_history):
            if entry.get("_placeholder"):
                continue
            if not entry.get("failed", False):
                score = entry.get("validation_composite", 0.0)
                if score > best_score:
                    best_score = score
                    best_idx = i
        return best_idx

    def _get_best_score(self) -> float:
        """Return best validation composite score from experiment history."""
        best_idx = self._best_experiment_index()
        return self.experiment_history[best_idx].get("validation_composite", 0.0)

    def _check_plateau(self) -> None:
        """Force-stop if no new best in the last N successful experiments.

        Overrides exploration requirements — this is the hard safety net
        that prevents the deadlock where the agent can't stop and can't explore.
        Only activates after at least plateau_window experiments have completed.
        """
        successful = [
            e
            for e in self.experiment_history
            if not e.get("failed") and not e.get("_placeholder")
        ]
        if len(successful) < self.plateau_window + 1:
            return

        best_idx = self._best_experiment_index()
        best_exp_id = self.experiment_history[best_idx].get("experiment_id")

        # Count successful experiments after the best one
        found_best = False
        experiments_since_best = 0
        for e in successful:
            if e.get("experiment_id") == best_exp_id:
                found_best = True
                continue
            if found_best:
                experiments_since_best += 1

        if experiments_since_best >= self.plateau_window:
            self.done = True
            self.logger.info(
                "Plateau detected — no new best in %d experiments after %s. Stopping.",
                experiments_since_best,
                best_exp_id,
            )

    def _compute_noise_band(self) -> Optional[float]:
        """Compute std of last N successful experiment scores."""
        window = int(os.environ.get("DS_NOISE_WINDOW_SIZE", "5"))
        successful_scores = [
            e["validation_composite"]
            for e in self.experiment_history
            if not e.get("failed", False) and not e.get("_placeholder")
        ]
        if len(successful_scores) < window:
            return None
        return float(np.std(successful_scores[-window:]))

    # ── Experiment Execution ──────────────────────────────────────

    def _paused_result(self) -> Dict[str, Any]:
        """The run() return when the breaker is tripped: the trip, and the history so far."""
        return {
            "status": "paused",
            "circuit_breaker": self.circuit_breaker.to_dict(),
            "experiment_history": self._history_for_output(self.experiment_history),
        }

    def _record_outcome(
        self, outcome: StageOutcome, experiment_id: Optional[str]
    ) -> None:
        """Record an outcome in the breaker, and a ConsecutiveFailures value for a failure."""
        count = self.circuit_breaker.record(outcome)
        observability = getattr(self.ctx, "observability", None)
        if outcome.status == "failed" and observability is not None:
            observability.record_value(
                phase="optimization",
                role="circuit_breaker",
                metric="ConsecutiveFailures",
                value=count,
                unit="Count",
                experiment_id=experiment_id,
                stage=outcome.stage,
                error_class=outcome.error_class,
            )

    def _run_experiment(
        self, config: ExperimentConfig, rationale: str
    ) -> ExperimentResult:
        """Run a single experiment via subprocess for process isolation and clean logging."""
        with self._experiment_lock:
            exp_id = experiment_id(len(self.experiment_history))
            # Reserve a slot to prevent ID collision in parallel execution
            self.experiment_history.append(
                {"experiment_id": exp_id, "_placeholder": True}
            )
            slot_idx = len(self.experiment_history) - 1
        # The heartbeat's counters see an experiment only once it is persisted, so a
        # batch of long experiments would otherwise read as no progress.
        self._mark_progress()
        start = time.time()

        try:
            import subprocess
            import tempfile

            src_dir = os.path.dirname(os.path.abspath(__file__))
            agents_dir = os.path.dirname(os.path.dirname(src_dir))

            env = os.environ.copy()
            env["PYTHONPATH"] = os.path.dirname(src_dir)

            config_file = tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            )
            json.dump(config.model_dump(), config_file)
            config_file.close()

            split_file = tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            )
            json.dump(self.optimization_split_results, split_file)
            split_file.close()

            # Determine whether to reuse existing KB or create new one
            baseline_config = ExperimentConfig(
                **(self.initial_results.get("experiment_config", {}))
            )
            if config.needs_new_kb(baseline_config):
                skip_args = []
                self.logger.info(
                    "Experiment %s needs new KB (ingestion params changed)", exp_id
                )
            else:
                kb_id = self.initial_results.get("kb_id", "")
                skip_args = ["--skip-ingestion", "--kb-id", kb_id]

            try:
                sp_result = subprocess.run(  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                    # list-form, no shell=True; args are sys.executable + fixed module + tempfile paths + internal session_id
                    [
                        sys.executable,
                        "-m",
                        "shared.run_single_experiment",
                        "--config-file",
                        config_file.name,
                        "--split-results-file",
                        split_file.name,
                        "--session-id",
                        self.session_id,
                        "--iteration",
                        str(slot_idx),
                    ]
                    + skip_args,
                    cwd=agents_dir,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,  # Capture stderr for credential failure diagnostics
                    text=True,
                    timeout=7200,
                )
            finally:
                # Read diagnostic sidecar before cleanup
                diag_path = config_file.name + ".diag"
                diag_text = ""
                try:
                    with open(diag_path, "r", encoding="utf-8") as _df:
                        diag_text = _df.read()
                    os.unlink(diag_path)
                except OSError:
                    pass
                os.unlink(config_file.name)
                os.unlink(split_file.name)

            if sp_result.returncode != 0:
                # Subprocess prints JSON error to stdout on failure
                error_detail = (
                    sp_result.stdout.strip() if sp_result.stdout else "(no output)"
                )
                stderr_full = sp_result.stderr or ""
                # Grab first 4KB (startup diagnostics) and last 2KB (failure context)
                stderr_head = stderr_full[:4000]
                stderr_tail = stderr_full[-2000:]
                self.logger.error(
                    "Experiment %s subprocess failed (exit=%d): %s\n"
                    "--- CREDENTIAL DIAGNOSTICS (sidecar) ---\n%s\n"
                    "--- stderr HEAD (first 4KB) ---\n%s\n"
                    "--- stderr TAIL (last 2KB — failure context) ---\n%s",
                    exp_id,
                    sp_result.returncode,
                    error_detail,
                    diag_text or "(sidecar not written)",
                    stderr_head,
                    stderr_tail,
                )
                try:
                    payload = json.loads(sp_result.stdout) if sp_result.stdout else {}
                except json.JSONDecodeError:
                    payload = {}
                raise ChildExperimentError(
                    f"Experiment {exp_id} subprocess failed (exit={sp_result.returncode}): {error_detail}",
                    payload,
                )

            result = json.loads(sp_result.stdout)
            # Replay the child's stage outcomes into the breaker (ingest, qa, judge).
            for d in result.get("stage_outcomes", []):
                self._record_outcome(StageOutcome(**d), experiment_id=exp_id)

            # Merge this experiment's observability shard into the session ledger.
            # Merge-on-read + idempotent by key, so a missing shard degrades that
            # experiment's contribution rather than failing the run.
            observability = getattr(self.ctx, "observability", None)
            if observability is not None and self._s3_bucket:
                from shared.observability import read_shard

                shard = read_shard(
                    self._s3_bucket,
                    self.session_id,
                    exp_id,
                    self.config.metrics_s3_prefix,
                )
                if shard:
                    with self._experiment_lock:
                        observability.merge(shard)
                        self._merged_shard_eids.add(exp_id)

            # Track KB for cleanup (catches intermediate KBs from parallel batches)
            if result.get("kb_id"):
                self._all_created_kb_ids.add(result["kb_id"])

            duration = time.time() - start
            val_composite = result["evaluation_scores"]["validation_composite"]
            train_composite = result["evaluation_scores"]["training_composite"]
            val_metrics = result["evaluation_scores"]["validation_metrics"]

            # Fill the reserved slot
            exp_entry = {
                "experiment_id": exp_id,
                "config": config.model_dump(),
                "kb_id": result["kb_id"],
                "training_composite": train_composite,
                "validation_composite": val_composite,
                "training_metrics": result["evaluation_scores"]["training_metrics"],
                "validation_metrics": val_metrics,
                "kb_reused": result.get("kb_reused", False),
                "prompt_version": self.prompt_template_version,
                "agent_rationale": rationale,
                "failed": False,
                "error": None,
                "duration_seconds": duration,
                "retrieval_resilience": result.get("retrieval_resilience", {}),
                "timestamp": get_iso_timestamp(),
                "user_initiated": False,
            }
            with self._experiment_lock:
                self.experiment_history[slot_idx] = exp_entry
                self.budget_used += 1
                self.consecutive_failures = 0

            self.ctx.append_log(
                "optimization",
                "experiment_complete",
                json.dumps(
                    {
                        "experiment_id": exp_id,
                        "validation_composite": round(val_composite, 4),
                        "training_composite": round(train_composite, 4),
                        "kb_id": result["kb_id"],
                        "kb_reused": result.get("kb_reused", False),
                        "duration_seconds": round(duration, 1),
                    }
                ),
            )

            return ExperimentResult(
                experiment_id=exp_id,
                validation_composite=val_composite,
                training_composite=train_composite,
                metrics=val_metrics,
                duration_seconds=duration,
                kb_reused=result.get("kb_reused", False),
            )

        except Exception as exc:
            duration = time.time() - start
            # Replay whatever stage outcomes the child managed to report, then add one
            # parent qa failure only when it reported no failure of its own (a crash, a
            # kill at 7200 s, or a failure outside a stage).
            payload = getattr(exc, "payload", {}) or {}
            child_outcomes = payload.get("stage_outcomes", [])
            for d in child_outcomes:
                self._record_outcome(StageOutcome(**d), experiment_id=exp_id)
            if not any(o.get("status") == "failed" for o in child_outcomes):
                error_class = payload.get("error_class") or classify_exception(exc).value
                self._record_outcome(
                    StageOutcome(
                        stage="qa",
                        status="failed",
                        error_class=error_class,
                        error_message=str(exc),
                        duration_seconds=duration,
                    ),
                    experiment_id=exp_id,
                )
            with self._experiment_lock:
                self.experiment_history[slot_idx] = {
                    "experiment_id": exp_id,
                    "config": config.model_dump(),
                    "kb_id": "",
                    "training_composite": 0.0,
                    "validation_composite": 0.0,
                    "training_metrics": {},
                    "validation_metrics": {},
                    "kb_reused": False,
                    "prompt_version": self.prompt_template_version,
                    "agent_rationale": rationale,
                    "failed": True,
                    "error": str(exc),
                    "duration_seconds": duration,
                    "timestamp": get_iso_timestamp(),
                }
                self.budget_used += 1
                self.consecutive_failures += 1
            self.logger.error("Experiment %s failed: %s", exp_id, exc)

            self.ctx.append_log(
                "optimization",
                "experiment_failed",
                json.dumps(
                    {
                        "experiment_id": exp_id,
                        "error": str(exc),
                        "duration_seconds": round(duration, 1),
                    }
                ),
            )

            return ExperimentResult(
                experiment_id=exp_id,
                duration_seconds=duration,
                error=str(exc),
            )

    def _run_parallel_batch(
        self, configs: List[ExperimentConfig], rationale: str
    ) -> List[ExperimentResult]:
        """Run multiple experiments, parallel if they share the same KB."""
        if len(configs) == 1:
            return [self._run_experiment(configs[0], rationale)]

        # Group by ingestion fingerprint
        groups: Dict[str, List[ExperimentConfig]] = {}
        for cfg in configs:
            fp = json.dumps(cfg.to_ingestion_config(), sort_keys=True)
            groups.setdefault(fp, []).append(cfg)

        results = []
        for _fp, group_configs in groups.items():
            if len(group_configs) == 1:
                results.append(self._run_experiment(group_configs[0], rationale))
            else:
                # Parallel execution for same-KB configs. Stagger launches by 2s to avoid
                # simultaneous IMDS credential-resolution bursts. Each subprocess now caches its
                # boto3.Session (run_single_experiment.py), so the stagger is defense-in-depth.
                with ThreadPoolExecutor(max_workers=len(group_configs)) as executor:
                    futures = {}
                    for i, cfg in enumerate(group_configs):
                        if i > 0:
                            time.sleep(2)
                        futures[
                            executor.submit(self._run_experiment, cfg, rationale)
                        ] = cfg
                    for future in as_completed(futures):
                        results.append(future.result())

        # Persist state after batch completes (single-writer: orchestrator thread)
        self._persist_inner_loop_state()
        return results

    # ── DSPy & Retry ──────────────────────────────────────────────

    def _load_persisted_answers(
        self, best_idx: int
    ) -> Optional[Dict[str, List[Dict[str, Any]]]]:
        """Load the winning experiment's persisted pre-COPRO answers for the DSPy trainset.

        Reads ``training_answers.json`` + ``validation_answers.json`` from
        ``sessions/{session_id}/experiments/exp-{best_idx}/`` using the 0-based unpadded
        ``best_idx`` — the same index ``run_single_experiment`` persisted under — NOT the
        zero-padded ``experiment_id``.

        Args:
            best_idx: 0-based index of the winning experiment in ``experiment_history``.

        Returns:
            A dict with ``training_answers`` and ``validation_answers``, or None when either file
            is missing or unreadable — the caller then re-runs the pre-COPRO QA live.
        """
        bucket = os.environ.get("DS_S3_BUCKET", "")
        if not bucket:
            self.logger.warning(
                "DS_S3_BUCKET not set — cannot load persisted answers; re-running QA"
            )
            return None
        # Try this run's experiment folder (exp-NNN) first, then the pre-rename 0-based
        # folder (exp-N), so sessions saved before the rename still read.
        for base in (
            experiment_folder(self.session_id, experiment_id(best_idx)),
            legacy_experiment_folder(self.session_id, best_idx),
        ):
            loaded = self._read_persisted_answers(bucket, base)
            if loaded is not None:
                self.logger.info(
                    "Loaded saved answers from %s — %d train / %d val "
                    "(reused for DSPy, no re-retrieval)",
                    base,
                    len(loaded["training_answers"]),
                    len(loaded["validation_answers"]),
                )
                return loaded
        return None

    def _read_persisted_answers(
        self, bucket: str, base: str
    ) -> Optional[Dict[str, List[Dict[str, Any]]]]:
        """Read one folder's answer files, or None when either is missing or malformed.

        Args:
            bucket: The S3 bucket holding the session's artifacts.
            base: The folder prefix to read ``training_answers.json`` and
                ``validation_answers.json`` from.

        Returns:
            The ``{training_answers, validation_answers}`` dict, or None so the caller falls
            back to the legacy folder (and ultimately re-runs the pre-COPRO QA live).
        """
        try:
            session = get_boto3_session()
            s3_client = session.client("s3", config=get_boto3_client_config())
            loaded: Dict[str, List[Dict[str, Any]]] = {}
            for field, filename in (
                ("training_answers", TRAINING_ANSWERS_FILE),
                ("validation_answers", VALIDATION_ANSWERS_FILE),
            ):
                obj = s3_client.get_object(Bucket=bucket, Key=f"{base}/{filename}")
                parsed = json.loads(obj["Body"].read().decode("utf-8"))
                # A present-but-empty or wrong-shape file (partial/aborted write, or a prior
                # all-skipped run) must not feed COPRO an empty/malformed trainset. Treat it like a
                # missing file so the caller re-runs the pre-COPRO QA live.
                if (
                    not isinstance(parsed, list)
                    or not parsed
                    or not all(isinstance(x, dict) for x in parsed)
                ):
                    raise ValueError(f"{filename} is empty or not a list of records")
                loaded[field] = parsed
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.logger.warning(
                "Could not load persisted answers from %s (%s)",
                base,
                exc,
            )
            return None
        return loaded

    @staticmethod
    def _baseline_duration(ctx: Any) -> Optional[float]:
        """Return the baseline experiment's measured duration, or None if unmeasured.

        The baseline is built in a subprocess that records its duration on its shard;
        the dispatcher merges that shard into the session ledger before this runs.
        """
        observability = getattr(ctx, "observability", None)
        if observability is None:
            return None
        return observability.scalar_value(
            MATERIALIZATION_PHASE,
            "materialization",
            "ExperimentDurationSeconds",
            experiment_id(0),
        )

    def _mark_progress(self) -> None:
        """Restart the heartbeat's progress time before a long post-sweep step."""
        mark = getattr(self.ctx, "mark_progress", None)
        if callable(mark):
            mark()

    def _log_boundary(self, action: str) -> None:
        """Write one optimization-phase boundary entry, tolerating a ctx without a log."""
        append = getattr(self.ctx, "append_log", None)
        if callable(append):
            append("optimization", action)

    def _retrigger_dspy(self, target_kb_id: str, rationale: str) -> RetriggerDspyOutput:
        """Re-optimize prompt via DSPy against a specific KB."""
        self._mark_progress()  # covers the mid-sweep tool and the end-of-sweep step
        start = time.time()

        orchestrator = MaterializationOrchestrator(
            config=self.config,
            session_id=self.session_id,
            factory=self.factory,
            ctx=self.ctx,
            observability=getattr(self.ctx, "observability", None),
        )

        best_idx = self._best_experiment_index()
        best_config = ExperimentConfig(**self.experiment_history[best_idx]["config"])

        # Load the winning experiment's persisted pre-COPRO answers to skip a redundant retrieval
        # pass. None (missing/unreadable file) falls back to re-running the QA live.
        result = orchestrator.run(
            experiment_config=best_config,
            split_results=self.optimization_split_results,
            phase_key=f"dspy_trigger_{self.dspy_trigger_count + 1}",
            run_dspy=True,
            skip_ingestion=True,
            kb_id=target_kb_id,
            prebuilt_answers=self._load_persisted_answers(best_idx),
        )

        duration = time.time() - start
        self.dspy_trigger_count += 1

        # Record the DSPy stage's own outcome (if the node returned one); stage_outcomes
        # from the re-run are ignored here, so a retrigger failure counts once as dspy.
        dspy_outcome = result.get("stage_outcome")
        if dspy_outcome:
            self._record_outcome(StageOutcome(**dspy_outcome), experiment_id=None)

        # `run()` always emits "optimized_prompt", set to None on a no-op/failed/throttled retrigger,
        # so dict.get's default never fires. Coerce falsy to the in-force prompt so a no-op reads as
        # "no change" instead of bumping the version or setting current_best_prompt=None.
        new_prompt = result.get("optimized_prompt") or self.current_best_prompt
        prompt_changed = new_prompt != self.current_best_prompt

        best_so_far_updated = None
        dspy_adopted = False
        if prompt_changed:
            # Update prompt state
            old_version = self.prompt_template_version
            version_num = int(old_version.replace("v", "")) + 1
            self.prompt_template_version = f"v{version_num}"
            self.current_best_prompt = new_prompt

            # Store DSPy re-evaluation score separately — never overwrite original. Compute the
            # adoption decision BEFORE the incumbent is overwritten below.
            winner = self.experiment_history[best_idx]
            new_score = result["evaluation_scores"]["validation_composite"]
            new_metrics = result["evaluation_scores"].get("validation_metrics", {})
            incumbent_score = winner["validation_composite"]
            dspy_adopted = new_score > incumbent_score
            # Keep the experiment's own scores from before any DSPy prompt. Adoption
            # replaces them below, and the report needs both to show the change.
            winner.setdefault("incumbent_validation_composite", incumbent_score)
            winner.setdefault(
                "incumbent_validation_metrics",
                dict(winner.get("validation_metrics", {})),
            )
            # The dspy_* fields describe the prompt now in force: a later attempt that
            # is rejected must not replace an earlier one that was adopted.
            if dspy_adopted or not winner.get("dspy_adopted"):
                winner["dspy_validation_composite"] = new_score
                winner["dspy_validation_metrics"] = new_metrics
                winner["dspy_prompt_version"] = self.prompt_template_version
                # Record the adoption decision explicitly at the point it is made — the
                # single source of truth the report reads.
                winner["dspy_adopted"] = dspy_adopted

            # Only update the authoritative scores if DSPy improved them. The composite
            # and the per-dimension metrics move together so they describe one prompt.
            if dspy_adopted:
                winner["validation_composite"] = new_score
                winner["validation_metrics"] = new_metrics
                winner["prompt_version"] = self.prompt_template_version
                best_so_far_updated = new_score

        self.ctx.append_log(
            "optimization",
            "dspy_trigger",
            json.dumps(
                {
                    "target_kb_id": target_kb_id,
                    "prompt_changed": prompt_changed,
                    "dspy_adopted": dspy_adopted,
                    "new_prompt_version": self.prompt_template_version,
                    "best_so_far_updated": best_so_far_updated,
                    "duration_seconds": round(duration, 1),
                    # The post-COPRO re-eval retrieves live; its reductions/skips ride
                    # run()'s return dict. Record them so they are not lost.
                    "retrieval_resilience": result.get("retrieval_resilience", {}),
                }
            ),
        )

        return RetriggerDspyOutput(
            new_prompt_version=self.prompt_template_version,
            prompt_changed=prompt_changed,
            candidates_tested=result.get("dspy_candidates_tested", 0),
            duration_seconds=duration,
            best_so_far_updated=best_so_far_updated,
        )

    def _retry_failed(self, experiment_id: str, rationale: str) -> RetryFailedOutput:
        """Retry a previously failed experiment."""
        # Find the failed experiment
        failed_exp = next(
            (e for e in self.experiment_history if e["experiment_id"] == experiment_id),
            None,
        )
        if not failed_exp:
            return RetryFailedOutput(
                experiment_id=experiment_id,
                classification="structural_confirmed",
                error="Original experiment not found",
            )

        config = ExperimentConfig(**failed_exp["config"])
        result = self._run_experiment(config, rationale)

        # Update the new entry with parent reference
        self.experiment_history[-1]["parent_id"] = experiment_id

        if result.error:
            return RetryFailedOutput(
                experiment_id=result.experiment_id,
                classification="structural_confirmed",
                error=result.error,
            )

        return RetryFailedOutput(
            experiment_id=result.experiment_id,
            classification="transient_recovered",
            validation_composite=result.validation_composite,
        )

    # ── Validation ────────────────────────────────────────────────

    def _validate_experiment_config(
        self, config: ExperimentConfig
    ) -> Tuple[bool, Optional[str]]:
        """Validate cross-field constraints. Returns (valid, error_with_ranges)."""
        if config.chunking_strategy == "HIERARCHICAL":
            if (
                not config.hierarchical_parent_tokens
                or not config.hierarchical_child_tokens
            ):
                return False, (
                    "HIERARCHICAL requires hierarchical_parent_tokens (1024-4096) "
                    "and hierarchical_child_tokens (128-1024)."
                )
            if config.hierarchical_child_tokens >= config.hierarchical_parent_tokens:
                return False, (
                    "hierarchical_child_tokens must be < hierarchical_parent_tokens. "
                    f"Got child={config.hierarchical_child_tokens}, parent={config.hierarchical_parent_tokens}."
                )

        if config.chunking_strategy == "SEMANTIC":
            if not config.semantic_max_tokens:
                return False, ("SEMANTIC requires semantic_max_tokens (256-2048).")

        if config.search_type not in ("SEMANTIC", "HYBRID"):
            return (
                False,
                f"search_type must be 'SEMANTIC' or 'HYBRID'. Got '{config.search_type}'.",
            )

        if config.chunking_strategy not in (
            "FIXED_SIZE",
            "HIERARCHICAL",
            "SEMANTIC",
            "NONE",
        ):
            return False, (
                f"chunking_strategy must be FIXED_SIZE, HIERARCHICAL, SEMANTIC, or NONE. "
                f"Got '{config.chunking_strategy}'."
            )

        return True, None

    # ── Test Evaluation & Cleanup ─────────────────────────────────

    def _run_post_sweep_tail(
        self, best_idx: int, best_config: ExperimentConfig, winning_kb_id: str
    ) -> Tuple[ExperimentConfig, int, Dict[str, Any]]:
        """Run the guarded post-sweep tail: DSPy retrigger + test-set eval, cleanup in finally.

        Runs in-process, so a residual failure — e.g. a question still over 1 MB at the fallback
        floor — is caught: it records the raw facts and keeps the incumbent config instead of
        aborting the run, and cleanup runs in ``finally`` either way so no knowledge base leaks.

        Args:
            best_idx: 0-based index of the winning experiment.
            best_config: The winning experiment's config (may be replaced if DSPy is adopted).
            winning_kb_id: The winning knowledge base id, reused by the retrigger and test eval.

        Returns:
            ``(best_config, best_idx, test_scores)`` — best_config/best_idx updated if a DSPy
            prompt was adopted; test_scores empty when the tail raised.
        """
        test_scores: Dict[str, Any] = {}
        current_step = self.post_sweep_step or "dspy_trigger"
        try:
            if (
                current_step == "dspy_trigger"
                and self.dspy_mode == "end_only"
                and not self.circuit_breaker.tripped
            ):
                self.logger.info(
                    "Running end-of-optimization DSPy on winning KB: %s", winning_kb_id
                )
                self._mark_progress()
                # Bracket the DSPy step so the report can split it out of the sweep.
                self._log_boundary("dspy_trigger_start")
                dspy_result = self._retrigger_dspy(
                    winning_kb_id, "End-of-optimization prompt refinement"
                )
                # Gate on the measured improvement, not on whether the text differs. A DSPy prompt
                # that merely differs is the common case, and adopting it would hand step 5 a prompt
                # that scored worse than the one the reported best_validation_composite came from.
                if dspy_result.best_so_far_updated is not None:
                    self.logger.info(
                        "DSPy improved prompt — version: %s, new best: %.4f",
                        dspy_result.new_prompt_version,
                        dspy_result.best_so_far_updated,
                    )
                    best_idx = self._best_experiment_index()
                    config_dict = self.experiment_history[best_idx]["config"].copy()
                    config_dict["prompt_template"] = self.current_best_prompt or ""
                    # The test result reads the version from the config, so it must
                    # name the adopted prompt, not the seed's "v1".
                    config_dict["prompt_template_version"] = (
                        dspy_result.new_prompt_version
                    )
                    self.experiment_history[best_idx]["config"] = config_dict
                    best_config = ExperimentConfig(**config_dict)
                else:
                    # Not silent: a discarded DSPy result is the outcome that needs explaining.
                    self.logger.info(
                        "DSPy prompt not adopted — scored %s against incumbent %.4f "
                        "(text changed: %s). Winning config keeps its own prompt.",
                        self.experiment_history[best_idx].get(
                            "dspy_validation_composite"
                        ),
                        self.experiment_history[best_idx]["validation_composite"],
                        dspy_result.prompt_changed,
                    )

            # 5. Test set evaluation on best config — skipped if the DSPy step tripped.
            if not self.circuit_breaker.tripped:
                self.post_sweep_step = current_step = "test_set_evaluation"
                self._persist_inner_loop_state()
                self._mark_progress()
                # Bracket the test-set evaluation so the report can split it from the sweep.
                self._log_boundary("test_evaluation_start")
                test_scores = self._run_test_set_evaluation(best_config, winning_kb_id)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # The step that raised feeds its outcome to the breaker before the facts
            # are recorded, so a tail failure trips with the right stage.
            self._record_outcome(
                StageOutcome(
                    stage="dspy" if current_step == "dspy_trigger" else "test",
                    status="failed",
                    error_class=classify_exception(exc).value,
                    error_message=str(exc),
                ),
                experiment_id=None,
            )
            self._record_post_sweep_failure(
                step=current_step,
                error=repr(exc),
                action="kept incumbent config; ran cleanup",
            )
        finally:
            # Checkpoint metrics BEFORE teardown so the optimization phase's numbers
            # reach S3 even if cleanup raises. checkpoint() swallows
            # its own failures and is a no-op when metrics are disabled. getattr guards
            # ctx doubles that predate the observability field.
            observability = getattr(self.ctx, "observability", None)
            if observability is not None:
                observability.checkpoint()
                # Shards are now durable in the session ledger — safe to delete.
                if self._s3_bucket:
                    from shared.observability import delete_shard

                    for eid in list(self._merged_shard_eids):
                        delete_shard(
                            self._s3_bucket,
                            self.session_id,
                            eid,
                            self.config.metrics_s3_prefix,
                        )
                    self._merged_shard_eids.clear()
            # 6. KB cleanup — always runs, whether or not the tail succeeded.
            self._cleanup_knowledge_bases(winning_kb_id)
            # 7. Record how many knowledge bases remain, after cleanup, so an operator
            # sees the account's headroom against the cap on every run.
            self._record_active_knowledge_bases()
        return best_config, best_idx, test_scores

    def _record_served_prompt(self, best_idx: int) -> None:
        """Record the prompt string + version that actually served the winning experiment.

        Adoption is signalled by the winning entry's ``prompt_version``: ``_retrigger_dspy`` bumps
        it past "v1" only when a DSPy re-optimization beat the incumbent (the adoption gate), and
        ``_run_post_sweep_tail`` then wrote that prompt into the winning config. Otherwise the
        built-in seed served, recorded as "default"/"v1". Display only — leaves the config that fed
        generation untouched.

        Args:
            best_idx: 0-based index of the winning experiment in ``experiment_history``.
        """
        winning = self.experiment_history[best_idx]
        adopted = winning.get("prompt_version", "v1") != "v1" and bool(self.current_best_prompt)
        if adopted:
            # prompt_version already reflects the adopted version (the adoption gate set it).
            winning["prompt_template"] = self.current_best_prompt
        else:
            winning["prompt_template"] = DEFAULT_PROMPT_LABEL
            winning["prompt_version"] = "v1"

    def _record_post_sweep_failure(self, step: str, error: str, action: str) -> None:
        """Record the raw facts of a post-sweep tail failure.

        Records the step, exception, and action taken as facts — no judgment label such as
        "degraded" — to the run log so an operator can see what happened.

        Args:
            step: The step that failed (for example ``test_set_evaluation``).
            error: The exception repr (type and message).
            action: The action taken (for example "kept incumbent config; ran cleanup").
        """
        facts = {"step": step, "error": error[:500], "action": action}
        self.logger.error("Post-sweep tail failed: %s", json.dumps(facts))
        self.ctx.append_log("optimization", "post_sweep_failure", json.dumps(facts))

    def _run_test_set_evaluation(
        self, best_config: ExperimentConfig, winning_kb_id: str
    ) -> Dict[str, Any]:
        """Evaluate winning config on the full held-out test set."""
        self.logger.info("Test set evaluation — KB: %s", winning_kb_id)
        start = time.time()

        test_questions = self._load_jsonl(self.split_results["test_qa_path"])

        orchestrator = MaterializationOrchestrator(
            config=self.config,
            session_id=self.session_id,
            factory=self.factory,
            ctx=self.ctx,
            observability=getattr(self.ctx, "observability", None),
        )
        test_answers, test_resilience_raw = orchestrator._run_qa_against_kb(
            questions=test_questions,
            kb_id=winning_kb_id,
            experiment_config=best_config,
            phase="test_evaluation",
        )
        # Test-set eval calls the QA path directly, so attach its own reductions/skips
        # (namespaced "test:") rather than losing them.
        test_resilience = merge_retrieval_resilience([("test", test_resilience_raw)])

        recall_scores = [
            compute_recall_over_words(
                model_output=a.get("generated_answer", ""),
                target_output=a.get("ground_truth_answer", ""),
            )
            for a in test_answers
        ]
        avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0

        llm_entry = self.config.get_llm_entry_for_model(best_config.generator_model)
        judge_results = compute_llm_judge_scores(
            qa_results=test_answers,
            s3_bucket=self._s3_bucket,
            session_id=self.session_id,
            phase_key="test_evaluation",
            split_name="test",
            evaluator_model=self.config.bedrock_eval_judge_model,
            role_arn=self.config.bedrock_eval_role_arn,
            generator_model_id=llm_entry["model_id"],
            retriever_k=best_config.retriever_k,
            observability=getattr(self.ctx, "observability", None),
        )
        # A weighted dimension scored for no test question fails the stage, before
        # the composite reads its .get(..., 0.0) diagnostic defaults.
        require_judge_coverage(judge_results, "test")

        # Per-dimension aggregate means — diagnostics only; not fed to the composite.
        judge_avgs = judge_results.get("averages", {})
        test_metrics = {
            "recall_over_words": avg_recall,
            "correctness": judge_avgs.get(
                "correctness", judge_avgs.get("Correctness", 0.0)
            ),
            "completeness": judge_avgs.get(
                "completeness", judge_avgs.get("Completeness", 0.0)
            ),
            "faithfulness": judge_avgs.get(
                "faithfulness", judge_avgs.get("Faithfulness", 0.0)
            ),
            "helpfulness": judge_avgs.get(
                "helpfulness", judge_avgs.get("Helpfulness", 0.0)
            ),
        }

        # Composite: per-question composite, then mean — joins each test question's judge dimensions
        # to its recall, matching the sync path and the val/train path.
        test_composite = aggregate_per_question_composite(
            judge_results.get("per_question_scores", []),
            recall_scores,
        )["composite"]

        best_idx = self._best_experiment_index()
        self.experiment_history[best_idx]["test_composite"] = test_composite
        self.experiment_history[best_idx]["test_metrics"] = test_metrics

        # Record the prompt that actually served this test eval. best_config.prompt_template is the
        # literal fed to KnowledgeBaseRag; an empty value ran on DEFAULT_SYSTEM_PROMPT, shown as
        # "default" so the persisted test result names the seed rather than a blank.
        served_prompt = best_config.prompt_template or DEFAULT_PROMPT_LABEL
        served_prompt_version = best_config.prompt_template_version or "v1"
        duration_seconds = round(time.time() - start, 1)

        # Mirror the duration into the ledger as a scalar, matching how the materialize and
        # DSPy steps record ExperimentDurationSeconds. experiment_id stays None so it is not
        # counted as an experiment in the cost by_experiment grouping; scalars are excluded
        # from cost totals either way.
        observability = getattr(self.ctx, "observability", None)
        if observability is not None:
            observability.record_value(
                "test_evaluation",
                "test_evaluation",
                "ExperimentDurationSeconds",
                duration_seconds,
                "Seconds",
            )

        self.ctx.append_log(
            "optimization",
            "test_evaluation",
            json.dumps(
                {
                    "test_composite": round(test_composite, 4),
                    "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
                    "duration_seconds": duration_seconds,
                    "retrieval_resilience": test_resilience,
                    "served_prompt_version": served_prompt_version,
                }
            ),
        )

        self._record_outcome(
            StageOutcome(
                stage="test", status="applied", duration_seconds=time.time() - start
            ),
            experiment_id=None,
        )

        self.logger.info("Test composite: %.4f", test_composite)
        return {
            "test_composite": test_composite,
            "test_metrics": test_metrics,
            # How many test questions were answered and scored; the report's
            # confidence interval depends on it.
            "sample_size": len(test_answers),
            "retrieval_resilience": test_resilience,
            "served_prompt": served_prompt,
            "served_prompt_version": served_prompt_version,
        }

    def _record_active_knowledge_bases(self) -> None:
        """Record the account-wide knowledge-base count after cleanup; never raise.

        One ActiveKnowledgeBases value per run shows the operator the account's
        headroom against the L-60DA3E0D cap. A listing failure records a degradation
        instead and the run continues. Re-checkpoints so the value reaches S3 even
        though the phase's main checkpoint already ran before teardown.
        """
        observability = getattr(self.ctx, "observability", None)
        if observability is None:
            return
        try:
            session = get_boto3_session()
            bedrock_agent = session.client(
                "bedrock-agent", config=get_boto3_client_config()
            )
            count = 0
            paginator = bedrock_agent.get_paginator("list_knowledge_bases")
            for page in paginator.paginate(maxResults=100):
                count += len(page.get("knowledgeBaseSummaries", []))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            observability.record_degradation(
                phase="optimization",
                role="circuit_breaker",
                reason=classify_exception(exc).value,
                step="active_knowledge_bases",
            )
            observability.checkpoint()
            return
        observability.record_value(
            phase="optimization",
            role="circuit_breaker",
            metric="ActiveKnowledgeBases",
            value=count,
            unit="Count",
        )
        observability.checkpoint()

    def _cleanup_knowledge_bases(self, winning_kb_id: str) -> Dict[str, Any]:
        """Delete all non-winning KBs created during optimization.

        Uses three sources to find KBs to clean up:
        1. In-memory _all_created_kb_ids tracker
        2. S3 KB registry for this session
        3. Bedrock API listing (catches orphans from crashes/failed ingestions)
        """
        # Collect from in-memory tracker
        all_kb_ids = set(self._all_created_kb_ids)

        # Also scan KB registry for this session (catches failed ingestions
        # where the KB was created but the experiment never completed)
        try:
            registry_key = f"sessions/{self.session_id}/kb_registry.json"
            response = self._get_s3_client().get_object(
                Bucket=self._s3_bucket, Key=registry_key
            )
            registry = json.loads(response["Body"].read())
            for kb_id in registry.get("knowledge_bases", {}):
                all_kb_ids.add(kb_id)
        except Exception:
            pass  # Registry may not exist

        # Scan Bedrock API for KBs matching this session's naming prefix.
        # This catches orphaned KBs from crashes where the KB was created
        # but never made it into experiment_history or the registry.
        session_prefix = f"autorag-{self.session_id[:12]}"
        session = get_boto3_session()
        client_config = get_boto3_client_config()
        bedrock_agent = session.client("bedrock-agent", config=client_config)

        try:
            paginator = bedrock_agent.get_paginator("list_knowledge_bases")
            for page in paginator.paginate(maxResults=100):
                for kb_summary in page.get("knowledgeBaseSummaries", []):
                    if kb_summary.get("name", "").startswith(session_prefix):
                        all_kb_ids.add(kb_summary["knowledgeBaseId"])
        except Exception as exc:
            self.logger.warning("Failed to list KBs for cleanup scan: %s", exc)

        # Never delete the winning KB or the initial Phase 2 KB
        initial_kb_id = self.experiment_history[0].get("kb_id")
        kbs_to_delete = all_kb_ids - {winning_kb_id}
        if initial_kb_id:
            kbs_to_delete -= {initial_kb_id}

        deleted = 0
        for kb_id in kbs_to_delete:
            try:
                bedrock_agent.delete_knowledge_base(knowledgeBaseId=kb_id)
                deleted += 1
            except Exception as exc:
                if "ResourceNotFoundException" not in str(exc):
                    self.logger.warning("Failed to delete KB %s: %s", kb_id, exc)

        result = {"winning_kb_id": winning_kb_id, "kbs_deleted": deleted}
        self.ctx.append_log(
            "optimization",
            "kb_cleanup",
            json.dumps(result),
        )
        self.logger.info("Cleanup — deleted %d KBs", deleted)
        return result

    # ── Subset Setup ──────────────────────────────────────────────

    def _setup_optimization_subsets(self) -> None:
        """Build difficulty-stratified subsets and upload to S3."""
        scored_train, scored_val = self._build_scored_qa_list()

        train_size = self.config.optimization_train_subset_size
        val_size = self.config.optimization_val_subset_size

        self.train_subset = self._select_subset(scored_train, train_size)
        self.val_subset = self._select_subset(scored_val, val_size)

        train_path = (
            f"sessions/{self.session_id}/splits/optimization_train_subset.jsonl"
        )
        val_path = f"sessions/{self.session_id}/splits/optimization_val_subset.jsonl"
        self._upload_jsonl(self.train_subset, train_path)
        self._upload_jsonl(self.val_subset, val_path)

        self.optimization_split_results = {
            **self.split_results,
            "train_qa_path": f"s3://{self._s3_bucket}/{train_path}",
            "val_qa_path": f"s3://{self._s3_bucket}/{val_path}",
        }

    def _build_scored_qa_list(self) -> Tuple[List[Dict], List[Dict]]:
        """Load questions and zip with per-question recall scores from Phase 2.

        The recall scores come from the exp-001 (iteration 0) ``per_question_scores.json`` sibling
        artifact rather than ``initial_results["evaluation_scores"]``: they were moved out of
        pipeline_state to shrink it. The file preserves list order, so the zip against the QA
        questions stays position-aligned exactly as before.
        """
        train_questions = self._load_jsonl(self.split_results["train_qa_path"])
        val_questions = self._load_jsonl(self.split_results["val_qa_path"])

        per_question = self._load_initial_per_question_scores()
        train_scores = per_question["training_per_question"]["recall_scores"]
        val_scores = per_question["validation_per_question"]["recall_scores"]

        # strict=False preserves the prior zip-truncates-to-shortest behavior exactly (recall_scores
        # and questions can differ in length); it only makes that intent explicit for the linter.
        scored_train = [
            {**q, "recall_over_words": s}
            for q, s in zip(train_questions, train_scores, strict=False)
        ]
        scored_val = [
            {**q, "recall_over_words": s}
            for q, s in zip(val_questions, val_scores, strict=False)
        ]
        return scored_train, scored_val

    def _load_initial_per_question_scores(self) -> Dict[str, Any]:
        """Load exp-001's per-question scores from its S3 sibling artifact.

        Reads ``per_question_scores.json`` from ``sessions/{session_id}/experiments/exp-0/`` — the
        0-based iteration ``run_single_experiment`` persisted exp-001 under. Mirrors the S3 read in
        ``_load_persisted_answers``.

        Returns:
            The ``{training_per_question, validation_per_question}`` dict.

        Raises:
            RuntimeError: If the bucket is unset or the artifact is missing/unreadable — the scores
                are required to build the difficulty-stratified optimization subsets.
        """
        bucket = os.environ.get("DS_S3_BUCKET", "")
        if not bucket:
            raise RuntimeError("DS_S3_BUCKET not set — cannot load exp-001 per-question scores")
        # Try the baseline's experiment folder (exp-001) first, then the pre-rename exp-0.
        keys = [
            f"{experiment_folder(self.session_id, experiment_id(0))}/{PER_QUESTION_SCORES_FILE}",
            f"{legacy_experiment_folder(self.session_id, 0)}/{PER_QUESTION_SCORES_FILE}",
        ]
        last_exc: Optional[Exception] = None
        for key in keys:
            try:
                obj = self._get_s3_client().get_object(Bucket=bucket, Key=key)
                return json.loads(obj["Body"].read().decode("utf-8"))
            except Exception as exc:  # pylint: disable=broad-exception-caught
                last_exc = exc
        raise RuntimeError(
            f"Could not load exp-001 per-question scores from s3://{bucket}/ "
            f"(tried {keys}): {last_exc}"
        ) from last_exc

    @staticmethod
    def _select_subset(qa_results: List[Dict], subset_size: int) -> List[Dict]:
        """Select evenly-spaced samples across difficulty spectrum."""
        if subset_size == 0 or subset_size >= len(qa_results):
            return qa_results
        scored = sorted(qa_results, key=lambda q: q["recall_over_words"])
        indices = np.linspace(0, len(scored) - 1, subset_size, dtype=int)
        return [scored[i] for i in indices]

    # ── Persistence ───────────────────────────────────────────────

    def _persist_inner_loop_state(self) -> None:
        """Persist inner-loop state to pipeline_state.json via ctx.

        MUST be called from the orchestrator thread (after as_completed join),
        NEVER from worker threads (single-writer invariant).
        """
        self.ctx.experiment_history = self.experiment_history
        self.ctx.optimization_iteration = self.iteration
        self.ctx.optimization_budget_used = self.budget_used
        self.ctx.dspy_trigger_count = self.dspy_trigger_count
        self.ctx.circuit_breaker = self.circuit_breaker.to_dict()
        self.ctx.post_sweep_step = self.post_sweep_step
        self.ctx.optimization_split_results = self.optimization_split_results
        self.ctx.best_validation_composite = self._get_best_score()
        if self.experiment_history:
            best = max(
                (
                    e
                    for e in self.experiment_history
                    if not e.get("_placeholder") and not e.get("failed")
                ),
                key=lambda e: e.get("validation_composite", 0),
                default=None,
            )
            if best:
                self.ctx.best_config = best.get("config")
                self.ctx.winning_kb_id = best.get("kb_id", "")
        self.save_state()

    def _restore_from_checkpoint(self) -> None:
        """Hydrate orchestrator state from ctx fields (already loaded by CLIParams).

        Filters out corrupted entries (config=None) that result from container
        kills mid-experiment — these are incomplete and can't be resumed.
        """
        self.experiment_history = self.ctx.experiment_history or self.experiment_history

        # Filter out corrupted entries where config is None (container killed mid-experiment)
        original_count = len(self.experiment_history)
        self.experiment_history = [
            e
            for e in self.experiment_history
            if e.get("config") is not None or e.get("_placeholder")
        ]
        filtered_count = original_count - len(self.experiment_history)
        if filtered_count > 0:
            self.logger.warning(
                "Filtered %d corrupted entries (config=None) from experiment_history",
                filtered_count,
            )

        self.iteration = self.ctx.optimization_iteration or self.iteration
        self.budget_used = self.ctx.optimization_budget_used or self.budget_used
        self.dspy_trigger_count = (
            self.ctx.dspy_trigger_count or self.dspy_trigger_count
        )
        self.optimization_split_results = (
            self.ctx.optimization_split_results or self.split_results
        )
        self.post_sweep_step = getattr(self.ctx, "post_sweep_step", "") or ""

        # Rebuild _all_created_kb_ids from experiment_history
        for entry in self.experiment_history:
            kb_id = entry.get("kb_id")
            if kb_id:
                self._all_created_kb_ids.add(kb_id)

        # Re-merge shards from experiments that finished before the interruption. The
        # session ledger is written only post-sweep, so their tokens and cost would
        # otherwise be lost — they are not re-run. Records replace by key, so a shard
        # already in the preloaded ledger adds no tokens twice. Its degradations are
        # appended, though, so they double-count if a shard outlived a successful
        # post-sweep checkpoint (its delete failed).
        observability = getattr(self.ctx, "observability", None)
        if observability is not None and self._s3_bucket:
            from shared.observability import list_experiment_shards, read_shard

            for eid in list_experiment_shards(
                self._s3_bucket, self.session_id, self.config.metrics_s3_prefix
            ):
                shard = read_shard(
                    self._s3_bucket, self.session_id, eid, self.config.metrics_s3_prefix
                )
                if shard:
                    observability.merge(shard)
                    self._merged_shard_eids.add(eid)

    @staticmethod
    def _history_for_output(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return a display copy of experiment_history with empty prompts shown as "default".

        Maps each entry's ``config.prompt_template`` "" -> "default" on a copy so a reader sees the
        built-in seed was used. The live ``history`` is left byte-identical: it still feeds
        reconstruction into ExperimentConfig (and thus KnowledgeBaseRag), where a literal "default"
        would be used as the prompt body instead of resolving to DEFAULT_SYSTEM_PROMPT.

        Args:
            history: The live experiment_history list.

        Returns:
            A copy safe to serialize into experiment_history / pipeline_state for readers.
        """
        display: List[Dict[str, Any]] = []
        for entry in history:
            entry_copy = dict(entry)
            config = entry_copy.get("config")
            if isinstance(config, dict) and not config.get("prompt_template"):
                config_copy = dict(config)
                config_copy["prompt_template"] = DEFAULT_PROMPT_LABEL
                entry_copy["config"] = config_copy
            display.append(entry_copy)
        return display

    def _save_experiment_history(self) -> None:
        """Persist final experiment_history to S3 (display copy — empty prompts read "default")."""
        key = f"sessions/{self.session_id}/experiment_history.json"
        self._get_s3_client().put_object(
            Bucket=self._s3_bucket,
            Key=key,
            Body=json.dumps(
                self._history_for_output(self.experiment_history), indent=2, default=str
            ).encode(),
            ContentType="application/json",
        )

    # ── S3 Helpers ────────────────────────────────────────────────

    def _load_jsonl(self, s3_uri: str) -> List[Dict[str, Any]]:
        """Load a JSONL file from S3."""
        bucket, key = self._parse_s3_uri(s3_uri)
        response = self._get_s3_client().get_object(Bucket=bucket, Key=key)
        content = response["Body"].read().decode("utf-8")
        return [
            json.loads(line) for line in content.strip().split("\n") if line.strip()
        ]

    def _upload_jsonl(self, records: List[Dict], s3_key: str) -> None:
        """Upload a list of dicts as JSONL to S3."""
        body = "\n".join(json.dumps(r, default=str) for r in records)
        self._get_s3_client().put_object(
            Bucket=self._s3_bucket,
            Key=s3_key,
            Body=body.encode(),
            ContentType="application/jsonl",
        )

    @staticmethod
    def _parse_s3_uri(s3_uri: str) -> Tuple[str, str]:
        """Parse s3://amzn-s3-demo-bucket/key into (bucket, key)."""
        path = s3_uri.replace("s3://", "")
        bucket = path.split("/")[0]
        key = "/".join(path.split("/")[1:])
        return bucket, key
