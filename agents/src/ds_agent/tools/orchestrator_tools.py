"""OrchestratorTools — Agents-as-Tools dispatch for the RAG Orchestrator.

Each phase is exposed as its own named @tool (run_initialization, run_optimization,
run_reporting) — NOT a single run_phase(phase) dispatcher. The orchestrator LLM
reasons about which named tool to call.

All tools are closures built by _build_tools() capturing the factory reference.
The closure pattern is required because Strands generates tool input schema from
function parameters — a bound method would leak `self`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from strands import tool

from ds_agent.report_scores import dspy_adopted, own_validation_score
from ds_agent.utils.aws import get_logger
from shared.experiment_naming import experiment_id

if TYPE_CHECKING:
    from ds_agent.agents.agent_factory import DSAgentFactory
    from ds_agent.context import Context

logger = get_logger(__name__)


def _checkpoint_metrics(ctx: "Context") -> None:
    """Flush accumulated observability metrics at a phase boundary.

    A no-op when metrics are disabled or the substrate is unwired (getattr guard),
    and checkpoint() swallows its own sink failures, so it never fails a phase.
    """
    obs = getattr(ctx, "observability", None)
    if obs is not None:
        obs.checkpoint()


def _reset_circuit_breaker(ctx: "Context") -> None:
    """Clear a saved trip at a fresh /optimize, keeping the recorded outcomes.

    A latched trip holds until a fresh dispatch resets it, so this runs on the branch
    actually taken (Fargate launch or in-process) before the run starts.
    """
    from shared.circuit_breaker import CircuitBreakerState

    state = CircuitBreakerState.from_dict(getattr(ctx, "circuit_breaker", None) or {})
    state.reset()
    ctx.circuit_breaker = state.to_dict()


def _reload_ledger(ctx: "Context") -> None:
    """Refresh the in-memory cost ledger from S3 before a phase saves it.

    A warm container keeps the ledger it loaded before the Fargate sweep, while the
    sweep writes a fuller one to S3. Without this, the next checkpoint here would
    overwrite the sweep's costs with the older copy.
    """
    obs = getattr(ctx, "observability", None)
    if obs is None or not getattr(obs, "enabled", True):
        return
    from ds_agent.constants import get_s3_bucket
    from shared.config import DSConfig
    from shared.observability import read_session

    bucket = get_s3_bucket()
    if not bucket:
        return
    ledger = read_session(bucket, ctx.session_id, DSConfig().metrics_s3_prefix)
    if ledger:
        obs.reload(ledger)


def _own_validation_score(ctx: "Context", exp: dict) -> float | None:
    """Return an experiment's own validation score, or None if an old run lost it."""
    return own_validation_score(
        exp, ctx.experiment_history or [], ctx.initial_evaluation_scores
    )


def _fmt(score: float | None) -> str:
    """Format a score for the report; "n/a" when it is not known."""
    return "n/a" if score is None else f"{score:.4f}"


# Phase ordering for predecessor validation
_PHASE_ORDER = ["initialization", "materialization", "optimization", "reporting"]


def _duration_text(seconds: float | None) -> str:
    """Show a span in hours and minutes, or "n/a" when it was not measured."""
    if seconds is None:
        return "n/a"
    if seconds < 60:
        return f"{round(seconds)} s"
    minutes = round(seconds / 60)
    return (
        f"{minutes // 60} h {minutes % 60:02d} min"
        if minutes >= 60
        else f"{minutes} min"
    )


def _time_section(ctx: "Context", report: Any) -> list[str]:
    """Build the report's "Time" section: every hour of the run, named.

    Uses the report's durations block when the results agent attached one, and
    builds it from the run log otherwise (the agent can fail before attaching it).
    """
    from ds_agent.tools.results_tools import build_durations

    durations = report.get("durations") if isinstance(report, dict) else None
    if not durations:
        durations = build_durations(ctx.log, ctx.experiment_history or [])
    lines = ["## Time\n"]
    if durations.get("wall_clock_hours") is None:
        lines.append("No completed phase is recorded in the run log yet.\n")
        return lines
    lines.append(
        f"- **Wall clock**: {_duration_text(durations['wall_clock_hours'] * 3600)} "
        "(first phase start to last phase end)"
    )
    lines.append("")
    lines.append("| Phase | Time |")
    lines.append("|-------|------|")
    for phase, seconds in durations["by_phase_seconds"].items():
        lines.append(f"| {phase} | {_duration_text(seconds)} |")
    if durations["interrupted_seconds"] >= 1:
        lines.append(
            f"| interrupted (a phase that never ended) | "
            f"{_duration_text(durations['interrupted_seconds'])} |"
        )
    gaps = sum(durations["between_phases_seconds"])
    if gaps:
        lines.append(
            f"| between phases (waiting for the next command) | {_duration_text(gaps)} |"
        )
    lines.append("")
    breakdown = durations.get("fargate_breakdown_seconds")
    if breakdown:
        lines.append(f"**Inside {durations['fargate_breakdown_phase']} (Fargate):**\n")
        # Without markers around the baseline build (older logs), the time before
        # the launch may include it, so it is not called a wait.
        before_launch = (
            "wait before the Fargate launch"
            if "materialization" in breakdown or durations.get("breakdown_complete")
            else "before the Fargate launch (this log does not separate the baseline "
            "materialization)"
        )
        labels = {
            "setup": "setup before the baseline",
            "materialization": "baseline materialization",
            "dispatch_wait": before_launch,
            "fargate_start": "Fargate task start-up",
            "sweep": "optimization sweep",
            "experiments": "experiment sweep",
            "dspy": "DSPy prompt optimization",
            "test_eval": "test-set evaluation",
            "fargate_start_and_sweep": "Fargate task start-up and optimization sweep",
        }
        for key, label in labels.items():
            if key in breakdown:
                lines.append(f"- {label}: {_duration_text(breakdown[key])}")
        if not durations.get("breakdown_complete"):
            lines.append("- some parts were not recorded in this run's log")
        lines.append("")
    compute_note = (
        " — more than the wall-clock time, because experiments run in parallel"
        if durations.get("compute_exceeds_phase")
        else ""
    )
    lines.append(
        f"- **Experiment compute** (summed per experiment): "
        f"{_duration_text(durations['compute_hours_sum'] * 3600)}{compute_note}"
    )
    if durations["refusals"]:
        lines.append(f"- **Refused commands**: {len(durations['refusals'])}")
    for span in durations["open_spans"]:
        if span["phase"] != "reporting":
            lines.append(
                f"- **Still open**: {span['phase']} (started {span['started']})"
            )
    lines.append("")
    return lines


def record_refusal(
    ctx: "Context", phase: str, check: str, start_ts: str | None = None
) -> None:
    """Log a refused command under its phase, paired with the start it wrote, if any.

    Args:
        ctx: The session context.
        phase: The phase the command asked for.
        check: A short stable name for the check that refused.
        start_ts: The ts of the phase_start the same command wrote, or None when the
            refusal came before it.
    """
    ctx.append_log(
        phase, "phase_refused", json.dumps({"check": check, "start_ts": start_ts})
    )


class OrchestratorTools:
    """Stateful orchestrator tools — closures capture the factory reference."""

    def __init__(self, factory: "DSAgentFactory", job_runner: object | None = None):
        self.factory = factory
        self.job_runner = job_runner
        self._tools = self._build_tools()

    def get_tools(self) -> list:
        """Return the list of @tool closures for the Agent constructor."""
        return self._tools

    # ── Internal helpers ──

    def _validate_predecessor(self, phase: str) -> str | None:
        """Check that prerequisites are met for the given phase."""
        ctx = self.factory.ctx
        if phase == "materialization" and not ctx.split_results:
            return "Run /init first — no split results available."
        if phase == "optimization" and not ctx.split_results:
            return "Run /init first — no split results available."
        if phase == "reporting" and not ctx.experiment_history:
            return "Run /search first — no experiment results available."
        return None

    def _build_extra_instructions(self, phase: str) -> str:
        """Merge user context sources into one instruction block for sub-agent."""
        from ds_agent.constants import (
            ARTIFACT_EDA_OBSERVATIONS,
            ARTIFACT_USER_INSTRUCTIONS,
        )

        ctx = self.factory.ctx
        parts = []

        # eda_observations.md (if exists and phase > initialization)
        if phase != "initialization":
            obs_content = self._read_artifact(ARTIFACT_EDA_OBSERVATIONS)
            if obs_content:
                parts.append(f"## EDA Observations\n{obs_content}")

        # user_instructions.md — extract section for this phase
        instructions = self._read_phase_section(ARTIFACT_USER_INSTRUCTIONS, phase)
        if instructions:
            parts.append(f"## User Instructions\n{instructions}")

        return "\n\n".join(parts)

    def _read_artifact(self, filename: str) -> str:
        """Read an artifact from local disk, falling back to S3 if not found locally."""
        import os

        ctx = self.factory.ctx
        # Try local first
        local_path = Path(ctx.project_dir) / filename
        if local_path.exists():
            return local_path.read_text(encoding="utf-8").strip()
        # Fall back to S3 (handles resumed sessions on new containers)
        try:
            from ds_agent.constants import get_s3_bucket
            from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session

            bucket = get_s3_bucket()
            if bucket and ctx.session_id:
                session = get_boto3_session()
                s3_client = session.client("s3", config=get_boto3_client_config())
                s3_key = f"sessions/{ctx.session_id}/artifacts/{filename}"
                response = s3_client.get_object(Bucket=bucket, Key=s3_key)
                content = response["Body"].read().decode("utf-8").strip()
                # Cache locally for subsequent reads
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_text(content, encoding="utf-8")
                return content
        except Exception:
            pass
        return ""

    def _read_phase_section(self, filename: str, phase: str) -> str:
        """Parse markdown headers to extract a specific phase section."""
        ctx = self.factory.ctx
        filepath = Path(ctx.project_dir) / filename
        if not filepath.exists():
            return ""

        content = filepath.read_text(encoding="utf-8")
        lines = content.split("\n")
        in_section = False
        section_lines = []

        for line in lines:
            if line.strip().lower() == f"## {phase}":
                in_section = True
                continue
            if in_section:
                if line.startswith("## "):
                    break
                section_lines.append(line)

        return "\n".join(section_lines).strip()

    def _run_and_record(self, phase: str, extra_instructions: str = "") -> dict:
        """Shared dispatch logic: validate, invalidate downstream, run, save, log.

        Args:
            phase: Internal phase name (initialization/materialization/optimization/reporting)
            extra_instructions: Additional instructions from the user

        Returns:
            Dict with phase results or error.
        """
        import sys
        import time

        from ds_agent.constants import PHASE_LABELS
        from ds_agent.session_store import release_if_stopped

        ctx = self.factory.ctx
        # A stopped Fargate task's saved state comes first, before anything here saves.
        release_if_stopped(ctx)

        # Gate: configuration must be valid
        if not ctx.has_valid_configuration():
            record_refusal(ctx, phase, "configuration_incomplete")
            return {
                "error": "Configuration incomplete. Provide data_source and ground_truth_dataset."
            }

        # Gate: predecessor must be complete
        error = self._validate_predecessor(phase)
        if error:
            record_refusal(ctx, phase, "predecessor_missing")
            return {"error": error}

        # Invalidate downstream state (overwrite on re-run)
        # But DON'T invalidate optimization state if we're resuming from checkpoint
        if phase == "optimization" and ctx.optimization_iteration > 0:
            logger.info(
                "Resuming optimization from iteration %d, skipping invalidation",
                ctx.optimization_iteration,
            )
        else:
            ctx.invalidate_downstream(phase)
        start_ts = ctx.append_log(phase, "phase_start")

        # Build merged extra_instructions from local files + user input
        merged_instructions = self._build_extra_instructions(phase)
        if extra_instructions:
            merged_instructions = (
                f"{merged_instructions}\n\n{extra_instructions}".strip()
            )

        label = PHASE_LABELS.get(phase, phase)

        # ── Async dispatch (MCP mode): start background thread, return immediately ──
        import os

        if os.getenv("DS_AGENT_MODE") == "mcp" and self.job_runner is not None:

            def _execute():
                self._execute_phase_sync(phase, merged_instructions, label, start_ts)

            started = self.job_runner.start(
                session_id=ctx.session_id or "default-session",
                phase=phase,
                target_fn=_execute,
                ctx=ctx,
            )
            if started:
                return {
                    "status": "started",
                    "phase": phase,
                    "message": f"{label} started in background. Use get_status() to track progress.",
                }
            else:
                record_refusal(ctx, phase, "job_already_running", start_ts)
                return {
                    "error": f"A phase is already running for this session. Use get_status() to check progress."
                }

        # ── Synchronous dispatch (CLI mode) ──
        return self._execute_phase_sync(phase, merged_instructions, label, start_ts)

    def _execute_phase_sync(
        self,
        phase: str,
        merged_instructions: str,
        label: str,
        start_ts: str | None = None,
    ) -> dict:
        """Execute a phase synchronously. Called directly in CLI mode or from background thread in MCP mode.

        Writes the phase's end entry: phase_dispatched for a hand-off to Fargate (the
        task writes the real end), phase_complete only for a result without an error,
        phase_refused for a refused result (paired with start_ts, the phase_start the
        same command wrote), and phase_error for any other error. A paused result's
        phase_paused entry is already written, so nothing more is added.

        Args:
            phase: The phase to run.
            merged_instructions: Extra instructions for the phase's agent.
            label: The phase's display name for progress output.
            start_ts: The ts of the phase_start this command wrote, used to pair a
                refusal with it.

        Returns:
            The phase's result dict.
        """
        import sys
        import time

        ctx = self.factory.ctx

        # ── Real-time progress: phase start ──
        print(f"\n{'─'*50}", file=sys.stderr, flush=True)
        print(f"▶ {label}...", file=sys.stderr, flush=True)
        start_time = time.time()

        try:
            if phase == "initialization":
                result = self._dispatch_initialization(merged_instructions)
            elif phase in ("materialization", "optimization"):
                result = self._dispatch_optimization(merged_instructions, phase=phase)
            elif phase == "reporting":
                result = self._dispatch_reporting(merged_instructions)
            else:
                return {"error": f"Unknown phase: {phase}"}

            # ── Real-time progress: phase complete ──
            elapsed = time.time() - start_time
            summary = result.get("summary", "done")
            print(f"✓ {label} — {elapsed:.0f}s", file=sys.stderr, flush=True)
            print(f"  {summary}", file=sys.stderr, flush=True)

            if result.get("dispatched"):
                ctx.append_log(
                    phase,
                    "phase_dispatched",
                    json.dumps({"continues_in": result["dispatched"]}),
                )
            elif "error" not in result:
                duration_seconds = round(elapsed, 1)
                ctx.append_log(
                    phase,
                    "phase_complete",
                    json.dumps(
                        {
                            "summary": str(summary)[:200],
                            "duration_seconds": duration_seconds,
                        }
                    ),
                )
                # Mirror the phase duration into the ledger as a scalar, matching the
                # materialize/DSPy/test-eval steps so every phase's time is in both places.
                observability = getattr(ctx, "observability", None)
                if observability is not None:
                    observability.record_value(
                        phase,
                        phase,
                        "ExperimentDurationSeconds",
                        duration_seconds,
                        "Seconds",
                    )
                    # Flush: the phase's own _checkpoint_metrics ran inside the dispatch,
                    # before this scalar existed, so persist it here or it stays in memory.
                    observability.checkpoint()
            elif result.get("status") == "refused":
                ctx.append_log(
                    phase,
                    "phase_refused",
                    json.dumps(
                        {"check": result.get("check", ""), "start_ts": start_ts}
                    ),
                )
            elif result.get("status") != "paused":
                ctx.append_log(phase, "phase_error", str(result["error"])[:500])
            ctx.save_state()
            return result

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"✗ {label} FAILED — {elapsed:.0f}s", file=sys.stderr, flush=True)
            print(f"  Error: {e}", file=sys.stderr, flush=True)
            logger.error("Phase %s failed: %s", phase, e, exc_info=True)
            ctx.append_log(phase, "phase_error", str(e))
            ctx.save_state()
            return {"error": str(e)}

    def _execute_full_pipeline_sync(self) -> dict:
        """Execute the full pipeline synchronously. Used by background thread in MCP mode and directly in CLI."""
        import sys

        from ds_agent.constants import PHASE_LABELS, PIPELINE_PHASES

        ctx = self.factory.ctx
        phases = PIPELINE_PHASES
        results = {}

        print(f"\n{'═'*50}", file=sys.stderr, flush=True)
        print(f"  FULL PIPELINE", file=sys.stderr, flush=True)
        print(f"{'═'*50}", file=sys.stderr, flush=True)

        for i, phase in enumerate(phases, 1):
            if phase in ctx.phase_summaries:
                print(
                    f"\n⏭ [{i}/{len(phases)}] {phase} — already complete, skipping",
                    file=sys.stderr,
                    flush=True,
                )
                results[phase] = {
                    "skipped": True,
                    "summary": ctx.phase_summaries[phase],
                }
                continue

            label = PHASE_LABELS.get(phase, phase)
            print(f"\n[{i}/{len(phases)}]", file=sys.stderr, flush=True)

            # Build instructions and run synchronously (we're already in a background thread)
            merged_instructions = self._build_extra_instructions(phase)
            start_ts = ctx.append_log(phase, "phase_start")
            r = self._execute_phase_sync(phase, merged_instructions, label, start_ts)
            results[phase] = r

            if "error" in r:
                results["stopped_at"] = phase
                print(f"\n{'═'*50}", file=sys.stderr, flush=True)
                print(f"  PIPELINE STOPPED at {phase}", file=sys.stderr, flush=True)
                print(f"{'═'*50}", file=sys.stderr, flush=True)
                break
            if r.get("dispatched"):
                # The sweep continues on Fargate; reporting now would describe a run
                # that has not finished. Run /report once the sweep completes.
                results["stopped_at"] = phase
                results["message"] = (
                    "Optimization is running on Fargate. Run /report when it finishes."
                )
                print(
                    "\n  Optimization continues on Fargate; run /report when it finishes.",
                    file=sys.stderr,
                    flush=True,
                )
                break
        else:
            print(f"\n{'═'*50}", file=sys.stderr, flush=True)
            print(f"  PIPELINE COMPLETE ✓", file=sys.stderr, flush=True)
            print(f"{'═'*50}", file=sys.stderr, flush=True)

        return results

    def _dispatch_initialization(self, extra_instructions: str) -> dict:
        """Run Phase 1 via InitializationOrchestrator."""
        from shared.initialization_orchestrator import InitializationOrchestrator

        ctx = self.factory.ctx
        orch = InitializationOrchestrator(
            user_inputs=ctx.user_inputs_dict(),
            factory=self.factory,
            ctx=ctx,
            config=self.factory._get_shared_config(),
            session_id=ctx.session_id,
        )
        result = orch.run()

        # Record results in Context
        ctx.split_results = result["split_results"]
        ctx.experiment_config = result["experiment_config"]
        ctx.phase_summaries["initialization"] = (
            f"Split: {result['split_results'].get('train_count', 0)} train, "
            f"{result['split_results'].get('val_count', 0)} val, "
            f"{result['split_results'].get('test_count', 0)} test"
        )
        _checkpoint_metrics(ctx)  # phase-boundary flush
        return {"summary": ctx.phase_summaries["initialization"], **result}

    def _dispatch_optimization(
        self, extra_instructions: str, phase: str = "optimization"
    ) -> dict:
        """Run Phases 2-3 via MaterializationOrchestrator + OptimizationOrchestrator.

        run_optimization covers both materialization and optimization.
        Materialization runs first when initial_kb_id is unset.

        Args:
            extra_instructions: Extra instructions for the optimizing agent.
            phase: The phase that dispatched this (/materialize or /optimize); the
                entries written here are logged under it.

        Returns:
            The result dict; a refusal carries status "refused" and its check.
        """
        from shared.materialization_orchestrator import MaterializationOrchestrator
        from shared.optimization_orchestrator import OptimizationOrchestrator

        ctx = self.factory.ctx

        # Refuse before the baseline when the account is near the knowledge-base
        # cap, on fresh and resumed dispatches alike. A failed count read fails
        # open: a real cap is still caught mid-run as a quota_exceeded trip.
        import os as _os

        from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session
        from shared.circuit_breaker import check_kb_quota, classify_exception

        try:
            headroom = int(_os.environ.get("DS_KB_QUOTA_HEADROOM", "5"))
            agent_client = get_boto3_session().client(
                "bedrock-agent", config=get_boto3_client_config()
            )
            refusal = check_kb_quota(agent_client, headroom)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            observability = getattr(ctx, "observability", None)
            if observability is not None:
                observability.record_degradation(
                    phase="optimization",
                    role="circuit_breaker",
                    reason=classify_exception(exc).value,
                    step="kb_quota_check",
                )
            refusal = None
        if refusal:
            # spec 11: _execute_phase_sync writes the phase_refused entry for this return.
            return {
                "error": refusal,
                "status": "refused",
                "check": "kb_quota_headroom",
            }

        # Phase 2: Materialize baseline (if not already done)
        if not ctx.initial_kb_id:
            import json as _json
            import os as _os
            import subprocess as _sp
            import sys as _sys
            import tempfile as _tmp

            if not ctx.experiment_config:
                return {
                    "error": "Run /init first — no experiment configuration available.",
                    "status": "refused",
                    "check": "no_experiment_configuration",
                }

            # Run materialization in a subprocess to avoid Strands' asyncio
            # context deadlocking the ThreadPoolExecutor workers inside
            # _run_qa_against_kb. The subprocess gets its own connection pool.
            src_dir = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
            agents_dir = _os.path.dirname(src_dir)

            env = _os.environ.copy()
            env["PYTHONPATH"] = src_dir

            config_file = _tmp.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            )
            _json.dump(ctx.experiment_config, config_file)
            config_file.close()

            split_file = _tmp.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
            _json.dump(ctx.split_results, split_file)
            split_file.close()

            # The subprocess runs with ctx=None and writes no log entries, so mark its
            # span here. materialization_active keeps /status from reading the hours
            # of frozen counters as stalled.
            ctx.append_log(phase, "materialization_subprocess_start")
            ctx.materialization_active = True
            ctx.save_state()
            subprocess_outcome = "exception"
            try:
                cmd = [
                    _sys.executable,
                    "-m",
                    "shared.run_single_experiment",
                    "--config-file",
                    config_file.name,
                    "--split-results-file",
                    split_file.name,
                    "--session-id",
                    ctx.session_id,
                    "--iteration",
                    "0",
                ]
                # No --skip-ingestion here: this branch runs only when ctx.initial_kb_id is
                # unset, which is precisely the case where there is no KB to reuse. The
                # reuse path belongs to the optimizer, which passes a kb_id it created.

                result = _sp.run(  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                    cmd,  # list-form, no shell=True; cmd is sys.executable + fixed module + tempfile paths + internal session_id
                    cwd=agents_dir,
                    env=env,
                    stdout=_sp.PIPE,
                    stderr=None,  # Pass through to terminal for real-time logging
                    text=True,
                    timeout=14400,  # 4 hour timeout (materialization + eval takes 2-3h)
                )
                subprocess_outcome = f"exit {result.returncode}"
            except _sp.TimeoutExpired:
                subprocess_outcome = "timeout"
                raise RuntimeError("Materialization subprocess timed out after 14400s")
            except Exception as exc:
                subprocess_outcome = type(exc).__name__
                raise
            finally:
                _os.unlink(config_file.name)
                _os.unlink(split_file.name)
                # F-13: the child writes a <config-file>.diag credential-diagnostics
                # sidecar; delete it so it does not persist on disk.
                try:
                    _os.unlink(config_file.name + ".diag")
                except OSError:
                    pass
                ctx.append_log(
                    phase, "materialization_subprocess_end", subprocess_outcome
                )
                ctx.materialization_active = False
                ctx.mark_progress()  # the baseline finishing is progress
                ctx.save_state()

            if result.returncode != 0:
                error_detail = result.stdout.strip() if result.stdout else "(no output)"
                raise RuntimeError(
                    f"Materialization subprocess failed (exit={result.returncode}): {error_detail}"
                )

            mat_result = _json.loads(result.stdout)
            ctx.initial_kb_id = mat_result.get("kb_id", "")
            ctx.initial_evaluation_scores = mat_result.get("evaluation_scores")
            ctx.optimized_prompt = mat_result.get("optimized_prompt") or ""

            # Merge the baseline experiment's observability shard.
            # The iteration-0 subprocess (exp-001) wrote its own shard; the parent merges
            # it so the session ledger reflects the baseline build's tokens/cost.
            _obs = getattr(ctx, "observability", None)
            _merged_shard: tuple[str, str] | None = None  # (bucket, prefix)
            if _obs is not None:
                from ds_agent.constants import get_s3_bucket
                from shared.config import DSConfig
                from shared.observability import read_shard

                _bucket = get_s3_bucket()
                if _bucket:
                    # Prefix must match the subprocess writer's DS_METRICS_S3_PREFIX;
                    # a hardcoded default silently misses the shard when it is customized.
                    _prefix = DSConfig().metrics_s3_prefix
                    _shard = read_shard(_bucket, ctx.session_id, experiment_id(0), _prefix)
                    if _shard:
                        _obs.merge(_shard)
                        _merged_shard = (_bucket, _prefix)
            ctx.phase_summaries["materialization"] = (
                f"KB: {ctx.initial_kb_id}, "
                f"score: {mat_result.get('evaluation_scores', {}).get('validation_composite', 0):.3f}"
            )
            _checkpoint_metrics(ctx)  # phase-boundary flush
            if _merged_shard:
                from shared.observability import delete_shard

                # The baseline is in the session ledger now, so its shard can go.
                _bucket, _prefix = _merged_shard
                delete_shard(_bucket, ctx.session_id, experiment_id(0), _prefix)

        # Phase 3: Optimization — offload to Fargate if configured, else run in-process
        import os as _os

        fargate_cluster = _os.environ.get("DS_OPTIMIZE_CLUSTER", "")
        fargate_task_def = _os.environ.get("DS_OPTIMIZE_TASK_DEF", "")
        fargate_subnets = _os.environ.get("DS_OPTIMIZE_SUBNETS", "")

        if fargate_cluster and fargate_task_def and fargate_subnets.strip():
            # Launch on Fargate — returns immediately
            return self._launch_fargate_optimization(ctx, phase=phase)
        else:
            # Fallback: run in-container (no Fargate configured). A fresh dispatch
            # clears any latched trip before the run starts (D23).
            _reset_circuit_breaker(ctx)
            opt_orch = OptimizationOrchestrator(
                factory=self.factory,
                ctx=ctx,
                save_state=ctx.save_state,
                config=self.factory._get_shared_config(),
                session_id=ctx.session_id,
                split_results=ctx.split_results,
                initial_results={
                    "experiment_config": ctx.experiment_config,
                    "kb_id": ctx.initial_kb_id,
                    "evaluation_scores": ctx.initial_evaluation_scores,
                    "optimized_prompt": ctx.optimized_prompt,
                },
                eda_findings={},
                task_description=ctx.task_description,
            )
            opt_result = opt_orch.run()

            if opt_result.get("status") == "paused":
                # A trip ends the run paused: write the one terminal phase_paused entry
                # under the dispatching phase, skip the optimization summary, and return
                # the status as an error so the pipeline stops before reporting (D16).
                ctx.experiment_history = opt_result.get("experiment_history", [])
                breaker = opt_result.get("circuit_breaker", {})
                reason = breaker.get("reason") or "The circuit breaker tripped."
                ctx.circuit_breaker = breaker
                ctx.append_log(phase, "phase_paused", reason[:300])
                _checkpoint_metrics(ctx)  # save the breaker's scalars before any reload
                return {"error": reason, "status": "paused"}

            ctx.experiment_history = opt_result.get("experiment_history", [])
            ctx.best_config = opt_result.get("best_config")
            ctx.winning_kb_id = opt_result.get("winning_kb_id", "")
            ctx.test_scores = opt_result.get("test_scores")
            # best_validation_composite: see optimize_cli.py — the orchestrator owns it on ctx.
            ctx.phase_summaries["optimization"] = (
                f"Best: {ctx.best_validation_composite:.3f}, "
                f"experiments: {len(ctx.experiment_history)}, "
                f"KB: {ctx.winning_kb_id}"
            )
            _checkpoint_metrics(ctx)  # phase-boundary flush
            return {"summary": ctx.phase_summaries["optimization"], **opt_result}

    def _launch_fargate_optimization(
        self, ctx: "Context", phase: str = "optimization"
    ) -> dict:
        """Launch Phase 3 optimization as a Fargate task.

        Uses ecs:RunTask with container command override to invoke optimize_cli.py.
        Returns immediately — caller polls via /status.

        Args:
            ctx: The session context.
            phase: The phase that dispatched the launch; fargate_launched is logged
                under it.

        Returns:
            A started result marked "dispatched", or a refusal with its check.
        """
        import os as _os

        from ds_agent.utils.aws import get_boto3_session

        cluster = _os.environ["DS_OPTIMIZE_CLUSTER"]
        task_def = _os.environ["DS_OPTIMIZE_TASK_DEF"]
        subnets = _os.environ.get("DS_OPTIMIZE_SUBNETS", "").split(",")
        security_groups = _os.environ.get("DS_OPTIMIZE_SG", "").split(",")
        from ds_agent.constants import get_s3_bucket

        bucket = get_s3_bucket()
        region = _os.environ.get("AWS_REGION", "us-east-1")
        assign_public_ip = _os.environ.get("DS_OPTIMIZE_ASSIGN_PUBLIC_IP", "DISABLED")

        # Validate required inputs before launching a task
        if not bucket:
            return {
                "error": "DS_S3_BUCKET not configured — cannot launch Fargate optimization.",
                "status": "refused",
                "check": "s3_bucket_unset",
            }
        clean_subnets = [s.strip() for s in subnets if s.strip()]
        if not clean_subnets:
            return {
                "error": "DS_OPTIMIZE_SUBNETS not configured — cannot launch Fargate optimization.",
                "status": "refused",
                "check": "subnets_unset",
            }

        # Duplicate prevention: check if a Fargate task is already running
        if ctx.fargate_task_arn:
            running = self._is_fargate_task_running(ctx)
            if running is None:
                # Query failed — refuse to launch (fail closed)
                return {
                    "error": "Cannot verify Fargate task status (ECS query failed). Refusing to launch duplicate. Try again shortly.",
                    "fargate_task_arn": ctx.fargate_task_arn,
                    "status": "refused",
                    "check": "ecs_query_failed",
                }
            if running:
                return {
                    "error": "Optimization already running on Fargate. Use get_status() to check progress.",
                    "fargate_task_arn": ctx.fargate_task_arn,
                    "status": "refused",
                    "check": "fargate_already_running",
                }
            # Stale ARN — task confirmed stopped, clear it
            ctx.fargate_task_arn = ""
            ctx.fargate_cluster_arn = ""

        # A fresh dispatch clears any latched trip before the task starts (D23).
        _reset_circuit_breaker(ctx)

        # Save state before launch so Fargate can read it
        ctx.save_state()

        session = get_boto3_session()
        ecs = session.client("ecs", region_name=region)

        response = ecs.run_task(
            cluster=cluster,
            taskDefinition=task_def,
            launchType="FARGATE",
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": clean_subnets,
                    "securityGroups": [s.strip() for s in security_groups if s.strip()],
                    "assignPublicIp": assign_public_ip,
                }
            },
            overrides={
                "containerOverrides": [
                    {
                        "name": _os.environ.get(
                            "DS_OPTIMIZE_CONTAINER", "ds-agent-optimize"
                        ),
                        "command": [
                            "python",
                            "-m",
                            "shared.optimize_cli",
                            "--session-id",
                            ctx.session_id,
                            "--s3-bucket",
                            bucket,
                            "--region",
                            region,
                        ],
                    }
                ]
            },
            count=1,
        )

        # Extract task ARN from response
        tasks = response.get("tasks", [])
        if not tasks:
            failures = response.get("failures", [])
            reason = failures[0]["reason"] if failures else "Unknown"
            raise RuntimeError(f"Fargate RunTask failed: {reason}")

        task_arn = tasks[0]["taskArn"]
        logger.info("Fargate task launched: %s", task_arn)

        # Persist ARN in context for status polling + duplicate prevention
        ctx.fargate_task_arn = task_arn
        ctx.fargate_cluster_arn = cluster
        ctx.running_phase = "optimization"
        ctx.append_log(phase, "fargate_launched", task_arn)
        ctx.save_state()

        return {
            "summary": "Optimization launched on Fargate",
            "status": "started",
            # The Fargate task writes the phase's real end entry.
            "dispatched": "optimization",
            "fargate_task_arn": task_arn,
            "message": "Optimization running on Fargate. Use get_status() to track progress.",
        }

    def _is_fargate_task_running(self, ctx) -> bool | None:
        """Check if the tracked Fargate task is still running.

        Returns:
            True  — task is running (PROVISIONING/PENDING/ACTIVATING/RUNNING)
            False — task is confirmed stopped or not found
            None  — query failed (caller should fail closed)
        """
        from ds_agent.session_store import fargate_task_state

        state = fargate_task_state(ctx)
        return None if state is None else state == "running"

    def _dispatch_reporting(self, extra_instructions: str) -> dict:
        """Run Phase 4 via ResultsAgent."""
        ctx = self.factory.ctx
        _reload_ledger(ctx)
        agent = self.factory.results_agent(extra_instructions=extra_instructions)
        result = agent.run()

        ctx.final_report = result if isinstance(result, dict) else {"raw": str(result)}
        ctx.phase_summaries["reporting"] = "Report generated"
        _checkpoint_metrics(ctx)  # phase-boundary flush

        # Write report to local project_dir as markdown
        self._write_local_report(ctx, result)

        return {"summary": "Report generated", "report": ctx.final_report}

    def _write_local_report(self, ctx, report: dict | Any) -> None:
        """Write optimization_report.md to project_dir.

        Handles two input formats:
        1. LLM narrative output: dict with executive_summary, key_findings, etc.
        2. Raw tool output: dict with status, final_test_composite, experiment history, etc.

        Falls back to constructing a report from pipeline state if the input
        doesn't match expected LLM narrative keys.
        """
        from pathlib import Path

        report_path = Path(ctx.project_dir) / "optimization_report.md"

        # Check if report has LLM narrative keys (values should be strings, not nested dicts)
        narrative_keys = (
            "executive_summary",
            "key_findings",
            "best_config_explanation",
        )
        has_narrative = (
            isinstance(report, dict)
            and any(k in report for k in narrative_keys)
            and isinstance(report.get("executive_summary", ""), str)
        )
        if has_narrative:
            # LLM narrative format — use directly
            lines = ["# RAG Optimization Report\n"]
            if report.get("executive_summary"):
                lines.append(f"## Executive Summary\n\n{report['executive_summary']}\n")
            if report.get("key_findings"):
                lines.append("## Key Findings\n")
                for finding in report["key_findings"]:
                    lines.append(f"- {finding}")
                lines.append("")
            if report.get("best_config_explanation"):
                lines.append(
                    f"## Best Configuration\n\n{report['best_config_explanation']}\n"
                )
            if report.get("deployment_recommendation"):
                lines.append(
                    f"## Deployment Recommendation\n\n{report['deployment_recommendation']}\n"
                )
            if report.get("caveats"):
                lines.append("## Caveats\n")
                for caveat in report["caveats"]:
                    lines.append(f"- {caveat}")
                lines.append("")
            if report.get("target_assessment"):
                lines.append(f"## Target Assessment\n\n{report['target_assessment']}\n")
            lines.extend(_time_section(ctx, report))
            content = "\n".join(lines)
        else:
            # Raw tool output or string — construct report from pipeline state
            content = self._build_report_from_state(ctx, report)

        # Save locally and to S3
        ctx.save_artifact("optimization_report.md", content)
        logger.info("Wrote optimization_report.md (local + S3)")

    def _build_report_from_state(self, ctx, raw_report: Any) -> str:
        """Construct a formatted markdown report from pipeline state data."""
        lines = ["# RAG Optimization Report\n"]

        # Executive Summary
        lines.append("## Executive Summary\n")
        total_exps = len(ctx.experiment_history) if ctx.experiment_history else 0
        failed_exps = sum(1 for e in (ctx.experiment_history or []) if e.get("failed"))
        best_score = ctx.best_validation_composite
        target = ctx.score_target
        test_score = (ctx.test_scores or {}).get("test_composite", 0)

        if test_score > 0:
            lines.append(
                f"Optimization completed with **{total_exps} experiments** "
                f"({failed_exps} failed). Test score: **{test_score:.4f}** "
                f"(target: {target:.2f}, gap: {target - test_score:.3f}).\n"
            )
        else:
            lines.append(
                f"Optimization completed with **{total_exps} experiments** "
                f"({failed_exps} failed). Best validation score: **{best_score:.4f}** "
                f"(target: {target:.2f}, gap: {target - best_score:.3f}).\n"
            )

        # Best Configuration
        lines.append("## Best Configuration\n")
        if ctx.best_config:
            cfg = ctx.best_config
            lines.append("| Parameter | Value |")
            lines.append("|-----------|-------|")
            lines.append(f"| Generator Model | {cfg.get('generator_model', 'N/A')} |")
            lines.append(f"| Temperature | {cfg.get('temperature', 'N/A')} |")
            lines.append(
                f"| Chunking Strategy | {cfg.get('chunking_strategy', 'N/A')} |"
            )
            lines.append(
                f"| Chunk Size (tokens) | {cfg.get('chunk_size_tokens', 'N/A')} |"
            )
            lines.append(f"| Chunk Overlap | {cfg.get('chunk_overlap_pct', 'N/A')}% |")
            lines.append(f"| Embedding Model | {cfg.get('embedding_model', 'N/A')} |")
            lines.append(f"| Retriever K | {cfg.get('retriever_k', 'N/A')} |")
            lines.append(f"| Search Type | {cfg.get('search_type', 'N/A')} |")
            lines.append(f"| Knowledge Base ID | {ctx.winning_kb_id} |")
            lines.append("")
        else:
            lines.append("No best configuration found.\n")

        # Prompt Optimization (DSPy/COPRO) — deterministic, from the winning experiment's fields.
        winner = max(
            (e for e in (ctx.experiment_history or []) if not e.get("failed")),
            key=lambda e: e.get("validation_composite", 0),
            default=None,
        )
        if winner and winner.get("dspy_validation_composite") is not None and winner.get("dspy_prompt_version"):
            dspy_score = winner["dspy_validation_composite"]
            dspy_version = winner["dspy_prompt_version"]
            # The experiment's own score from before DSPy; adoption replaces
            # validation_composite with the DSPy score.
            incumbent = _own_validation_score(ctx, winner)
            served = winner.get("prompt_template") or "default"
            served_version = winner.get("prompt_version", "v1")
            adopted = dspy_adopted(winner)
            lines.append("## Prompt Optimization (DSPy/COPRO)\n")
            lines.append("| Field | Value |")
            lines.append("|-------|-------|")
            lines.append(f"| DSPy prompt version | {dspy_version} |")
            lines.append(f"| DSPy re-eval composite | {dspy_score:.4f} |")
            lines.append(f"| Incumbent composite | {_fmt(incumbent)} |")
            lines.append(f"| Outcome | {'ADOPTED' if adopted else 'REJECTED (incumbent kept)'} |")
            lines.append(f"| Served prompt | {served} (version {served_version}) |")
            lines.append("")

        # Experiment History
        lines.append("## Experiment History\n")
        lines.append("| # | Score | Chunking | Size | K | Search | Model | Status |")
        lines.append("|---|-------|----------|------|---|--------|-------|--------|")
        for exp in ctx.experiment_history or []:
            exp_id = exp.get("experiment_id", "?")
            # Each row shows the experiment's own score; an adopted DSPy prompt's score
            # is shown next to it rather than in its place.
            score = _own_validation_score(ctx, exp)
            failed = exp.get("failed", False)
            cfg = exp.get("config", {})
            status = "❌ FAILED" if failed else _fmt(score)
            if not failed and dspy_adopted(exp):
                status += (
                    f" → {exp.get('validation_composite', 0):.4f} "
                    f"(DSPy {exp.get('dspy_prompt_version', '')})"
                )
            lines.append(
                f"| {exp_id} | {status} | "
                f"{cfg.get('chunking_strategy', '?')} | "
                f"{cfg.get('chunk_size_tokens', '?')} | "
                f"{cfg.get('retriever_k', '?')} | "
                f"{cfg.get('search_type', '?')} | "
                f"{cfg.get('generator_model', '?')} | "
                f"{'Failed' if failed else 'OK'} |"
            )
        lines.append("")

        # Test Scores
        if ctx.test_scores:
            lines.append("## Test Set Evaluation\n")
            ts = ctx.test_scores
            # Per-dimension scores are stored under test_metrics.
            test_metrics = ts.get("test_metrics") or {}
            lines.append("| Metric | Score |")
            lines.append("|--------|-------|")
            if "test_composite" in ts:
                lines.append(f"| **Composite** | **{ts['test_composite']:.4f}** |")
            for metric in (
                "recall_over_words",
                "correctness",
                "completeness",
                "faithfulness",
                "helpfulness",
            ):
                if metric in test_metrics:
                    label = metric.replace("_", " ").title()
                    lines.append(f"| {label} | {test_metrics[metric]:.4f} |")
            lines.append("")

        # Scores Progress
        lines.append("## Score Progression\n")
        successful = [e for e in (ctx.experiment_history or []) if not e.get("failed")]
        if successful:
            # Start from the baseline's own score (before any DSPy prompt) and end at
            # the best score the pipeline kept, which may include an adopted prompt.
            start = _own_validation_score(ctx, successful[0])
            best = max(e.get("validation_composite", 0) for e in successful)
            lines.append(f"- **Starting score** (baseline, validation): {_fmt(start)}")
            lines.append(f"- **Best score** (validation): {best:.4f}")
            if start:
                gain = best - start
                lines.append(
                    f"- **Improvement**: {gain:+.4f} ({gain / start * 100:+.1f}%)"
                )
            lines.append("")

        lines.extend(_time_section(ctx, raw_report))

        # Task Description
        if ctx.task_description:
            lines.append("## Task Description\n")
            lines.append(f"{ctx.task_description}\n")

        return "\n".join(lines)

    # ── Tool builder ──

    def _build_tools(self) -> list:
        """Build @tool closures capturing self (OrchestratorTools instance)."""
        orchestrator_tools = self  # captured by closure

        @tool
        def run_initialization(extra_instructions: str = "") -> str:
            """Explore the data, recommend train/val/test splits, split the data,
            and produce the initial experiment configuration (Phase 1: EDA).

            Args:
                extra_instructions: Optional additional guidance for the EDA agent.
            """
            result = orchestrator_tools._run_and_record(
                "initialization", extra_instructions
            )
            return json.dumps(result, default=str)

        @tool
        def run_optimization(extra_instructions: str = "") -> str:
            """Run agentic hyperparameter optimization over the RAG configuration,
            evaluating experiments until the score target or plateau is reached
            (Phases 2-3: materialize baseline + optimize). Requires initialization first.

            Args:
                extra_instructions: Optional additional guidance for optimization.
            """
            result = orchestrator_tools._run_and_record(
                "optimization", extra_instructions
            )
            return json.dumps(result, default=str)

        @tool
        def run_reporting(extra_instructions: str = "") -> str:
            """Generate the final report interpreting the best configuration and
            experiment history (Phase 4). Pass SME feedback on score interpretation
            via extra_instructions. Requires optimization first.

            Args:
                extra_instructions: SME feedback or reporting guidance.
            """
            result = orchestrator_tools._run_and_record("reporting", extra_instructions)
            return json.dumps(result, default=str)

        @tool
        def run_full_pipeline() -> str:
            """Run the pipeline in order: initialization -> optimization -> reporting.
            Skips phases that have already completed successfully.
            Stops on first failure and returns results for all phases. When optimization
            is handed to Fargate it stops there: run reporting once the sweep finishes.
            """
            import os
            import sys

            from ds_agent.session_store import release_if_stopped

            ctx = orchestrator_tools.factory.ctx
            # A stopped Fargate task's saved state comes first, before anything saves.
            release_if_stopped(ctx)

            # ── Async dispatch (MCP mode): run entire pipeline as one background job ──
            if (
                os.getenv("DS_AGENT_MODE") == "mcp"
                and orchestrator_tools.job_runner is not None
            ):

                def _run_pipeline():
                    orchestrator_tools._execute_full_pipeline_sync()

                started = orchestrator_tools.job_runner.start(
                    session_id=ctx.session_id or "default-session",
                    phase="full_pipeline",
                    target_fn=_run_pipeline,
                    ctx=ctx,
                )
                if started:
                    return json.dumps(
                        {
                            "status": "started",
                            "phase": "full_pipeline",
                            "message": (
                                "Full pipeline started in background (initialization → "
                                "optimization on Fargate). Run /report when the sweep "
                                "finishes. Use get_status() to track progress."
                            ),
                        }
                    )
                else:
                    record_refusal(ctx, "full_pipeline", "job_already_running")
                    return json.dumps(
                        {
                            "error": "A phase is already running for this session. Use get_status() to check progress."
                        }
                    )

            # ── Synchronous (CLI mode) ──
            return json.dumps(
                orchestrator_tools._execute_full_pipeline_sync(), default=str
            )

        @tool
        def get_pipeline_status() -> str:
            """Get current pipeline status including completed phases, best config,
            experiment count, and score target progress."""
            ctx = orchestrator_tools.factory.ctx
            status = {
                "configured": ctx.has_valid_configuration(),
                "completed_phases": list(ctx.phase_summaries.keys()),
                "phase_summaries": ctx.phase_summaries,
                "best_validation_composite": ctx.best_validation_composite,
                "score_target": ctx.score_target,
                "experiments_run": len(ctx.experiment_history),
                "max_experiments": ctx.max_experiments,
                "winning_kb_id": ctx.winning_kb_id,
            }
            return json.dumps(status, default=str)

        @tool
        def set_configuration(key: str, value: str) -> str:
            """Set a configuration parameter or append per-phase user instructions.

            Valid keys: data_source, ground_truth_dataset, score_target, max_experiments,
            dspy_copro_breadth, dspy_copro_depth, task_description, or user_instructions.<phase>
            (e.g., user_instructions.optimization).

            Args:
                key: Configuration key to set.
                value: Configuration value.
            """
            ctx = orchestrator_tools.factory.ctx

            if key == "data_source":
                if not value.startswith("s3://"):
                    return json.dumps({"error": "data_source must start with s3://"})
                ctx.data_source = value
            elif key == "ground_truth_dataset":
                if not value.startswith("s3://"):
                    return json.dumps(
                        {"error": "ground_truth_dataset must start with s3://"}
                    )
                ctx.ground_truth_dataset = value
            elif key == "score_target":
                ctx.score_target = max(0.0, min(1.0, float(value)))
            elif key == "max_experiments":
                ctx.max_experiments = max(1, min(100, int(value)))
            elif key in ("dspy_copro_breadth", "dspy_copro_depth"):
                setattr(ctx, key, max(1, min(19, int(value))))
            elif key == "task_description":
                ctx.task_description = value
            elif key.startswith("user_instructions."):
                phase = key.split(".", 1)[1]
                filepath = Path(ctx.project_dir) / "user_instructions.md"
                # Append to the phase section
                if filepath.exists():
                    content = filepath.read_text(encoding="utf-8")
                else:
                    content = ""
                section_header = f"## {phase}"
                if section_header not in content:
                    content += f"\n{section_header}\n{value}\n"
                else:
                    # Append under existing section
                    content = content.replace(
                        section_header, f"{section_header}\n{value}", 1
                    )
                ctx.save_artifact("user_instructions.md", content)
                return json.dumps(
                    {"set": key, "value": value, "file": "user_instructions.md"}
                )
            else:
                return json.dumps({"error": f"Unknown key: {key}"})

            ctx.save_state()
            return json.dumps({"set": key, "value": value})

        @tool
        def get_experiment_history() -> str:
            """Get experiment history with configs and scores.
            Use to understand what was tried and how it performed."""
            ctx = orchestrator_tools.factory.ctx
            history = []
            for exp in ctx.experiment_history:
                history.append(
                    {
                        "experiment_id": exp.get("experiment_id"),
                        "validation_composite": exp.get("validation_composite"),
                        "config": exp.get("config"),
                        "kb_id": exp.get("kb_id"),
                        "failed": exp.get("failed", False),
                        "agent_rationale": exp.get("agent_rationale", ""),
                    }
                )
            return json.dumps(history, default=str)

        @tool
        def read_artifact(uri: str) -> str:
            """Read an artifact by local path or s3:// URI.

            Args:
                uri: Local file path or S3 URI of the artifact to read.
            """
            ctx = orchestrator_tools.factory.ctx
            if uri.startswith("s3://"):
                from ds_agent.constants import get_s3_bucket
                from ds_agent.utils.aws import (
                    get_boto3_client_config,
                    get_boto3_session,
                )

                parts = uri[5:].split("/", 1)
                if len(parts) != 2:
                    return json.dumps({"error": f"Invalid S3 URI: {uri}"})
                bucket, key = parts
                # R-1: confine to the configured bucket and the caller's own session prefix.
                allowed_prefix = f"sessions/{ctx.session_id}/"
                if bucket != get_s3_bucket() or not key.startswith(allowed_prefix):
                    return json.dumps(
                        {
                            "error": f"Access denied: s3://{bucket}/{key} is outside "
                            f"the caller's session prefix ({allowed_prefix})."
                        }
                    )
                session = get_boto3_session()
                s3 = session.client("s3", config=get_boto3_client_config())
                try:
                    resp = s3.get_object(Bucket=bucket, Key=key)
                    return resp["Body"].read().decode("utf-8")[:10000]
                except Exception as e:
                    return json.dumps({"error": str(e)})
            else:
                # R-1: never read the raw path (that let /etc/passwd through). Resolve under
                # project_dir and reject anything that escapes it via .. or a symlink.
                if not ctx.project_dir:
                    return json.dumps(
                        {"error": "Access denied: no project directory for this session."}
                    )
                project_root = Path(ctx.project_dir).resolve()
                candidate = (project_root / uri).resolve()
                try:
                    candidate.relative_to(project_root)
                except ValueError:
                    return json.dumps(
                        {"error": f"Access denied: {uri} resolves outside the project directory."}
                    )
                if candidate.exists():
                    return candidate.read_text(encoding="utf-8")[:10000]
                return json.dumps({"error": f"File not found: {uri}"})

        @tool
        def run_single_experiment(
            chunking_strategy: str = "",
            chunk_size_tokens: int = 0,
            chunk_overlap_pct: int = 0,
            embedding_model: str = "",
            retriever_k: int = 0,
            search_type: str = "",
            generator_model: str = "",
            temperature: float = -1.0,
        ) -> str:
            """Run a single RAG experiment with user-specified configuration.

            Runs one MaterializationOrchestrator cycle (KB creation if needed,
            QA execution, evaluation) and returns scores. Does NOT enter the
            agentic optimization loop. Use this to test a specific configuration.

            Only specify parameters you want to override — unspecified parameters
            use the current experiment_config values from the pipeline state.

            Args:
                chunking_strategy: FIXED_SIZE, HIERARCHICAL, SEMANTIC, or NONE.
                chunk_size_tokens: Max tokens per chunk (128-2048). For FIXED_SIZE.
                chunk_overlap_pct: Chunk overlap percentage (0-50). For FIXED_SIZE.
                embedding_model: Embedding model ID (e.g., amazon.titan-embed-text-v2:0).
                retriever_k: Number of passages to retrieve (1-50).
                search_type: SEMANTIC or HYBRID.
                generator_model: LLM model_name from config.json (e.g., claude-sonnet-v4.5).
                temperature: Sampling temperature (0.0-1.0).
            """
            import os as _os
            import subprocess as _sp
            import sys as _sys
            import tempfile as _tmp
            import time as _time

            ctx = orchestrator_tools.factory.ctx

            if not ctx.has_valid_configuration():
                return json.dumps(
                    {
                        "error": "Configuration incomplete. Provide data_source and ground_truth_dataset."
                    }
                )
            if not ctx.split_results:
                return json.dumps(
                    {"error": "Run /init first — no split results available."}
                )

            # Build config from current experiment_config with user overrides
            base_config = dict(ctx.experiment_config) if ctx.experiment_config else {}
            if chunking_strategy:
                base_config["chunking_strategy"] = chunking_strategy
            if chunk_size_tokens > 0:
                base_config["chunk_size_tokens"] = chunk_size_tokens
            if chunk_overlap_pct > 0:
                base_config["chunk_overlap_pct"] = chunk_overlap_pct
            if embedding_model:
                base_config["embedding_model"] = embedding_model
            if retriever_k > 0:
                base_config["retriever_k"] = retriever_k
            if search_type:
                base_config["search_type"] = search_type
            if generator_model:
                base_config["generator_model"] = generator_model
            if temperature >= 0.0:
                base_config["temperature"] = temperature

            # Validate via Pydantic
            try:
                from shared.models import ExperimentConfig

                config = ExperimentConfig(**base_config)
            except Exception as e:
                return json.dumps({"error": f"Invalid config: {e}"})

            # Determine KB reuse
            existing_kb = ctx.initial_kb_id or ctx.winning_kb_id
            if existing_kb and ctx.experiment_config:
                from shared.models import ExperimentConfig as EC

                try:
                    baseline = EC(**ctx.experiment_config)
                    needs_new = config.needs_new_kb(baseline)
                except Exception:
                    needs_new = True
            else:
                needs_new = not existing_kb

            # Run via subprocess
            src_dir = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
            agents_dir = _os.path.dirname(src_dir)

            env = _os.environ.copy()
            env["PYTHONPATH"] = src_dir

            config_file = _tmp.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            )
            json.dump(config.model_dump(), config_file)
            config_file.close()

            split_file = _tmp.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
            json.dump(ctx.split_results, split_file)
            split_file.close()

            # Next sequential 0-based index; experiment_id() adds the +1 so the shard id,
            # history id and folder all land on the single next exp-NNN.
            iteration = len(ctx.experiment_history)

            cmd = [
                _sys.executable,
                "-m",
                "shared.run_single_experiment",
                "--config-file",
                config_file.name,
                "--split-results-file",
                split_file.name,
                "--session-id",
                ctx.session_id,
                "--iteration",
                str(iteration),
            ]
            if not needs_new and existing_kb:
                cmd.extend(["--skip-ingestion", "--kb-id", existing_kb])

            import sys as _sys2

            print(f"\n{'─'*50}", file=_sys2.stderr, flush=True)
            print(
                f"▶ Running single experiment (iteration {iteration})...",
                file=_sys2.stderr,
                flush=True,
            )
            print(
                f"  Config: {config.chunking_strategy}, {config.chunk_size_tokens}tok, "
                f"k={config.retriever_k}, {config.search_type}, {config.generator_model}",
                file=_sys2.stderr,
                flush=True,
            )
            if needs_new:
                print(
                    "  Creating new KB (ingestion params changed)",
                    file=_sys2.stderr,
                    flush=True,
                )
            else:
                print(f"  Reusing KB: {existing_kb}", file=_sys2.stderr, flush=True)

            start = _time.time()
            try:
                sp_result = _sp.run(  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                    cmd,  # list-form, no shell=True; cmd is sys.executable + fixed module + tempfile paths + internal session_id
                    cwd=agents_dir,
                    env=env,
                    stdout=_sp.PIPE,
                    stderr=None,
                    text=True,
                    timeout=7200,
                )
            except _sp.TimeoutExpired:
                return json.dumps({"error": "Experiment timed out after 7200s"})
            finally:
                _os.unlink(config_file.name)
                _os.unlink(split_file.name)
                # F-13: drop the child's <config-file>.diag credential-diagnostics sidecar.
                try:
                    _os.unlink(config_file.name + ".diag")
                except OSError:
                    pass

            elapsed = _time.time() - start

            if sp_result.returncode != 0:
                error_detail = (
                    sp_result.stdout.strip() if sp_result.stdout else "(no output)"
                )
                print(
                    f"✗ Experiment failed — {elapsed:.0f}s",
                    file=_sys2.stderr,
                    flush=True,
                )
                return json.dumps(
                    {
                        "error": f"Experiment subprocess failed (exit={sp_result.returncode}): {error_detail}"
                    }
                )

            try:
                result = json.loads(sp_result.stdout)
            except json.JSONDecodeError as e:
                return json.dumps({"error": f"Failed to parse result: {e}"})

            # Merge this experiment's observability shard into the session ledger
            # (mirrors the sweep). The subprocess wrote exp-{iteration+1:03d}; without
            # this the user-run experiment's tokens/cost would be omitted and its
            # shard orphaned.
            _obs = getattr(ctx, "observability", None)
            if _obs is not None:
                from ds_agent.constants import get_s3_bucket
                from shared.config import DSConfig
                from shared.observability import delete_shard, read_shard

                _bucket = get_s3_bucket()
                if _bucket:
                    _prefix = DSConfig().metrics_s3_prefix
                    _eid = experiment_id(iteration)
                    _shard = read_shard(_bucket, ctx.session_id, _eid, _prefix)
                    if _shard:
                        _obs.merge(_shard)
                        _obs.checkpoint()
                        delete_shard(_bucket, ctx.session_id, _eid, _prefix)

            # Record in experiment history
            exp_entry = {
                "experiment_id": experiment_id(iteration),
                "config": config.model_dump(),
                "kb_id": result.get("kb_id", ""),
                "training_composite": result.get("evaluation_scores", {}).get(
                    "training_composite", 0
                ),
                "validation_composite": result.get("evaluation_scores", {}).get(
                    "validation_composite", 0
                ),
                "training_metrics": result.get("evaluation_scores", {}).get(
                    "training_metrics", {}
                ),
                "validation_metrics": result.get("evaluation_scores", {}).get(
                    "validation_metrics", {}
                ),
                "kb_reused": result.get("kb_reused", False),
                "failed": False,
                "user_initiated": True,
                "duration_seconds": elapsed,
            }
            ctx.experiment_history.append(exp_entry)

            # Update best if improved
            val_score = exp_entry["validation_composite"]
            if val_score > ctx.best_validation_composite:
                ctx.best_validation_composite = val_score
                ctx.best_config = config.model_dump()
                ctx.winning_kb_id = result.get("kb_id", ctx.winning_kb_id)

            ctx.append_log(
                "optimization",
                "user_experiment",
                json.dumps(
                    {
                        "experiment_id": exp_entry["experiment_id"],
                        "validation_composite": round(val_score, 4),
                        "config_summary": f"{config.chunking_strategy}, {config.chunk_size_tokens}tok, k={config.retriever_k}",
                    }
                ),
            )
            ctx.save_state()

            print(
                f"✓ Experiment complete — val: {val_score:.4f}, {elapsed:.0f}s",
                file=_sys2.stderr,
                flush=True,
            )

            return json.dumps(
                {
                    "experiment_id": exp_entry["experiment_id"],
                    "validation_composite": val_score,
                    "training_composite": exp_entry["training_composite"],
                    "kb_id": result.get("kb_id", ""),
                    "kb_reused": result.get("kb_reused", False),
                    "config": config.model_dump(),
                    "duration_seconds": round(elapsed, 1),
                    "is_new_best": val_score
                    > ctx.best_validation_composite - val_score,
                },
                default=str,
            )

        return [
            run_initialization,
            run_optimization,
            run_reporting,
            run_full_pipeline,
            get_pipeline_status,
            set_configuration,
            get_experiment_history,
            read_artifact,
            run_single_experiment,
        ]
