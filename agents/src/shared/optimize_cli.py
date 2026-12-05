"""optimize_cli.py — Fargate entry point for Phase 3 optimization.

Standalone CLI that runs the OptimizationOrchestrator in isolation.
Launched by AgentCore's MCP server via ecs:RunTask with container overrides.

Flow:
  1. Parse CLI args (--session-id, --s3-bucket, --region)
  2. Load pipeline_state.json from S3 (contains split_results, experiment_config, etc.)
  3. Reconstruct Context + DSAgentFactory
  4. Run OptimizationOrchestrator.run()
  5. Write final state back to S3
  6. Exit 0 on success, 1 on failure (error written to S3 last_error.json)

Credentials:
  On Fargate, credentials come via the ECS Container Credential Provider
  (AWS_CONTAINER_CREDENTIALS_RELATIVE_URI) — no IMDS contention, no rate limiting.
  Each task gets its own credential endpoint.

stdout: Reserved for final JSON result (success/failure summary)
stderr: All logging output
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from datetime import datetime, timezone

# Heartbeat interval — matches AsyncJobRunner's pattern
_HEARTBEAT_INTERVAL_SEC = 60


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DS Agent Phase 3 optimization on Fargate"
    )
    parser.add_argument(
        "--session-id", required=True, help="Session ID to load state from S3"
    )
    parser.add_argument(
        "--s3-bucket", required=True, help="S3 bucket containing session state"
    )
    parser.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION", "us-east-1"),
        help="AWS region (default: from AWS_REGION env or us-east-1)",
    )
    args = parser.parse_args()

    # Validate session_id to prevent path traversal / S3 key injection
    import re

    if not re.match(r"^[A-Za-z0-9_-]{1,128}$", args.session_id):
        parser.error(
            f"Invalid session-id: must be 1-128 alphanumeric/dash/underscore characters. "
            f"Got: {args.session_id[:50]!r}"
        )

    return args


def _load_state_from_s3(session_id: str, bucket: str, region: str) -> dict:
    """Load pipeline_state.json from S3."""
    import boto3

    s3 = boto3.client("s3", region_name=region)
    key = f"sessions/{session_id}/pipeline_state.json"
    print(
        f"[optimize_cli] Loading state from s3://{bucket}/{key}",
        file=sys.stderr,
        flush=True,
    )

    response = s3.get_object(Bucket=bucket, Key=key)
    return json.loads(response["Body"].read().decode("utf-8"))


def _save_state_to_s3(
    state_data: dict, session_id: str, bucket: str, region: str
) -> None:
    """Write pipeline_state.json back to S3."""
    import boto3

    s3 = boto3.client("s3", region_name=region)
    key = f"sessions/{session_id}/pipeline_state.json"
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(state_data, indent=2, default=str),
        ContentType="application/json",
    )
    print(
        f"[optimize_cli] State saved to s3://{bucket}/{key}",
        file=sys.stderr,
        flush=True,
    )


def _write_error_to_s3(
    session_id: str, bucket: str, region: str, error_msg: str, error_trace: str
) -> None:
    """Write last_error.json to S3 for the MCP server to read."""
    import boto3

    s3 = boto3.client("s3", region_name=region)
    key = f"sessions/{session_id}/last_error.json"
    error_data = {
        "session_id": session_id,
        "phase": "optimization",
        "error": error_msg[:500],
        "traceback": error_trace[-1000:],
        "ts": datetime.now(timezone.utc).isoformat(),
        "source": "fargate",
    }
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(error_data, indent=2),
        ContentType="application/json",
    )
    print(
        f"[optimize_cli] Error written to s3://{bucket}/{key}",
        file=sys.stderr,
        flush=True,
    )


def _start_heartbeat(ctx, stop_event: threading.Event) -> threading.Thread:
    """Start a background heartbeat thread that writes heartbeat_ts to S3 periodically.

    Mirrors AsyncJobRunner._heartbeat_loop so that any container reading
    pipeline_state.json from S3 can distinguish a running Fargate task
    from an interrupted one.
    """

    def _loop():
        while not stop_event.wait(timeout=_HEARTBEAT_INTERVAL_SEC):
            try:
                ctx.publish_heartbeat()
                ctx.save_state()
            except Exception as e:
                print(
                    f"[optimize_cli] Heartbeat save failed: {e}",
                    file=sys.stderr,
                    flush=True,
                )

    thread = threading.Thread(target=_loop, name="optimize-heartbeat", daemon=True)
    thread.start()
    return thread


def main() -> int:
    args = _parse_args()

    print(
        f"[optimize_cli] Starting optimization — session={args.session_id}, "
        f"bucket={args.s3_bucket}, region={args.region}",
        file=sys.stderr,
        flush=True,
    )

    # Set env vars that downstream code expects
    os.environ.setdefault("AWS_REGION", args.region)
    os.environ.setdefault("AWS_DEFAULT_REGION", args.region)
    os.environ.setdefault("DS_S3_BUCKET", args.s3_bucket)

    heartbeat_stop = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    ctx = None  # set only once the saved state has loaded

    try:
        # Load state
        state_data = _load_state_from_s3(args.session_id, args.s3_bucket, args.region)

        # Reconstruct Context
        from ds_agent.context import Context

        loaded = Context(
            session_id=args.session_id,
            project_dir=f"/tmp/ds-agent-{args.session_id[:12]}",
        )
        # Apply loaded state using the canonical method (includes validator re-clamping)
        loaded._apply_state_data(state_data, args.session_id)
        ctx = loaded
        # fargate_launched minus this entry is the time ECS and the container took to
        # start the task.
        ctx.append_log("optimization", "fargate_started")

        # Attach the observability substrate — session-scoped, config-gated.
        from shared.config import DSConfig
        from shared.observability import build_observability

        cfg = DSConfig()
        ctx.observability = build_observability(
            args.session_id,
            enabled=cfg.metrics_enabled,
            bucket=args.s3_bucket,
            prefix=cfg.metrics_s3_prefix,
        )

        # Mark running on Fargate. An error left by an earlier run does not belong
        # to this one.
        ctx.running_phase = "optimization"
        ctx.last_error = ""
        ctx.mark_progress()  # the task starting is progress the counters cannot see
        ctx.publish_heartbeat()
        ctx.save_state()

        # Start heartbeat thread
        heartbeat_thread = _start_heartbeat(ctx, heartbeat_stop)

        # Validate prerequisites
        if not ctx.split_results:
            raise RuntimeError("No split_results in state — run /init first")
        if not ctx.initial_kb_id:
            raise RuntimeError("No initial_kb_id in state — run /materialize first")
        if not ctx.experiment_config:
            raise RuntimeError("No experiment_config in state — run /init first")

        # Build factory (lightweight — just needs ctx for model config)
        from ds_agent.agents.agent_factory import DSAgentFactory

        factory = DSAgentFactory(ctx=ctx)

        # Build and run OptimizationOrchestrator
        from shared.config import DSConfig
        from shared.optimization_orchestrator import OptimizationOrchestrator

        config = DSConfig()

        opt_orch = OptimizationOrchestrator(
            factory=factory,
            ctx=ctx,
            save_state=ctx.save_state,
            config=config,
            session_id=args.session_id,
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

        print(
            "[optimize_cli] Running optimization loop...", file=sys.stderr, flush=True
        )
        opt_result = opt_orch.run()

        # Stop heartbeat, and wait for it: a beat saved after the final save below
        # would mark the run running again and drop its phase_complete.
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=5)

        # A tripped breaker ends the run paused: save the trip, write last_error.json,
        # and exit 0 so the agent's exit-0 reconcile reloads it on the next /status.
        if opt_result.get("status") == "paused":
            breaker = opt_result.get("circuit_breaker", {})
            reason = breaker.get("reason") or "The circuit breaker tripped."
            ctx.experiment_history = opt_result.get("experiment_history", [])
            ctx.circuit_breaker = breaker
            ctx.running_phase = ""
            ctx.heartbeat_ts = ""
            ctx.last_error = f"[optimization/fargate] {reason[:300]}"
            ctx.fargate_task_arn = ""
            ctx.fargate_cluster_arn = ""
            ctx.append_log("optimization", "phase_paused", reason[:300])
            ctx.save_state()
            try:
                _write_error_to_s3(
                    args.session_id, args.s3_bucket, args.region, reason, ""
                )
            except Exception as write_exc:  # pylint: disable=broad-exception-caught
                print(
                    f"[optimize_cli] Could not write last_error.json: {write_exc}",
                    file=sys.stderr,
                    flush=True,
                )
            print(json.dumps({"status": "paused", "reason": reason}))
            return 0

        # Update context with results
        ctx.experiment_history = opt_result.get("experiment_history", [])
        ctx.best_config = opt_result.get("best_config")
        ctx.winning_kb_id = opt_result.get("winning_kb_id", "")
        ctx.test_scores = opt_result.get("test_scores")
        # best_validation_composite is not in opt_result: _persist_inner_loop_state() already
        # set it on ctx. Reading it back here defaulted to 0.0 and clobbered the real score.
        ctx.phase_summaries["optimization"] = (
            f"Best: {ctx.best_validation_composite:.3f}, "
            f"experiments: {len(ctx.experiment_history)}, "
            f"KB: {ctx.winning_kb_id}"
        )

        # Clear running state AND Fargate tracking fields
        ctx.running_phase = ""
        ctx.heartbeat_ts = ""
        ctx.last_error = ""
        ctx.fargate_task_arn = ""
        ctx.fargate_cluster_arn = ""
        ctx.append_log(
            "optimization",
            "phase_complete",
            f"Fargate — {len(ctx.experiment_history)} experiments",
        )
        ctx.save_state()

        # Output summary to stdout (captured by parent if needed)
        summary = {
            "status": "completed",
            "best_validation_composite": ctx.best_validation_composite,
            "experiments_run": len(ctx.experiment_history),
            "winning_kb_id": ctx.winning_kb_id,
        }
        print(json.dumps(summary))
        return 0

    except Exception as e:
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            # A heartbeat saved after the cleanup below would mark the run running again.
            heartbeat_thread.join(timeout=5)
        error_msg = str(e)
        error_trace = traceback.format_exc()
        print(f"[optimize_cli] FAILED: {error_msg}", file=sys.stderr, flush=True)
        print(error_trace, file=sys.stderr, flush=True)

        # Write error to S3
        try:
            _write_error_to_s3(
                args.session_id, args.s3_bucket, args.region, error_msg, error_trace
            )
        except Exception as s3_err:
            print(
                f"[optimize_cli] Failed to write error to S3: {s3_err}",
                file=sys.stderr,
                flush=True,
            )

        # Clear the running state and log the failure through ctx, so the run log
        # keeps every entry this task wrote and the phase ends with phase_error.
        saved = False
        if ctx is not None:
            try:
                ctx.running_phase = ""
                ctx.heartbeat_ts = ""
                ctx.fargate_task_arn = ""
                ctx.fargate_cluster_arn = ""
                ctx.last_error = f"[optimization/fargate] {error_msg[:300]}"
                ctx.append_log("optimization", "phase_error", error_msg[:500])
                ctx.save_state()
                saved = True
            except Exception:  # pylint: disable=broad-exception-caught
                pass  # fall back to the raw write below

        # Without a usable ctx, clear running state directly on the saved document.
        if not saved:
            try:
                state_data = _load_state_from_s3(
                    args.session_id, args.s3_bucket, args.region
                )
                state_data["running_phase"] = ""
                state_data["heartbeat_ts"] = ""
                state_data["fargate_task_arn"] = ""
                state_data["fargate_cluster_arn"] = ""
                state_data["last_error"] = f"[optimization/fargate] {error_msg[:300]}"
                _save_state_to_s3(
                    state_data, args.session_id, args.s3_bucket, args.region
                )
            except Exception:  # pylint: disable=broad-exception-caught
                pass

        # Output error to stdout
        print(json.dumps({"status": "failed", "error": error_msg[:500]}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
