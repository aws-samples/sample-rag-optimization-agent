"""DS Agent MCP Server — Quick Suite entry point.

FastMCP server exposing two tools:
  - chat(message, session_id): Conversational interface to the RAG orchestrator
  - get_status(session_id): Structured pipeline progress for polling

Deployed on Bedrock AgentCore Runtime (server_protocol = "MCP", port 8000).
Quick Suite discovers tools via MCP tools/list and invokes via tools/call.

Usage (local dev):
    source .venv/bin/activate
    set -a && source .env && set +a
    python src/ds_agent/mcp_server.py

Usage (container):
    CMD ["python", "src/ds_agent/mcp_server.py"]
"""

import json
import os
from logging import Logger

from fastmcp import FastMCP

from ds_agent.async_runner import AsyncJobRunner
from ds_agent.command_parser import ParsedCommand, apply_inline_config, parse_message
from ds_agent.constants import (
    HELP_TEXT,
    get_s3_bucket,
)
from ds_agent.messages import (
    CONFIG_DISPLAY,
    CONFIG_UNRECOGNIZED_KEYS,
    CONFIG_UPDATED,
    METRICS_JUDGE_CAVEAT,
    NO_S3_BUCKET_SHORT,
    RESUME_LOAD_ERROR,
    RESUME_SESSION_NOT_FOUND,
    RESUME_SUCCESS,
    RESUME_USAGE,
)
from ds_agent.session_manager import SessionManager
from ds_agent.utils.aws import get_logger

logger: Logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# FastMCP Application
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="DS Agent — RAG Optimization",
    version="1.0.0",
    instructions=(
        "DS Agent automatically optimizes RAG chatbot configurations. "
        "It finds the best combination of chunking strategy, retrieval parameters, "
        "embedding model, and prompt template for your dataset.\n\n"
        "When a user connects for the first time, guide them through setup:\n"
        "1. Ask for their data source (S3 path to documents) and ground truth "
        "(S3 path to a JSONL file with question/answer pairs)\n"
        "2. Set configuration: /config data_source=s3://... ground_truth_dataset=s3://...\n"
        "3. Start the pipeline: /init → /optimize → /report\n\n"
        "Use the chat tool for all interactions. Use get_status to poll progress "
        "during long-running optimization (5-7 hours on Fargate).\n\n"
        "If the user seems unsure, suggest they type /help to see all available commands."
    ),
)

# Shared instances (created once per container lifetime)
job_runner = AsyncJobRunner()
session_manager = SessionManager(job_runner=job_runner)


# ---------------------------------------------------------------------------
# Health Endpoint (keepalive + monitoring)
# ---------------------------------------------------------------------------


@mcp.custom_route("/health", methods=["GET"])
async def health(request):
    """Health check endpoint for container liveness and keepalive pings."""
    from starlette.responses import JSONResponse

    active_jobs = [
        sid for sid in session_manager._sessions
        if job_runner.is_running(sid)
    ]
    return JSONResponse({
        "status": "healthy",
        "active_sessions": len(session_manager._sessions),
        "active_jobs": len(active_jobs),
        # Phases only, de-duplicated — no session ids on this unauthenticated route (F-2).
        "active_job_phases": sorted(
            {job_runner.get_running_phase(sid) for sid in active_jobs}
        ),
    })


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def chat(message: str, session_id: str) -> str:
    """Send a message to the DS Agent RAG optimization expert.

    DS Agent automatically optimizes RAG (Retrieval-Augmented Generation) chatbot
    configurations. Give it a document corpus (data_source: an S3 URI to PDF, DOCX,
    XLS/XLSX, CSV, TXT, or MD files) and a ground-truth Q&A set (ground_truth_dataset:
    an S3 URI to a JSONL file with at least 10 pairs). It searches combinations of
    chunking strategy (FIXED_SIZE, HIERARCHICAL, SEMANTIC, or NONE; there is no
    "recursive"), search type (SEMANTIC or HYBRID), retrieval depth k (1-50), embedding
    model (Amazon Titan Text Embeddings V2), and the generator model and prompt, scoring
    each on a held-out split and returning the best configuration with an auditable trace
    (there is no "leaderboard"; the full experiment trace is in /report). Timing: /init is
    ~12 min, then /optimize is 5-7h on Fargate; a full /run is ~6-8h. Example prompts you
    can type: "My documents are at s3://amzn-s3-demo-bucket/docs/ and ground truth at
    s3://amzn-s3-demo-bucket/qa.jsonl, optimize a RAG chatbot for them"; "What is the status
    of my run?"; "Show me the winning configuration and its score".
    Tunable via /config (e.g. "/config max_experiments=30 dspy_copro_breadth=6
    dspy_copro_depth=3"): score_target, max_experiments (1-100), and the DSPy COPRO size
    dspy_copro_breadth / dspy_copro_depth (each 1-19, product <= 19); these override the
    deployment defaults per session with no redeploy.
    Slash commands: /config, /init, /materialize, /optimize, /run, /report, /status,
    /metrics (cost, token counts, response time, circuit-breaker outcomes),
    /resume <id> (your own session only), /help; anything else is natural-language chat.
    Each chat thread is one isolated session; start a new chat to run another optimization.

    Args:
        message: Natural-language message or slash command.
        session_id: Caller-supplied session key. The connector should send a
            unique id per chat thread (see SECURITY.md).

    Returns:
        Agent response (natural language), or deterministic output for slash commands.
    """
    logger.info("chat() called: session=%s, msg_len=%d", session_id, len(message))

    try:
        ctx, orchestrator = session_manager.get_or_create(session_id)

        # Check if a long-running job is active for this session
        if job_runner.is_running(session_id):
            running_phase = job_runner.get_running_phase(session_id)
            # Only a refused phase command is a refusal; /status and plain chat are not.
            parsed = parse_message(message.strip())
            if parsed is not None and parsed.action in PHASE_COMMANDS:
                from ds_agent.tools.orchestrator_tools import record_refusal

                record_refusal(ctx, parsed.action, "job_already_running")
            return (
                f"A phase is already running for this session "
                f"(phase: {running_phase}). Use get_status() to check progress, "
                f"or wait for it to complete."
            )

        # A Fargate task that has stopped still owns the saved state until it is
        # released. Release it before this message's config or command is applied,
        # so the user's changes land on top of the task's results.
        # /status is left out: its own path releases the task and reports the failure,
        # which releasing here first would hide.
        parsed_message = parse_message(message.strip())
        is_status = parsed_message is not None and parsed_message.action == "status"
        if ctx.fargate_task_arn and not is_status:
            from ds_agent.session_store import release_if_stopped

            release_if_stopped(ctx)

        # --- Deterministic slash command dispatch ---
        # Bypass LLM for known commands to prevent hallucinated tool calls.
        # The LLM sometimes responds "Optimization started!" without actually
        # invoking the run_optimization tool.
        slash_response = _handle_slash_command(message.strip(), session_id, ctx)
        if slash_response is not None:
            # Persist state after direct dispatch. While a Fargate task is tracked it
            # owns the saved state, so this cached copy must not overwrite it.
            if not job_runner.is_running(session_id) and not ctx.fargate_task_arn:
                session_manager.save_session(session_id)
            return slash_response

        # --- Natural language path: LLM orchestrator ---
        response = orchestrator.run_command(message)

        # Persist state after conversational messages (config changes, etc.)
        # Skip if a background job or a Fargate task is running — it owns the state.
        if not job_runner.is_running(session_id) and not ctx.fargate_task_arn:
            session_manager.save_session(session_id)

        return response or "No response from agent."

    except Exception as e:
        logger.error("chat() failed: session=%s, error=%s", session_id, e, exc_info=True)
        return "An internal error occurred — please retry. If it persists, contact the operator."


# Slash-command actions that start a phase.
PHASE_COMMANDS = (
    "initialization",
    "materialization",
    "optimization",
    "full_pipeline",
    "reporting",
)


def _handle_slash_command(message: str, session_id: str, ctx) -> str | None:
    """Handle deterministic slash commands — bypass LLM for reliability.

    Returns a response string if the message was a slash command, or None
    to fall through to the LLM orchestrator.
    """
    import json as _json

    parsed = parse_message(message)
    if parsed is None:
        return None

    logger.info("Command dispatch: action=%s, session=%s", parsed.action, session_id)

    # Phase dispatch commands
    if parsed.action in ("initialization", "materialization", "optimization", "full_pipeline"):
        # One run per session: refuse a second optimization only when a run actually
        # completed — i.e. at least one non-failed experiment with a real score. A crash
        # that left only failed or unscored placeholder entries must NOT lock the session.
        # ctx is loaded here (get_or_create ran in chat()), so read experiment_history
        # directly — no status round-trip. A new run means a new chat.
        completed_run = any(
            not e.get("failed", False) and (e.get("validation_composite") or 0) > 0
            for e in (ctx.experiment_history or [])
        )
        if parsed.action in ("optimization", "full_pipeline") and completed_run:
            return (
                "This session already has a completed run. Start a new chat to run another "
                "optimization — each chat thread is one isolated session."
            )
        remaining = apply_inline_config(parsed.extra, ctx)
        return _dispatch_phase(parsed.action, session_id, ctx, remaining)
    elif parsed.action == "reporting":
        # /report passes extra directly as instructions (no inline config parsing)
        return _dispatch_phase("reporting", session_id, ctx, parsed.extra)
    elif parsed.action == "config":
        return _handle_config_command(parsed.extra, ctx)
    elif parsed.action == "status":
        status = session_manager.get_status_dict(session_id)
        if job_runner.is_running(session_id):
            from ds_agent.session_store import apply_run_verdict

            phase = job_runner.get_running_phase(session_id)
            apply_run_verdict(status, ctx.liveness_state(), phase)
            status["running_phase"] = phase
        return _json.dumps(status, indent=2)
    elif parsed.action == "metrics":
        return _handle_metrics_command(session_id, ctx)
    elif parsed.action == "help":
        return HELP_TEXT
    elif parsed.action == "resume":
        if not parsed.extra:
            return RESUME_USAGE
        return _resume_session(parsed.extra.strip(), session_id)

    return None


def _resume_session(target_session_id: str, current_session_id: str) -> str:
    """Resume your own previous session — reload its state into the current context."""
    import json as _json

    from ds_agent.constants import SESSION_ID_PATTERN

    # F-2: a caller may only resume their own session, and the id must be well-formed
    # (it becomes an S3 key prefix). Cross-session resume is the config-poisoning path.
    if not SESSION_ID_PATTERN.match(target_session_id):
        return RESUME_SESSION_NOT_FOUND.format(session_id=target_session_id)
    if target_session_id != current_session_id:
        return (
            "Resuming another session is disabled: you can only /resume your own prior "
            "session_id. See SECURITY.md for the session isolation model."
        )

    from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session

    bucket = get_s3_bucket()
    if not bucket:
        return NO_S3_BUCKET_SHORT

    try:
        session = get_boto3_session()
        s3_client = session.client("s3", config=get_boto3_client_config())

        # Verify target session exists
        try:
            state_resp = s3_client.get_object(
                Bucket=bucket, Key=f"sessions/{target_session_id}/pipeline_state.json"
            )
            state = _json.loads(state_resp["Body"].read().decode("utf-8"))
        except s3_client.exceptions.NoSuchKey:
            return RESUME_SESSION_NOT_FOUND.format(session_id=target_session_id)
        except Exception as e:
            return RESUME_LOAD_ERROR.format(session_id=target_session_id, error=e)

        # Get or create context for current session and load target's state
        ctx, orchestrator = session_manager.get_or_create(current_session_id)

        # Copy the target session's state into current context
        # This effectively "resumes" — the user keeps their current session_id
        # but gets all the pipeline state from the target
        ctx._apply_state_data(state, current_session_id)
        ctx.session_id = current_session_id  # Keep current session_id for new writes

        # Copy S3 data reference so new writes go to current session
        # but reads (experiment history, splits) still reference original paths.
        # The target's log replaces this session's, so it is not merged.
        ctx.save_state(merge_log=False)

        phases = list(state.get("phase_summaries", {}).keys())
        best = state.get("best_validation_composite", 0)
        exp_count = len(state.get("experiment_history", []))

        return RESUME_SUCCESS.format(
            session_id=target_session_id,
            phases=', '.join(phases) or 'none',
            exp_count=exp_count,
            best_score=best,
        )

    except Exception as e:
        logger.error("Resume failed: %s", e, exc_info=True)
        return "Could not resume the session — please retry. If it persists, contact the operator."


def _handle_metrics_command(session_id: str, ctx) -> str:
    """Return cost, token, response-time, circuit-breaker, and prompt metrics as JSON.

    Read-only aggregation of the observability ledger (cost + token counts), the
    run-timing durations (spec 11), the persisted circuit-breaker state (spec 9), and
    the resolved default system prompt (plus any adopted DSPy prompt). Safe before any
    phase has run: a missing source renders as an empty/zero section rather than raising.
    """
    import json as _json

    out: dict = {"session_id": session_id}

    obs = getattr(ctx, "observability", None)
    rollup = obs.rollup() if obs is not None else {}
    records = rollup.get("records", []) if isinstance(rollup, dict) else []
    summary = rollup.get("rollup", {}) if isinstance(rollup, dict) else {}

    # Cost — the same summary block /status surfaces (two exactness classes kept separate).
    out["cost"] = {
        key: summary[key]
        for key in (
            "exact_total_usd",
            "lower_bound_total_usd",
            "combined_total_usd",
            "judge_lower_bound_usd",
            "judge_share_of_combined",
            "by_role_usd",
            "by_phase_usd",
        )
        if key in summary
    }

    # Token counts — aggregated from records; the cost summary keeps tokens out of its totals.
    input_total = output_total = 0
    tokens_by_role: dict[str, dict[str, int]] = {}
    for rec in records:
        if rec.get("metric") is not None:
            continue  # scalar record (duration/count), not a token record
        in_tok = rec.get("input_tokens") or 0
        out_tok = rec.get("output_tokens") or 0
        if not (in_tok or out_tok):
            continue
        input_total += in_tok
        output_total += out_tok
        slot = tokens_by_role.setdefault(
            rec.get("role", "unknown"), {"input_tokens": 0, "output_tokens": 0}
        )
        slot["input_tokens"] += in_tok
        slot["output_tokens"] += out_tok
    out["tokens"] = {
        "input_tokens": input_total,
        "output_tokens": output_total,
        "total_tokens": input_total + output_total,
        "by_role": tokens_by_role,
        # The llm_judge_batch role carries input only; its output tokens are unmeasurable.
        "caveats": [METRICS_JUDGE_CAVEAT],
    }

    # Response time — spec 11 run-timing, computed on demand from the run log.
    try:
        from ds_agent.tools.results_tools import build_durations

        out["response_time"] = build_durations(
            getattr(ctx, "log", None) or [],
            getattr(ctx, "experiment_history", None) or [],
        )
    except Exception as exc:  # best-effort; never fail the command on a timing gap
        out["response_time"] = {"error": f"durations unavailable: {exc}"}

    # Circuit breaker — persisted state dict (spec 9), summarized.
    breaker = getattr(ctx, "circuit_breaker", None) or {}
    outcomes = breaker.get("outcomes", []) or []
    by_status: dict[str, int] = {}
    by_error_class: dict[str, int] = {}
    recent_failures: list[dict] = []
    for outcome in outcomes:
        status = outcome.get("status", "")
        by_status[status] = by_status.get(status, 0) + 1
        error_class = outcome.get("error_class") or ""
        if error_class:
            by_error_class[error_class] = by_error_class.get(error_class, 0) + 1
        if status == "failed":
            recent_failures.append(
                {
                    "stage": outcome.get("stage"),
                    "error_class": outcome.get("error_class"),
                    "error_message": (outcome.get("error_message") or "")[:300],
                    "attempts": outcome.get("attempts"),
                    "concurrency": outcome.get("concurrency"),
                }
            )
    out["circuit_breaker"] = {
        "tripped": breaker.get("tripped", False),
        "tripped_stage": breaker.get("tripped_stage"),
        "tripped_error_class": breaker.get("tripped_error_class"),
        "tripped_count": breaker.get("tripped_count"),
        "reason": breaker.get("reason"),
        "last_error_message": breaker.get("last_error_message"),
        "consecutive_counts": breaker.get("consecutive_counts"),
        "outcomes_summary": {
            "by_status": by_status,
            "by_error_class": by_error_class,
            "recent_failures": recent_failures[-5:],
        },
    }

    # Prompt — dereference the "default" label to the real text the baseline runs on, plus any
    # adopted DSPy prompt. The pipeline records the baseline prompt as the label "default" (the
    # actual body lives only in code), so without this a user cannot see what served the baseline.
    try:
        from shared.config import DEFAULT_PERSONA, DSConfig
        from shared.kb_rag import resolved_default_system_prompt

        try:
            persona = DSConfig().get_rag_config().get("persona", DEFAULT_PERSONA)
        except Exception:  # config unreadable; fall back to the baked-in persona
            persona = DEFAULT_PERSONA
        prompt_section: dict = {
            "default_system_prompt": resolved_default_system_prompt(persona)
        }
        history = getattr(ctx, "experiment_history", None) or []
        adopted = next(
            (
                e.get("prompt_template")
                for e in reversed(history)
                if e.get("prompt_template") and e.get("prompt_template") != "default"
            ),
            None,
        )
        if adopted:
            prompt_section["adopted_prompt"] = adopted
        out["prompt"] = prompt_section
    except Exception as exc:  # best-effort; never fail the command on a prompt gap
        out["prompt"] = {"error": f"prompt unavailable: {exc}"}

    return _json.dumps(out, indent=2, default=str)


def _handle_config_command(extra: str, ctx) -> str:
    """Handle /config key=value ... — deterministic config setting (no LLM)."""
    if not extra:
        return CONFIG_DISPLAY.format(
            data_source=ctx.data_source or '(not set)',
            ground_truth_dataset=ctx.ground_truth_dataset or '(not set)',
            score_target=ctx.score_target,
            max_experiments=ctx.max_experiments,
            dspy_copro_breadth=ctx.dspy_copro_breadth or '(default)',
            dspy_copro_depth=ctx.dspy_copro_depth or '(default)',
            task_description=ctx.task_description or '(not set)',
        )

    remaining = apply_inline_config(extra, ctx)
    if remaining:
        return CONFIG_UNRECOGNIZED_KEYS.format(remaining=remaining)

    return CONFIG_UPDATED.format(
        data_source=ctx.data_source or '(not set)',
        ground_truth_dataset=ctx.ground_truth_dataset or '(not set)',
        score_target=ctx.score_target,
        max_experiments=ctx.max_experiments,
        dspy_copro_breadth=ctx.dspy_copro_breadth or '(default)',
        dspy_copro_depth=ctx.dspy_copro_depth or '(default)',
    )


def _dispatch_phase(phase: str, session_id: str, ctx, extra_instructions: str) -> str:
    """Directly dispatch a pipeline phase via OrchestratorTools (no LLM).

    This is the deterministic path — guaranteed to call the tool, not hallucinate.
    """
    import json as _json
    import traceback as _tb

    from ds_agent.tools.orchestrator_tools import OrchestratorTools

    # Get the OrchestratorTools from session_manager's cached tools
    orch_tools = session_manager.get_orchestrator_tools(session_id)
    if orch_tools is None:
        logger.warning("No OrchestratorTools for session=%s — cannot dispatch directly", session_id)
        return "Error: Session not fully initialized. Please retry or start a new session."

    logger.info("Slash dispatch: phase=%s, session=%s", phase, session_id)

    try:
        if phase == "full_pipeline":
            # Async dispatch for full pipeline
            import os
            if os.getenv("DS_AGENT_MODE") == "mcp" and job_runner is not None:
                def _run_pipeline():
                    orch_tools._execute_full_pipeline_sync()

                started = job_runner.start(
                    session_id=session_id,
                    phase="full_pipeline",
                    target_fn=_run_pipeline,
                    ctx=ctx,
                )
                if started:
                    result = {"status": "started", "phase": "full_pipeline"}
                else:
                    from ds_agent.tools.orchestrator_tools import record_refusal

                    record_refusal(ctx, "full_pipeline", "job_already_running")
                    result = {"error": "A phase is already running. Use get_status() to check progress."}
            else:
                result = orch_tools._execute_full_pipeline_sync()
        else:
            result = orch_tools._run_and_record(phase, extra_instructions)

        logger.info("Slash dispatch result: phase=%s, result_keys=%s", phase, list(result.keys()) if isinstance(result, dict) else type(result))

        if isinstance(result, dict):
            if result.get("status") == "started":
                # Phase timing estimates for user visibility
                _PHASE_TIMINGS = {
                    "initialization": "~12 min",
                    "materialization": "~2-2.5 hours (KB build + baseline evaluation)",
                    "optimization": "~5-7 hours (30 experiments, ~30-60 min each)",
                    "full_pipeline": "~6-8 hours (initialization + optimization; then /report)",
                    "reporting": "~1-3 min",
                }
                timing = _PHASE_TIMINGS.get(phase, "")
                timing_line = f"\nExpected duration: {timing}" if timing else ""
                return (
                    f"✅ {phase.replace('_', ' ').title()} started in background."
                    f"{timing_line}\n"
                    f"Use get_status() to track progress."
                )
            elif "error" in result:
                return f"❌ {result['error']}"
            else:
                summary = result.get("summary", "")
                if summary:
                    return f"✅ {phase.replace('_', ' ').title()} completed.\n{summary}"
                return _json.dumps(result, indent=2, default=str)
        return str(result)

    except Exception as e:
        error_detail = _tb.format_exc()
        logger.error("Slash dispatch FAILED: phase=%s, session=%s, error=%s\n%s", phase, session_id, e, error_detail)
        return (
            "❌ Phase dispatch failed — please retry. If it persists, contact the "
            "operator (details are in the server logs)."
        )


@mcp.tool()
def get_status(session_id: str) -> str:
    """Get current pipeline status for a session.

    Returns structured progress: completed phases, experiment count,
    best score, running/idle status. Use this to poll during long-running
    optimization (2-5 hours).

    Args:
        session_id: The session to check.

    Returns:
        JSON-formatted status string.
    """
    logger.info("get_status() called: session=%s", session_id)

    try:
        # get_status_dict is the single place the status is decided: it holds the same
        # job_runner this module does, checks it first, and falls back to the persisted
        # heartbeat for phases running on another container or on Fargate. A second
        # overlay used to sit here and rewrite any status outside a four-name allowlist
        # to "idle", which is how a running phase could be reported as not running.
        status_data = session_manager.get_status_dict(session_id)

        return json.dumps(status_data, indent=2)

    except Exception as e:
        logger.error("get_status() failed: session=%s, error=%s", session_id, e)
        # Return a generic message to the caller; the detail is in the logs above.
        return json.dumps({
            "session_id": session_id,
            "status": "unknown",
            "error": "internal error retrieving status",
        })


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def _log_credential_diagnostics() -> None:
    """Log AWS credential source at startup for debugging expiry issues.

    AgentCore containers receive credentials via one of:
    1. ECS container credentials (AWS_CONTAINER_CREDENTIALS_RELATIVE_URI) — auto-refreshing
    2. IMDS/IMDSv2 (instance metadata) — auto-refreshing
    3. AWS_ROLE_ARN + AWS_ROLE_SESSION_NAME — one-shot STS AssumeRole (EXPIRES)
    4. Environment variables (AWS_ACCESS_KEY_ID) — static (EXPIRES)

    Cases 1-2 auto-refresh. Cases 3-4 expire after 1-12 hours and cause
    "Unable to locate credentials" errors in long-running jobs.
    """
    import boto3

    # Log which env vars are set (values redacted for security)
    cred_vars = {
        "AWS_ROLE_ARN": os.getenv("AWS_ROLE_ARN", "<not set>"),
        "AWS_ROLE_SESSION_NAME": os.getenv("AWS_ROLE_SESSION_NAME", "<not set>"),
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": os.getenv(
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "<not set>"
        ),
        "AWS_CONTAINER_CREDENTIALS_FULL_URI": os.getenv(
            "AWS_CONTAINER_CREDENTIALS_FULL_URI", "<not set>"
        ),
        "AWS_ACCESS_KEY_ID": "****" if os.getenv("AWS_ACCESS_KEY_ID") else "<not set>",
        "AWS_WEB_IDENTITY_TOKEN_FILE": os.getenv("AWS_WEB_IDENTITY_TOKEN_FILE", "<not set>"),
    }
    logger.info("=== AWS Credential Diagnostics ===")
    for k, v in cred_vars.items():
        logger.info("  %s = %s", k, v)

    # Determine effective credential source
    try:
        session = boto3.Session()
        credentials = session.get_credentials()
        if credentials:
            resolved = credentials.get_frozen_credentials()
            # The method attribute tells us where creds came from
            cred_method = getattr(credentials, "method", "unknown")
            logger.info("  Credential method: %s", cred_method)
            logger.info(
                "  Access key prefix: %s****",
                resolved.access_key[:4] if resolved.access_key else "None",
            )
            logger.info("  Token present: %s", bool(resolved.token))
        else:
            logger.warning("  No credentials resolved!")
    except Exception as e:
        logger.warning("  Credential probe failed: %s", e)

    # Determine if credentials will auto-refresh
    if os.getenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") or os.getenv(
        "AWS_CONTAINER_CREDENTIALS_FULL_URI"
    ):
        logger.info("  ✓ Container credential provider detected — auto-refreshing")
    elif os.getenv("AWS_ROLE_ARN") and os.getenv("AWS_ROLE_SESSION_NAME"):
        logger.warning(
            "  ⚠ AWS_ROLE_ARN + AWS_ROLE_SESSION_NAME set — get_boto3_session() "
            "will do a ONE-SHOT AssumeRole. Credentials WILL EXPIRE after ~1h. "
            "Long-running jobs must refresh."
        )
    elif os.getenv("AWS_ACCESS_KEY_ID"):
        logger.warning(
            "  ⚠ Static AWS_ACCESS_KEY_ID detected — credentials will expire if temporary"
        )
    else:
        logger.info("  Credential source: default boto3 chain (IMDS/profile/etc)")

    logger.info("=== End Credential Diagnostics ===")


def main():
    """Start the MCP server."""
    host = os.getenv("MCP_HOST", "0.0.0.0")  # nosec B104 - AgentCore container requires bind-all; override via MCP_HOST
    port = int(os.getenv("MCP_PORT", "8000"))

    # Log credential source BEFORE serving requests — critical for debugging
    # "Unable to locate credentials" errors in long-running optimization jobs
    _log_credential_diagnostics()

    logger.info("Starting DS Agent MCP Server on %s:%d", host, port)
    # stateless_http and json_response are set via environment variables:
    #   FASTMCP_STATELESS_HTTP=true (required by AgentCore)
    #   FASTMCP_JSON_RESPONSE=true (required by Gateway tool discovery)
    # These are injected by Terraform in agentcore.tf environment_variables block.
    mcp.run(transport="streamable-http", host=host, port=port)


if __name__ == "__main__":
    main()
