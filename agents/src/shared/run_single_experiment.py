"""run_single_experiment.py - Subprocess entry point for isolated experiment execution.

Invoked by OptimizationOrchestrator._run_experiment_subprocess() in a child process.
ALL logging goes to stderr. stdout is reserved for JSON result output only.

Credential diagnostics run BEFORE any third-party import, because importing
ds_agent.utils.aws calls logging.basicConfig(force=True) and drops handlers
installed before it. Results are written to a sidecar file (<config-file>.diag)
that the parent reads after subprocess exit.
"""

import json
import os
import sys
import time


# ── Credential diagnostics — runs BEFORE any third-party import ────────────
# Write to a sidecar file so diagnostics survive regardless of what later imports
# do to logging handlers. Also print to stderr as backup.
def _run_credential_diagnostics() -> str:
    """Probe IMDS and boto3 credentials. Returns diagnostic text."""
    lines: list = []
    lines.append(f"=== Subprocess Credential Diagnostics (PID {os.getpid()}) ===")
    lines.append(f"Timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")

    # 1. Environment variables
    cred_keys = [
        "AWS_ROLE_ARN",
        "AWS_ROLE_SESSION_NAME",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_ACCESS_KEY_ID",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_REGION",
    ]
    lines.append("-- Credential Env Vars --")
    for k in cred_keys:
        v = os.environ.get(k)
        if k == "AWS_ACCESS_KEY_ID" and v:
            lines.append(f"  {k} = {v[:4]}****")
        else:
            lines.append(f"  {k} = {v if v else '<not set>'}")

    # 2. IMDS probe (stdlib only — no boto3 dependency)
    lines.append("-- IMDS Probe --")
    try:
        import urllib.request

        token_req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        # nosec B310 - fixed link-local IMDS address; stdlib-only credential
        # diagnostic (deliberately no boto3 dependency), not attacker-controlled.
        token = urllib.request.urlopen(token_req, timeout=2).read().decode()  # nosec B310
        cred_req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            headers={"X-aws-ec2-metadata-token": token},
        )
        role_name = urllib.request.urlopen(cred_req, timeout=2).read().decode().strip()  # nosec B310
        lines.append(f"  IMDS: OK — role={role_name}, token_len={len(token)}")
    except Exception as imds_err:
        lines.append(f"  IMDS: FAILED — {imds_err}")

    # 3. boto3 probe (import boto3 here, before anything reconfigures logging)
    lines.append("-- boto3 Probe --")
    try:
        import boto3

        sess = boto3.Session()
        creds = sess.get_credentials()
        if creds:
            frozen = creds.get_frozen_credentials()
            method = getattr(creds, "method", "unknown")
            key_prefix = frozen.access_key[:4] if frozen.access_key else "None"
            lines.append(f"  boto3: OK — method={method}, key_prefix={key_prefix}****")
        else:
            lines.append("  boto3: FAILED — no credentials resolved")
    except Exception as boto_err:
        lines.append(f"  boto3: FAILED — {boto_err}")

    lines.append("=== End Subprocess Credential Diagnostics ===")
    return "\n".join(lines)


# Run diagnostics IMMEDIATELY — before any logging configuration or third-party imports
_DIAG_TEXT = _run_credential_diagnostics()
# Print to stderr as primary output (before any import can reconfigure handlers)
print(_DIAG_TEXT, file=sys.stderr, flush=True)

# Write to sidecar file if --config-file is in argv (parent reads <config-file>.diag)
_diag_file_written = False
for _i, _arg in enumerate(sys.argv):
    if _arg == "--config-file" and _i + 1 < len(sys.argv):
        _diag_path = sys.argv[_i + 1] + ".diag"
        try:
            with open(_diag_path, "w", encoding="utf-8") as _df:
                _df.write(_DIAG_TEXT)
            _diag_file_written = True
        except OSError:
            pass  # Non-fatal — stderr output is the primary channel
        break


# NOW configure logging. The diagnostics above already ran, because
# ds_agent.utils.aws calls basicConfig(force=True) at import and would drop the
# handler this line installs.
import logging

logging.basicConfig(
    stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
)

# Session caching lives in ds_agent.utils.aws.get_boto3_session, which every module
# under ds_agent and shared resolves through. What stood here was a second cache plus
# monkeypatches onto legacy_common and eight legacy_core modules, needed only while
# legacy chains ran the Q&A: twenty workers each built their own Session and exhausted
# IMDS. The migrated chain has no legacy in its path, so the patches have nothing left
# to patch and the local cache duplicated the canonical one, minus its profile and region
# handling.


def main() -> None:
    """Run a single experiment in an isolated subprocess."""
    import argparse

    from shared.circuit_breaker import classify_exception
    from shared.config import DSConfig
    from shared.materialization_orchestrator import MaterializationOrchestrator
    from shared.models import ExperimentConfig

    parser = argparse.ArgumentParser(description="Run single experiment subprocess")
    parser.add_argument(
        "--config-file", required=True, help="Path to experiment config JSON file"
    )
    parser.add_argument(
        "--split-results-file", required=True, help="Path to split_results JSON file"
    )
    parser.add_argument("--session-id", required=True, help="Session identifier")
    parser.add_argument(
        "--iteration", required=True, type=int, help="Experiment iteration number"
    )
    parser.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Skip KB ingestion (reuse existing)",
    )
    parser.add_argument("--kb-id", default=None, help="Pre-existing KB ID to reuse")
    args = parser.parse_args()

    orchestrator = None  # may be unset if the failure is before it is built
    try:
        # Load config and split_results from temp files
        with open(args.config_file, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        with open(args.split_results_file, "r", encoding="utf-8") as f:
            split_results = json.load(f)

        # Debug: confirm skip_ingestion is parsed
        print(
            f"DEBUG subprocess: skip_ingestion={args.skip_ingestion}, kb_id={args.kb_id}",
            file=sys.stderr,
        )

        experiment_config = ExperimentConfig(**config_data)
        ds_config = DSConfig()

        # Observability shard for this experiment. The subprocess has ctx=None, so it
        # writes its own shard that the parent merges on return. The parent finds that
        # shard by experiment id, so eid must reconstruct the exact id the parent uses:
        # "exp-001", "exp-002", ... = (iteration + 1) zero-padded to 3 digits. The two
        # sides share no memory, so a mismatch would silently lose this run's tokens/cost.
        from shared.experiment_naming import experiment_id
        from shared.observability import build_observability

        eid = experiment_id(args.iteration)
        observability = build_observability(
            args.session_id,
            enabled=ds_config.metrics_enabled,
            bucket=os.environ.get("DS_S3_BUCKET", ""),
            prefix=ds_config.metrics_s3_prefix,
            experiment_id=eid,
        )

        orchestrator = MaterializationOrchestrator(
            config=ds_config,
            session_id=args.session_id,
            factory=None,
            ctx=None,
            observability=observability,
            experiment_id=eid,
        )

        result = orchestrator.run(
            experiment_config=experiment_config,
            split_results=split_results,
            phase_key=eid,
            run_dspy=False,
            skip_ingestion=args.skip_ingestion,
            kb_id=args.kb_id,
        )

        # Write this experiment's shard before exiting so the parent can merge it.
        observability.checkpoint()

        # Print result JSON to stdout (only output on stdout)
        print(json.dumps(result, default=str))

    except Exception as exc:
        # On failure, print error JSON to stdout and exit 1. The parent reads error_class
        # and replays stage_outcomes into the circuit breaker.
        error_result = {
            "status": "failed",
            "error": str(exc)[:1000],
            "error_class": classify_exception(exc).value,
            "stage_outcomes": getattr(orchestrator, "stage_outcomes", []),
        }
        print(json.dumps(error_result))
        sys.exit(1)


if __name__ == "__main__":
    main()
