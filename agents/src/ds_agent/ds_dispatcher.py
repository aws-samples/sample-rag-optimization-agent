"""ds — One-shot CLI dispatcher for the DS Agent.

Executes a single command non-interactively and prints results to stdout.
No streaming output (callback_handler=None). Used in CI/batch pipelines.
"""

from __future__ import annotations

import json
import sys

from ds_agent.config.params import CLIParams
from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)


def main():
    """Entry point for ds CLI dispatcher."""
    import os
    from pathlib import Path

    # Pin CWD to agents/ so relative paths resolve the same however the CLI was invoked. Config
    # lookup no longer depends on this: both loaders derive config.json from their own __file__.
    agents_dir = Path(__file__).resolve().parent.parent.parent
    os.chdir(agents_dir)

    parser = CLIParams.arg_parser(prog="ds")
    parser.add_argument(
        "command",
        nargs="?",
        default="/optimize",
        help="Command to execute (default: /optimize). Examples: /init, /optimize, /report, /status",
    )
    args = parser.parse_args()
    params = CLIParams.from_args(args)

    # Validate required args for non-interactive mode
    if not params.data_source or not params.ground_truth_dataset:
        print(
            "Error: --data-source and --ground-truth are required for ds dispatcher.",
            file=sys.stderr,
        )
        sys.exit(1)

    ctx, factory = params.build_context_and_factory()

    # Create orchestrator without streaming (batch mode)
    factory.response_callback = None  # Suppress streaming
    orchestrator, _ = factory.orchestrator()

    command = args.command

    try:
        response = orchestrator.run_command(command)
        # Output result as JSON if possible, else plain text
        try:
            parsed = json.loads(response)
            print(json.dumps(parsed, indent=2, default=str))
        except (json.JSONDecodeError, TypeError):
            print(response)
    except Exception as e:
        logger.error("Command failed: %s", e)
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        sys.exit(1)
    finally:
        factory.shutdown()
        ctx.save_state()


if __name__ == "__main__":
    main()
