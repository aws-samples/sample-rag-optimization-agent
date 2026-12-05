"""ds-chat — Interactive REPL transport for the DS Agent.

Provides a multi-turn conversational interface with slash commands,
real-time streaming, and Ctrl+C cancellation support.
"""

from __future__ import annotations

import signal
import sys
import threading

from ds_agent.agents.orchestrator import RAGOrchestratorAgent
from ds_agent.config.params import CLIParams
from ds_agent.utils.aws import get_logger
from ds_agent.utils.status_renderer import render_status
from ds_agent.utils.terminal import banner, help_text

logger = get_logger(__name__)

# Slash command -> internal phase mapping
_SLASH_COMMANDS = {
    "/optimize": "run_full_pipeline",
    "/init": "run_initialization",
    "/materialize": "run_materialization",
    "/search": "run_optimization",
    "/report": "run_reporting",
    "/status": "status",
    "/help": "help",
    "/quit": "quit",
    "/exit": "quit",
}


def main():
    """Entry point for ds-chat CLI."""
    import os
    from pathlib import Path

    # Load .env from the package directory (replicates ECS container env vars)
    env_file = Path(__file__).parent.parent.parent / ".env"
    if not env_file.exists():
        # Also check CWD
        env_file = Path.cwd() / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                # Strip 'export ' prefix if present
                if line.startswith("export "):
                    line = line[7:]
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())

    parser = CLIParams.arg_parser(prog="ds-chat")
    args = parser.parse_args()
    params = CLIParams.from_args(args)

    ctx, factory = params.build_context_and_factory()

    # Enable streaming so user sees LLM tokens in real-time
    factory.response_callback = "default"

    # Create orchestrator with streaming callback
    orchestrator, _ = factory.orchestrator()

    # Print banner and help
    print(banner())
    if ctx.has_valid_configuration():
        print(f"  Session: {ctx.session_id}")
        print(f"  Data source: {ctx.data_source}")
        print(f"  Config: ready\n")
    else:
        print("  Configuration incomplete — I'll guide you through setup.\n")
    print(help_text())

    # Cancellation state
    _cancel_count = [0]
    _active_thread: list[threading.Thread | None] = [None]

    def _signal_handler(signum, frame):
        _cancel_count[0] += 1
        if _cancel_count[0] >= 2:
            print("\n\nExiting.")
            sys.exit(0)
        # First Ctrl+C: cancel the active agent
        print("\n[Cancelling... press Ctrl+C again to exit]")
        if hasattr(orchestrator, '_agent') and orchestrator._agent:
            orchestrator._agent.cancel()

    signal.signal(signal.SIGINT, _signal_handler)

    # REPL loop
    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        _cancel_count[0] = 0  # Reset cancel counter

        # Handle slash commands
        cmd_lower = user_input.split()[0].lower() if user_input.startswith("/") else ""
        if cmd_lower in _SLASH_COMMANDS:
            action = _SLASH_COMMANDS[cmd_lower]
            if action == "quit":
                print("Goodbye.")
                break
            elif action == "help":
                print(help_text())
                continue
            elif action == "status":
                print(render_status(ctx))
                continue
            # Phase commands pass through to orchestrator
            # Append any text after the slash command as extra instructions
            extra = user_input[len(cmd_lower):].strip()
            command = f"/{action}" if not extra else f"/{action} {extra}"
        else:
            command = user_input

        # Run command through orchestrator
        try:
            response = orchestrator.run_command(command)
            if response:
                print(f"\n{response}")
            # Show status after phase completions
            if cmd_lower in ("/init", "/optimize", "/search", "/materialize", "/report"):
                print(f"\n{render_status(ctx)}")
        except Exception as e:
            logger.error("Error: %s", e)
            print(f"\n[Error] {e}")

    # Cleanup
    factory.shutdown()
    ctx.save_state()


if __name__ == "__main__":
    main()
