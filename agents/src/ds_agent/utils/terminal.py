"""Terminal utilities — ANSI colors, banner, and help text for ds-chat.

Provides:
- Color class with ANSI escape constants
- Helper functions for colored text (bold, green, yellow, red, cyan, dim)
- banner() — the DS Agent welcome banner
- help_text() — slash command help reference
"""

from __future__ import annotations


class Color:
    """ANSI color escape codes for terminal output."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    CYAN = "\033[36m"
    GRAY = "\033[90m"


def bold(text: str) -> str:
    """Wrap text in bold ANSI escape."""
    return f"{Color.BOLD}{text}{Color.RESET}"


def green(text: str) -> str:
    """Wrap text in green ANSI escape."""
    return f"{Color.GREEN}{text}{Color.RESET}"


def yellow(text: str) -> str:
    """Wrap text in yellow ANSI escape."""
    return f"{Color.YELLOW}{text}{Color.RESET}"


def red(text: str) -> str:
    """Wrap text in red ANSI escape."""
    return f"{Color.RED}{text}{Color.RESET}"


def cyan(text: str) -> str:
    """Wrap text in cyan ANSI escape."""
    return f"{Color.CYAN}{text}{Color.RESET}"


def blue(text: str) -> str:
    """Wrap text in blue ANSI escape."""
    return f"{Color.BLUE}{text}{Color.RESET}"


def dim(text: str) -> str:
    """Wrap text in dim ANSI escape."""
    return f"{Color.DIM}{text}{Color.RESET}"


def banner() -> str:
    """DS Agent welcome banner for interactive chat mode.

    Returns:
        Multi-line banner string with ANSI colors.
    """
    return (
        f"\n{Color.BOLD}{Color.CYAN}"
        "╔══════════════════════════════════════════╗\n"
        "║         DS Agent — RAG Optimizer         ║\n"
        "╚══════════════════════════════════════════╝"
        f"{Color.RESET}\n\n"
        f"  {Color.DIM}Type a message or use /help for commands.{Color.RESET}\n"
    )


def help_text() -> str:
    """Slash command help text for ds-chat.

    Returns:
        Formatted help string listing available commands.
    """
    return (
        f"\n{Color.BOLD}Available Commands:{Color.RESET}\n"
        f"  {Color.CYAN}/optimize{Color.RESET}      "
        "Run full pipeline (init → materialize → optimize → report)\n"
        f"  {Color.CYAN}/init{Color.RESET}          "
        "Explore data, recommend splits, suggest hyperparameters\n"
        f"  {Color.CYAN}/materialize{Color.RESET}   "
        "Run a single experiment (e.g., /materialize try chunk_size 768 with HYBRID)\n"
        f"  {Color.CYAN}/search{Color.RESET}        "
        "Run agentic hyperparameter optimization\n"
        f"  {Color.CYAN}/report{Color.RESET}        "
        "Generate final report\n"
        f"\n{Color.BOLD}Status & Config:{Color.RESET}\n"
        f"  {Color.CYAN}/status{Color.RESET}        "
        "Show pipeline status and completed phases\n"
        f"  {Color.CYAN}/history{Color.RESET}       "
        "Show experiment history with scores\n"
        f"  {Color.CYAN}/config{Color.RESET}        "
        "Show current configuration\n"
        f"  {Color.CYAN}/set KEY VAL{Color.RESET}   "
        "Set a configuration parameter\n"
        f"\n{Color.BOLD}Session:{Color.RESET}\n"
        f"  {Color.CYAN}/cancel{Color.RESET}        "
        "Cancel currently running phase\n"
        f"  {Color.CYAN}/reset{Color.RESET}         "
        "Reset pipeline state (keeps config)\n"
        f"  {Color.CYAN}/help{Color.RESET}          "
        "Show this help message\n"
        f"  {Color.CYAN}/quit{Color.RESET}          "
        "Exit ds-chat\n"
    )
