"""experiment_naming.py - One name per experiment across every trace file."""

MATERIALIZATION_PHASE = "materialization"


def experiment_id(iteration: int) -> str:
    """Return the experiment's one name, counted from 1: iteration 0 is exp-001."""
    return f"exp-{iteration + 1:03d}"


def experiment_folder(session_id: str, name: str) -> str:
    """Return the S3 prefix for one experiment's or step's saved files.

    Args:
        session_id: The run's session id.
        name: The Experiment_Id (exp-NNN) or step key (for example dspy_trigger_1).

    Returns:
        The S3 prefix, for example sessions/{session_id}/experiments/exp-001.
    """
    return f"sessions/{session_id}/experiments/{name}"


def judge_folder(session_id: str, name: str) -> str:
    """Return the S3 prefix for one experiment's or step's judge inputs and outputs.

    Args:
        session_id: The run's session id.
        name: The Experiment_Id (exp-NNN) or step key (for example dspy_trigger_1).

    Returns:
        The S3 prefix, for example sessions/{session_id}/evaluations/exp-001.
    """
    return f"sessions/{session_id}/evaluations/{name}"


def legacy_experiment_folder(session_id: str, iteration: int) -> str:
    """Return the folder that pre-rename sessions used (counted from 0).

    Args:
        session_id: The run's session id.
        iteration: The 0-based iteration index the older naming scheme used.

    Returns:
        The legacy S3 prefix, for example sessions/{session_id}/experiments/exp-0.
    """
    return f"sessions/{session_id}/experiments/exp-{iteration}"
