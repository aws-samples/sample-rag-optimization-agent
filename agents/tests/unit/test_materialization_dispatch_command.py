"""The command line _dispatch_optimization builds for the materialization subprocess.

Nothing covered this construction before, which is how a dead reuse branch survived: the code
read a ``kb_id`` key out of ``ctx.split_results``, but the only producer of that dict
(InitializationOrchestrator._data_splitting_node) never writes one, and the branch sat inside
``if not ctx.initial_kb_id``, so both operands of its ``or`` were always falsy. These tests pin
what the command must and must not carry, and that the subprocess result lands on the Context.
"""

import json

import pytest

from ds_agent.context import Context, S3Paths
from ds_agent.tools.orchestrator_tools import OrchestratorTools


class FakeCompleted:
    """Stands in for subprocess.CompletedProcess."""

    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.returncode = returncode


MATERIALIZATION_OUTPUT = {
    "kb_id": "NEWKB00001",
    "evaluation_scores": {"validation_composite": 0.86},
    "optimized_prompt": "",
    "experiment_config": {"generator_model": "claude-sonnet-v4.5"},
}


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    """An OrchestratorTools whose materialization subprocess is faked, recording the command."""
    ctx = Context(
        data_source="s3://amzn-s3-demo-bucket/d",
        ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
        project_dir=str(tmp_path),
        session_id="test-session",
        s3_paths=S3Paths(bucket="amzn-s3-demo-bucket", session_id="test-session"),
        # What _data_splitting_node actually returns: no kb_id anywhere in it.
        split_results={
            "train_qa_path": "s3://amzn-s3-demo-bucket/train.jsonl",
            "val_qa_path": "s3://amzn-s3-demo-bucket/val.jsonl",
            "test_qa_path": "s3://amzn-s3-demo-bucket/test.jsonl",
            "train_count": 100,
        },
        experiment_config={"generator_model": "claude-sonnet-v4.5"},
    )

    recorded = {}

    def fake_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded["kwargs"] = kwargs
        return FakeCompleted(json.dumps(MATERIALIZATION_OUTPUT))

    monkeypatch.setattr("subprocess.run", fake_run)
    # Stop the run short of Phase 3, which is a separate dispatch.
    monkeypatch.delenv("DS_OPTIMIZE_CLUSTER", raising=False)

    factory = type("Factory", (), {"ctx": ctx})()
    tools = OrchestratorTools(factory=factory)
    return tools, ctx, recorded


def _run(dispatch):
    """Drive the materialization half, swallowing the Phase 3 failure that follows it."""
    tools, ctx, recorded = dispatch
    try:
        tools._dispatch_optimization(extra_instructions="")
    except Exception:
        # Phase 3 needs a real factory and orchestrator; materialization has already run.
        pass
    return recorded


class TestIngestionIsNotSkipped:
    """This branch runs only when no KB exists, so there is nothing to reuse."""

    def test_the_command_does_not_skip_ingestion(self, dispatch):
        cmd = _run(dispatch)["cmd"]
        assert "--skip-ingestion" not in cmd
        assert "--kb-id" not in cmd

    def test_split_results_carries_no_kb_id_to_read(self, dispatch):
        """The premise of the removed branch. If a producer starts writing one, revisit it."""
        _tools, ctx, _recorded = dispatch
        assert "kb_id" not in ctx.split_results


class TestTheCommandShape:
    """The subprocess is the only way Phase 2 runs, so its arguments are a contract."""

    def test_it_invokes_run_single_experiment(self, dispatch):
        cmd = _run(dispatch)["cmd"]
        assert cmd[1:3] == ["-m", "shared.run_single_experiment"]

    def test_it_passes_the_session_and_iteration(self, dispatch):
        cmd = _run(dispatch)["cmd"]
        assert cmd[cmd.index("--session-id") + 1] == "test-session"
        assert cmd[cmd.index("--iteration") + 1] == "0"

    def test_it_passes_both_temp_files(self, dispatch):
        cmd = _run(dispatch)["cmd"]
        assert cmd[cmd.index("--config-file") + 1].endswith(".json")
        assert cmd[cmd.index("--split-results-file") + 1].endswith(".json")

    def test_stdout_is_captured_because_the_result_is_parsed_from_it(self, dispatch):
        assert _run(dispatch)["kwargs"]["stdout"] is not None


class TestTheResultLandsOnTheContext:
    """Downstream phases read these fields, not the subprocess output."""

    def test_the_kb_id_is_recorded(self, dispatch):
        _tools, ctx, _recorded = dispatch
        _run(dispatch)
        assert ctx.initial_kb_id == "NEWKB00001"

    def test_the_scores_are_recorded(self, dispatch):
        _tools, ctx, _recorded = dispatch
        _run(dispatch)
        assert ctx.initial_evaluation_scores == {"validation_composite": 0.86}


class TestItRefusesWithoutAConfig:
    def test_missing_experiment_config_is_an_error_not_a_crash(self, dispatch):
        tools, ctx, _recorded = dispatch
        ctx.experiment_config = None
        assert "error" in tools._dispatch_optimization(extra_instructions="")
