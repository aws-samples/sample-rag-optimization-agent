"""Unit tests for ds_agent.tools.orchestrator_tools — dispatch, config, and tool closures."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ds_agent.context import Context
from ds_agent.tools.orchestrator_tools import OrchestratorTools


def _make_tools_with_ctx(**ctx_kwargs) -> tuple:
    """Create OrchestratorTools + Context with mock factory."""
    defaults = {
        "data_source": "s3://amzn-s3-demo-bucket/data/",
        "ground_truth_dataset": "s3://amzn-s3-demo-bucket/qa.jsonl",
        "score_target": 0.85,
    }
    defaults.update(ctx_kwargs)

    with tempfile.TemporaryDirectory() as tmpdir:
        defaults.setdefault("project_dir", tmpdir)
        ctx = Context(**defaults)
        factory = MagicMock()
        factory.ctx = ctx
        tools = OrchestratorTools(factory=factory)
        # Return tmpdir to keep it alive if caller needs it
        return tools, ctx, factory, tmpdir


class TestRunAndRecordGates:
    """Test _run_and_record validation gates."""

    def test_rejects_incomplete_config(self):
        """No data_source → error returned."""
        ctx = Context(data_source="", ground_truth_dataset="")
        factory = MagicMock()
        factory.ctx = ctx
        tools = OrchestratorTools(factory=factory)

        result = tools._run_and_record("initialization")
        assert "error" in result
        assert "Configuration incomplete" in result["error"]

    def test_rejects_missing_predecessor(self):
        """Optimization without experiment_config → error returned."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
                split_results={"train_qa_path": "s3://amzn-s3-demo-b/train.jsonl"},
                experiment_config=None,  # no config from initialization
                initial_kb_id="",  # no KB yet
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            result = tools._run_and_record("optimization")
            assert "error" in result
            assert "/init" in result["error"]

    def test_calls_invalidate_downstream(self):
        """Re-running initialization should clear downstream state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
                phase_summaries={"initialization": "done", "optimization": "done"},
                experiment_history=[{"id": "exp-001"}],
                best_validation_composite=0.75,
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            # Mock the dispatch to avoid real execution
            with patch.object(tools, "_dispatch_initialization", return_value={"summary": "ok"}):
                tools._run_and_record("initialization")

            # Downstream state should be cleared
            assert "optimization" not in ctx.phase_summaries
            assert ctx.experiment_history == []
            assert ctx.best_validation_composite == 0.0

    def test_logs_phase_start_and_complete(self):
        """Audit log records phase_start and phase_complete."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            with patch.object(tools, "_dispatch_initialization", return_value={"summary": "ok"}):
                tools._run_and_record("initialization")

            actions = [entry["action"] for entry in ctx.log]
            assert "phase_start" in actions
            assert "phase_complete" in actions

    def test_calls_save_state_on_success(self):
        """save_state() called after successful dispatch."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            with patch.object(tools, "_dispatch_initialization", return_value={"summary": "ok"}):
                tools._run_and_record("initialization")

            # save_state writes to project_dir/pipeline_state.json
            state_file = Path(tmpdir) / "pipeline_state.json"
            assert state_file.exists()

    def test_error_in_dispatch_is_captured(self):
        """Exception during dispatch is caught and returned as error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            with patch.object(tools, "_dispatch_initialization", side_effect=RuntimeError("Boom")):
                result = tools._run_and_record("initialization")

            assert "error" in result
            assert "Boom" in result["error"]

    def test_unknown_phase_returns_error(self):
        """Unknown phase name → error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            result = tools._run_and_record("nonexistent_phase")
            assert "error" in result
            assert "Unknown phase" in result["error"]


class TestSetConfigurationTool:
    """Test the set_configuration @tool closure."""

    def test_set_data_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            set_config = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "set_configuration":
                    set_config = t
                    break

            result = json.loads(set_config(key="data_source", value="s3://amzn-s3-demo-bucket-updated/data/"))
            assert result["set"] == "data_source"
            assert ctx.data_source == "s3://amzn-s3-demo-bucket-updated/data/"

    def test_set_data_source_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            set_config = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "set_configuration":
                    set_config = t
                    break

            result = json.loads(set_config(key="data_source", value="/local/path"))
            assert "error" in result
            assert "s3://" in result["error"]

    def test_set_score_target(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            set_config = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "set_configuration":
                    set_config = t
                    break

            set_config(key="score_target", value="0.92")
            assert ctx.score_target == 0.92

    def test_set_max_experiments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            set_config = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "set_configuration":
                    set_config = t
                    break

            set_config(key="max_experiments", value="50")
            assert ctx.max_experiments == 50

    def test_set_task_description(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            set_config = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "set_configuration":
                    set_config = t
                    break

            set_config(key="task_description", value="Financial Q&A RAG")
            assert ctx.task_description == "Financial Q&A RAG"

    def test_set_user_instructions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            set_config = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "set_configuration":
                    set_config = t
                    break

            result = json.loads(set_config(key="user_instructions.optimization", value="Prefer FIXED_SIZE"))
            assert result["set"] == "user_instructions.optimization"
            filepath = Path(tmpdir) / "user_instructions.md"
            assert filepath.exists()
            content = filepath.read_text()
            assert "Prefer FIXED_SIZE" in content

    def test_unknown_key_returns_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            set_config = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "set_configuration":
                    set_config = t
                    break

            result = json.loads(set_config(key="invalid_key", value="anything"))
            assert "error" in result


class TestGetPipelineStatusTool:
    """Test the get_pipeline_status @tool closure."""

    def test_returns_correct_structure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
                phase_summaries={"initialization": "Split done"},
                best_validation_composite=0.78,
                score_target=0.85,
                experiment_history=[{"id": "exp-001"}],
                winning_kb_id="kb-123",
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            get_status = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "get_pipeline_status":
                    get_status = t
                    break

            result = json.loads(get_status())
            assert result["configured"] is True
            assert "initialization" in result["completed_phases"]
            assert result["best_validation_composite"] == 0.78
            assert result["score_target"] == 0.85
            assert result["experiments_run"] == 1
            assert result["winning_kb_id"] == "kb-123"


class TestGetExperimentHistoryTool:
    """Test the get_experiment_history @tool closure."""

    def test_returns_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
                experiment_history=[
                    {"experiment_id": "exp-001", "validation_composite": 0.65, "config": {"k": 5}, "kb_id": "kb-1", "failed": False, "agent_rationale": "Initial exploration"},
                    {"experiment_id": "exp-002", "validation_composite": 0.72, "config": {"k": 10}, "kb_id": "kb-2", "failed": False, "agent_rationale": "Increase k"},
                ],
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            get_history = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "get_experiment_history":
                    get_history = t
                    break

            result = json.loads(get_history())
            assert len(result) == 2
            assert result[0]["experiment_id"] == "exp-001"
            assert result[1]["validation_composite"] == 0.72


class TestReadArtifactTool:
    """Test the read_artifact @tool closure."""

    def test_reads_local_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a local artifact
            artifact_path = Path(tmpdir) / "result.json"
            artifact_path.write_text('{"score": 0.85}')

            ctx = Context(data_source="s3://amzn-s3-demo-b/d", ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl", project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            read_artifact = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "read_artifact":
                    read_artifact = t
                    break

            result = read_artifact(uri=str(artifact_path))
            assert "0.85" in result

    def test_reads_s3_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(data_source="s3://amzn-s3-demo-b/d", ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl", project_dir=tmpdir)
            ctx.session_id = "sid123"
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            read_artifact = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "read_artifact":
                    read_artifact = t
                    break

            # Mock the S3 call inside read_artifact (imports are inside the function)
            with patch("ds_agent.utils.aws.get_boto3_session") as mock_session, \
                 patch("ds_agent.utils.aws.get_boto3_client_config") as mock_cfg, \
                 patch("ds_agent.constants.get_s3_bucket", return_value="amzn-s3-demo-bucket"):
                mock_s3 = MagicMock()
                mock_session.return_value.client.return_value = mock_s3
                from io import BytesIO
                mock_s3.get_object.return_value = {"Body": BytesIO(b'{"data": "from_s3"}')}
                mock_cfg.return_value = MagicMock()

                # R-1: a key under the caller's own session prefix in the configured bucket is allowed.
                result = read_artifact(uri="s3://amzn-s3-demo-bucket/sessions/sid123/artifacts/result.json")
                assert "from_s3" in result

                # R-1: a key outside the caller's session prefix is denied before any get_object.
                denied = read_artifact(uri="s3://amzn-s3-demo-bucket/sessions/other/x.json")
                assert "Access denied" in denied


class TestRunFullPipelineTool:
    """Test the run_full_pipeline @tool closure."""

    def test_stops_on_first_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
            )
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            run_full = None
            for t in tools.get_tools():
                if getattr(t, "__name__", "") == "run_full_pipeline":
                    run_full = t
                    break

            # Mock _execute_phase_sync (called by _execute_full_pipeline_sync)
            # _run_and_record is used by individual tool closures, not the pipeline
            call_count = [0]
            def side_effect(phase, merged_instructions, label, start_ts=None):
                call_count[0] += 1
                if phase == "initialization":
                    return {"summary": "init done"}
                return {"error": "KB creation failed"}

            with patch.object(tools, "_execute_phase_sync", side_effect=side_effect):
                result = json.loads(run_full())

            assert result["initialization"]["summary"] == "init done"
            assert "error" in result["optimization"]
            assert result["stopped_at"] == "optimization"
            assert "reporting" not in result


class TestGetTools:
    """Test that get_tools() returns all expected tool closures."""

    def test_all_tools_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(project_dir=tmpdir)
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            tool_list = tools.get_tools()
            names = [getattr(t, "__name__", "") for t in tool_list]

            expected = [
                "run_initialization",
                "run_optimization",
                "run_reporting",
                "run_full_pipeline",
                "get_pipeline_status",
                "set_configuration",
                "get_experiment_history",
                "read_artifact",
            ]
            for name in expected:
                assert name in names, f"Missing tool: {name}"


class TestMaterializeCommandUsesOneName:
    """A /materialize experiment has one name.

    The single next sequential exp-NNN is used across its subprocess --iteration arg,
    history id and folders.
    """

    def _run_materialize(self, history_len):
        """Run the run_single_experiment tool with a mocked subprocess; return (cmd, ctx)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context(
                data_source="s3://amzn-s3-demo-b/d",
                ground_truth_dataset="s3://amzn-s3-demo-b/q.jsonl",
                project_dir=tmpdir,
                experiment_config={"generator_model": "claude-sonnet-v4.5"},
                split_results={"train_qa_path": "s3://b/t.jsonl"},
                experiment_history=[
                    {"experiment_id": f"exp-{i + 1:03d}"} for i in range(history_len)
                ],
            )
            ctx.observability = None  # skip the shard-merge block
            factory = MagicMock()
            factory.ctx = ctx
            tools = OrchestratorTools(factory=factory)

            materialize = next(
                t
                for t in tools.get_tools()
                if getattr(t, "__name__", "") == "run_single_experiment"
            )

            canned = json.dumps(
                {
                    "kb_id": "kb-x",
                    "kb_reused": False,
                    "evaluation_scores": {
                        "training_composite": 0.5,
                        "validation_composite": 0.6,
                        "training_metrics": {},
                        "validation_metrics": {},
                    },
                }
            )
            with patch("subprocess.run") as mock_run:
                mock_run.return_value = MagicMock(returncode=0, stdout=canned)
                out = json.loads(materialize())
            cmd = mock_run.call_args.args[0]
            return cmd, ctx, out

    @pytest.mark.parametrize("history_len", [1, 3, 7])
    def test_one_sequential_name_everywhere(self, history_len):
        cmd, ctx, out = self._run_materialize(history_len)
        expected_id = f"exp-{history_len + 1:03d}"

        # Subprocess --iteration is the 0-based index; experiment_id() adds the +1.
        iteration_arg = cmd[cmd.index("--iteration") + 1]
        assert iteration_arg == str(history_len)

        # History id, the tool's returned id, and the appended entry all agree on one name.
        entry = ctx.experiment_history[-1]
        assert entry["experiment_id"] == expected_id
        assert out["experiment_id"] == expected_id
        assert "exp-user-" not in entry["experiment_id"]
        assert entry["user_initiated"] is True
        # No skipped number: the new id is exactly one past the prior count.
        assert len(ctx.experiment_history) == history_len + 1
