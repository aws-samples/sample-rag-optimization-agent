"""Unit tests for experiment-count accuracy in status output.

A production optimization run reported 17 experiments when 16 had run and only
6 succeeded: the newest history entry is a `_placeholder` slot reserved before
dispatch, and failures were counted alongside successes.
"""

from ds_agent.session_manager import SessionManager


class TestSummarizeExperiments:
    """Tests for experiment count accuracy in status output."""

    def test_placeholder_excluded_from_completed(self):
        """A reserved slot for an in-flight experiment is not 'completed'."""
        history = [
            {"experiment_id": "exp-001", "failed": False},
            {"experiment_id": "exp-002", "_placeholder": True},
        ]
        result = SessionManager._summarize_experiments(history, 30)
        assert result["completed"] == 1
        assert result["in_flight"] == 1

    def test_failures_separated_from_successes(self):
        history = [
            {"experiment_id": "exp-001", "failed": False},
            {"experiment_id": "exp-002", "failed": True},
            {"experiment_id": "exp-003", "failed": True},
        ]
        result = SessionManager._summarize_experiments(history, 30)
        assert result == {
            "completed": 3,
            "succeeded": 1,
            "failed": 2,
            "in_flight": 0,
            "total_budget": 30,
        }

    def test_production_run_shape(self):
        """The real failing run: 17 entries, 16 run, 6 succeeded, 1 in flight."""
        history = [
            {"experiment_id": f"exp-{i:03d}", "failed": i not in (1, 4, 5, 8, 11, 14)}
            for i in range(1, 17)
        ]
        history.append({"experiment_id": "exp-017", "_placeholder": True})

        result = SessionManager._summarize_experiments(history, 30)
        assert result["completed"] == 16
        assert result["succeeded"] == 6
        assert result["failed"] == 10
        assert result["in_flight"] == 1

    def test_none_history(self):
        result = SessionManager._summarize_experiments(None, 30)
        assert result["completed"] == 0
        assert result["in_flight"] == 0

    def test_non_dict_entries_ignored(self):
        """Malformed state must not raise while answering a status poll."""
        result = SessionManager._summarize_experiments(["junk", None, {"failed": False}], 30)
        assert result["completed"] == 1

    def test_both_status_paths_agree(self):
        """A caller must get the same counts regardless of which container answers.

        _build_status_from_context reads an in-memory Context;
        _build_status_from_state_data reads raw pipeline_state.json from S3.
        """

        class Ctx:
            experiment_history = [
                {"experiment_id": "exp-001", "failed": False},
                {"experiment_id": "exp-002", "failed": True},
                {"experiment_id": "exp-003", "_placeholder": True},
            ]
            max_experiments = 30
            phase_summaries = {"initialization": "done"}
            best_validation_composite = 0.5
            best_config = None
            data_source = "s3://amzn-s3-demo-bucket/d"
            task_description = "t"
            fargate_task_arn = ""
            fargate_cluster_arn = ""

            def has_valid_configuration(self):
                return True

        sm = SessionManager()
        from_ctx = sm._build_status_from_context(Ctx(), "sess-x")
        from_s3 = sm._build_status_from_state_data(
            {
                "experiment_history": Ctx.experiment_history,
                "max_experiments": 30,
                "phase_summaries": Ctx.phase_summaries,
                "best_validation_composite": 0.5,
                "data_source": "s3://amzn-s3-demo-bucket/d",
                "ground_truth_dataset": "s3://amzn-s3-demo-bucket/gt",
                "task_description": "t",
            },
            "sess-x",
        )
        assert from_ctx["experiments"] == from_s3["experiments"]
        assert from_s3["experiments"]["completed"] == 2
        assert from_s3["experiments"]["in_flight"] == 1
