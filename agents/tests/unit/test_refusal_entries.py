"""Unit tests that every refused command leaves one phase_refused entry.

A refusal that writes nothing looks the same as work in progress. Each refusal now
logs which check refused and, when the same command already wrote a phase_start,
that start's ts, so the report pairs the two and never closes another span.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from ds_agent import mcp_server
from ds_agent.context import Context
from ds_agent.tools.orchestrator_tools import OrchestratorTools


@pytest.fixture(autouse=True)
def _no_s3(monkeypatch):
    monkeypatch.delenv("DS_S3_BUCKET", raising=False)
    monkeypatch.delenv("DS_AGENT_MODE", raising=False)


def _ctx(tmp_path, **fields: Any) -> Context:
    ctx = Context(
        data_source="s3://amzn-s3-demo-bucket/docs",
        ground_truth_dataset="s3://amzn-s3-demo-bucket/qa.jsonl",
        project_dir=str(tmp_path),
        session_id="refusal-session",
    )
    for name, value in fields.items():
        setattr(ctx, name, value)
    return ctx


def _tools(ctx: Context) -> OrchestratorTools:
    return OrchestratorTools(factory=type("Factory", (), {"ctx": ctx})())


def _refusals(ctx: Context) -> List[Dict[str, Any]]:
    return [
        {"phase": e["phase"], **json.loads(e["detail"])}
        for e in ctx.log
        if e["action"] == "phase_refused"
    ]


class TestGatesBeforeTheStart:
    def test_missing_configuration_is_logged_without_a_start(self, tmp_path):
        ctx = _ctx(tmp_path, data_source="")
        result = _tools(ctx)._run_and_record("optimization")
        assert set(result) == {"error"}
        assert _refusals(ctx) == [
            {
                "phase": "optimization",
                "check": "configuration_incomplete",
                "start_ts": None,
            }
        ]
        assert [e["action"] for e in ctx.log] == ["phase_refused"]

    def test_a_missing_predecessor_is_logged(self, tmp_path):
        ctx = _ctx(tmp_path)
        _tools(ctx)._run_and_record("optimization")  # /init has not run
        assert _refusals(ctx)[0]["check"] == "predecessor_missing"


class TestJobAlreadyRunning:
    def test_the_refusal_pairs_with_the_start_it_wrote(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DS_AGENT_MODE", "mcp")
        ctx = _ctx(tmp_path, split_results={"train_count": 1})
        tools = _tools(ctx)
        tools.job_runner = type("Runner", (), {"start": lambda self, **_k: False})()
        tools._run_and_record("optimization")
        start = next(e for e in ctx.log if e["action"] == "phase_start")
        assert _refusals(ctx) == [
            {
                "phase": "optimization",
                "check": "job_already_running",
                "start_ts": start["ts"],
            }
        ]
        assert ctx.log[-1]["action"] == "phase_refused"  # nothing after it


@pytest.mark.parametrize(
    "env,fields,check",
    [
        ({}, {"fargate_task_arn": ""}, "s3_bucket_unset"),
        ({"DS_S3_BUCKET": "amzn-s3-demo-bucket"}, {}, "subnets_unset"),
    ],
)
def test_launch_refusals_are_refused_results(tmp_path, monkeypatch, env, fields, check):
    monkeypatch.setenv("DS_OPTIMIZE_CLUSTER", "c")
    monkeypatch.setenv("DS_OPTIMIZE_TASK_DEF", "td")
    monkeypatch.delenv("DS_OPTIMIZE_SUBNETS", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    ctx = _ctx(tmp_path, **fields)
    result = _tools(ctx)._launch_fargate_optimization(ctx)
    assert result["status"] == "refused"
    assert result["check"] == check
    assert "error" in result


@pytest.mark.parametrize(
    "running,check",
    [(None, "ecs_query_failed"), (True, "fargate_already_running")],
)
def test_a_tracked_task_refuses_a_second_launch(tmp_path, monkeypatch, running, check):
    for name, value in {
        "DS_OPTIMIZE_CLUSTER": "c",
        "DS_OPTIMIZE_TASK_DEF": "td",
        "DS_OPTIMIZE_SUBNETS": "subnet-1",
        "DS_S3_BUCKET": "amzn-s3-demo-bucket",
    }.items():
        monkeypatch.setenv(name, value)
    ctx = _ctx(tmp_path, fargate_task_arn="arn:aws:ecs:us-east-1:0:task/c/t")
    tools = _tools(ctx)
    tools._is_fargate_task_running = lambda _ctx: running
    result = tools._launch_fargate_optimization(ctx)
    assert (result["status"], result["check"]) == ("refused", check)
    assert result["fargate_task_arn"] == ctx.fargate_task_arn  # existing key kept


def test_a_dispatch_refusal_is_logged_once_by_the_phase_runner(tmp_path):
    ctx = _ctx(tmp_path, experiment_config=None)
    tools = _tools(ctx)
    start_ts = ctx.append_log("optimization", "phase_start")
    result = tools._execute_phase_sync("optimization", "", "optimization", start_ts)
    assert result["check"] == "no_experiment_configuration"
    assert _refusals(ctx) == [
        {
            "phase": "optimization",
            "check": "no_experiment_configuration",
            "start_ts": start_ts,
        }
    ]
    assert ctx.log[-1]["action"] == "phase_refused"


class TestChatWhileAJobRuns:
    def _chat(self, monkeypatch, ctx: Context, message: str) -> None:
        monkeypatch.setattr(
            mcp_server.session_manager, "get_or_create", lambda _sid: (ctx, None)
        )
        monkeypatch.setattr(mcp_server.job_runner, "is_running", lambda _sid: True)
        monkeypatch.setattr(
            mcp_server.job_runner, "get_running_phase", lambda _sid: "optimization"
        )
        mcp_server.chat(message, "refusal-session")

    def test_a_refused_phase_command_is_logged(self, tmp_path, monkeypatch):
        ctx = _ctx(tmp_path)
        self._chat(monkeypatch, ctx, "/optimize")
        assert _refusals(ctx) == [
            {"phase": "optimization", "check": "job_already_running", "start_ts": None}
        ]

    @pytest.mark.parametrize("message", ["/status", "how is it going?"])
    def test_status_and_plain_chat_are_not_refusals(
        self, tmp_path, monkeypatch, message
    ):
        ctx = _ctx(tmp_path)
        self._chat(monkeypatch, ctx, message)
        assert _refusals(ctx) == []


class TestRunRefusals:
    def test_the_run_tool_logs_its_refusal(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DS_AGENT_MODE", "mcp")
        ctx = _ctx(tmp_path)
        tools = _tools(ctx)
        tools.job_runner = type("Runner", (), {"start": lambda self, **_k: False})()
        run_full = next(
            t
            for t in tools.get_tools()
            if getattr(t, "__name__", "") == "run_full_pipeline"
        )
        run_full()
        assert _refusals(ctx) == [
            {"phase": "full_pipeline", "check": "job_already_running", "start_ts": None}
        ]

    def test_the_run_command_logs_its_refusal(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DS_AGENT_MODE", "mcp")
        ctx = _ctx(tmp_path)
        monkeypatch.setattr(
            mcp_server.session_manager,
            "get_orchestrator_tools",
            lambda _sid: _tools(ctx),
        )
        monkeypatch.setattr(mcp_server.job_runner, "start", lambda **_k: False)
        mcp_server._dispatch_phase("full_pipeline", "refusal-session", ctx, "")
        assert _refusals(ctx)[0]["phase"] == "full_pipeline"
