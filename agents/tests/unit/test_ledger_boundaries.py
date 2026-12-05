"""Unit tests for the session ledger at the reporting and baseline boundaries.

Reporting runs in a long-lived container that loaded the ledger before the Fargate
sweep wrote a fuller one, so it must refresh from S3 before it saves. The baseline's
shard must be deleted once the session ledger holds it.
"""

import json
from typing import Dict, List

import pytest

from ds_agent.context import Context, S3Paths
from ds_agent.tools.orchestrator_tools import OrchestratorTools, _reload_ledger
from shared.observability import Observability, S3MetricSink, session_key

SID = "test-session"
BUCKET = "b"


class _NoSuchKey(Exception):
    """An absent-object S3 error, shaped like botocore's."""

    def __init__(self) -> None:
        super().__init__("not found")
        self.response = {"Error": {"Code": "NoSuchKey"}}


class FakeS3:
    """An in-memory S3 with the calls the ledger helpers make."""

    def __init__(self) -> None:
        self.objects: Dict[str, bytes] = {}
        self.deleted: List[str] = []
        self.events: List[str] = []  # "put:<key>" / "delete:<key>", in call order

    def put_object(self, Bucket, Key, Body):  # noqa: N803 - boto3 casing
        self.objects[Key] = Body.encode() if isinstance(Body, str) else Body
        self.events.append(f"put:{Key}")

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        if Key not in self.objects:
            raise _NoSuchKey()
        data = self.objects[Key]
        return {"Body": type("Body", (), {"read": lambda self: data})()}

    def delete_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        self.objects.pop(Key, None)
        self.deleted.append(Key)
        self.events.append(f"delete:{Key}")


@pytest.fixture
def fake_s3(monkeypatch):
    """Point the ledger's S3 helpers at one in-memory bucket."""
    s3 = FakeS3()
    session = type("Session", (), {"client": lambda self, _name, config=None: s3})()
    monkeypatch.setattr("shared.observability.get_boto3_session", lambda: session)
    monkeypatch.setenv("DS_S3_BUCKET", BUCKET)
    monkeypatch.delenv("DS_METRICS_S3_PREFIX", raising=False)
    return s3


def _record(eid, role, phase="optimization"):
    return {
        "phase": phase,
        "role": role,
        "model_id": "model-x",
        "exactness": "exact",
        "experiment_id": eid,
        "input_tokens": 10,
        "cost_usd": 1.0,
    }


def _context(tmp_path) -> Context:
    ctx = Context(
        data_source="s3://amzn-s3-demo-bucket/d",
        ground_truth_dataset="s3://amzn-s3-demo-bucket/q.jsonl",
        project_dir=str(tmp_path),
        session_id=SID,
        s3_paths=S3Paths(bucket=BUCKET, session_id=SID),
        split_results={
            "train_qa_path": "s3://amzn-s3-demo-bucket/train.jsonl",
            "val_qa_path": "s3://amzn-s3-demo-bucket/val.jsonl",
            "test_qa_path": "s3://amzn-s3-demo-bucket/test.jsonl",
            "train_count": 100,
        },
        experiment_config={"generator_model": "claude-sonnet-v4.5"},
    )
    ctx.observability = Observability(SID, sinks=[S3MetricSink(BUCKET, SID)])
    return ctx


class TestReportingReload:
    """The warm container's ledger is refreshed from the sweep's S3 copy."""

    def test_reload_picks_up_what_the_sweep_wrote(self, fake_s3, tmp_path):
        ctx = _context(tmp_path)
        ctx.observability.merge(
            {"records": [_record(None, "eda_agent", "initialization")]}
        )
        swept = {
            "records": [
                _record(None, "eda_agent", "initialization"),
                _record("exp-002", "rag_generation"),
                _record(None, "dspy_optimizer"),
            ]
        }
        fake_s3.put_object(Bucket=BUCKET, Key=session_key(SID), Body=json.dumps(swept))

        _reload_ledger(ctx)
        ctx.observability.checkpoint()

        written = json.loads(fake_s3.objects[session_key(SID)])
        assert {r["role"] for r in written["records"]} == {
            "eda_agent",
            "rag_generation",
            "dspy_optimizer",
        }

    def test_no_ledger_on_s3_leaves_memory_alone(self, fake_s3, tmp_path):
        ctx = _context(tmp_path)
        ctx.observability.merge(
            {"records": [_record(None, "eda_agent", "initialization")]}
        )
        _reload_ledger(ctx)
        assert len(ctx.observability.rollup()["records"]) == 1

    def test_reporting_reloads_before_the_report_runs(
        self, fake_s3, tmp_path, monkeypatch
    ):
        # The report file upload is not under test and would reach real S3.
        monkeypatch.setattr(OrchestratorTools, "_write_local_report", lambda *a: None)
        ctx = _context(tmp_path)
        swept = {"records": [_record(None, "dspy_optimizer")]}
        fake_s3.put_object(Bucket=BUCKET, Key=session_key(SID), Body=json.dumps(swept))
        seen = {}

        class _Agent:
            def run(self):
                seen["roles"] = {
                    r["role"] for r in ctx.observability.rollup()["records"]
                }
                return {"executive_summary": "ok"}

        factory = type(
            "Factory",
            (),
            {"ctx": ctx, "results_agent": lambda self, extra_instructions="": _Agent()},
        )()
        OrchestratorTools(factory=factory)._dispatch_reporting("")
        assert seen["roles"] == {"dspy_optimizer"}


class TestBaselineShard:
    """The baseline shard goes once the session ledger holds its records."""

    def test_the_baseline_shard_is_deleted_after_the_ledger_is_written(
        self, fake_s3, tmp_path, monkeypatch
    ):
        ctx = _context(tmp_path)
        shard_key = session_key(SID, "sessions", "exp-001")
        shard = {"records": [_record("exp-001", "rag_generation")]}
        fake_s3.put_object(Bucket=BUCKET, Key=shard_key, Body=json.dumps(shard))

        output = {
            "kb_id": "NEWKB00001",
            "evaluation_scores": {"validation_composite": 0.86},
            "optimized_prompt": "",
        }
        completed = type("Done", (), {"stdout": json.dumps(output), "returncode": 0})()
        monkeypatch.setattr("subprocess.run", lambda cmd, **kwargs: completed)
        monkeypatch.delenv("DS_OPTIMIZE_CLUSTER", raising=False)

        tools = OrchestratorTools(factory=type("Factory", (), {"ctx": ctx})())
        try:
            tools._dispatch_optimization(extra_instructions="")
        except Exception:  # pylint: disable=broad-exception-caught
            # Phase 3 needs a real factory; the baseline half has already run.
            pass

        assert shard_key not in fake_s3.objects
        ledger = json.loads(fake_s3.objects[session_key(SID)])
        assert [r["experiment_id"] for r in ledger["records"]] == ["exp-001"]
        # One ledger write at the phase boundary, and the shard goes only after it.
        ledger_puts = [e for e in fake_s3.events if e == f"put:{session_key(SID)}"]
        assert len(ledger_puts) == 1
        order = [
            e
            for e in fake_s3.events
            if e.endswith(session_key(SID)) or e.endswith(shard_key)
        ]
        assert order.index(f"put:{session_key(SID)}") < order.index(
            f"delete:{shard_key}"
        )
