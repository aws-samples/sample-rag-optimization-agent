"""Unit tests for shared.observability — the token/cost metric substrate."""

import json
from typing import Any, Dict, List

import pytest

from shared.observability import (
    MetricRecord,
    MetricSink,
    Observability,
    Usage,
    build_observability,
    session_key,
)


class CollectingSink(MetricSink):
    """Records every payload it is asked to write (a real sink, not a mock)."""

    def __init__(self) -> None:
        self.payloads: List[Dict[str, Any]] = []

    def write(self, payload: Dict[str, Any]) -> None:
        self.payloads.append(payload)


class FailingSink(MetricSink):
    """A sink whose write always raises, to prove checkpoint swallows and counts."""

    def write(self, payload: Dict[str, Any]) -> None:
        raise RuntimeError("sink is down")


def _rec(**kwargs: Any) -> MetricRecord:
    """Build a MetricRecord with sensible token/cost defaults for a test."""
    kwargs.setdefault("phase", "optimization")
    kwargs.setdefault("role", "rag_generation")
    kwargs.setdefault("model_id", "model-x")
    kwargs.setdefault("exactness", "exact")
    return MetricRecord(**kwargs)


class TestAttributionKey:
    """The accumulation key carries session + experiment alongside the group fields."""

    def test_attribution_key_carries_session_and_experiment(self):
        rec = _rec(experiment_id="exp-001")
        key = rec.key("sess-1")
        # The trailing None is the metric slot; token records leave it empty.
        assert key == (
            "sess-1",
            "optimization",
            "exp-001",
            "rag_generation",
            "model-x",
            None,
        )


class TestDenylist:
    """Every PAYLOAD_DENYLIST field is stripped before emission."""

    def test_evaluation_text_never_reaches_a_sink(self):
        obs = Observability("sess-1")
        obs.record(
            _rec(
                usage=Usage(input_tokens=10),
                properties={
                    "question": "what is X?",
                    "generated_answer": "X is Y",
                    "retrieved_contexts": ["doc1"],
                    "ground_truth_answer": "X is Z",
                    "source_documents": ["s3://amzn-s3-demo-doc"],
                    "kb_id": "kb-123",  # allowed, must survive
                },
            )
        )
        payload = obs.rollup()
        props = payload["records"][0]["properties"]
        for banned in (
            "question",
            "generated_answer",
            "retrieved_contexts",
            "ground_truth_answer",
            "source_documents",
        ):
            assert banned not in props
        assert props["kb_id"] == "kb-123"


class TestOmitNone:
    """Serialization omits unexposed (None) usage sub-fields."""

    def test_only_exposed_usage_fields_serialize(self):
        obs = Observability("sess-1")
        obs.record(_rec(usage=Usage(input_tokens=100)))  # output/cache stay None
        entry = obs.rollup()["records"][0]
        assert entry["input_tokens"] == 100
        assert "output_tokens" not in entry
        assert "cache_read_input_tokens" not in entry
        assert "cache_write_input_tokens" not in entry


class TestCheckpointSwallow:
    """A sink that raises leaves the caller unchanged and increments the counter."""

    def test_failing_sink_is_swallowed_and_counted(self):
        obs = Observability("sess-1", sinks=[FailingSink()])
        obs.record(_rec(usage=Usage(input_tokens=5)))
        # Must not raise.
        obs.checkpoint()
        assert obs._swallowed_checkpoints == 1
        # A second attempt counts again and still does not raise.
        obs.checkpoint()
        assert obs._swallowed_checkpoints == 2

    def test_working_sink_receives_the_payload(self):
        sink = CollectingSink()
        obs = Observability("sess-1", sinks=[sink])
        obs.record(_rec(usage=Usage(input_tokens=5)))
        obs.checkpoint()
        assert len(sink.payloads) == 1
        assert sink.payloads[0]["session_id"] == "sess-1"
        assert obs._swallowed_checkpoints == 0


class TestMerge:
    """Same attribution key merges into one; any key difference stays separate."""

    def test_same_key_records_merge_and_usage_adds(self):
        obs = Observability("sess-1")
        obs.record(
            _rec(experiment_id="exp-001", usage=Usage(input_tokens=100), cost_usd=1.0)
        )
        obs.record(
            _rec(experiment_id="exp-001", usage=Usage(input_tokens=50), cost_usd=0.5)
        )
        records = obs.rollup()["records"]
        assert len(records) == 1
        assert records[0]["input_tokens"] == 150
        assert records[0]["cost_usd"] == 1.5

    def test_differing_model_id_stays_separate(self):
        obs = Observability("sess-1")
        obs.record(_rec(model_id="model-a", usage=Usage(input_tokens=10)))
        obs.record(_rec(model_id="model-b", usage=Usage(input_tokens=20)))
        assert len(obs.rollup()["records"]) == 2

    def test_differing_experiment_id_stays_separate(self):
        obs = Observability("sess-1")
        obs.record(_rec(experiment_id="exp-001", usage=Usage(input_tokens=10)))
        obs.record(_rec(experiment_id="exp-002", usage=Usage(input_tokens=20)))
        assert len(obs.rollup()["records"]) == 2


class TestEnabledSwitch:
    """DS_METRICS_ENABLED master switch: disabled => every mutator is a no-op."""

    def test_disabled_record_and_checkpoint_are_noops(self):
        sink = CollectingSink()
        obs = Observability("sess-1", sinks=[sink], enabled=False)
        obs.record(_rec(usage=Usage(input_tokens=100)))
        obs.record_degradation("optimization", "llm_judge_batch", "dropped", count=5)
        obs.merge({"records": [{"phase": "p", "role": "r"}]})
        obs.checkpoint()
        # Nothing accumulated, nothing written.
        payload = obs.rollup()
        assert payload["records"] == []
        assert payload["degradations"] == []
        assert sink.payloads == []

    def test_enabled_is_the_default(self):
        obs = Observability("sess-1")
        obs.record(_rec(usage=Usage(input_tokens=1)))
        assert len(obs.rollup()["records"]) == 1


class TestBuildObservability:
    """build_observability wires flags to sinks without touching AWS when it should not."""

    def test_disabled_builds_no_sink_even_with_bucket(self):
        obs = build_observability("sess-1", enabled=False, bucket="amzn-s3-demo-bucket")
        assert obs._enabled is False
        assert obs._sinks == []

    def test_enabled_without_bucket_builds_no_sink(self):
        obs = build_observability("sess-1", enabled=True, bucket="")
        assert obs._enabled is True
        assert obs._sinks == []


class TestCostStamping:
    """cost_usd is stamped from litellm's bundled price map at record time."""

    PRICED_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

    def test_priced_model_gets_a_positive_cost(self):
        obs = Observability("sess-1")
        obs.record_converse_usage(
            phase="optimization",
            role="rag_generation",
            model_id=self.PRICED_MODEL,
            usage={"inputTokens": 1000, "outputTokens": 500},
        )
        entry = obs.rollup()["records"][0]
        assert entry["cost_usd"] > 0
        # A priced record carries no cost_status (the presence of cost_usd is the signal).
        assert "cost_status" not in entry.get("properties", {})

    def test_no_model_id_gets_no_cost(self):
        obs = Observability("sess-1")
        obs.record(_rec(model_id=None, usage=Usage(input_tokens=1000)))
        entry = obs.rollup()["records"][0]
        assert "cost_usd" not in entry
        # The reason a cost is absent is recorded on the entry itself.
        assert entry["properties"]["cost_status"] == "no_model_id"

    def test_no_token_surface_gets_no_cost(self):
        # Embeddings-style: a doc count, no tokens -> no fabricated cost.
        obs = Observability("sess-1")
        obs.record(
            _rec(
                role="embeddings",
                model_id="amazon.titan-embed-text-v2:0",
                exactness="exact",
                properties={"documents_embedded": 500},
            )
        )
        entry = obs.rollup()["records"][0]
        assert "cost_usd" not in entry
        assert entry["properties"]["cost_status"] == "no_token_surface"

    def test_unpriced_model_is_counted_not_guessed(self):
        obs = Observability("sess-1")
        obs.record(
            _rec(model_id="totally-made-up-model", usage=Usage(input_tokens=100))
        )
        entry = obs.rollup()["records"][0]
        assert "cost_usd" not in entry
        assert "totally-made-up-model" in obs._unpriced_models
        # The entry says WHY it is cost-less, not just the rollup count.
        assert entry["properties"]["cost_status"] == "unpriced_model"

    def test_caller_set_cost_is_preserved(self):
        obs = Observability("sess-1")
        obs.record(
            _rec(
                model_id=self.PRICED_MODEL,
                usage=Usage(input_tokens=1000),
                cost_usd=9.99,
            )
        )
        assert obs.rollup()["records"][0]["cost_usd"] == 9.99


class TestShardBoundary:
    """Subprocess shard path + idempotent merge into the session ledger."""

    def test_session_key_is_the_canonical_ledger(self):
        assert session_key("sess-1") == "sessions/sess-1/observability.json"
        assert session_key("sess-1", "metrics") == "metrics/sess-1/observability.json"

    def test_session_key_shard_path_includes_experiment(self):
        assert (
            session_key("sess-1", "sessions", "exp-001")
            == "sessions/sess-1/experiments/exp-001/observability.json"
        )

    def test_build_observability_shard_mode_targets_the_shard_key(self):
        # No AWS: assert nothing (bucket empty) so no S3 client is built, but the
        # experiment_id flows to the key logic through session_key (tested above).
        obs = build_observability(
            "sess-1", enabled=True, bucket="", experiment_id="exp-001"
        )
        assert obs._sinks == []  # bucketless: no sink constructed

    def test_parent_merges_a_subprocess_shard(self):
        # Simulate the subprocess: accumulate, roll up to a shard payload.
        sub = Observability("sess-1")
        sub.record(
            _rec(
                experiment_id="exp-001",
                role="rag_generation",
                usage=Usage(input_tokens=1000),
                cost_usd=1.0,
            )
        )
        shard = sub.rollup()

        parent = Observability("sess-1")
        parent.merge(shard)
        records = parent.rollup()["records"]
        assert len(records) == 1
        assert records[0]["role"] == "rag_generation"
        assert records[0]["input_tokens"] == 1000

    def test_merge_carries_degradations(self):
        # A shard's degradation counters must reach the session ledger, not just records.
        sub = Observability("sess-1")
        sub.record_degradation(
            "materialize_0", "llm_judge_batch", "count_tokens_denied"
        )
        sub.record_degradation(
            "materialize_0", "llm_judge_batch", "count_tokens_denied"
        )
        parent = Observability("sess-1")
        parent.merge(sub.rollup())
        degr = parent.rollup()["degradations"]
        assert len(degr) == 2  # both train+val denials preserved (not collapsed)
        assert (
            parent.rollup()["rollup"]["degradation_summary"]["count_tokens_denied"] == 2
        )

    def test_merge_accumulates_onto_prior_records_not_clobber(self):
        # Simulates /optimize preloading the /init session ledger: eda_agent must survive.
        prior = Observability("sess-1")
        prior.record(
            _rec(
                role="eda_agent",
                phase="initialization",
                usage=Usage(input_tokens=100),
                cost_usd=0.5,
            )
        )
        fresh = Observability("sess-1")
        fresh.merge(prior.rollup())  # preload prior session
        fresh.record(
            _rec(
                role="rag_generation",
                phase="optimization",
                experiment_id="exp-001",
                usage=Usage(input_tokens=200),
                cost_usd=1.0,
            )
        )
        roles = {r["role"] for r in fresh.rollup()["records"]}
        assert roles == {"eda_agent", "rag_generation"}  # prior not clobbered

    def test_re_merging_the_same_shard_is_idempotent(self):
        sub = Observability("sess-1")
        sub.record(
            _rec(experiment_id="exp-001", usage=Usage(input_tokens=1000), cost_usd=1.0)
        )
        shard = sub.rollup()

        parent = Observability("sess-1")
        parent.merge(shard)
        parent.merge(shard)  # re-read of the same shard must not double-count
        records = parent.rollup()["records"]
        assert len(records) == 1
        assert records[0]["input_tokens"] == 1000
        assert records[0]["cost_usd"] == 1.0


class TestEmbeddingsVolume:
    """Embeddings are an exact document-count volume line, never a cost."""

    def test_embeddings_record_carries_count_and_no_cost(self):
        obs = Observability("sess-1")
        obs.record(
            MetricRecord(
                phase="optimization",
                role="embeddings",
                model_id="amazon.titan-embed-text-v2:0",
                exactness="exact",
                experiment_id="exp-002",
                properties={"documents_embedded": 500, "reused": False},
            )
        )
        entry = obs.rollup()["records"][0]
        assert entry["role"] == "embeddings"
        assert entry["exactness"] == "exact"
        assert entry["properties"]["documents_embedded"] == 500
        assert "cost_usd" not in entry
        assert "input_tokens" not in entry
        assert "output_tokens" not in entry


class TestRollupSummary:
    """The rollup summary keeps cost classes separate and reports volume/shares."""

    PRICED = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

    def _populated(self):
        obs = Observability("sess-1")
        # RAG generation — exact, priced.
        obs.record_converse_usage(
            phase="optimization",
            role="rag_generation",
            model_id=self.PRICED,
            experiment_id="exp-002",
            usage={"inputTokens": 1000, "outputTokens": 500},
        )
        # Batch judge — lower_bound, priced.
        obs.record(
            MetricRecord(
                phase="optimization",
                role="llm_judge_batch",
                model_id=self.PRICED,
                exactness="lower_bound",
                experiment_id="exp-002",
                usage=Usage(input_tokens=2000),
            )
        )
        # Embeddings — exact volume, no cost.
        obs.record(
            MetricRecord(
                phase="optimization",
                role="embeddings",
                model_id="amazon.titan-embed-text-v2:0",
                exactness="exact",
                experiment_id="exp-002",
                properties={"documents_embedded": 500},
            )
        )
        obs.record_degradation(
            "optimization", "llm_judge_batch", "dropped_scores", count=10
        )
        return obs

    def test_judge_lower_bound_counts_only_judge_records(self):
        # DSPy's cost becomes a lower bound when its call history fills. It belongs
        # in the lower-bound total, not in the judge line.
        obs = self._populated()
        obs.record(
            MetricRecord(
                phase="optimization",
                role="dspy_optimizer",
                model_id="model-x",
                exactness="lower_bound",
                usage=Usage(input_tokens=10),
                cost_usd=100.0,
            )
        )
        summary = obs.rollup()["rollup"]
        judge = summary["by_role_usd"]["llm_judge_batch"]
        assert summary["judge_lower_bound_usd"] == judge
        assert summary["lower_bound_total_usd"] == round(judge + 100.0, 6)
        assert round(summary["combined_total_usd"], 6) == round(
            summary["exact_total_usd"] + summary["lower_bound_total_usd"], 6
        )

    def test_summary_separates_cost_classes_and_reports_volume(self):
        summary = self._populated().rollup()["rollup"]
        assert summary["exact_total_usd"] > 0  # rag_generation
        assert summary["judge_lower_bound_usd"] > 0  # batch judge
        # combined = exact + every lower bound (no estimated class in V1)
        assert round(summary["combined_total_usd"], 6) == round(
            summary["exact_total_usd"] + summary["lower_bound_total_usd"], 6
        )
        assert "estimated_total_usd" not in summary
        # Embeddings are volume, never a cost line.
        assert summary["embeddings_documents_embedded"] == 500
        assert "embeddings" not in summary["by_role_usd"]
        assert set(summary["by_role_usd"]) == {"rag_generation", "llm_judge_batch"}
        assert summary["by_experiment_usd"]["exp-002"] > 0
        assert summary["by_phase_usd"]["optimization"] > 0
        # judge_share = batch judge / combined, in (0, 1).
        assert 0 < summary["judge_share_of_combined"] <= 1
        assert summary["degradation_summary"]["dropped_scores"] == 10
        assert "unpriced_models" in summary["degradation_summary"]


class TestDegradation:
    """record_degradation surfaces a partial measurement in the payload."""

    def test_degradation_is_recorded(self):
        obs = Observability("sess-1")
        obs.record_degradation(
            "optimization", "llm_judge_batch", "dropped_scores", count=10
        )
        degradations = obs.rollup()["degradations"]
        assert degradations == [
            {
                "phase": "optimization",
                "role": "llm_judge_batch",
                "reason": "dropped_scores",
                "count": 10,
            }
        ]

    def test_matching_degradation_is_annotated_on_the_record(self):
        # A degraded record self-describes: its (phase, role) degradations ride on
        # the entry, not only in the separate top-level list.
        obs = Observability("sess-1")
        obs.record(
            _rec(
                phase="materialize_0",
                role="llm_judge_batch",
                exactness="lower_bound",
                usage=Usage(input_tokens=2000),
            )
        )
        obs.record_degradation(
            "materialize_0", "llm_judge_batch", "dropped_scores", count=210
        )
        entry = obs.rollup()["records"][0]
        assert entry["degradations"] == [{"reason": "dropped_scores", "count": 210}]

    def test_unrelated_record_gets_no_degradation_annotation(self):
        obs = Observability("sess-1")
        obs.record(_rec(role="rag_generation", usage=Usage(input_tokens=10)))
        obs.record_degradation(
            "materialize_0", "llm_judge_batch", "dropped_scores", count=5
        )
        # The rag_generation record has a different (phase, role), so no annotation.
        assert "degradations" not in obs.rollup()["records"][0]


def test_rollup_stamps_litellm_version():
    """The cost report carries the litellm version so a stale price set is visible."""
    obs = Observability("sess-1")
    obs.record_converse_usage(
        phase="optimization",
        role="rag_generation",
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        usage={"inputTokens": 10, "outputTokens": 5},
    )
    assert obs.rollup()["rollup"]["litellm_version"]  # non-empty version string


class TestPricedVersions:
    """Each priced record carries its litellm version, so a mixed ledger shows the mix."""

    def _priced(self, eid: str, version: str) -> Dict[str, Any]:
        return {
            "phase": "optimization",
            "role": "rag_generation",
            "model_id": "model-x",
            "exactness": "exact",
            "experiment_id": eid,
            "input_tokens": 10,
            "cost_usd": 1.0,
            "properties": {"litellm_version": version},
        }

    def test_a_priced_record_carries_the_version_that_priced_it(self):
        obs = Observability("sess-1")
        obs.record_converse_usage(
            phase="optimization",
            role="rag_generation",
            model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            usage={"inputTokens": 10, "outputTokens": 5},
        )
        payload = obs.rollup()
        stamped = payload["records"][0]["properties"]["litellm_version"]
        assert stamped == payload["rollup"]["litellm_version"]
        assert payload["rollup"]["litellm_versions_priced"] == [stamped]

    def test_merged_records_priced_by_two_versions_show_both(self):
        obs = Observability("sess-1")
        obs.merge({"records": [self._priced("exp-001", "1.93.0")]})
        obs.merge({"records": [self._priced("exp-002", "1.95.0")]})
        versions = obs.rollup()["rollup"]["litellm_versions_priced"]
        assert versions == ["1.93.0", "1.95.0"]

    def test_records_from_before_the_stamp_show_as_unknown(self):
        old = self._priced("exp-001", "x")
        del old["properties"]
        obs = Observability("sess-1")
        obs.merge({"records": [old]})
        assert obs.rollup()["rollup"]["litellm_versions_priced"] == ["unknown"]

    def test_an_unpriced_record_adds_no_version(self):
        obs = Observability("sess-1")
        obs.record(_rec(role="embeddings", usage=Usage()))  # no token surface
        assert obs.rollup()["rollup"]["litellm_versions_priced"] == []


class TestReload:
    """A long-lived ledger refreshed from a newer S3 copy never overwrites it."""

    def _record(self, eid: str | None, role: str, phase: str) -> Dict[str, Any]:
        return {
            "phase": phase,
            "role": role,
            "model_id": "model-x",
            "exactness": "exact",
            "experiment_id": eid,
            "input_tokens": 10,
            "cost_usd": 1.0,
        }

    def _warm_and_swept(self):
        """A warm ledger holding init + baseline, and the fuller copy a sweep wrote."""
        dropped = {
            "phase": "materialize_0",
            "role": "llm_judge_batch",
            "reason": "dropped_scores",
            "count": 1,
        }
        early = {
            "records": [
                self._record(None, "eda_agent", "initialization"),
                self._record("exp-001", "rag_generation", "optimization"),
            ],
            "degradations": [dropped],
        }
        swept = {
            "records": early["records"]
            + [
                self._record("exp-002", "rag_generation", "optimization"),
                self._record(None, "dspy_optimizer", "optimization"),
            ],
            "degradations": [dropped],
        }
        sink = CollectingSink()
        warm = Observability("sess-1", sinks=[sink])
        warm.merge(early)
        return warm, swept, sink

    def test_checkpoint_after_reload_keeps_every_swept_record(self):
        warm, swept, sink = self._warm_and_swept()
        warm.reload(swept)
        warm.checkpoint()
        written = {
            (r["experiment_id"], r["role"]) for r in sink.payloads[-1]["records"]
        }
        assert written == {
            (None, "eda_agent"),
            ("exp-001", "rag_generation"),
            ("exp-002", "rag_generation"),
            (None, "dspy_optimizer"),
        }

    def test_without_reload_the_warm_copy_would_drop_the_sweep(self):
        # The failure the reload exists for: the stale copy is what gets written.
        warm, _swept, sink = self._warm_and_swept()
        warm.checkpoint()
        assert len(sink.payloads[-1]["records"]) == 2

    def test_reload_does_not_double_count_degradations(self):
        warm, swept, _sink = self._warm_and_swept()
        warm.reload(swept)
        summary = warm.rollup()["rollup"]["degradation_summary"]
        assert summary["dropped_scores"] == 1

    def test_a_record_only_in_memory_survives_the_reload(self):
        # An earlier checkpoint write failed, so S3 never saw this record.
        warm, swept, _sink = self._warm_and_swept()
        warm.record(_rec(phase="reporting", role="results_agent", cost_usd=0.5))
        warm.reload(swept)
        roles = {r["role"] for r in warm.rollup()["records"]}
        assert "results_agent" in roles

    def test_the_reloaded_copy_wins_on_a_shared_key(self):
        warm, swept, _sink = self._warm_and_swept()
        swept["records"][1] = dict(swept["records"][1], input_tokens=999)
        warm.reload(swept)
        exp1 = [r for r in warm.rollup()["records"] if r["experiment_id"] == "exp-001"]
        assert exp1[0]["input_tokens"] == 999


class _NoSuchKey(Exception):
    """An absent-object S3 error, shaped like botocore's."""

    def __init__(self) -> None:
        super().__init__("not found")
        self.response = {"Error": {"Code": "NoSuchKey"}}


class FakeS3:
    """An in-memory S3 with the four calls the shard helpers make."""

    def __init__(self) -> None:
        self.objects: Dict[str, bytes] = {}
        self.deleted: List[str] = []

    def put_object(self, Bucket, Key, Body):  # noqa: N803 - boto3 casing
        self.objects[Key] = Body.encode() if isinstance(Body, str) else Body

    def get_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        if Key not in self.objects:
            raise _NoSuchKey()

        class _Body:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

        return {"Body": _Body(self.objects[Key])}

    def delete_object(self, Bucket, Key):  # noqa: N803 - boto3 casing
        self.objects.pop(Key, None)
        self.deleted.append(Key)

    def get_paginator(self, _operation):
        objects = self.objects

        class _Paginator:
            def paginate(self, Bucket, Prefix):  # noqa: N803 - boto3 casing
                yield {
                    "Contents": [
                        {"Key": k} for k in sorted(objects) if k.startswith(Prefix)
                    ]
                }

        return _Paginator()


@pytest.fixture
def fake_s3(monkeypatch):
    """Point shared.observability's S3 helpers at one in-memory bucket."""
    s3 = FakeS3()

    class _Session:
        def client(self, _name, config=None):
            return s3

    monkeypatch.setattr("shared.observability.get_boto3_session", lambda: _Session())
    return s3


SID = "sess-shard"


class TestShardLifecycle:
    """A shard is the recovery source until the session ledger is durable."""

    def _shard_payload(self, eid, tokens):
        return {
            "records": [
                {
                    "phase": "optimization",
                    "role": "rag_generation",
                    "model_id": "model-x",
                    "exactness": "exact",
                    "experiment_id": eid,
                    "input_tokens": tokens,
                    "cost_usd": 1.0,
                }
            ]
        }

    def test_absent_shard_degrades_and_never_raises(self, fake_s3):
        # The subprocess died before it could write. Reading its shard returns None
        # and the parent records the gap instead of failing the run.
        from shared.observability import read_shard

        obs = Observability(SID)
        assert read_shard("amzn-s3-demo-bucket", SID, "exp-002") is None
        obs.record_degradation("optimization", "rag_generation", "shard_missing")
        payload = obs.rollup()
        assert payload["rollup"]["degradation_summary"]["shard_missing"] == 1

    def test_shard_survives_until_the_ledger_is_checkpointed(self, fake_s3):
        from shared.observability import (
            S3MetricSink,
            delete_shard,
            list_experiment_shards,
            read_shard,
        )

        shard_key = session_key(SID, "sessions", "exp-001")
        fake_s3.put_object(
            Bucket="amzn-s3-demo-bucket",
            Key=shard_key,
            Body=json.dumps(self._shard_payload("exp-001", 700)),
        )
        assert list_experiment_shards("amzn-s3-demo-bucket", SID) == ["exp-001"]

        obs = Observability(SID, sinks=[S3MetricSink("amzn-s3-demo-bucket", SID)])
        obs.merge(read_shard("amzn-s3-demo-bucket", SID, "exp-001"))
        # Merged in memory only — the shard must still be on S3 at this point.
        assert shard_key in fake_s3.objects
        assert session_key(SID) not in fake_s3.objects

        obs.checkpoint()
        assert session_key(SID) in fake_s3.objects
        delete_shard("amzn-s3-demo-bucket", SID, "exp-001")

        assert shard_key not in fake_s3.objects
        assert list_experiment_shards("amzn-s3-demo-bucket", SID) == []
        ledger = json.loads(fake_s3.objects[session_key(SID)])
        assert ledger["records"][0]["input_tokens"] == 700
        assert ledger["rollup"]["by_experiment_usd"]["exp-001"] == 1.0

    def test_deleting_an_already_deleted_shard_is_harmless(self, fake_s3):
        from shared.observability import delete_shard

        delete_shard("amzn-s3-demo-bucket", SID, "exp-009")  # never existed; must not raise


def test_no_code_path_parses_subprocess_stdout_for_token_data():
    """Tokens cross the process boundary through S3 shards, never through stdout.

    The dispatch code does parse stdout for the experiment result. This pins that it
    never reads a token or cost field out of it, so a truncated or interleaved log
    cannot corrupt the ledger.
    """
    import pathlib
    import re

    src = pathlib.Path(__file__).resolve().parents[2] / "src"
    token_fields = (
        "inputTokens",
        "outputTokens",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "usage",
    )
    offenders = []
    for path in (
        src / "ds_agent" / "tools" / "orchestrator_tools.py",
        src / "shared" / "optimize_cli.py",
        src / "shared" / "run_single_experiment.py",
    ):
        for num, line in enumerate(path.read_text().splitlines(), start=1):
            code = line.split("#", 1)[0]
            if not re.search(r"stdout|stderr", code):
                continue
            if any(field in code for field in token_fields):
                offenders.append(f"{path.name}:{num}: {line.strip()}")
    assert not offenders, "stdout is read for token data: " + "; ".join(offenders)


def _duration(obs: Observability, seconds: float, **properties: Any) -> None:
    """Record the baseline experiment's duration the way materialization does."""
    obs.record_value(
        "materialize_0",
        "materialization",
        "ExperimentDurationSeconds",
        seconds,
        "Seconds",
        experiment_id="exp-001",
        **properties,
    )


class TestScalarRecords:
    """Single-number records keep their latest value and stay out of cost totals."""

    def test_a_later_value_replaces_the_earlier_one(self):
        obs = Observability("sess-1")
        _duration(obs, 100.0, node_durations={"kb_creation": 10.0})
        _duration(obs, 250.0, node_durations={"kb_creation": 20.0})
        records = obs.rollup()["records"]
        assert len(records) == 1
        assert records[0]["value"] == 250.0
        assert records[0]["properties"]["node_durations"] == {"kb_creation": 20.0}

    def test_a_value_after_a_ledger_preload_replaces_the_preloaded_one(self):
        earlier = Observability("sess-1")
        _duration(earlier, 100.0)
        obs = Observability("sess-1")
        obs.merge(earlier.rollup())
        _duration(obs, 300.0)
        assert (
            obs.scalar_value(
                "materialize_0",
                "materialization",
                "ExperimentDurationSeconds",
                "exp-001",
            )
            == 300.0
        )

    def test_a_scalar_survives_rollup_merge_reload_and_checkpoint(self):
        source = Observability("sess-1")
        _duration(source, 1698.0)
        merged = Observability("sess-1")
        merged.merge(source.rollup())
        sink = CollectingSink()
        reloaded = Observability("sess-1", sinks=[sink])
        reloaded.reload(merged.rollup())
        reloaded.checkpoint()
        (record,) = sink.payloads[-1]["records"]
        assert record["metric"] == "ExperimentDurationSeconds"
        assert record["value"] == 1698.0
        assert record["unit"] == "Seconds"

    def test_scalar_value_is_none_when_nothing_was_recorded(self):
        assert (
            Observability("sess-1").scalar_value(
                "materialize_0", "materialization", "ExperimentDurationSeconds"
            )
            is None
        )

    def test_scalars_never_touch_token_records_or_cost_totals(self):
        obs = Observability("sess-1")
        obs.record(
            _rec(usage=Usage(input_tokens=10), cost_usd=1.0, phase="materialize_0")
        )
        _duration(obs, 500.0)
        summary = obs.rollup()["rollup"]
        assert summary["exact_total_usd"] == 1.0
        assert summary["by_phase_usd"] == {"materialize_0": 1.0}
        assert [s["metric"] for s in summary["scalars"]] == [
            "ExperimentDurationSeconds"
        ]

    def test_legacy_materialize_phase_still_rolls_up(self):
        """The rollup groups by whatever ``phase`` string a record carries, with no allowlist,
        so a pre-rename ``materialize_N`` ledger rolls up unchanged.
        """
        obs = Observability("sess-1")
        obs.record(
            _rec(usage=Usage(input_tokens=10), cost_usd=0.5, phase="materialize_0")
        )
        obs.record(
            _rec(usage=Usage(input_tokens=10), cost_usd=0.25, phase="materialize_3")
        )
        by_phase = obs.rollup()["rollup"]["by_phase_usd"]
        assert by_phase == {"materialize_0": 0.5, "materialize_3": 0.25}

    def test_token_records_still_add_up_on_a_shared_key(self):
        obs = Observability("sess-1")
        for _ in range(2):
            obs.record(
                _rec(
                    usage=Usage(input_tokens=10),
                    cost_usd=1.0,
                    properties={"judge_calls": 3},
                )
            )
        (record,) = obs.rollup()["records"]
        assert record["input_tokens"] == 20
        assert record["cost_usd"] == 2.0
        assert record["properties"]["judge_calls"] == 6
        assert "metric" not in record

    def test_a_scalar_is_not_priced(self):
        obs = Observability("sess-1")
        _duration(obs, 5.0)
        (record,) = obs.rollup()["records"]
        assert "cost_usd" not in record
        assert "cost_status" not in record.get("properties", {})

    def test_degradations_are_not_attached_to_scalars(self):
        obs = Observability("sess-1")
        _duration(obs, 5.0)
        obs.record_degradation("materialize_0", "materialization", "usage_missing")
        (record,) = obs.rollup()["records"]
        assert "degradations" not in record

    def test_no_scalars_leaves_the_summary_unchanged(self):
        obs = Observability("sess-1")
        obs.record(_rec(usage=Usage(input_tokens=1), cost_usd=0.5))
        assert "scalars" not in obs.rollup()["rollup"]

    def test_disabled_metrics_record_no_scalar(self):
        obs = Observability("sess-1", enabled=False)
        _duration(obs, 5.0)
        assert obs.rollup()["records"] == []


class TestCurrentNode:
    """A shard writer names its running node; the session ledger never does."""

    def test_the_envelope_has_no_node_until_one_is_set(self):
        payload = Observability("sess-1").rollup()
        assert "current_node" not in payload
        assert "updated_at" not in payload

    def test_a_set_node_appears_with_its_time(self):
        obs = Observability("sess-1")
        obs.set_current_node("evaluation")
        payload = obs.rollup()
        assert payload["current_node"] == "evaluation"
        assert payload["updated_at"].endswith("+00:00")
