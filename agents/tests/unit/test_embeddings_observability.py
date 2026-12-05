"""Unit tests for the embeddings volume record on the KB ingestion path.

Embeddings have no token surface: Bedrock embeds server-side during
``start_ingestion_job`` and reports only document counts. So the record carries a
document count and no cost, and a reuse — which re-embeds nothing — books nothing.
"""

import pytest

from shared.config import DSConfig
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.models import ExperimentConfig
from shared.observability import Observability

KB_ID = "TESTKB00001"


class FakeIngestionWorkflow:
    """Stands in for BedrockKBIngestionWorkflow; returns a canned ingestion result."""

    result = {}

    def __init__(self, **_kwargs):
        pass

    def run_full_ingestion(self, config):
        return dict(FakeIngestionWorkflow.result)


@pytest.fixture(autouse=True)
def fake_workflow(monkeypatch):
    """Replace the ingestion workflow in the orchestrator's namespace."""
    monkeypatch.setattr(
        "shared.materialization_orchestrator.BedrockKBIngestionWorkflow",
        FakeIngestionWorkflow,
    )


def _ingest(result):
    """Run the ingest node against a canned result and return the ledger's records."""
    FakeIngestionWorkflow.result = result
    obs = Observability("test-session")
    orchestrator = MaterializationOrchestrator(
        config=DSConfig(),
        session_id="test-session",
        observability=obs,
        experiment_id="exp-001",
    )
    orchestrator._ingest_kb_node(
        experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
        split_results={},
        phase_key="materialize_0",
    )
    return obs.rollup()


class TestEmbeddingsVolumeRecord:
    def test_fresh_ingestion_records_the_document_count_and_no_cost(self):
        payload = _ingest(
            {
                "kb_id": KB_ID,
                "success": True,
                "retrieval_validated": True,
                "reused": False,
                "documents_indexed": 11,
            }
        )
        records = [r for r in payload["records"] if r["role"] == "embeddings"]
        assert len(records) == 1
        assert records[0]["exactness"] == "exact"
        assert records[0]["properties"]["documents_embedded"] == 11
        assert "input_tokens" not in records[0]
        assert "output_tokens" not in records[0]
        assert records[0].get("cost_usd") is None
        # A volume line, never a cost class.
        assert payload["rollup"]["embeddings_documents_embedded"] == 11
        assert "embeddings" not in payload["rollup"]["by_role_usd"]

    def test_reused_kb_records_no_embedding_at_all(self):
        # A cache hit re-embeds nothing, so counting it would inflate the volume.
        payload = _ingest(
            {
                "kb_id": KB_ID,
                "success": True,
                "retrieval_validated": True,
                "reused": True,
                "documents_indexed": 11,
            }
        )
        assert [r for r in payload["records"] if r["role"] == "embeddings"] == []
        assert "embeddings_documents_embedded" not in payload["rollup"]
