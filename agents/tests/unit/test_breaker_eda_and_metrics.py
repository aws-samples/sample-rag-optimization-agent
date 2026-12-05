"""Unit tests for group-7 EDA document errors and group-8 breaker metrics.

Covers the classified EDA error row, the BDA poll failing on a ClientError status,
the per-error-class EDA degradation grouping, and the ActiveKnowledgeBases scalar.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ds_agent.tools.eda_tools import (
    _error_result,
    _poll_bda_job,
    _record_document_degradations,
)
from shared.observability import Observability


class _ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class TestErrorResult:
    """D25: an error row carries a classified error_class and the botocore code."""

    def test_a_client_error_is_classified(self):
        row = _error_result(
            s3_uri="s3://amzn-s3-demo-bucket/doc.pdf",
            error="denied",
            exc=_ClientError("AccessDeniedException"),
        )
        assert row["error_class"] == "iam_permission"
        assert row["error_code"] == "AccessDeniedException"

    def test_a_non_exception_failure_is_unknown(self):
        row = _error_result(
            s3_uri="s3://amzn-s3-demo-bucket/doc.xyz",
            error="Unsupported file extension: .xyz",
        )
        assert row["error_class"] == "unknown"
        assert row["error_code"] == ""


class TestPollBdaClientError:
    """D25: a ClientError BDA status fails the poll with the service's message."""

    def test_client_error_status_raises_with_detail(self):
        client = MagicMock()
        client.get_data_automation_status.return_value = {
            "status": "ClientError",
            "errorType": "ServiceError",
            "errorMessage": "input document is corrupt",
        }
        with pytest.raises(RuntimeError, match="BDA job failed with status:") as exc:
            _poll_bda_job(client, {}, "arn:bda:job")
        assert "input document is corrupt" in str(exc.value)


class TestRecordDocumentDegradations:
    """D25/Property 13: non-success rows group by error class into degradations."""

    def test_rows_group_by_error_class(self):
        observability = MagicMock()
        results = [
            {"status": "success"},
            {"status": "error", "error_class": "iam_permission"},
            {"status": "error", "error_class": "iam_permission"},
            {"status": "error", "error_class": "unknown"},
            {"status": "partial"},  # BDA completed, no standard output
        ]
        _record_document_degradations(observability, results)
        calls = {
            c.kwargs["reason"]: c.kwargs["count"]
            for c in observability.record_degradation.call_args_list
        }
        assert calls == {"iam_permission": 2, "unknown": 1, "no_standard_output": 1}
        for c in observability.record_degradation.call_args_list:
            assert c.kwargs["phase"] == "eda"
            assert c.kwargs["role"] == "bda"

    def test_all_success_records_nothing(self):
        observability = MagicMock()
        _record_document_degradations(observability, [{"status": "success"}])
        observability.record_degradation.assert_not_called()


class TestActiveKnowledgeBases:
    """D26: one ActiveKnowledgeBases value per run; a second run replaces it."""

    def _orchestrator(self, obs):
        from shared.optimization_orchestrator import OptimizationOrchestrator

        inst = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        inst.ctx = type("Ctx", (), {"observability": obs})()
        return inst

    def _patch_kb_count(self, monkeypatch, pages):
        class _Paginator:
            def paginate(self, **_kw):
                return iter(pages)

        agent = MagicMock()
        agent.get_paginator.return_value = _Paginator()
        session = MagicMock()
        session.client.return_value = agent
        monkeypatch.setattr(
            "shared.optimization_orchestrator.get_boto3_session", lambda: session
        )
        monkeypatch.setattr(
            "shared.optimization_orchestrator.get_boto3_client_config", lambda: None
        )

    def _active_record(self, obs):
        actives = [
            r
            for r in obs.rollup()["records"]
            if r.get("metric") == "ActiveKnowledgeBases"
        ]
        return actives

    def test_records_the_count_and_a_second_run_replaces_it(self, monkeypatch):
        obs = Observability("sess-kb")
        inst = self._orchestrator(obs)

        self._patch_kb_count(
            monkeypatch,
            [{"knowledgeBaseSummaries": [{}, {}]}, {"knowledgeBaseSummaries": [{}]}],
        )
        inst._record_active_knowledge_bases()
        actives = self._active_record(obs)
        assert len(actives) == 1
        assert actives[0]["value"] == 3

        # A second run with a different count replaces the same key, not appends.
        self._patch_kb_count(monkeypatch, [{"knowledgeBaseSummaries": [{}]}])
        inst._record_active_knowledge_bases()
        actives = self._active_record(obs)
        assert len(actives) == 1
        assert actives[0]["value"] == 1

    def test_a_listing_failure_records_a_degradation(self, monkeypatch):
        obs = MagicMock()
        inst = self._orchestrator(obs)
        session = MagicMock()
        session.client.side_effect = _ClientError("AccessDeniedException")
        monkeypatch.setattr(
            "shared.optimization_orchestrator.get_boto3_session", lambda: session
        )
        monkeypatch.setattr(
            "shared.optimization_orchestrator.get_boto3_client_config", lambda: None
        )
        inst._record_active_knowledge_bases()
        obs.record_degradation.assert_called_once()
        assert (
            obs.record_degradation.call_args.kwargs["step"] == "active_knowledge_bases"
        )
        obs.record_value.assert_not_called()
