"""Unit tests for the single S3 session reader and the heartbeat rules on top of it.

A live optimization run reported `/status` as "idle" while its own heartbeat was
43 seconds old against a 180-second threshold. The cause was a read that returned
None for three different reasons (bucket unset, object absent, read failed) with no
log line telling them apart, and callers reading None as "nothing is running". These
tests pin the distinction: an absent object stays quiet, a failed read says so, and
a phase running on a worker this process cannot see still reports as running.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from ds_agent.session_store import (
    HEARTBEAT_STALE_THRESHOLD_SEC,
    heartbeat_age_seconds,
    is_heartbeat_fresh,
    load_session_document,
    running_state_from_state_data,
)

LOGGER_NAME = "ds_agent.session_store"


def _ts(age_seconds: float) -> str:
    """ISO 8601 UTC timestamp `age_seconds` in the past."""
    return (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()


@pytest.fixture
def bucket(monkeypatch):
    """Configure a bucket name so the reader gets past its bucket check."""
    monkeypatch.setenv("DS_S3_BUCKET", "amzn-s3-demo-test-bucket")
    return "amzn-s3-demo-test-bucket"


def _patched_s3(get_object_result=None, get_object_error=None):
    """Patch the boto3 seam session_store imports and return the mock s3 client."""
    mock_s3 = MagicMock()
    if get_object_error is not None:
        mock_s3.get_object.side_effect = get_object_error
    else:
        mock_s3.get_object.return_value = get_object_result
    session_patch = patch("ds_agent.utils.aws.get_boto3_session")
    config_patch = patch("ds_agent.utils.aws.get_boto3_client_config")
    return mock_s3, session_patch, config_patch


class TestLoadSessionDocument:
    """The reader must distinguish "nothing saved" from "could not look"."""

    def test_returns_parsed_json(self, bucket):
        mock_s3, session_patch, config_patch = _patched_s3(
            get_object_result={"Body": BytesIO(b'{"running_phase": "optimization"}')}
        )
        with session_patch as mock_session, config_patch:
            mock_session.return_value.client.return_value = mock_s3
            result = load_session_document("sess-1", "pipeline_state.json")

        assert result == {"running_phase": "optimization"}
        mock_s3.get_object.assert_called_once_with(
            Bucket="amzn-s3-demo-test-bucket", Key="sessions/sess-1/pipeline_state.json"
        )

    def test_unset_bucket_returns_none_without_calling_s3(self, monkeypatch):
        monkeypatch.delenv("DS_S3_BUCKET", raising=False)
        with patch("ds_agent.utils.aws.get_boto3_session") as mock_session:
            assert load_session_document("sess-1", "pipeline_state.json") is None
            mock_session.assert_not_called()

    def test_absent_object_logs_at_debug_not_warning(self, bucket, caplog):
        """A session that has not saved yet is normal and must not raise alarm."""
        error = ClientError(
            {"Error": {"Code": "NoSuchKey", "Message": "The key does not exist"}},
            "GetObject",
        )
        mock_s3, session_patch, config_patch = _patched_s3(get_object_error=error)
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            with session_patch as mock_session, config_patch:
                mock_session.return_value.client.return_value = mock_s3
                assert load_session_document("sess-1", "pipeline_state.json") is None

        levels = {r.levelno for r in caplog.records if r.name == LOGGER_NAME}
        assert logging.WARNING not in levels
        assert logging.DEBUG in levels

    def test_failed_read_logs_a_warning_naming_key_and_consequence(self, bucket, caplog):
        """The defect this module exists for: a swallowed read left no trace at all."""
        error = ClientError(
            {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}}, "GetObject"
        )
        mock_s3, session_patch, config_patch = _patched_s3(get_object_error=error)
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            with session_patch as mock_session, config_patch:
                mock_session.return_value.client.return_value = mock_s3
                assert load_session_document("sess-1", "pipeline_state.json") is None

        warnings = [
            r for r in caplog.records if r.name == LOGGER_NAME and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        message = warnings[0].getMessage()
        assert "sessions/sess-1/pipeline_state.json" in message
        assert "AccessDenied" in message

    def test_malformed_json_is_a_warning_not_a_crash(self, bucket, caplog):
        mock_s3, session_patch, config_patch = _patched_s3(
            get_object_result={"Body": BytesIO(b"not json at all")}
        )
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            with session_patch as mock_session, config_patch:
                mock_session.return_value.client.return_value = mock_s3
                assert load_session_document("sess-1", "pipeline_state.json") is None

        assert any(
            r.levelno == logging.WARNING for r in caplog.records if r.name == LOGGER_NAME
        )


class TestHeartbeatAge:
    """The staleness rule that decides running from interrupted."""

    def test_absent_heartbeat_has_no_age(self):
        assert heartbeat_age_seconds("") is None
        assert is_heartbeat_fresh("") is False

    def test_fresh_heartbeat(self):
        age = heartbeat_age_seconds(_ts(43.4))
        assert age is not None
        assert 43 <= age < 60
        assert is_heartbeat_fresh(_ts(43.4)) is True

    def test_the_reported_defect_case_is_fresh(self):
        """43.4s against a 180s threshold: the run that was reported idle."""
        assert 43.4 < HEARTBEAT_STALE_THRESHOLD_SEC
        assert is_heartbeat_fresh(_ts(43.4)) is True

    def test_at_the_threshold_is_still_fresh(self):
        assert is_heartbeat_fresh(_ts(HEARTBEAT_STALE_THRESHOLD_SEC - 1)) is True

    def test_past_the_threshold_is_stale(self):
        assert is_heartbeat_fresh(_ts(HEARTBEAT_STALE_THRESHOLD_SEC + 1)) is False

    def test_trailing_z_offset_parses(self):
        ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        assert is_heartbeat_fresh(ts) is True

    def test_naive_timestamp_is_read_as_utc(self):
        """A writer that dropped the offset must not make the subtraction raise."""
        naive = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        age = heartbeat_age_seconds(naive)
        assert age is not None
        assert abs(age) < 60

    def test_unparseable_timestamp_warns_and_reads_as_interrupted(self, caplog):
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            assert heartbeat_age_seconds("last tuesday") is None
        assert any(
            r.levelno == logging.WARNING for r in caplog.records if r.name == LOGGER_NAME
        )
        assert is_heartbeat_fresh("last tuesday") is False


class TestRunningStateFromStateData:
    """Classifying persisted state, which is the only cross-worker signal."""

    def test_no_running_phase_means_nothing_in_flight(self):
        assert running_state_from_state_data({}) is None
        assert running_state_from_state_data({"running_phase": ""}) is None

    def test_fresh_heartbeat_means_running(self):
        state = {"running_phase": "optimization", "heartbeat_ts": _ts(10)}
        assert running_state_from_state_data(state) == ("running", "optimization")

    def test_stale_heartbeat_means_interrupted(self):
        state = {
            "running_phase": "optimization",
            "heartbeat_ts": _ts(HEARTBEAT_STALE_THRESHOLD_SEC + 120),
        }
        assert running_state_from_state_data(state) == ("interrupted", "optimization")

    def test_running_phase_with_no_heartbeat_is_interrupted(self):
        state = {"running_phase": "materialization"}
        assert running_state_from_state_data(state) == ("interrupted", "materialization")
