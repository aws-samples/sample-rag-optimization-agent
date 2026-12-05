"""Unit tests for spec 22 session-access hardening (F-2 interim + R-1 guards).

Covers the offline-testable units: the shared pattern, the load_session_document
choke-point rejection, the removed /sessions command, and the /resume own-session
guard. read_artifact's allowlist and /health's id-stripping are exercised by the
live integration test (tasks.md 7.2), since both are coupled to the running server.
"""

from __future__ import annotations

from ds_agent.command_parser import parse_message
from ds_agent.constants import SESSION_ID_PATTERN
from ds_agent.session_store import load_session_document


def test_pattern_accepts_valid_and_rejects_malformed():
    assert SESSION_ID_PATTERN.match("e2e30med4x2a1020")
    assert SESSION_ID_PATTERN.match("session_20261019_new")
    assert not SESSION_ID_PATTERN.match("../other")
    assert not SESSION_ID_PATTERN.match("a/b/pipeline_state")
    assert not SESSION_ID_PATTERN.match("")


def test_load_session_document_rejects_malformed_before_s3():
    # The pattern check runs before get_s3_bucket(), so a malformed id returns None
    # with no network — a valid foreign id is not special-cased (that is accepted residual).
    assert load_session_document("../other-session", "pipeline_state.json") is None
    assert load_session_document("a/b", "pipeline_state.json") is None


def test_load_session_document_raises_on_malformed_when_asked():
    import pytest

    with pytest.raises(ValueError):
        load_session_document("../x", "pipeline_state.json", raise_on_error=True)


def test_sessions_is_no_longer_a_command():
    parsed = parse_message("/sessions")
    assert parsed is None or parsed.action != "sessions"
    parsed_list = parse_message("/list")
    assert parsed_list is None or parsed_list.action != "sessions"


def test_resume_refuses_a_foreign_session():
    from ds_agent.mcp_server import _resume_session

    out = _resume_session("someone-elses-session", "my-session")
    assert "only /resume your own" in out


def test_resume_rejects_a_malformed_target():
    from ds_agent.mcp_server import _resume_session

    out = _resume_session("../x", "../x")
    # Malformed target returns the not-found message, never reaching S3.
    assert "../x" in out
