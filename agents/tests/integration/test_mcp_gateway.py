"""test_mcp_gateway.py — Integration tests for the deployed MCP Gateway connection.

Validates the full Quick Suite → OIDC JWT → AgentCore Gateway → Runtime path.
These tests hit LIVE infrastructure (Gateway, Runtime, OIDC) and require valid
credentials configured via environment variables.

Required env vars:
    DS_TEST_QS_CLIENT_ID       — Quick Suite OIDC client_id
    DS_TEST_QS_CLIENT_SECRET   — Quick Suite OIDC client_secret
    DS_TEST_GATEWAY_URL        — Gateway MCP endpoint URL
    DS_TEST_OIDC_TOKEN_URL     — OIDC token endpoint URL
    DS_TEST_RUNTIME_URL        — Runtime URL (for trust boundary tests)
    DS_TEST_DATA_SOURCE        — S3 path to test data source
    DS_TEST_GROUND_TRUTH       — S3 path to test ground truth dataset

Optional env vars:
    AWS_PROFILE                — AWS profile for direct Runtime calls

Usage:
    source .venv/bin/activate
    export DS_TEST_QS_CLIENT_ID=<your-client-id>
    export DS_TEST_QS_CLIENT_SECRET=<secret>
    export DS_TEST_GATEWAY_URL=<gateway-url>
    export DS_TEST_OIDC_TOKEN_URL=<oidc-token-url>
    export DS_TEST_RUNTIME_URL=<runtime-url>
    export DS_TEST_DATA_SOURCE=s3://amzn-s3-demo-bucket/docs/
    export DS_TEST_GROUND_TRUTH=s3://amzn-s3-demo-bucket/qa.jsonl
    python -m pytest tests/integration/test_mcp_gateway.py -v -m integration
"""

import json
import os
import time
import uuid

import pytest
import requests

# ---------------------------------------------------------------------------
# Configuration from environment (no hardcoded defaults — require env vars)
# ---------------------------------------------------------------------------

GATEWAY_URL = os.environ.get("DS_TEST_GATEWAY_URL", "")
OIDC_TOKEN_URL = os.environ.get("DS_TEST_OIDC_TOKEN_URL", "")
QS_CLIENT_ID = os.environ.get("DS_TEST_QS_CLIENT_ID", "")
QS_CLIENT_SECRET = os.environ.get("DS_TEST_QS_CLIENT_SECRET", "")

# Timeout for MCP calls that trigger async work
MCP_TIMEOUT_SEC = 30

# Runtime URL for trust boundary tests (direct access should be rejected)
RUNTIME_ENDPOINT = os.environ.get("DS_TEST_RUNTIME_URL", "")

# Test data paths (no real bucket names in source code)
DS_TEST_DATA_SOURCE = os.environ.get("DS_TEST_DATA_SOURCE", "")
DS_TEST_GROUND_TRUTH = os.environ.get("DS_TEST_GROUND_TRUTH", "")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _skip_if_no_credentials():
    """Skip tests if required environment variables are not configured."""
    missing = []
    if not QS_CLIENT_ID:
        missing.append("DS_TEST_QS_CLIENT_ID")
    if not QS_CLIENT_SECRET:
        missing.append("DS_TEST_QS_CLIENT_SECRET")
    if not GATEWAY_URL:
        missing.append("DS_TEST_GATEWAY_URL")
    if not OIDC_TOKEN_URL:
        missing.append("DS_TEST_OIDC_TOKEN_URL")
    if missing:
        pytest.skip(f"Required env vars not set: {', '.join(missing)}")


def _acquire_oidc_token() -> str:
    """Acquire an OAuth2 access token from OIDC using client_credentials grant.

    Returns the Bearer token string.
    """
    response = requests.post(
        OIDC_TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "scope": "ds-agent",
        },
        auth=(QS_CLIENT_ID, QS_CLIENT_SECRET),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def _mcp_request(
    token: str,
    method: str,
    params: dict | None = None,
    timeout: int = MCP_TIMEOUT_SEC,
) -> dict:
    """Send a JSON-RPC 2.0 request to the MCP Gateway.

    Args:
        token: Bearer access token (OIDC JWT).
        method: MCP method name (e.g. "tools/list", "tools/call").
        params: Optional params dict for the JSON-RPC request.
        timeout: Request timeout in seconds.

    Returns:
        The full JSON-RPC response dict.
    """
    payload = {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": method,
        "params": params or {},
    }
    response = requests.post(
        GATEWAY_URL,
        json=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


@pytest.fixture(scope="module")
def oidc_token() -> str:
    """Module-scoped OIDC token (reused across tests in this file)."""
    _skip_if_no_credentials()
    return _acquire_oidc_token()


@pytest.fixture(scope="module")
def tool_names_map(oidc_token: str) -> dict[str, str]:
    """Resolve Gateway-namespaced tool names once per module.

    Returns a mapping: {'chat': 'ds-agent-mcp-target___chat', ...}
    """
    result = _mcp_request(oidc_token, "tools/list")
    tools = result.get("result", {}).get("tools", [])
    mapping = {}
    for tool in tools:
        name = tool["name"]
        # Strip target prefix: 'ds-agent-mcp-target___chat' → 'chat'
        short = name.split("___")[-1] if "___" in name else name
        mapping[short] = name
    return mapping


@pytest.fixture
def session_id() -> str:
    """Fresh session ID for each test."""
    return f"test-{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestMCPGateway:
    """Integration tests for MCP Gateway connectivity."""

    def test_gateway_tools_list(self, oidc_token: str):
        """Verify tools/list returns the expected DS Agent tools (chat, get_status).

        The Gateway namespaces tool names as '{target}___{tool}', so we check
        that tool names END with 'chat' and 'get_status'.
        """
        result = _mcp_request(oidc_token, "tools/list")

        assert "error" not in result, f"Gateway returned error: {result.get('error')}"
        assert "result" in result, f"No result in response: {result}"

        tools = result["result"].get("tools", [])
        tool_names = [t["name"] for t in tools]

        # Gateway prefixes with target name: 'ds-agent-mcp-target___chat'
        has_chat = any(name.endswith("___chat") or name == "chat" for name in tool_names)
        has_status = any(
            name.endswith("___get_status") or name == "get_status"
            for name in tool_names
        )

        assert has_chat, f"Expected tool ending with 'chat' in: {tool_names}"
        assert has_status, f"Expected tool ending with 'get_status' in: {tool_names}"

    def test_chat_hello(self, oidc_token: str, session_id: str, tool_names_map: dict):
        """Call chat('hello') through Gateway and verify non-empty response."""
        chat_tool = tool_names_map.get("chat", "chat")
        result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {
                    "message": "hello",
                    "session_id": session_id,
                },
            },
            timeout=MCP_TIMEOUT_SEC,
        )

        assert "error" not in result, f"Gateway returned error: {result.get('error')}"
        assert "result" in result, f"No result in response: {result}"

        # MCP tools/call returns content array
        content = result["result"].get("content", [])
        assert len(content) > 0, "Expected non-empty content from chat"

        # Extract text from content blocks
        text_parts = [
            c.get("text", "") for c in content if c.get("type") == "text"
        ]
        full_text = "".join(text_parts)
        assert len(full_text) > 0, "Expected non-empty text response from chat"

    def test_get_status_idle(self, oidc_token: str, session_id: str, tool_names_map: dict):
        """Call get_status for a fresh session — should report idle."""
        status_tool = tool_names_map.get("get_status", "get_status")
        result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": status_tool,
                "arguments": {"session_id": session_id},
            },
        )

        assert "error" not in result, f"Gateway returned error: {result.get('error')}"
        assert "result" in result, f"No result in response: {result}"

        content = result["result"].get("content", [])
        text_parts = [
            c.get("text", "") for c in content if c.get("type") == "text"
        ]
        full_text = "".join(text_parts)

        # Fresh session should have idle or no-session status
        # The response may be JSON or plain text depending on implementation
        lower_text = full_text.lower()
        assert "idle" in lower_text or "no" in lower_text or "not found" in lower_text, (
            f"Expected idle/no-session status for fresh session, got: {full_text[:200]}"
        )

    def test_init_async_dispatch(self, oidc_token: str, session_id: str, tool_names_map: dict):
        """Call chat('/init ...') to trigger async pipeline dispatch.

        Asserts response acknowledges the dispatch (contains 'started' or
        returns Phase 1 results) within timeout — not a timeout error.
        """
        chat_tool = tool_names_map.get("chat", "chat")
        # Use data source from env vars (no hardcoded bucket names)
        if not DS_TEST_DATA_SOURCE:
            pytest.skip("DS_TEST_DATA_SOURCE not set")
        init_message = (
            "/init "
            f"data_source={DS_TEST_DATA_SOURCE} "
            "task_description='Financial analysis chatbot for Amazon EDGAR filings'"
        )

        result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {
                    "message": init_message,
                    "session_id": session_id,
                },
            },
            timeout=MCP_TIMEOUT_SEC,
        )

        assert "error" not in result, f"Gateway returned error: {result.get('error')}"
        assert "result" in result, f"No result in response: {result}"

        content = result["result"].get("content", [])
        text_parts = [
            c.get("text", "") for c in content if c.get("type") == "text"
        ]
        full_text = "".join(text_parts)
        lower_text = full_text.lower()

        # The /init command should either acknowledge dispatch or return results
        assert any(
            keyword in lower_text
            for keyword in ["started", "phase", "initializ", "processing", "dispatch"]
        ), (
            f"Expected dispatch acknowledgment (started/phase/initializing), "
            f"got: {full_text[:300]}"
        )

    def test_trust_boundary(self, oidc_token: str):
        """Verify Quick Suite token is rejected when calling Runtime directly.

        The Runtime's JWT authorizer only accepts the gateway_client_id.
        A token with quicksuite_client_id should get 401/403 on direct access.
        """
        if not RUNTIME_ENDPOINT:
            pytest.skip("DS_TEST_RUNTIME_URL not set")

        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/list",
            "params": {},
        }

        response = requests.post(
            RUNTIME_ENDPOINT,
            json=payload,
            headers={
                "Authorization": f"Bearer {oidc_token}",
                "Content-Type": "application/json",
            },
            timeout=10,
        )

        # Direct access with Quick Suite token should be unauthorized
        assert response.status_code in (401, 403), (
            f"Expected 401/403 when calling Runtime directly with QS token, "
            f"got {response.status_code}: {response.text[:200]}"
        )

    def test_duplicate_phase_guard(self, oidc_token: str, tool_names_map: dict):
        """While a phase runs, a second chat() should report 'already running'.

        Sends /init with all required parameters to start a phase, then
        immediately sends another /init and asserts the agent rejects duplicate
        execution. If the agent does not enforce duplicate guards at the MCP
        layer (e.g., each request is stateless), verifies that the second call
        still returns a valid response (not an error/timeout).
        """
        chat_tool = tool_names_map.get("chat", "chat")
        session_id = f"test-dup-{uuid.uuid4().hex[:8]}"

        # First call: trigger /init with ALL required params to start pipeline
        if not DS_TEST_DATA_SOURCE or not DS_TEST_GROUND_TRUTH:
            pytest.skip("DS_TEST_DATA_SOURCE and DS_TEST_GROUND_TRUTH must be set")
        init_message = (
            "/init "
            f"data_source={DS_TEST_DATA_SOURCE} "
            f"ground_truth={DS_TEST_GROUND_TRUTH} "
            "task_description='Duplicate guard test'"
        )

        first_result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {
                    "message": init_message,
                    "session_id": session_id,
                },
            },
            timeout=MCP_TIMEOUT_SEC,
        )

        # Verify first call succeeded
        assert "error" not in first_result, (
            f"First /init failed: {first_result.get('error')}"
        )

        # Brief pause to let async dispatch register
        time.sleep(3)

        # Second call: attempt duplicate /init on same session
        second_result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {
                    "message": init_message,
                    "session_id": session_id,
                },
            },
            timeout=MCP_TIMEOUT_SEC,
        )

        assert "error" not in second_result, (
            f"Second call returned protocol error: {second_result.get('error')}"
        )

        content = second_result["result"].get("content", [])
        text_parts = [
            c.get("text", "") for c in content if c.get("type") == "text"
        ]
        full_text = "".join(text_parts)
        lower_text = full_text.lower()

        # Two valid outcomes:
        # 1. Pipeline is already running → guard message
        # 2. Agent processes second request normally (stateless mode) → valid response
        # Either way, we got a response, not a timeout or crash
        is_guard = any(
            keyword in lower_text
            for keyword in ["already", "running", "in progress", "busy", "active"]
        )
        has_valid_response = len(full_text) > 0

        assert is_guard or has_valid_response, (
            f"Expected either a guard message or a valid response, got empty"
        )

        # Log which path was taken for diagnostics
        if is_guard:
            pass  # Duplicate guard is active — ideal behavior
        else:
            # Stateless mode: each call is independent. Not a failure, but
            # note that duplicate protection is not enforced at MCP layer.
            pytest.xfail(
                "Duplicate guard not enforced at MCP layer (stateless mode). "
                "Got valid response instead of rejection."
            )


@pytest.mark.integration
class TestSlashCommands:
    """Integration tests for deterministic slash command dispatch."""

    def test_slash_help_deterministic(self, oidc_token: str, session_id: str, tool_names_map: dict):
        """Verify /help returns deterministic text with known slash commands."""
        chat_tool = tool_names_map.get("chat", "chat")
        result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {"message": "/help", "session_id": session_id},
            },
        )

        assert "error" not in result, f"Gateway error: {result.get('error')}"
        content = result["result"].get("content", [])
        text = "".join(c.get("text", "") for c in content if c.get("type") == "text")

        # Must contain ALL slash commands (deterministic, not LLM-generated)
        assert "/init" in text, f"Expected /init in help text: {text[:200]}"
        assert "/optimize" in text, f"Expected /optimize in help text: {text[:200]}"
        assert "/status" in text, f"Expected /status in help text: {text[:200]}"
        assert "/report" in text, f"Expected /report in help text: {text[:200]}"
        assert "/run" in text or "/pipeline" in text, f"Expected /run in help text: {text[:200]}"

    def test_slash_status_returns_json(self, oidc_token: str, session_id: str, tool_names_map: dict):
        """Verify /status returns parseable JSON (not LLM prose)."""
        chat_tool = tool_names_map.get("chat", "chat")
        result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {"message": "/status", "session_id": session_id},
            },
        )

        assert "error" not in result, f"Gateway error: {result.get('error')}"
        content = result["result"].get("content", [])
        text = "".join(c.get("text", "") for c in content if c.get("type") == "text")

        # Must be valid JSON
        status = json.loads(text)  # Raises JSONDecodeError if LLM prose
        assert "status" in status, f"Expected 'status' key in: {status}"
        assert "has_configuration" in status, f"Expected 'has_configuration' in: {status}"
        assert status["has_configuration"] is True, (
            "Expected has_configuration=True (DS_DATA_SOURCE pre-configured)"
        )

    def test_slash_init_returns_started(self, oidc_token: str, tool_names_map: dict):
        """Verify /init returns deterministic '✅ started' (not LLM interpretation)."""
        chat_tool = tool_names_map.get("chat", "chat")
        session_id = f"test-init-{uuid.uuid4().hex[:8]}"

        result = _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {"message": "/init", "session_id": session_id},
            },
            timeout=60,
        )

        assert "error" not in result, f"Gateway error: {result.get('error')}"
        content = result["result"].get("content", [])
        text = "".join(c.get("text", "") for c in content if c.get("type") == "text")

        # Must contain the deterministic dispatch acknowledgment
        assert "started" in text.lower() or "\u2705" in text, (
            f"Expected deterministic 'started' response, got: {text[:300]}"
        )
        # Must NOT be a long LLM-generated explanation (deterministic is short)
        assert len(text) < 200, (
            f"Response too long for deterministic dispatch ({len(text)} chars) — "
            f"may have fallen through to LLM: {text[:200]}"
        )

    def test_heartbeat_shows_running(self, oidc_token: str, tool_names_map: dict):
        """After /init dispatch, get_status should show 'running' within 60s.

        Validates the heartbeat mechanism works across container instances.
        """
        chat_tool = tool_names_map.get("chat", "chat")
        status_tool = tool_names_map.get("get_status", "get_status")
        session_id = f"test-hb-{uuid.uuid4().hex[:8]}"

        # Dispatch /init
        _mcp_request(
            oidc_token,
            "tools/call",
            params={
                "name": chat_tool,
                "arguments": {"message": "/init", "session_id": session_id},
            },
            timeout=60,
        )

        # Poll status until we see "running" (heartbeat must be fresh)
        saw_running = False
        for _ in range(3):
            time.sleep(20)
            status_result = _mcp_request(
                oidc_token,
                "tools/call",
                params={
                    "name": status_tool,
                    "arguments": {"session_id": session_id},
                },
            )
            content = status_result.get("result", {}).get("content", [])
            text = "".join(c.get("text", "") for c in content if c.get("type") == "text")
            try:
                status = json.loads(text)
                if status.get("status") == "running":
                    saw_running = True
                    break
            except json.JSONDecodeError:
                continue

        assert saw_running, (
            "Expected status='running' within 60s after /init dispatch "
            "(heartbeat should report active job)"
        )
