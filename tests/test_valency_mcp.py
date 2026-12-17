"""Offline unit tests for .mcp.json dual-MCP config and ValencyMCPClient."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from sem_agent.valency_client import ValencyAuthError, ValencyMCPClient, run_dual_mcp_grounding


def test_repo_mcp_json_has_dual_servers_without_absolute_paths() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / ".mcp.json"
    data = json.loads(cfg_path.read_text())
    servers = data["mcpServers"]
    assert "bearoscopes-sem-agent" in servers
    assert "valency-mcp" in servers
    assert servers["valency-mcp"]["url"] == "https://labs.valency.io/mcp"
    raw = cfg_path.read_text()
    assert "/Users/" not in raw and "/home/" not in raw


def test_valency_client_401_raises_clear_oauth_guidance() -> None:
    transport = httpx.MockTransport(
        lambda req: httpx.Response(401, json={"error": {"code": -32001, "message": "Missing Authorization"}})
    )
    http = httpx.Client(transport=transport)
    client = ValencyMCPClient(http_client=http)
    with pytest.raises(ValencyAuthError, match="OAuth"):
        client.initialize()


def test_valency_client_parses_sse_and_runs_dual_mcp_grounding(tmp_path: Path) -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer test-token"
        body = json.loads(req.content.decode("utf-8"))
        method = body["method"]
        req_id = body.get("id")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"mcp-session-id": "sess-1", "content-type": "application/json"},
                json={"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202, text="")
        if method == "tools/list":
            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "search_papers",
                            "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                        }
                    ]
                },
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"event: message\ndata: {json.dumps(payload)}\n\n",
            )
        if method == "tools/call":
            q = body["params"]["arguments"]["query"]
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"- Cited Paper for `{q[:32]}` (DOI: 10.1000/mock)"}],
                        "isError": False,
                    },
                },
            )
        raise AssertionError(f"Unexpected method: {method}")

    http = httpx.Client(transport=httpx.MockTransport(_handler))
    client = ValencyMCPClient(access_token="test-token", http_client=http)
    out_md = tmp_path / "valency_grounding.md"
    rep = run_dual_mcp_grounding(["um-mems-width", "um-asic-pad"], seed=101, client=client, output_md=out_md)
    assert rep["sem_runs"] == 2
    assert rep["valency_queries"] == 2
    text = out_md.read_text()
    assert "um-mems-width" in text and "um-asic-pad" in text
    assert "10.1000/mock" in text
