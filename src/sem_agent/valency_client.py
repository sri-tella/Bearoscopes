"""Streamable-HTTP client for Valency MCP and dual-MCP literature grounding."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from sem_agent.mcp_server import handle_jsonrpc_request


DEFAULT_VALENCY_MCP_URL = "https://labs.valency.io/mcp"

PHYSICS_LITERATURE_QUERIES: dict[str, str] = {
    "um-mems-width": (
        "scanning electron microscopy critical dimension metrology edge detection "
        "MEMS comb finger subpixel secondary electron"
    ),
    "um-asic-pad": (
        "backscattered electron BSE scanning electron microscopy buried semiconductor "
        "passivation penetration 20 kV 25 kV bond pad"
    ),
    "um-tilt-height": (
        "tilted scanning electron microscopy stage tilt 3D height measurement "
        "stereoscopy silicon MEMS aspect ratio"
    ),
    "hunt-broken-wire": (
        "automated semiconductor wafer SEM defect inspection computer vision "
        "DINOv2 anomaly detection interconnect"
    ),
}

DUAL_MCP_CLAUDE_PROMPT = (
    "You have two MCP servers connected: `bearoscopes-sem-agent` and `valency-mcp`.\n"
    "1. Use `bearoscopes-sem-agent` (`sem_run_offline_task`) to run `um-mems-width`, `um-asic-pad`, "
    "`um-tilt-height`, and `hunt-broken-wire` at seed=101.\n"
    "2. Use `valency-mcp` to search peer-reviewed literature grounding:\n"
    "   - 20-25 kV BSE electron penetration depth through passivation vs 4-10 kV ETD surface imaging\n"
    "   - Autonomous SEM autofocus / astigmatism sharpness optimization (Tenengrad / FFT)\n"
    "   - Eucentric tilt 3D SEM height metrology\n"
    "   - DINOv2 / foundation-model anomaly detection in semiconductor wafer SEM inspection\n"
    "3. Save a concise citation-grounded Markdown report with DOI/URL links and BibTeX references to "
    "`docs/valency_literature_grounding.md`."
)


class ValencyAuthError(RuntimeError):
    """Raised when Valency MCP rejects an unauthenticated request (HTTP 401)."""


def _parse_mcp_http_payload(resp: httpx.Response) -> dict[str, Any]:
    """Decode either direct JSON-RPC or Streamable-HTTP SSE (`data: {...}`) responses."""
    ctype = resp.headers.get("content-type", "").lower()
    if "text/event-stream" in ctype or resp.text.lstrip().startswith("event:") or resp.text.lstrip().startswith("data:"):
        last_obj: dict[str, Any] | None = None
        for line in resp.text.splitlines():
            s = line.strip()
            if s.startswith("data:"):
                payload = s[5:].strip()
                if payload and payload != "[DONE]":
                    last_obj = json.loads(payload)
        if last_obj is not None:
            return last_obj
        raise ValueError(f"No JSON-RPC payload found in SSE response: {resp.text[:200]}")
    return dict(resp.json())


class ValencyMCPClient:
    """Minimal Streamable-HTTP JSON-RPC 2.0 client for Valency MCP."""

    def __init__(
        self,
        url: str | None = None,
        access_token: str | None = None,
        http_client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.url = (url or os.environ.get("VALENCY_MCP_URL") or DEFAULT_VALENCY_MCP_URL).strip()
        self.access_token = (
            access_token if access_token is not None else os.environ.get("VALENCY_ACCESS_TOKEN", "")
        ).strip()
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout, follow_redirects=True)
        self._session_id: str | None = None
        self._req_id = 0

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "ValencyMCPClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _rpc(self, method: str, params: dict[str, Any] | None = None, notify: bool = False) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self._req_id += 1
            body["id"] = self._req_id

        resp = self._http.post(self.url, headers=headers, json=body)
        if resp.status_code == 401:
            raise ValencyAuthError(
                f"Valency MCP ({self.url}) requires OAuth authentication (HTTP 401). "
                "Sign in interactively via Claude Code (`claude` -> `/mcp` -> `valency-mcp`) "
                "or set VALENCY_ACCESS_TOKEN in your environment."
            )
        resp.raise_for_status()
        if "mcp-session-id" in resp.headers:
            self._session_id = resp.headers["mcp-session-id"]
        if notify or not resp.text.strip():
            return {}
        data = _parse_mcp_http_payload(resp)
        if "error" in data:
            raise RuntimeError(f"Valency MCP error for {method}: {data['error']}")
        return dict(data.get("result") or {})

    def initialize(self) -> dict[str, Any]:
        res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "bearoscopes-valency-client", "version": "0.1.0"},
            },
        )
        self._rpc("notifications/initialized", notify=True)
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._rpc("tools/list", {})
        return list(res.get("tools") or [])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments})


def _pick_search_tool(tools: list[dict[str, Any]]) -> tuple[str, str]:
    """Select the best literature search tool and query parameter name from Valency tools/list."""
    ranked = sorted(
        tools,
        key=lambda t: (
            0 if "search" in str(t.get("name", "")).lower() else 1,
            0 if "paper" in str(t.get("name", "")).lower() else 1,
        ),
    )
    if not ranked:
        raise RuntimeError("Valency MCP returned zero tools.")
    chosen = ranked[0]
    props = dict(chosen.get("inputSchema", {}).get("properties") or {})
    for cand in ("query", "q", "search_query", "keywords", "text"):
        if cand in props:
            return str(chosen["name"]), cand
    req = list(chosen.get("inputSchema", {}).get("required") or [])
    if req:
        return str(chosen["name"]), str(req[0])
    if props:
        return str(chosen["name"]), next(iter(props))
    return str(chosen["name"]), "query"


def _extract_tool_text(call_res: dict[str, Any]) -> str:
    parts = [
        str(c.get("text", ""))
        for c in (call_res.get("content") or [])
        if isinstance(c, dict) and c.get("type") == "text"
    ]
    return "\n".join(p for p in parts if p).strip() or json.dumps(call_res, indent=2)


def run_dual_mcp_grounding(
    tasks: list[str],
    seed: int,
    client: ValencyMCPClient,
    output_md: Path,
) -> dict[str, Any]:
    """Run local bearoscopes-sem-agent MCP tasks and ground each modality via Valency MCP."""
    client.initialize()
    tools = client.list_tools()
    search_tool, query_param = _pick_search_tool(tools)

    sem_rows: list[dict[str, Any]] = []
    lit_sections: list[dict[str, str]] = []
    for cid in tasks:
        rpc_resp = handle_jsonrpc_request({
            "jsonrpc": "2.0",
            "id": cid,
            "method": "tools/call",
            "params": {"name": "sem_run_offline_task", "arguments": {"challenge_id": cid, "seed": seed}},
        })
        assert rpc_resp is not None
        sem_data = json.loads(rpc_resp["result"]["content"][0]["text"])
        sem_rows.append(sem_data)

        query = PHYSICS_LITERATURE_QUERIES.get(
            cid, f"scanning electron microscopy {sem_data.get('specimen', '')} {sem_data.get('task_kind', '')}"
        )
        val_res = client.call_tool(search_tool, {query_param: query})
        lit_sections.append({
            "challenge_id": cid,
            "query": query,
            "tool": search_tool,
            "response": _extract_tool_text(val_res),
        })

    lines = [
        "# Dual-MCP Literature Grounding Report (`bearoscopes-sem-agent` + `valency-mcp`)",
        "",
        f"- **SEM MCP Server:** `bearoscopes-sem-agent` (`sem-agent mcp-serve`, seed `{seed}`)",
        f"- **Valency MCP Endpoint:** `{client.url}` (tool: `{search_tool}`)",
        "",
        "## 1. Autonomous SEM MCP Run Telemetry",
        "",
        "| Challenge ID | Specimen | Task Kind | Result | Error | Actions | Touch Alarms |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for r in sem_rows:
        status = "PASS" if r.get("correct") else "FAIL"
        lines.append(
            f"| `{r.get('challenge_id')}` | `{r.get('specimen')}` | `{r.get('task_kind')}` | "
            f"**{status}** | `{r.get('error')}` | {r.get('actions_used')} | {r.get('touch_alarms')} |"
        )
    lines.extend(["", "## 2. Valency MCP Literature Grounding", ""])
    for sec in lit_sections:
        lines.extend([
            f"### `{sec['challenge_id']}`",
            f"- **Query (`{sec['tool']}`):** `{sec['query']}`",
            "",
            sec["response"],
            "",
        ])

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines))
    return {"sem_runs": len(sem_rows), "valency_queries": len(lit_sections), "output_md": str(output_md)}
