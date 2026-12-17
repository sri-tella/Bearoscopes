"""Lightweight stdio Model Context Protocol (MCP) server for Universal SEM Agent."""

from __future__ import annotations

import json
import math
import sys
from typing import Any, TextIO

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig
from sem_agent.sim.local_sem import LocalSEMSession, build_benchmark_suite
from sem_agent.task_spec import parse_task_deterministic


MCP_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "sem_list_tasks",
        "description": "List all 20 offline SEM physics twin benchmark tasks (16 Challenge 3.3 metrology + 4 Challenge 3.2 defect hunt).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seed": {"type": "integer", "default": 101},
            },
        },
    },
    {
        "name": "sem_compile_brief",
        "description": "Compile a natural-language SEM challenge brief into a deterministic TaskSpec with physics routing policy.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "challenge_id": {"type": "string"},
                "specimen": {"type": "string"},
                "brief": {"type": "string"},
                "answer_type": {"type": "string", "enum": ["measure", "locate"]},
            },
            "required": ["brief"],
        },
    },
    {
        "name": "sem_run_offline_task",
        "description": "Run UniversalSEMAgent end-to-end on any offline physics twin task and return accuracy, score, actions, and touch alarms.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "challenge_id": {"type": "string"},
                "seed": {"type": "integer", "default": 101},
            },
            "required": ["challenge_id"],
        },
    },
    {
        "name": "sem_check_safety_bounds",
        "description": "Validate proposed microscope controls (wd, hv, tilt, mag) against safety guardrails (wd >= wdMin + 0.5 mm).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "wd": {"type": "number"},
                "wd_min": {"type": "number", "default": 0.004},
                "hv": {"type": "number"},
                "tilt": {"type": "number"},
                "mag": {"type": "number"},
            },
        },
    },
]


def _call_mcp_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "sem_list_tasks":
        seed = int(args.get("seed", 101))
        tasks = build_benchmark_suite(seed=seed)
        items = [
            {
                "id": t.challenge["id"],
                "specimen": t.specimen,
                "answer_type": t.challenge["answer"],
                "brief": t.challenge["brief"],
            }
            for t in tasks
        ]
        return {"tasks": items, "count": len(items)}

    if name == "sem_compile_brief":
        ch = {
            "id": args.get("challenge_id", "custom-task"),
            "specimen": args.get("specimen", ""),
            "brief": args["brief"],
            "answer": args.get("answer_type", "measure"),
        }
        spec = parse_task_deterministic(ch)
        return spec.model_dump(mode="json")

    if name == "sem_run_offline_task":
        cid = str(args["challenge_id"])
        seed = int(args.get("seed", 101))
        tasks = {t.challenge["id"]: t for t in build_benchmark_suite(seed=seed)}
        if cid not in tasks:
            raise ValueError(f"Unknown challenge_id '{cid}'. Available: {sorted(tasks)}")
        t = tasks[cid]
        sess = LocalSEMSession(specimen=t.specimen, seed=t.seed, challenge=t.challenge, truth=t.truth)
        agent = UniversalSEMAgent(config=AgentConfig(llm_backend="rule", use_dinov2=False))
        res = agent.solve(sess, t.challenge, dry_run=False)
        if t.challenge["answer"] == "measure":
            err = abs(float(res.answer["value"]) - float(t.truth["value"])) / max(abs(float(t.truth["value"])), 1e-18)
            err_label = f"{err * 100:.3f}%"
        else:
            err = math.hypot(float(res.answer["x"]) - float(t.truth["x"]), float(res.answer["y"]) - float(t.truth["y"]))
            err_label = f"{err * 1e6:.3f} um"
        return {
            "challenge_id": cid,
            "specimen": t.specimen,
            "task_kind": res.task_kind,
            "correct": bool(res.submission_reply.get("correct")),
            "score": float(res.submission_reply.get("score", 0.0)),
            "error": err_label,
            "actions_used": res.actions_used,
            "touch_alarms": res.touch_alarms,
            "answer": res.answer,
        }

    if name == "sem_check_safety_bounds":
        wd_min = float(args.get("wd_min", 0.004))
        floor = wd_min + 0.0005
        warnings: list[str] = []
        clamped: dict[str, Any] = {}
        if "wd" in args:
            wd = float(args["wd"])
            if wd < floor:
                warnings.append(f"wd={wd:.5f} m violates safety floor {floor:.5f} m (wdMin + 0.5 mm)")
            clamped["wd"] = max(wd, floor)
        if "hv" in args:
            hv = float(args["hv"])
            clamped["hv"] = min(max(hv, 500.0), 30000.0)
            if clamped["hv"] != hv:
                warnings.append(f"hv clamped to [500, 30000] V: {clamped['hv']}")
        if "tilt" in args:
            tilt = float(args["tilt"])
            clamped["tilt"] = min(max(tilt, -0.7854), 0.7854)
            if clamped["tilt"] != tilt:
                warnings.append(f"tilt clamped to [-0.7854, 0.7854] rad: {clamped['tilt']}")
        if "mag" in args:
            mag = float(args["mag"])
            clamped["mag"] = min(max(mag, 50.0), 200000.0)
        return {"safe": len(warnings) == 0, "warnings": warnings, "clamped": clamped}

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP request; return response dict or None for notifications."""
    req_id = req.get("id")
    method = str(req.get("method", ""))
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if req_id is None and method.startswith("notifications/"):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "bearoscopes-sem-agent", "version": "0.1.0"},
            }
        elif method == "tools/list":
            result = {"tools": MCP_TOOLS}
        elif method == "tools/call":
            tname = str(params.get("name", ""))
            targs = dict(params.get("arguments") or {})
            out = _call_mcp_tool(tname, targs)
            result = {"content": [{"type": "text", "text": json.dumps(out, indent=2)}], "isError": False}
        elif method == "ping":
            result = {}
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": f"{type(exc).__name__}: {exc}"})}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
        }


def serve_stdio(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Run line-delimited JSON-RPC 2.0 MCP server over stdio."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for raw in in_stream:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
            continue
        resp = handle_jsonrpc_request(req)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
    return 0
