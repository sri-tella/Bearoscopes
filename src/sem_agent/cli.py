"""CLI entrypoint for Universal SEM Agent (`uv run sem-agent ...`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

import httpx
from semtwin import Client, TwinError

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig, EnvSecrets
from sem_agent.env_wrapper import patient_call
from sem_agent.sim.local_sem import LocalSEMSession, build_benchmark_suite
from sem_agent.task_spec import parse_task_deterministic


def _enable_http2(client: Client, timeout: float = 35.0) -> None:
    """Configure persistent keep-alive httpx transport (HTTP/1.1 avoids HTTP/2 stream stalls)."""
    old = client.http
    client.http = httpx.Client(
        http2=False,
        base_url=client.url,
        headers={"X-API-Key": client.key},
        timeout=httpx.Timeout(connect=10.0, read=timeout, write=20.0, pool=15.0),
        limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=30.0),
    )
    old.close()


def _cmd_inspect(args: argparse.Namespace) -> int:
    sec = EnvSecrets.from_env()
    key = sec.key_for_track(args.track)
    if not sec.semtwin_url or not key:
        print(f"SEMTWIN_URL and track {args.track} API key must be set in .env", file=sys.stderr)
        return 1
    info = Client.info(sec.semtwin_url)
    c = Client(sec.semtwin_url, key)
    try:
        me = c.me()
        chs = c.challenges()
        print(f"Server: {info['name']} v{info['version']}")
        print(f"Team/Operator: {me['team']} / {me['operator']} (competition={me['competition']['slug']})")
        print(f"Challenges ({len(chs)}):")
        practice_specs: list[dict[str, Any]] = []
        for ch in chs:
            b = ch["budget"]
            cid = ch["id"]
            pts = ch.get("points")
            print(
                f"  - {cid:26s} | {ch['specimen']:10s} | {ch['answer']:7s} | "
                f"pts={str(pts):5s} | restart={ch.get('restart')} | status={ch['status']} | attempts={b['attempts']}"
            )
            if pts == 0 or ch.get("restart") is True or cid.startswith("try-"):
                practice_specs.append(c.challenge(cid))
        if getattr(args, "dump_practice", None) and practice_specs:
            p = Path(args.dump_practice)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(practice_specs, indent=2))
            print(f"Saved {len(practice_specs)} practice challenge spec(s) to {p}")
    finally:
        c.close()
    return 0


def _cmd_benchmark_local(args: argparse.Namespace) -> int:
    sec = EnvSecrets.from_env()
    verify_vlm = getattr(args, "verify_vlm", False)
    cfg = AgentConfig(
        llm_backend=args.llm,
        use_dinov2=not args.no_dino,
        always_verify_vlm=verify_vlm,
        max_llm_calls=30 if verify_vlm else 5,
        verbose=args.verbose,
    )
    agent = UniversalSEMAgent(config=cfg, secrets=sec)
    tasks = build_benchmark_suite(seed=args.seed)
    if args.limit and args.limit > 0:
        tasks = tasks[: args.limit]

    passed = 0
    total_score = 0.0
    print(f"{'Challenge':26s} | {'Specimen':9s} | {'Result':7s} | {'RelErr/Dist':12s} | {'Acts':4s} | {'Wall(s)':7s} | {'Score':7s}")
    print("-" * 92)
    for t in tasks:
        sess = LocalSEMSession(
            specimen=t.specimen,
            seed=t.seed,
            challenge=t.challenge,
            truth=t.truth,
        )
        res = agent.solve(sess, t.challenge, dry_run=False)
        ok = bool(res.submission_reply.get("correct"))
        score = float(res.submission_reply.get("score", 0.0))
        if ok:
            passed += 1
        total_score += score

        if t.challenge["answer"] == "measure":
            err = abs(float(res.answer["value"]) - float(t.truth["value"])) / max(abs(float(t.truth["value"])), 1e-18)
            err_str = f"{err * 100:.2f}%"
        else:
            import math
            err = math.hypot(float(res.answer["x"]) - float(t.truth["x"]), float(res.answer["y"]) - float(t.truth["y"]))
            err_str = f"{err * 1e6:.2f} um"

        status_str = "PASS" if ok else "FAIL"
        print(
            f"{t.challenge['id']:26s} | {t.specimen:9s} | {status_str:7s} | {err_str:12s} | "
            f"{res.actions_used:4d} | {res.wall_elapsed_s:7.2f} | {score:7.1f}"
        )

    print("-" * 92)
    print(
        f"Passed: {passed}/{len(tasks)} | Total Score: {total_score:.1f} | "
        f"LLM Calls: {agent.vlm.calls_used} | LLM Cost: ${agent.vlm.estimated_cost_usd:.4f} | "
        f"LLM Latency: {agent.vlm.total_latency_s:.2f}s"
    )
    return 0 if passed == len(tasks) else 1


def _cmd_test_sandbox(args: argparse.Namespace) -> int:
    sec = EnvSecrets.from_env()
    key = sec.key_for_track(args.track)
    if not sec.semtwin_url or not key:
        print(f"SEMTWIN_URL and track {args.track} key must be set in .env", file=sys.stderr)
        return 1
    c = Client(sec.semtwin_url, key, timeout=90.0)
    _enable_http2(c, timeout=35.0)
    sess = None
    try:
        for i in range(6):
            try:
                sess = c.session(specimen=args.specimen, seed=args.seed)
                break
            except TwinError as e:
                if e.status in (429, 503):
                    time.sleep(min(float(e.retry_after or 5.0), 15.0))
                else:
                    raise
        if sess is None:
            print("Remote sandbox server busy (503) after retries.")
            return 2

        dummy_challenge = {
            "id": f"sandbox-{args.specimen}",
            "brief": f"Sandbox dry-run alignment and metrology check on {args.specimen}.",
            "specimen": args.specimen,
            "answer": "measure",
            "answer_format": {"type": "measure", "tolerance": 0.05, "tolerance_unit": "relative"},
            "budget": {"time": 300.0, "actions": 120, "attempts": 1},
            "timing": "wall",
        }
        cfg = AgentConfig(llm_backend=args.llm, use_dinov2=not args.no_dino)
        agent = UniversalSEMAgent(config=cfg, secrets=sec)
        res = agent.solve(sess, dummy_challenge, dry_run=True)
        print(json.dumps({
            "challenge_id": res.challenge_id,
            "actions_used": res.actions_used,
            "frames_acquired": res.frames_acquired,
            "wall_elapsed_s": round(res.wall_elapsed_s, 2),
            "touch_alarms": res.touch_alarms,
            "answer_dry_run": res.answer,
        }, indent=2))
        return 0
    finally:
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass
        c.close()


def _cmd_run_challenge(args: argparse.Namespace) -> int:
    if not args.i_understand_one_attempt and not args.practice:
        print(
            "Refusing to run scored 1-attempt challenge without --i-understand-one-attempt (or --practice for 0-pt tasks).",
            file=sys.stderr,
        )
        return 2
    sec = EnvSecrets.from_env()
    key = sec.key_for_track(args.track)
    if not sec.semtwin_url or not key:
        print(f"SEMTWIN_URL and track {args.track} key must be set in .env", file=sys.stderr)
        return 1
    c = Client(sec.semtwin_url, key, timeout=90.0)
    _enable_http2(c, timeout=35.0)
    cfg = AgentConfig(
        llm_backend=args.llm,
        use_dinov2=not getattr(args, "no_dino", False),
        enforce_scored_budget=getattr(args, "scored_budget", False),
    )
    agent = UniversalSEMAgent(config=cfg, secrets=sec)
    sess = None
    is_practice = False
    run_status: str | None = None
    try:
        ch_desc = patient_call(lambda: c.challenge(args.challenge_id))
        is_practice = (
            ch_desc.get("points") == 0
            or ch_desc.get("restart") is True
            or args.challenge_id.startswith("try-")
            or "practice" in str(ch_desc.get("title", "")).lower()
        )
        if args.practice and not args.i_understand_one_attempt and not is_practice:
            print(
                f"Refusing '{args.challenge_id}': not a 0-pt/restartable Practice challenge (points={ch_desc.get('points')}, restart={ch_desc.get('restart')}).",
                file=sys.stderr,
            )
            return 2
        if is_practice and ch_desc.get("restart") is True and ch_desc.get("status") not in ("available", None) and (getattr(args, "restart", False) or ch_desc.get("status") in ("open", "solved", "failed", "expired")):
            patient_call(lambda: c.request("POST", f"/v1/challenges/{args.challenge_id}/restart"))
            ch_desc = patient_call(lambda: c.challenge(args.challenge_id))
        sess = patient_call(lambda: c.start(args.challenge_id))
        res = agent.solve(sess, ch_desc, dry_run=args.dry_run)
        run_status = str((res.submission_reply or {}).get("status", ""))
        print(json.dumps({
            "challenge_id": res.challenge_id,
            "answer": res.answer,
            "submission": res.submission_reply,
            "confidence": round(res.confidence, 3),
            "actions_used": res.actions_used,
            "wall_elapsed_s": round(res.wall_elapsed_s, 2),
            "touch_alarms": res.touch_alarms,
        }, indent=2))
        return 0
    finally:
        if sess is not None:
            if is_practice and run_status in ("open", "", None):
                try:
                    sess.give_up()
                except Exception:
                    pass
            try:
                sess.close()
            except Exception:
                pass
        c.close()


def _cmd_register_3_2(args: argparse.Namespace) -> int:
    sec = EnvSecrets.from_env()
    if not sec.semtwin_url or not sec.invite_code_3_2:
        print("SEMTWIN_URL and invite_code_3_2 must be set in .env", file=sys.stderr)
        return 1
    kwargs = {"team_code": sec.invite_code_3_2} if args.join else {"invite": sec.invite_code_3_2}
    reg = Client.register(sec.semtwin_url, args.team, args.operator, kind="agent", **kwargs)
    env_path = Path(".env")
    existing = env_path.read_text() if env_path.exists() else ""
    lines = [ln for ln in existing.splitlines() if not ln.startswith("SEMTWIN_KEY_3_2=") and not ln.startswith("SEMTWIN_TEAM_CODE_3_2=")]
    lines.append(f"SEMTWIN_KEY_3_2={str(reg)}")
    if getattr(reg, "team_code", None):
        lines.append(f"SEMTWIN_TEAM_CODE_3_2={reg.team_code}")
    env_path.write_text("\n".join(lines) + "\n")
    print(f"Registered operator '{args.operator}' in team '{args.team}' for Challenge 3.2 and saved SEMTWIN_KEY_3_2 to .env.")
    return 0


def _cmd_claude_demo(args: argparse.Namespace) -> int:
    from dataclasses import asdict
    from sem_agent.llm.claude_tool_agent import ClaudeToolSEMAgent

    sec = EnvSecrets.from_env()
    if not sec.anthropic_api_key:
        print("ANTHROPIC_API_KEY (or ANT_KEY) must be set in .env for claude-demo", file=sys.stderr)
        return 1
    cfg = AgentConfig(llm_backend="claude")
    agent = ClaudeToolSEMAgent(config=cfg, secrets=sec)
    suite = {t.challenge["id"]: t for t in build_benchmark_suite(seed=args.seed)}
    wanted = [s.strip() for s in args.tasks.split(",") if s.strip()]
    missing = [cid for cid in wanted if cid not in suite]
    if missing:
        print(f"Unknown task(s): {missing}. Available: {sorted(suite)}", file=sys.stderr)
        return 1

    results = []
    print(f"Model: {cfg.claude_model}")
    print(f"{'Challenge':20s} | {'Specimen':9s} | {'Result':6s} | {'Error':10s} | {'Tools':5s} | {'Acts':4s} | {'Wall(s)':7s} | {'Cost($)':7s}")
    print("-" * 88)
    for cid in wanted:
        t = suite[cid]
        sess = LocalSEMSession(specimen=t.specimen, seed=t.seed, challenge=t.challenge, truth=t.truth)
        res = agent.solve(sess, t.challenge, truth=t.truth)
        results.append(res)
        status = "PASS" if res.correct else "FAIL"
        print(
            f"{res.challenge_id:20s} | {res.specimen:9s} | {status:6s} | {res.error_str:10s} | "
            f"{res.tool_calls:5d} | {res.actions_used:4d} | {res.wall_elapsed_s:7.2f} | {res.estimated_cost_usd:7.4f}"
        )

    passed = sum(1 for r in results if r.correct)
    tot_cost = sum(r.estimated_cost_usd for r in results)
    tot_wall = sum(r.wall_elapsed_s for r in results)
    tot_tools = sum(r.tool_calls for r in results)
    tot_alarms = sum(r.touch_alarms for r in results)
    print("-" * 88)
    print(
        f"Passed: {passed}/{len(results)} | Tool Calls: {tot_tools} | "
        f"Touch Alarms: {tot_alarms} | Total Wall: {tot_wall:.2f}s | Total Cost: ${tot_cost:.4f}"
    )
    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([asdict(r) for r in results], indent=2))
    return 0 if passed == len(results) else 1


def _cmd_mcp_serve(args: argparse.Namespace) -> int:
    from sem_agent.mcp_server import serve_stdio
    return serve_stdio()


def _cmd_valency_ground(args: argparse.Namespace) -> int:
    from sem_agent.valency_client import DUAL_MCP_CLAUDE_PROMPT, ValencyAuthError, ValencyMCPClient, run_dual_mcp_grounding

    if args.dry_run_prompt:
        print("1. Launch Claude Code in this directory and authenticate `valency-mcp` once via `/mcp`:")
        print("     claude")
        print("2. Paste this dual-MCP prompt:")
        print("---")
        print(DUAL_MCP_CLAUDE_PROMPT)
        return 0

    tasks = [s.strip() for s in args.tasks.split(",") if s.strip()]
    with ValencyMCPClient(url=args.url) as client:
        try:
            rep = run_dual_mcp_grounding(tasks, seed=args.seed, client=client, output_md=Path(args.output))
        except ValencyAuthError as exc:
            print(f"Auth required: {exc}", file=sys.stderr)
            print("\nInteractive Claude Code dual-MCP prompt:\n" + DUAL_MCP_CLAUDE_PROMPT, file=sys.stderr)
            return 2
    print(json.dumps(rep, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sem-agent", description="Universal SEM Autonomous Agent CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="Read-only inspection of remote server & challenges")
    p_insp.add_argument("--track", choices=["3.3", "3.2"], default="3.3")
    p_insp.add_argument("--dump-practice", default="")
    p_insp.set_defaults(func=_cmd_inspect)

    p_bm = sub.add_parser("benchmark-local", help="Run offline physics benchmark (16 metrology + 4 defect hunt)")
    p_bm.add_argument("--llm", choices=["rule", "mlx", "kodiak", "minimax", "claude"], default="rule")
    p_bm.add_argument("--seed", type=int, default=101)
    p_bm.add_argument("--limit", type=int, default=0)
    p_bm.add_argument("--no-dino", action="store_true")
    p_bm.add_argument("--verify-vlm", action="store_true", help="Force VLM visual QA verification on every task")
    p_bm.add_argument("--verbose", action="store_true")
    p_bm.set_defaults(func=_cmd_benchmark_local)

    p_sb = sub.add_parser("test-sandbox", help="Run dry-run test against unscored remote sandbox")
    p_sb.add_argument("--track", choices=["3.3", "3.2"], default="3.3")
    p_sb.add_argument("--specimen", default="mems")
    p_sb.add_argument("--seed", type=int, default=7)
    p_sb.add_argument("--llm", choices=["rule", "mlx", "kodiak", "minimax", "claude"], default="rule")
    p_sb.add_argument("--no-dino", action="store_true")
    p_sb.set_defaults(func=_cmd_test_sandbox)

    p_rc = sub.add_parser("run-challenge", help="Run a challenge (0-pt --practice or explicit --i-understand-one-attempt)")
    p_rc.add_argument("challenge_id")
    p_rc.add_argument("--track", choices=["3.3", "3.2"], default="3.3")
    p_rc.add_argument("--llm", choices=["rule", "mlx", "kodiak", "minimax", "claude"], default="claude")
    p_rc.add_argument("--no-dino", action="store_true")
    p_rc.add_argument("--dry-run", action="store_true")
    p_rc.add_argument("--practice", action="store_true")
    p_rc.add_argument("--restart", action="store_true", help="Restart a restartable 0-pt Practice challenge before starting")
    p_rc.add_argument("--scored-budget", action="store_true", help="Clamp budget to scored limits (150 actions, 600s) during practice")
    p_rc.add_argument("--i-understand-one-attempt", action="store_true")
    p_rc.set_defaults(func=_cmd_run_challenge)

    p_reg = sub.add_parser("register-3-2", help="Register Challenge 3.2 operator with invite_code_3_2")
    p_reg.add_argument("--team", required=True)
    p_reg.add_argument("--operator", required=True)
    p_reg.add_argument("--join", action="store_true", help="Join an existing team using invite_code_3_2 as team_code")
    p_reg.set_defaults(func=_cmd_register_3_2)

    p_cd = sub.add_parser("claude-demo", help="Run native Anthropic tool_use SEM agent on offline physics twin")
    p_cd.add_argument(
        "--tasks",
        default="um-mems-width,um-asic-pad,um-tilt-height,hunt-broken-wire",
        help="Comma-separated offline physics twin challenge IDs",
    )
    p_cd.add_argument("--seed", type=int, default=101)
    p_cd.add_argument("--save-json", default="")
    p_cd.set_defaults(func=_cmd_claude_demo)

    p_mcp = sub.add_parser("mcp-serve", help="Run stdio MCP server exposing offline SEM tools")
    p_mcp.set_defaults(func=_cmd_mcp_serve)

    p_val = sub.add_parser("valency-ground", help="Run dual-MCP SEM execution + Valency MCP literature grounding")
    p_val.add_argument("--tasks", default="um-mems-width,um-asic-pad,um-tilt-height,hunt-broken-wire")
    p_val.add_argument("--seed", type=int, default=101)
    p_val.add_argument("--output", default="docs/valency_literature_grounding.md")
    p_val.add_argument("--url", default="https://labs.valency.io/mcp")
    p_val.add_argument("--dry-run-prompt", action="store_true", help="Print interactive Claude Code dual-MCP OAuth prompt")
    p_val.set_defaults(func=_cmd_valency_ground)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
