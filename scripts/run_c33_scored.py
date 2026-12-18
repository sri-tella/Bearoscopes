"""Official 1-attempt Challenge 3.3 scored runner with transport hardening and forensic logging."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from dotenv import load_dotenv
from semtwin import Client

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig, EnvSecrets
from sem_agent.env_wrapper import patient_call


def _make_scored_client(url: str, key: str) -> Client:
    c = Client(url, key, timeout=90.0)
    old = c.http
    c.http = httpx.Client(
        http2=False,
        base_url=c.url,
        headers={"X-API-Key": c.key},
        timeout=httpx.Timeout(connect=15.0, read=90.0, write=30.0, pool=30.0),
        limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=15.0),
    )
    old.close()
    return c


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Challenge 3.3 scored challenges safely (1 attempt each).")
    parser.add_argument("--key-env", required=True, help="Env var holding operator API key.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for telemetry and summary.")
    parser.add_argument("--i-understand-one-attempt", action="store_true", help="Required safety confirmation.")
    parser.add_argument("--only", default="", help="Optional comma-separated challenge IDs to run.")
    args = parser.parse_args()

    if not args.i_understand_one_attempt:
        print("Refusing to run scored 1-attempt challenges without --i-understand-one-attempt.", file=sys.stderr)
        return 2

    load_dotenv()
    url = os.environ.get("SEMTWIN_URL", "https://virtual-sem-hackathon.bracara-photonics.com")
    key = os.environ.get(args.key_env, "")
    if not key:
        print(f"Missing required API key env var: {args.key_env}", file=sys.stderr)
        return 1

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sec = replace(EnvSecrets.from_env(), semtwin_url=url, semtwin_key=key)
    c = _make_scored_client(url, key)
    rows: list[dict[str, Any]] = []

    try:
        ch_list = patient_call(lambda: [ch for ch in c.challenges() if str(ch.get("id", "")).startswith("um-")])
        agent = UniversalSEMAgent(
            config=AgentConfig(
                llm_backend="rule",
                use_dinov2=False,
                enforce_scored_budget=True,
                save_telemetry_dir=args.out_dir,
            ),
            secrets=sec,
        )
        print(f"Loaded {len(ch_list)} Challenge 3.3 tasks for {args.key_env}.", flush=True)

        for ch_meta in ch_list:
            cid = str(ch_meta["id"])
            if only_set is not None and cid not in only_set:
                continue
            ch_desc = patient_call(lambda cid=cid: c.challenge(cid))
            left = int(ch_desc.get("attempts_left", 0) or 0)
            if left <= 0:
                print(f"  SKIP {cid:24s} (attempts_left=0, best={ch_desc.get('best')})", flush=True)
                continue

            sess = patient_call(lambda cid=cid: c.start(cid))
            try:
                res = agent.solve(sess, ch_desc, dry_run=False)
            finally:
                try:
                    sess.close()
                except Exception:
                    pass

            rep = res.submission_reply or {}
            score = float(rep.get("score") or (rep.get("run") or {}).get("score") or 0.0)
            correct = rep.get("correct")
            if correct is None and isinstance(rep.get("run"), dict):
                correct = rep["run"].get("correct")
            status = str(rep.get("status", ""))
            row = {
                "id": cid,
                "specimen": res.task_kind,
                "value": float(res.answer.get("value", 0.0)),
                "score": score,
                "correct": bool(correct) if correct is not None else (score > 0.0),
                "status": status,
                "actions": int(res.actions_used),
                "frames": int(res.frames_acquired),
                "wall_s": round(float(res.wall_elapsed_s), 2),
                "sim_s": round(float(res.sim_elapsed_s), 2),
                "alarms": int(res.touch_alarms),
                "reply": rep,
            }
            rows.append(row)
            (args.out_dir / "summary.json").write_text(json.dumps({"key_env": args.key_env, "rows": rows}, indent=2))
            print(
                f"  {cid:24s} | sc={score:7.2f} ok={str(row['correct']):5s} st={status:8s} "
                f"| acts={row['actions']:2d} fr={row['frames']:2d} wall={row['wall_s']:5.2f}s sim={row['sim_s']:5.2f}s alm={row['alarms']} "
                f"| val={row['value']:.6e}",
                flush=True,
            )

        me = patient_call(c.me)
        lb = patient_call(c.leaderboard)
        open_s = c.sessions()
        assert len(open_s) == 0, f"Leaked sessions: {open_s}"
        tot_sc = sum(r["score"] for r in rows)
        passed = sum(1 for r in rows if r["correct"])
        print(f"\n=== TOKEN SUMMARY ({args.key_env}): {passed}/{len(rows)} correct | RUN SUM={tot_sc:.2f} | me.score={me.get('score')} ===", flush=True)
        ops = lb.get("operators", [])[:5] if isinstance(lb, dict) else []
        tms = lb.get("teams", [])[:5] if isinstance(lb, dict) else []
        print("Top operators:", ops, flush=True)
        print("Top teams:", tms, flush=True)
        (args.out_dir / "summary.json").write_text(
            json.dumps({"key_env": args.key_env, "me": me, "rows": rows, "top_operators": ops, "top_teams": tms}, indent=2)
        )
    finally:
        for s_obj in c.sessions():
            try:
                s_obj.close()
            except Exception:
                pass
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
