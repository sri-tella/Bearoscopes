"""Turnkey UK-runner preflight, Practice gate, and final Challenge 3.2 submission runner."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from semtwin import Client

from sem_agent.config import EnvSecrets

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"

PRACTICE_TASKS = [
    "try-hunt-patch-unetched",
    "try-hunt-patch-etched",
    "try-hunt-pad-crack",
    "try-hunt-particle-find",
    "try-hunt-particle-size",
    "try-hunt-track-short",
    "try-hunt-track-crack",
    "try-hunt-gap-particle",
    "try-hunt-cone-angle",
]

# Canary first (fast, ~15-19 actions) to validate live UK t_charged before running remaining 8 tasks
SCORED_TASKS = [
    "hunt-patch-etched",
    "hunt-patch-unetched",
    "hunt-pad-crack",
    "hunt-particle-find",
    "hunt-particle-size",
    "hunt-track-short",
    "hunt-track-crack",
    "hunt-gap-particle",
    "hunt-cone-angle",
]


def _extract_drift_nm(stage_meta: str) -> float:
    m = re.search(r"charge drift\s+([0-9.]+)\s*(nm|um)", stage_meta, re.I)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * (1000.0 if m.group(2).lower() == "um" else 1.0)


def cmd_check_uk() -> int:
    sec = EnvSecrets.from_env()
    key = sec.key_for_track("3.2")
    if not sec.semtwin_url or not key:
        print("ERROR: SEMTWIN_URL or SEMTWIN_KEY_3_2 missing in .env", file=sys.stderr)
        return 1
    c = Client(sec.semtwin_url, key)
    try:
        # Warm-up + 5-sample RTT benchmark (never prints any key)
        me = c.me()
        rtts_ms: list[float] = []
        for _ in range(5):
            t0 = time.monotonic()
            c.me()
            rtts_ms.append((time.monotonic() - t0) * 1000.0)
        sessions = c.sessions()
        chs = c.challenges()
    finally:
        c.close()

    team = me.get("team")
    op = me.get("operator")
    comp = (me.get("competition") or {}).get("slug")
    med_rtt = statistics.median(rtts_ms)
    hunt = [ch for ch in chs if ch["id"].startswith("hunt-")]
    avail = [ch["id"] for ch in hunt if ch.get("status") == "available"]

    print(f"Identity:    team={team} | operator={op} | kind={me.get('kind')} | comp={comp}")
    print(f"RTT samples: {[round(x, 1) for x in rtts_ms]} ms | median={med_rtt:.1f} ms")
    print(f"Sessions:    open={len(sessions)}")
    print(f"Hunt tasks:  available={len(avail)}/{len(hunt)}")
    for ch in hunt:
        print(f"  - {ch['id']:22s} status={ch.get('status')} attempts={(ch.get('budget') or {}).get('attempts')}")

    ok = True
    if team != "Bearoscopes" or comp != "sem-defect-hunt":
        print("FAIL: Account is not Bearoscopes / sem-defect-hunt", file=sys.stderr)
        ok = False
    if sessions:
        print("FAIL: Close stale open sessions before running", file=sys.stderr)
        ok = False
    if len(avail) != 9:
        print(f"FAIL: Expected 9/9 available hunt-* tasks, got {len(avail)}", file=sys.stderr)
        ok = False
    if med_rtt > 65.0:
        print(f"WARN: Median RTT {med_rtt:.1f} ms > 65 ms (check wired UK network / VPN)", file=sys.stderr)
    return 0 if ok else 2


def cmd_practice() -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    rows: list[dict[str, Any]] = []
    all_ok = True
    tot_wall = 0.0
    tot_acts = 0
    tot_http = 0
    print("=== UK Pre-Flight Practice Gate (9/9 randomized --scored-budget) ===", flush=True)
    for idx, cid in enumerate(PRACTICE_TASKS):
        if idx > 0:
            time.sleep(1.5)
        cmd = [
            sys.executable,
            "-m",
            "sem_agent.cli",
            "run-challenge",
            cid,
            "--track",
            "3.2",
            "--practice",
            "--restart",
            "--scored-budget",
            "--llm",
            "rule",
            "--no-dino",
        ]
        proc = subprocess.run(cmd, cwd=ROOT, env=env)
        tel_p = RUNS_DIR / cid / "telemetry.json"
        if proc.returncode != 0 or not tel_p.exists():
            print(f"FAIL: {cid} rc={proc.returncode}", flush=True)
            all_ok = False
            continue
        t = json.loads(tel_p.read_text())
        sub = t.get("submission") or {}
        tb = t.get("timing_breakdown") or {}
        ro_f = t.get("readouts_final") or {}
        drift_nm = _extract_drift_nm(str(ro_f.get("stageMeta", "")))
        acts = int(t.get("actions_used", 0))
        http = int(tb.get("http_calls", 0))
        wall = float(t.get("wall_elapsed_s", 0.0))
        img_w = float(tb.get("img_wall_s", 0.0))
        ta = int(t.get("touch_alarms", 0))
        chg = bool(ro_f.get("charging", False))
        drift_warn_nm = (
            450.0
            if cid == "try-hunt-track-crack"
            else (120.0 if cid == "try-hunt-gap-particle" else 200.0)
        )
        ok = bool(sub.get("correct")) and ta == 0 and (not chg) and drift_nm <= 600.0 and img_w < 2.0
        warn_tag = " [WARN high drift]" if drift_nm > drift_warn_nm else ""
        if not ok:
            all_ok = False
        tot_wall += wall
        tot_acts += acts
        tot_http += http
        print(
            f"  {cid:26s} | correct={str(sub.get('correct')):5s} | act={acts:3d} http={http:3d} | "
            f"wall={wall:5.2f}s img={img_w:4.2f}s | drift={drift_nm:5.1f}nm | ta={ta} chg={chg}{warn_tag}",
            flush=True,
        )
        rows.append(
            {
                "challenge_id": cid,
                "correct": bool(sub.get("correct")),
                "actions_used": acts,
                "http_calls": http,
                "wall_elapsed_s": wall,
                "img_wall_s": img_w,
                "drift_nm": drift_nm,
                "touch_alarms": ta,
                "charging": chg,
            }
        )
    out_p = RUNS_DIR / "uk_practice_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2) + "\n")
    solved = sum(1 for r in rows if r.get("correct"))
    max_drift = max((r.get("drift_nm", 0.0) for r in rows), default=0.0)
    print(
        f"PRACTICE SUMMARY: {solved}/9 solved | acts={tot_acts} | http={tot_http} | "
        f"wall={tot_wall:.1f}s | max_drift={max_drift:.1f}nm",
        flush=True,
    )
    return 0 if (all_ok and solved == 9) else 1


def cmd_scored(no_canary_stop: bool) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    results: list[dict[str, Any]] = []
    summary_path = RUNS_DIR / "scored_uk_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, cid in enumerate(SCORED_TASKS):
        if idx > 0:
            time.sleep(3.0)
        raw_dir = RUNS_DIR / cid
        arch_dir = RUNS_DIR / f"scored_uk_{cid}"
        if arch_dir.exists():
            arch_dir = RUNS_DIR / f"scored_uk_{cid}_{int(time.time())}"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)

        cmd = [
            sys.executable,
            "-m",
            "sem_agent.cli",
            "run-challenge",
            cid,
            "--track",
            "3.2",
            "--i-understand-one-attempt",
            "--llm",
            "claude",
        ]
        print(f"=== Running SCORED {cid} -> {arch_dir.name} ===", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, env=env)
        if raw_dir.exists():
            shutil.copytree(raw_dir, arch_dir)

        telem_path = arch_dir / "telemetry.json"
        row: dict[str, Any] = {
            "challenge_id": cid,
            "archive_dir": str(arch_dir),
            "returncode": proc.returncode,
        }
        if telem_path.exists():
            telem = json.loads(telem_path.read_text())
            row.update(telem)
        results.append(row)
        summary_path.write_text(json.dumps(results, indent=2) + "\n")

        sub = row.get("submission") or {}
        tb = row.get("timing_breakdown") or {}
        sc = float(sub.get("score") or 0.0)
        st = sub.get("status")
        acts = row.get("actions_used")
        wall = row.get("wall_elapsed_s")
        http = tb.get("http_calls")
        print(
            f"=== Finished {cid}: rc={proc.returncode} status={st} score={sc:.2f} "
            f"acts={acts} http={http} wall={wall}s ===",
            flush=True,
        )
        if proc.returncode != 0:
            print(f"Stopping early because {cid} exited with {proc.returncode}", flush=True)
            return proc.returncode
        if idx == 0 and cid == "hunt-patch-etched" and sc < 975.0 and not no_canary_stop:
            print(
                f"CANARY STOP: hunt-patch-etched scored {sc:.2f} < 975.0 "
                "(inspect runs/scored_uk_hunt-patch-etched/ before running remaining 8; "
                "pass --no-canary-stop to override).",
                flush=True,
            )
            return 3

    total = sum(float((r.get("submission") or {}).get("score") or 0.0) for r in results)
    solved = sum(1 for r in results if (r.get("submission") or {}).get("status") == "solved")
    print(f"\nALL 9 UK SCORED DONE: solved={solved}/9 total_score={total:.2f}", flush=True)

    try:
        sec = EnvSecrets.from_env()
        c = Client(sec.semtwin_url, sec.key_for_track("3.2"))
        lb = c.leaderboard()
        c.close()
        teams = sorted(lb.get("teams", []), key=lambda x: -float(x.get("score", 0)))
        print("\n=== Live Team Leaderboard ===")
        for rank, t in enumerate(teams[:6], 1):
            print(f"  #{rank:2d} {t['team']:18s} {float(t['score']):.2f}")
    except Exception as exc:
        print(f"Leaderboard query note: {exc}", flush=True)
    return 0


def cmd_offline_gate() -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    print("=== Gate 1a: pytest -q ===", flush=True)
    p1 = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=env)
    if p1.returncode != 0:
        return p1.returncode
    print("\n=== Gate 1b: benchmark-local --llm rule --no-dino ===", flush=True)
    p2 = subprocess.run(
        [sys.executable, "-m", "sem_agent.cli", "benchmark-local", "--llm", "rule", "--no-dino"],
        cwd=ROOT,
        env=env,
    )
    return p2.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey UK preflight, Practice gate, and final Challenge 3.2 submission runner.")
    ap.add_argument("--offline-gate", action="store_true", help="Gate 1: Run pytest -q and benchmark-local (0 live calls).")
    ap.add_argument("--check-uk", action="store_true", help="Gate 2: Verify UK RTT, Bearoscopes identity, and 9/9 hunt-* availability.")
    ap.add_argument("--practice", action="store_true", help="Gate 3: Run 9/9 randomized Practice gate sweep (--scored-budget).")
    ap.add_argument("--scored", action="store_true", help="Gate 4: Run all 9 scored 1-attempt hunt-* challenges sequentially.")
    ap.add_argument("--i-understand-one-attempt", action="store_true", help="Required confirmation flag alongside --scored.")
    ap.add_argument("--no-canary-stop", action="store_true", help="Continue past canary even if hunt-patch-etched < 975.")
    args = ap.parse_args()

    if args.offline_gate:
        return cmd_offline_gate()
    if args.check_uk:
        return cmd_check_uk()
    if args.practice:
        return cmd_practice()
    if args.scored:
        if not args.i_understand_one_attempt:
            print("ERROR: --scored requires --i-understand-one-attempt", file=sys.stderr)
            return 1
        return cmd_scored(args.no_canary_stop)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
