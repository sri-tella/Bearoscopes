"""Capture clean 16-bit sandbox tiles (or offline twin fallback) and composite exact defects."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from semtwin import Client, TwinError

from sem_agent.config import EnvSecrets
from sem_agent.env_wrapper import patient_call
from sem_agent.perception.anomaly_dino import AnomalyDINO
from sem_agent.perception.defect_detectors import (
    detect_broken_connection,
    detect_cracks,
    detect_fabrication_defect,
    detect_particles,
)
from sem_agent.sim.local_sem import LocalSEMSession


def _composite_defect(
    bg_u16: np.ndarray,
    kind: str,
    pixel_m: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Overlay realistic defect matching local noise floor onto a 16-bit (768, 1024) tile."""
    h, w = bg_u16.shape
    arr = bg_u16.astype(np.float32)
    p10, p50, p90 = np.percentile(arr, (10.0, 50.0, 90.0))
    span = max(float(p90 - p10), 18000.0)
    noise_est = float(np.std(arr[:64, :64] - np.median(arr[:64, :64])))
    noise_est = min(max(noise_est, 400.0), 3000.0)

    cx = float(rng.uniform(0.28 * w, 0.72 * w))
    cy = float(rng.uniform(0.28 * h, 0.72 * h))
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    if kind in ("crack", "broken_connection"):
        # Pick the quietest interior sub-region so synthetic cracks/traces aren't masked by bright ribs
        best_q = float("inf")
        for gx in np.linspace(0.25 * w, 0.75 * w, 5):
            for gy in np.linspace(0.25 * h, 0.75 * h, 4):
                patch = arr[int(gy) - 55 : int(gy) + 55, int(gx) - 90 : int(gx) + 90]
                score = float(np.std(patch)) + float(np.max(patch)) * 0.25
                if score < best_q:
                    best_q = score
                    cx = float(gx + rng.uniform(-12.0, 12.0))
                    cy = float(gy + rng.uniform(-10.0, 10.0))

    if kind == "particle":
        rad_px = float(rng.uniform(12.0, 24.0))
        d = np.hypot(xx - cx, yy - cy)
        mask = d <= rad_px
        # Bright particle with edge halo
        arr[mask] = np.clip(p90 + 0.55 * span + rng.normal(0.0, noise_est, size=arr.shape)[mask], 0, 65535)
        truth = {"kind": kind, "u_px": cx, "v_px": cy, "equiv_diameter_m": 2.0 * rad_px * pixel_m}
    elif kind == "crack":
        half_len = float(rng.uniform(55.0, 80.0))
        width_px = float(rng.uniform(3.0, 4.5))
        dy_curve = cy + 6.0 * np.sin((xx - cx) / max(half_len * 0.4, 1.0) * math.pi)
        mask = (np.abs(xx - cx) <= half_len) & (np.abs(yy - dy_curve) <= 0.5 * width_px)
        arr[mask] = np.clip(p10 - 0.55 * span + rng.normal(0.0, noise_est * 0.3, size=arr.shape)[mask], 0, 65535)
        truth = {"kind": kind, "u_px": cx, "v_px": cy, "length_m": 2.0 * half_len * pixel_m}
    elif kind == "broken_connection":
        # Clear local trace corridor to substrate so patterned IC lines do not mask the synthetic cut
        clear_strip = (np.abs(yy - cy) <= 42.0) & (np.abs(xx - cx) <= 210.0)
        arr[clear_strip] = np.clip(p10 + rng.normal(0.0, noise_est * 0.4, size=arr.shape)[clear_strip], 0, 65535)
        # Draw bright horizontal trace with clean open gap centered at (cx, cy)
        gap_px = float(rng.uniform(5.5, 8.0))
        trace_h = 8.0
        in_trace = (np.abs(yy - cy) <= 0.5 * trace_h) & (np.abs(xx - cx) <= 180.0)
        in_gap = np.abs(xx - cx) <= 0.5 * gap_px
        arr[in_trace & (~in_gap)] = np.clip(p90 + 0.85 * span, 0, 65535)
        arr[in_trace & in_gap] = np.clip(p10 - 0.1 * span, 0, 65535)
        truth = {"kind": kind, "u_px": cx, "v_px": cy, "gap_m": gap_px * pixel_m}
    else:  # fabrication_defect
        half_sz = float(rng.uniform(18.0, 30.0))
        mask = (np.abs(xx - cx) <= half_sz) & (np.abs(yy - cy) <= half_sz)
        arr[mask] = np.clip(p90 + 0.45 * span + rng.normal(0.0, noise_est * 0.5, size=arr.shape)[mask], 0, 65535)
        truth = {"kind": kind, "u_px": cx, "v_px": cy, "area_m2": (2.0 * half_sz * pixel_m) ** 2}

    return np.clip(np.rint(arr), 0, 65535).astype(np.uint16), truth


def _capture_live_tiles(specimens: list[str], seed: int) -> list[tuple[str, np.ndarray, float]] | None:
    sec = EnvSecrets.from_env()
    if not sec.semtwin_url or not sec.semtwin_key:
        return None
    c = Client(sec.semtwin_url, sec.semtwin_key, timeout=90.0)
    tiles: list[tuple[str, np.ndarray, float]] = []
    try:
        for idx, sp in enumerate(specimens):
            try:
                sess = patient_call(lambda: c.session(specimen=sp, seed=seed + idx))
            except Exception:
                return None
            try:
                patient_call(lambda: sess.set(mag=1200, dwell=1.5e-6))
                for act in ("autoFocus", "autoStig", "autoCB"):
                    try:
                        patient_call(lambda a=act: sess.act(a))
                    except TwinError:
                        pass
                img, ro = patient_call(sess.acquire)
                print(
                    f"Captured live {sp}: shape={img.shape} dtype={img.dtype} pixel={float(ro['pixel']):.3e}",
                    flush=True,
                )
                tiles.append((sp, img, float(ro["pixel"])))
            finally:
                try:
                    sess.close()
                except Exception:
                    pass
        return tiles
    finally:
        c.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & evaluate 16-bit semi-synthetic sandbox defect benchmark")
    ap.add_argument("--fallback-local", action="store_true", help="Fallback to LocalSEMSession if remote returns 503")
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()

    out_dir = Path("data/sandbox_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    tiles = _capture_live_tiles(["mems", "pic", "cpu", "optics"], seed=args.seed)
    source = "live_sandbox"
    if tiles is None:
        if not args.fallback_local:
            print("Remote sandbox unavailable (503 busy). Re-run with --fallback-local to test compositing.")
            return 2
        source = "local_sem_fallback"
        tiles = []
        for idx, sp in enumerate(["soimems", "photonic", "asic", "metalens"]):
            ls = LocalSEMSession(specimen=sp, seed=args.seed + idx)
            st_y = 120e-6 if sp in ("photonic", "asic") else 0.0
            ls.set(mag=1200, dwell=4e-6, stageX=0.0, stageY=st_y, rot=0.0, srot=0.0, tilt=0.0, focus=0.010, wd=0.010)
            img, ro = ls.acquire()
            tiles.append((sp, img, float(ro["pixel"])))

    dino = AnomalyDINO(use_dinov2=False)
    detectors = {
        "particle": detect_particles,
        "crack": detect_cracks,
        "broken_connection": detect_broken_connection,
        "fabrication_defect": lambda img, px: detect_fabrication_defect(img, px, anomaly_dino=dino),
    }
    report: list[dict[str, Any]] = []
    passed = 0
    for idx, (sp, bg, pixel_m) in enumerate(tiles):
        kind = list(detectors.keys())[idx % len(detectors)]
        comp, truth = _composite_defect(bg, kind, pixel_m, rng)
        np.savez_compressed(out_dir / f"{idx:02d}_{sp}_{kind}.npz", image=comp, pixel_m=pixel_m)
        det = detectors[kind](comp, pixel_m)
        err_px = math.hypot(det.u_px - truth["u_px"], det.v_px - truth["v_px"])
        ok = det.found and err_px <= 25.0
        if ok:
            passed += 1
        entry = {
            "specimen": sp,
            "kind": kind,
            "found": det.found,
            "err_px": round(err_px, 2),
            "confidence": round(det.confidence, 3),
            "pass": ok,
        }
        report.append(entry)
        print(f"{sp:10s} | {kind:18s} | err={err_px:6.2f} px | conf={det.confidence:.2f} | {'PASS' if ok else 'FAIL'}")

    summary = {"source": source, "passed": passed, "total": len(report), "cases": report}
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2))
    print(f"Source: {source} | Passed: {passed}/{len(report)}")
    return 0 if passed == len(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
