"""Evaluate current detectors across all archived scored 16-bit frames and cone calibration archives."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2

from sem_agent.alignment import fft_sharpness
from sem_agent.env_wrapper import pixel_to_stage_delta
from sem_agent.perception.defect_detectors import (
    detect_asic_track_defect,
    detect_cracks,
    detect_mems_gap_particle,
    detect_metalens_patch,
    detect_particles,
    measure_pillar_cone_angle_rad,
)

RUNS_DIR = Path(os.environ.get("SEM_RUNS_DIR") or (Path(__file__).resolve().parent.parent / "runs"))

TOLS: dict[str, tuple[float, str]] = {
    "hunt-patch-unetched": (0.03, "rel"),
    "hunt-patch-etched": (3.0e-6, "abs"),
    "hunt-pad-crack": (1.5e-6, "abs"),
    "hunt-particle-find": (2.0e-6, "abs"),
    "hunt-particle-size": (0.04, "rel"),
    "hunt-track-short": (0.6e-6, "abs"),
    "hunt-track-crack": (0.6e-6, "abs"),
    "hunt-gap-particle": (0.45e-6, "abs"),
    "hunt-cone-angle": (0.10, "rel"),
}

# Certified scalar truths triangulated from Sri/Nick/Liam scored runs.
# Locate references are consensus estimates from sharp scored archives (not official server ground truth).
TRUTH: dict[str, Any] = {
    "hunt-patch-unetched": 21.0000e-6,
    "hunt-particle-size": 9.8000e-6,
    "hunt-cone-angle": 0.1605703,
    "hunt-patch-etched": (-33.57e-6, -97.15e-6),
    "hunt-track-short": (-428.18e-6, 239.58e-6),
    "hunt-track-crack": (-467.89e-6, 79.13e-6),
    "hunt-pad-crack": (519.25e-6, -250.00e-6),
    "hunt-particle-find": (435.20e-6, -368.18e-6),
    "hunt-gap-particle": (-222.79e-6, -143.84e-6),
}


def projected_score(err: float, tol: float, charged_s: float) -> float:
    if err > tol:
        return 0.0
    q = 1.0 - 0.5 * (err / tol)
    return 1000.0 * q * math.exp(-charged_s / 900.0)


def _eval_cone_calibrations() -> tuple[int, int]:
    """Replay all multi-seed cone-angle calibration archives against their accepted intervals."""
    specs = (
        ("cone_cal_summary.json", "cone_cal_{}", "hq_raw_u16.png"),
        ("tilt_cal_summary.json", "tilt_cal_{}", "hq0_u16.png"),
        ("mid_cal_summary.json", "mid_cal_{}", "hq20k_u16.png"),
        ("unclip_cal_v2_summary.json", "unclip_cal_{}", "hq20k_u16.png"),
    )
    total = 0
    passed = 0
    print("\n=== Cone-Angle Calibration Replay ===")
    print(f"{'Archive':28s} {'Alpha':>10s} {'Bounds [lo, hi]':>22s} {'rb_pk':>8s} {'folds':>6s} {'Pass':>5s}")
    print("-" * 86)
    for sum_name, dir_fmt, img_name in specs:
        sum_path = RUNS_DIR / sum_name
        if not sum_path.exists():
            continue
        for rec in json.loads(sum_path.read_text()):
            sid = rec["session"]
            img_p = RUNS_DIR / dir_fmt.format(sid) / img_name
            if not img_p.exists():
                continue
            lo, hi = 0.0, 1.0
            for att in rec.get("attempts", []):
                val = float(att["value"])
                if att.get("reply", {}).get("correct"):
                    lo = max(lo, val / 1.10)
                    hi = min(hi, val / 0.90)
            if not (lo < hi < 0.99):
                continue
            for att in rec.get("attempts", []):
                val = float(att["value"])
                if not att.get("reply", {}).get("correct"):
                    if val < lo:
                        lo = max(lo, val / 0.90)
                    if val > hi:
                        hi = min(hi, val / 1.10)
            px = float(rec.get("pixel_20k_m", rec.get("pixel_m", 6.201171875e-9)))
            im = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            det = measure_pillar_cone_angle_rad(im, px, 0.6e-6)
            alpha = float(det.diagnostics["cone_angle_rad"])
            ok = lo <= alpha <= hi
            total += 1
            if ok:
                passed += 1
            rb = float(det.diagnostics.get("rb_pk_px") or 0.0)
            folds = int(det.diagnostics.get("folds") or 0)
            print(
                f"{dir_fmt.format(sid):28s} {alpha:10.5f} [{lo:8.5f}, {hi:8.5f}] "
                f"{rb:8.3f} {folds:6d} {'PASS' if ok else 'FAIL':>5s}"
            )
    print(f"Calibration summary: {passed}/{total} PASS")
    return passed, total


def main() -> None:
    print(f"{'Task':22s} {'Run':5s} {'Pred':>18s} {'Err':>10s} {'q':>7s} {'S@5s':>7s} {'S@15s':>7s} {'geo4':>6s}")
    print("-" * 92)
    best_q_scores: dict[str, float] = {}
    liam_q_scores: dict[str, float] = {}
    for cid in TOLS:
        tol, _ = TOLS[cid]
        truth = TRUTH[cid]
        for who in ("sri", "nick", "liam"):
            d = RUNS_DIR / f"scored_{who}_{cid}"
            img_p = d / "hq_raw_u16.png"
            tr_p = d / "trace.jsonl"
            if not (img_p.exists() and tr_p.exists()):
                continue
            im = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
            acqs = [json.loads(l) for l in tr_p.read_text().splitlines() if l.strip()]
            acqs = [e for e in acqs if e.get("op") == "acquire"]
            acq = acqs[-1]
            px = float(acq["pixel"])
            st = acq["stage"]
            geo4 = fft_sharpness(cv2.resize(im, (512, 384), interpolation=cv2.INTER_AREA), mode="geo4")

            if cid == "hunt-particle-size":
                det = detect_particles(im, px, min_diam_m=2.5e-6)
                val = det.equiv_diameter_m
                err = abs(val - truth) / truth
                pred_str = f"{val * 1e6:8.4f} um"
                err_str = f"{err * 100:6.3f}%"
            elif cid == "hunt-patch-unetched":
                det = detect_metalens_patch(im, px, mode="unetched")
                val = math.sqrt(det.area_m2) if det.area_m2 > 0 else det.equiv_diameter_m
                err = abs(val - truth) / truth
                pred_str = f"{val * 1e6:8.4f} um"
                err_str = f"{err * 100:6.3f}%"
            elif cid == "hunt-cone-angle":
                det = measure_pillar_cone_angle_rad(im, px, 0.6e-6)
                val = float(det.diagnostics["cone_angle_rad"])
                err = abs(val - truth) / truth
                pred_str = f"{val:8.5f} rad"
                err_str = f"{err * 100:6.3f}%"
            else:
                if cid == "hunt-patch-etched":
                    det = detect_metalens_patch(im, px, mode="etched")
                elif cid == "hunt-pad-crack":
                    det = detect_cracks(im, px, pad_only=True)
                elif cid == "hunt-particle-find":
                    det = detect_particles(im, px, min_diam_m=2.5e-6)
                elif cid == "hunt-track-short":
                    det = detect_asic_track_defect(im, px, mode="m3_short")
                elif cid == "hunt-track-crack":
                    det = detect_asic_track_defect(im, px, mode="m4_crack")
                else:
                    det = detect_mems_gap_particle(im, px)
                dx, dy = pixel_to_stage_delta(det.u_px - 512.0, det.v_px - 384.0, px)
                tx, ty = float(st["x"]) + dx, float(st["y"]) + dy
                err = math.hypot(tx - truth[0], ty - truth[1]) if det.found else 9.99e-3
                pred_str = f"({tx*1e6:6.2f},{ty*1e6:6.2f})" if det.found else "NOT_FOUND"
                err_str = f"{err * 1e9:6.1f} nm" if err < 1e-3 else "MISS"

            q = max(0.0, 1.0 - 0.5 * err / tol) if err <= tol else 0.0
            s5 = projected_score(err, tol, 5.0)
            s15 = projected_score(err, tol, 15.0)
            # Exclude blurry failed nick gap-particle frame from quality ceiling
            if not (who == "nick" and cid == "hunt-gap-particle"):
                best_q_scores[cid] = max(best_q_scores.get(cid, 0.0), q)
            if who == "liam":
                liam_q_scores[cid] = q
            print(f"{cid:22s} {who:5s} {pred_str:>18s} {err_str:>10s} {q:7.4f} {s5:7.2f} {s15:7.2f} {geo4:6.2f}")

    tot_s5 = sum(q * 1000.0 * math.exp(-5.0 / 900.0) for q in best_q_scores.values())
    tot_s15 = sum(q * 1000.0 * math.exp(-15.0 / 900.0) for q in best_q_scores.values())
    liam_s5 = sum(q * 1000.0 * math.exp(-5.0 / 900.0) for q in liam_q_scores.values())
    print("-" * 92)
    print(
        f"Team-Best Quality Ceiling (q): {sum(best_q_scores.values()) * 1000.0:.2f} | "
        f"@5s/task: {tot_s5:.2f} | @15s/task: {tot_s15:.2f}"
    )
    print(
        f"Liam-Replay Quality (q):       {sum(liam_q_scores.values()) * 1000.0:.2f} | "
        f"@5s/task: {liam_s5:.2f}"
    )
    _eval_cone_calibrations()


if __name__ == "__main__":
    main()
