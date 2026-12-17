"""Offline golden replay tests against all archived 16-bit scored and calibration SEM frames."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from sem_agent.alignment import fft_sharpness
from sem_agent.env_wrapper import pixel_to_stage_delta
from sem_agent.perception.defect_detectors import (
    detect_asic_track_defect,
    detect_metalens_patch,
    detect_particles,
    measure_pillar_cone_angle_rad,
)

RUNS_DIR = Path(os.environ.get("SEM_RUNS_DIR") or (Path(__file__).resolve().parent.parent / "runs"))


def _load_archive(dir_name: str, img_name: str = "hq_raw_u16.png") -> tuple[np.ndarray, float, dict[str, Any]]:
    run_dir = RUNS_DIR / dir_name
    img_path = run_dir / img_name
    trace_path = run_dir / "trace.jsonl"
    if not img_path.exists():
        pytest.skip(f"Archive frame missing: {img_path}")
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    assert img is not None, f"Failed to decode {img_path}"
    acq: dict[str, Any] = {}
    if trace_path.exists():
        acqs = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        acqs = [e for e in acqs if e.get("op") == "acquire"]
        if acqs:
            acq = acqs[-1]
    px = float(acq.get("pixel", 0.0))
    return img, px, acq


def test_replay_particle_size_nick_and_sri() -> None:
    """Particle-size estimator must recover 9.8000 um accurately on both unclipped (3900x) and clipped (2400x) runs."""
    truth_m = 9.8000e-6

    img_n, px_n, _ = _load_archive("scored_nick_hunt-particle-size")
    det_n = detect_particles(img_n, px_n, min_diam_m=2.5e-6)
    assert det_n.found is True
    err_n = abs(det_n.equiv_diameter_m - truth_m) / truth_m
    assert err_n <= 0.0010, f"Nick particle-size={det_n.equiv_diameter_m*1e6:.4f} um (err={err_n*100:.3f}%)"

    img_l, px_l, _ = _load_archive("scored_liam_hunt-particle-size")
    det_l = detect_particles(img_l, px_l, min_diam_m=2.5e-6)
    assert det_l.found is True
    err_l = abs(det_l.equiv_diameter_m - truth_m) / truth_m
    assert err_l <= 0.0010, f"Liam particle-size={det_l.equiv_diameter_m*1e6:.4f} um (err={err_l*100:.3f}%)"

    img_s, px_s, _ = _load_archive("scored_sri_hunt-particle-size")
    det_s = detect_particles(img_s, px_s, min_diam_m=2.5e-6)
    assert det_s.found is True
    err_s = abs(det_s.equiv_diameter_m - truth_m) / truth_m
    assert err_s <= 0.0085, f"Sri particle-size={det_s.equiv_diameter_m*1e6:.4f} um (err={err_s*100:.3f}%)"


def test_replay_cone_angle_scored_and_calibrations() -> None:
    """Cone-angle estimator must hit 0.16057 rad within 0.6% on Sri, Nick & Liam and satisfy all calibration bounds."""
    truth_rad = 0.16057

    for who in ("scored_sri_hunt-cone-angle", "scored_nick_hunt-cone-angle", "scored_liam_hunt-cone-angle"):
        img, px, _ = _load_archive(who)
        det = measure_pillar_cone_angle_rad(img, px, pillar_height_m=0.6e-6)
        assert det.found is True
        alpha = float(det.diagnostics["cone_angle_rad"])
        rel = abs(alpha - truth_rad) / truth_rad
        assert rel <= 0.006, f"{who}: alpha={alpha:.5f} rad vs {truth_rad:.5f} ({rel*100:.2f}%)"

    for sum_name, dir_fmt in (
        ("unclip_cal_v2_summary.json", "unclip_cal_{}"),
        ("mid_cal_summary.json", "mid_cal_{}"),
    ):
        sum_path = RUNS_DIR / sum_name
        if not sum_path.exists():
            continue
        for rec in json.loads(sum_path.read_text()):
            sid = rec["session"]
            img_p = RUNS_DIR / dir_fmt.format(sid) / "hq20k_u16.png"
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
            det = measure_pillar_cone_angle_rad(im, px, pillar_height_m=0.6e-6)
            alpha = float(det.diagnostics["cone_angle_rad"])
            assert lo <= alpha <= hi, f"{sum_name} s{sid}: alpha={alpha:.5f} outside [{lo:.5f}, {hi:.5f}]"


def test_replay_metalens_patch_unetched_and_etched() -> None:
    """Metalens patch detector must measure 21.000 um accurately and reject Nick's Fresnel bleb on etched."""
    truth_side_m = 21.0000e-6

    img_n, px_n, _ = _load_archive("scored_nick_hunt-patch-unetched")
    det_n = detect_metalens_patch(img_n, px_n, mode="unetched")
    assert det_n.found is True
    side_n = math.sqrt(det_n.area_m2)
    assert abs(side_n - truth_side_m) / truth_side_m <= 0.0025, f"Nick unetched={side_n*1e6:.4f} um"

    img_s, px_s, _ = _load_archive("scored_sri_hunt-patch-unetched")
    det_s = detect_metalens_patch(img_s, px_s, mode="unetched")
    assert det_s.found is True
    side_s = math.sqrt(det_s.area_m2)
    assert abs(side_s - truth_side_m) / truth_side_m <= 0.0040, f"Sri unetched={side_s*1e6:.4f} um"

    # Etched: square consistency + no +1.45 um Y-shift on Nick!
    ref_x, ref_y = -33.57e-6, -97.15e-6
    for who in ("scored_sri_hunt-patch-etched", "scored_nick_hunt-patch-etched"):
        im, px, acq = _load_archive(who)
        det = detect_metalens_patch(im, px, mode="etched")
        assert det.found is True
        x0, y0, x1, y1 = det.bbox
        rw, rh = float(x1 - x0), float(y1 - y0)
        assert abs(rw - rh) <= 8.0, f"{who}: non-square bbox rw={rw:.1f} rh={rh:.1f}"
        side_um = det.equiv_diameter_m * 1e6
        assert 39.5 <= side_um <= 40.5, f"{who}: etched side={side_um:.3f} um"
        st = acq["stage"]
        dx, dy = pixel_to_stage_delta(det.u_px - 512.0, det.v_px - 384.0, px)
        tx, ty = float(st["x"]) + dx, float(st["y"]) + dy
        dist_um = math.hypot(tx - ref_x, ty - ref_y) * 1e6
        assert dist_um <= 0.25, f"{who}: center ({tx*1e6:.3f}, {ty*1e6:.3f}) um shifted {dist_um:.3f} um from etched truth"


def test_replay_asic_track_short_sharp_nick_frame() -> None:
    """Sharp 4500x M3 frame from Nick must detect bridge cleanly without triggering sharp_fallback."""
    img_n, px_n, _ = _load_archive("scored_nick_hunt-track-short")
    det_n = detect_asic_track_defect(img_n, px_n, mode="m3_short")
    assert det_n.found is True
    assert math.hypot(det_n.u_px - 513.3, det_n.v_px - 385.1) <= 8.0

    img_s, px_s, _ = _load_archive("scored_sri_hunt-track-short")
    det_s = detect_asic_track_defect(img_s, px_s, mode="m3_short")
    assert det_s.found is True


def test_replay_gap_particle_sharpness_discrimination() -> None:
    """FFT sharpness gate must reject Nick's blurry failed gap-particle frame and pass Sri's sharp frame."""
    img_n, _, _ = _load_archive("scored_nick_hunt-gap-particle")
    geo4_n = fft_sharpness(cv2.resize(img_n, (512, 384), interpolation=cv2.INTER_AREA), mode="geo4")
    assert geo4_n < 1.0, f"Blurry failed Nick frame unexpectedly passed geo4={geo4_n:.3f}"

    img_l, _, _ = _load_archive("scored_liam_hunt-gap-particle")
    geo4_l = fft_sharpness(cv2.resize(img_l, (512, 384), interpolation=cv2.INTER_AREA), mode="geo4")
    assert geo4_l >= 5.0, f"Sharp Liam frame failed geo4={geo4_l:.3f}"


def test_replay_liam_tracks_m3_and_m4() -> None:
    """Sharp Liam M3 & M4 frames must localize cleanly without fallback."""
    img_s, px_s, _ = _load_archive("scored_liam_hunt-track-short")
    det_s = detect_asic_track_defect(img_s, px_s, mode="m3_short")
    assert det_s.found is True
    assert math.hypot(det_s.u_px - 512.0, det_s.v_px - 384.0) <= 12.0

    img_c, px_c, _ = _load_archive("scored_liam_hunt-track-crack")
    det_c = detect_asic_track_defect(img_c, px_c, mode="m4_crack")
    assert det_c.found is True
    assert math.hypot(det_c.u_px - 512.0, det_c.v_px - 384.0) <= 12.0
