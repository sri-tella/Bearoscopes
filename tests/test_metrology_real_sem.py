"""Unit and real-SEM saved-frame tests for Challenge 3.3 metrology upgrades."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from sem_agent.perception.defect_detectors import locate_asic_layer_band_with_margin
from sem_agent.perception.metrology import (
    measure_asic_single_layer_track,
    measure_bond_pad,
    measure_cladding_step_wall,
    measure_grating,
    measure_mems_comb,
    measure_periodic_pitch,
    measure_pillar_diameter,
    measure_tilt_height,
)


def _u16(arr_01: np.ndarray) -> np.ndarray:
    return np.clip(arr_01 * 65535.0, 0, 65535).astype(np.uint16)


def test_mems_comb_horizontal_transpose() -> None:
    """Horizontal alternating moving/fixed MEMS fingers must transpose & measure accurately."""
    img = np.full((768, 1024), 0.15, dtype=np.float32)
    # Moving/fixed finger sequence along Y: w=40 px, g_n=16 px, w_f=40 px, g_w=104 px -> pitch=200 px
    y = 40
    while y + 120 < 720:
        img[y : y + 40, 200:900] = 0.80
        img[y + 56 : y + 96, 100:800] = 0.80
        y += 200
    px_m = 5e-8
    u16 = _u16(img)
    r_w = measure_mems_comb(u16, px_m, mode="width")
    r_g = measure_mems_comb(u16, px_m, mode="gap_narrow")
    r_p = measure_mems_comb(u16, px_m, mode="moving_pitch")
    assert r_w.diagnostics["transposed"] is True
    assert abs(r_w.value - 40.0 * px_m) / (40.0 * px_m) < 0.03
    assert abs(r_g.value - 16.0 * px_m) / (16.0 * px_m) < 0.04
    assert abs(r_p.value - 200.0 * px_m) / (200.0 * px_m) < 0.02


def test_tilt_height_double_rim_holes() -> None:
    """Double bright rim on tilted etch-release holes measures H = L_proj / sin(tilt)."""
    img = np.full((768, 1024), 0.45, dtype=np.float32)
    tilt = 0.60
    span_px = 24
    # Two rectangular etch holes with upper rim at y_hole - span_px and lower inner ledge rim at y_hole
    for hx in (160, 460, 740):
        hy = 400
        hw, hh = 110, 70
        img[hy - span_px - 1 : hy - span_px + 2, hx : hx + hw] = 0.88
        img[hy - span_px + 2 : hy - 1, hx : hx + hw] = 0.35
        img[hy - 1 : hy + 2, hx : hx + hw] = 0.92
        img[hy + 2 : hy + hh, hx : hx + hw] = 0.05
    px_m = 5e-8
    res = measure_tilt_height(_u16(img), px_m, tilt_rad=tilt)
    expected = span_px * px_m / math.sin(tilt)
    assert res.diagnostics.get("n_holes", 0) >= 2
    assert abs(res.value - expected) / expected < 0.02


def test_periodic_pitch_heater_masked_arc() -> None:
    """Bright vertical metal heater bars overlaying buried arcs are masked and arc pitch recovered."""
    h, w = 768, 1024
    yy, xx = np.indices((h, w), dtype=np.float32)
    cx, cy = w / 2.0, 950.0
    rr = np.hypot(xx - cx, yy - cy)
    # Concentric arcs of period 48 px in top bundle
    arcs = 0.35 + 0.15 * np.exp(-0.5 * ((rr % 48.0 - 24.0) / 4.5) ** 2)
    arcs[(rr < 680) | (rr > 880)] = 0.35
    # Overlay bright vertical heater bars every 180 px
    for bx in (180, 360, 540, 720, 900):
        arcs[:, bx - 10 : bx + 10] = 0.98
    px_m = 8e-8
    res = measure_periodic_pitch(_u16(arcs), px_m)
    assert res.diagnostics.get("method") == "heater_masked_arc"
    assert abs(res.value - 48.0 * px_m) / (48.0 * px_m) < 0.03


def test_periodic_pitch_flat_guard() -> None:
    """Flat image must return 0.0 without crashing."""
    res = measure_periodic_pitch(np.full((256, 256), 30000, dtype=np.uint16), 1e-7)
    assert res.value == 0.0
    assert res.confidence <= 0.2


def test_cladding_step_wall() -> None:
    """Cladding wall measurement extracts dark sidewall trough span at tilted incidence."""
    img = np.full((768, 1024), 0.55, dtype=np.float32)
    tilt = 0.785
    span = 30
    img[320 : 320 + span, 100:924] = 0.12
    img[320 + span :, 100:924] = 0.42
    px_m = 3.1e-8
    res = measure_cladding_step_wall(_u16(img), px_m, tilt_rad=tilt)
    expected = span * px_m / math.sin(tilt)
    assert abs(res.value - expected) / expected < 0.05


def test_bond_pad_with_feed_trace_and_shelf() -> None:
    """Outer buried Al plateau (with bottom vertical feed trace) recovers true outer side length."""
    img = np.full((768, 1024), 0.15, dtype=np.float32)
    # Outer buried Al pad: [212..812] in X (600 px), [84..684] in Y (600 px)
    img[84:684, 212:812] = 0.42
    # Brighter inner passivation opening: [242..782] x [114..654] (540 px)
    img[114:654, 242:782] = 0.85
    # Vertical feed trace attached at bottom center
    img[654:768, 492:532] = 0.85
    px_m = 1.2e-7
    res = measure_bond_pad(_u16(img), px_m)
    assert abs(res.value - 600.0 * px_m) / (600.0 * px_m) < 0.015


def test_asic_single_layer_track_and_locator() -> None:
    """Single-layer track detector handles both horizontal (M1/M3) and vertical (M2/M4) wires."""
    img_h = np.full((768, 1024), 0.25, dtype=np.float32)
    for y in (160, 320, 480, 640):
        img_h[y : y + 32, :] = 0.80
    px_m = 1e-8
    res_h = measure_asic_single_layer_track(_u16(img_h), px_m, layer_name="M3")
    assert res_h.diagnostics["transposed"] is True
    assert abs(res_h.value - 32.0 * px_m) / (32.0 * px_m) < 0.03

    # Verify M1..M4 matched filter ordering in locate_asic_layer_band_with_margin
    win_img = np.full((768, 1024), 0.2, dtype=np.float32)
    x0, s = 260, 96
    for y in range(180, 600, 12):
        win_img[y : y + 4, x0 + 6 : x0 + s - 6] = 0.7
        win_img[y : y + 4, x0 + 2 * s + 6 : x0 + 3 * s - 6] = 0.7
    for x in range(x0 + s + 8, x0 + 2 * s - 8, 14):
        win_img[180:600, x : x + 5] = 0.7
    for x in range(x0 + 3 * s + 8, x0 + 4 * s - 8, 18):
        win_img[180:600, x : x + 7] = 0.7
    boxes = [locate_asic_layer_band_with_margin(_u16(win_img), l)[0][0] for l in ("M1", "M2", "M3", "M4")]
    assert boxes == sorted(boxes) and len(set(boxes)) == 4


def test_conical_pillar_folded_top_diameter() -> None:
    """Folded conical pillar unit cell recovers inner plateau top diameter (d_in_g), not outer base."""
    h, w = 768, 1024
    yy, xx = np.indices((h, w), dtype=np.float32)
    p = 110.0
    dx = (xx - 55.0) % p - 55.0
    dy = (yy - 55.0) % p - 55.0
    rr = np.hypot(dx, dy)
    # Plateau core r<26 (0.45), bright conical sidewall peak at r=33 (0.95), dark substrate r>42 (0.20)
    img = np.full((h, w), 0.20, dtype=np.float32)
    img[rr <= 26.0] = 0.45
    ring = np.exp(-0.5 * ((rr - 32.0) / 3.5) ** 2)
    img = np.maximum(img, 0.20 + 0.75 * ring)
    px_m = 6.5e-9
    res = measure_pillar_diameter(_u16(img), px_m)
    assert res.diagnostics.get("method") == "folded_conical_top"
    # True inner top diameter ~ 2 * 27..30 px (~13-15% smaller than outer base ~68-74 px)
    assert 50.0 * px_m <= res.value <= 62.0 * px_m


@pytest.mark.skipif(not Path("runs/c33_sandbox_probe/cal_s7/pil_etd_3000_u16.png").exists(), reason="Saved probe PNGs not present")
def test_saved_real_sem_frames_consistency() -> None:
    """Cross-detector & cross-tilt invariance on captured seed-7 Virtual SEM frames."""
    base = Path("runs/c33_sandbox_probe")
    g_etd = measure_grating(cv2.imread(str(base / "photonic/s7/grat_left_flare_etd5k_6k_u16.png"), cv2.IMREAD_UNCHANGED), 0.127 / 6000 / 1024, "duty")
    g_bse = measure_grating(cv2.imread(str(base / "photonic/s7/grat_left_flare_bse10k_6k_u16.png"), cv2.IMREAD_UNCHANGED), 0.127 / 6000 / 1024, "duty")
    assert abs(g_etd.value - g_bse.value) / g_etd.value < 0.01

    t52 = measure_tilt_height(cv2.imread(str(base / "cal_s7/mems_tilt_etd_t52_u16.png"), cv2.IMREAD_UNCHANGED), 0.127 / 2500 / 1024, 0.52)
    t68 = measure_tilt_height(cv2.imread(str(base / "cal_s7/mems_tilt_etd_t68_u16.png"), cv2.IMREAD_UNCHANGED), 0.127 / 2500 / 1024, 0.68)
    assert abs(t52.value - t68.value) / t52.value < 0.015

    im_bse5k = cv2.imread(str(base / "soimems/s7/comb_bse_10000v_5000x_u16.png"), cv2.IMREAD_UNCHANGED)
    im_etd2k = cv2.imread(str(base / "soimems/s7/comb_etd_5000v_2000x_u16.png"), cv2.IMREAD_UNCHANGED)
    w_bse = measure_mems_comb(im_bse5k, 0.127 / 5000 / 1024, "width")
    g_bse = measure_mems_comb(im_bse5k, 0.127 / 5000 / 1024, "gap_narrow")
    w_etd = measure_mems_comb(im_etd2k, 0.127 / 2000 / 1024, "width")
    assert 3.05e-6 <= w_bse.value <= 3.15e-6
    assert 1.08e-6 <= g_bse.value <= 1.15e-6
    assert abs(w_bse.value - w_etd.value) / w_bse.value < 0.015
