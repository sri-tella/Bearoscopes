"""Unit and real-SEM saved-frame tests for Challenge 3.3 metrology upgrades."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from sem_agent.agent import UniversalSEMAgent
from sem_agent.perception.defect_detectors import (
    find_mems_comb_banks_checked,
    locate_asic_layer_band_with_margin,
)
from sem_agent.perception.metrology import (
    measure_asic_single_layer_track,
    measure_bond_pad,
    measure_cladding_step_wall,
    measure_cladding_stereo_gap,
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


def test_grating_subharmonic_halo_guard() -> None:
    """Autocorrelation guard prevents 3rd-harmonic ETD double-edge halo trapping on ~1048 nm pitch."""
    h, w = 768, 1024
    px_m = 1.24e-8
    pitch_px = 84.5
    tooth_px = 38.0
    x = np.arange(w, dtype=np.float32)
    phase = np.mod(x, pitch_px)
    prof = np.full(w, 0.35, dtype=np.float32)
    # Sharp bright rim & dark edge trench at rising and falling transitions plus tooth dip creating strong 3rd harmonic
    prof[phase < tooth_px] = 0.44
    prof[(phase < 2.0) | ((phase >= tooth_px - 2.0) & (phase < tooth_px))] = 0.92
    prof[((phase >= tooth_px) & (phase < tooth_px + 3.0)) | (phase >= pitch_px - 3.0)] = 0.05
    # Add periodic trench sub-feature at 1/3 and 2/3 of pitch so 3rd harmonic FFT bin exceeds 1st harmonic
    prof[np.abs(phase - 0.5 * tooth_px) < 3.0] = 0.12
    prof[np.abs(phase - (tooth_px + 0.5 * (pitch_px - tooth_px))) < 3.0] = 0.78
    img = np.broadcast_to(prof[None, :], (h, w)).copy()
    rp = measure_grating(_u16(img), px_m, mode="pitch")
    rd = measure_grating(_u16(img), px_m, mode="duty")
    expected_pitch = pitch_px * px_m
    assert abs(rp.value - expected_pitch) / expected_pitch < 0.01
    assert abs(rd.value - (tooth_px / pitch_px)) < 0.03


def test_cladding_sin_bright_face_with_rim_decay() -> None:
    """SiN bright sidewall face tracks floor walk instead of stopping at bright top-rim decay."""
    h, w = 768, 1024
    tilt = 0.65
    y = np.arange(h, dtype=np.float64)
    prof = np.full(h, 0.17, dtype=np.float64)
    prof[280:300] = 0.28
    # Bright sidewall face from y=300 to y=322 with strong top-rim spike at y=301..305 decaying to 0.50 then stepping to floor at 322
    for yi in range(300, 323):
        frac = (yi - 300) / 22.0
        prof[yi] = 0.88 - 0.35 * min(1.0, frac * 2.5) - 0.10 * frac
    prof[301:304] = 0.90
    prof[323:] = 0.275
    img = np.broadcast_to((prof / np.max(prof) * 0.85)[:, None], (h, w)).copy()
    px_m = 1.24e-8
    res = measure_cladding_step_wall(_u16(img), px_m, tilt_rad=tilt, wall_kind="sin")
    assert res.diagnostics["mode"] == "sin_bright_face"
    assert abs(float(res.diagnostics["span_px"]) - 22.0) <= 1.5


def test_cladding_stereo_gap() -> None:
    """Stereo parallax gap detector measures exact spacing between SIN_BOT (-g) and OX_BOT (+g)."""
    h, w = 768, 1024
    img = np.full((h, w), 0.35, dtype=np.float32)
    img[:210, :] = 0.72
    img[210:500, :] = 0.25
    img[500:, :] = 0.68
    px_m = 6.2e-8
    res = measure_cladding_stereo_gap(_u16(img), px_m)
    assert abs(res.value - 290.0 * px_m) / (290.0 * px_m) < 0.005


def test_tilt_height_comb_sidewall_floor_hum_guard() -> None:
    """Forward-scan Case B stops at true wall foot despite floor scan-hum crest near next finger."""
    h, w = 768, 1024
    tilt = 0.50
    img = np.full((h, w), 0.22, dtype=np.float32)
    # Alternating comb fingers: narrow 15-px upper gap, wide 145-px lower gap with distinct bright sidewall step (32 px) + floor hum
    for y0 in (80, 320, 560):
        img[y0 : y0 + 36, 200:850] = 0.76
        ym = y0 + 51
        img[ym : ym + 42, 200:850] = 0.76
        # Vertical/scalloped sidewall below top edge: drops to 0.52 plateau down to ym+74, then drops to floor 0.22
        for dy in range(32):
            img[ym + 42 + dy, 200:850] = 0.53 - 0.12 * (dy / 32.0)
        # Small floor scan-hum crest near next finger that stays below wall_thr
        img[ym + 135 : ym + 140, 200:850] = 0.30
    px_m = 6e-8
    res = measure_tilt_height(_u16(img), px_m, tilt_rad=tilt)
    assert res.diagnostics.get("method") == "comb_sidewall"
    expected = 32.0 * px_m / math.sin(tilt)
    assert abs(res.value - expected) / expected < 0.08


def test_find_best_2d_corner_uv_locks_on_corner() -> None:
    """_find_best_2d_corner_uv must lock onto a 90-deg corner within <= 3 px despite strong 1D stripes."""
    img = np.full((768, 1024), 0.18, dtype=np.float32)
    # Strong 1D vertical stripes on the left (full height, zero |Gx|*|Gy|)
    for x in range(60, 260, 16):
        img[:, x : x + 8] = 0.88
    # Sharp 2D rectangular pad/block whose top-left corner is at (620, 290)
    img[290:540, 620:880] = 0.82
    # Blank substrate at bottom-left
    # Test ROI restricted around top-left corner and also full-frame corner lock
    u_c, v_c = UniversalSEMAgent._find_best_2d_corner_uv(_u16(img), roi=(500, 180, 740, 400), margin=40)
    assert math.hypot(u_c - 620.0, v_c - 290.0) <= 3.0
    u_all, v_all = UniversalSEMAgent._find_best_2d_corner_uv(_u16(img), margin=40)
    assert min(
        math.hypot(u_all - xc, v_all - yc)
        for xc, yc in ((620.0, 290.0), (880.0, 290.0), (620.0, 540.0), (880.0, 540.0))
    ) <= 3.0


def test_tilt_height_bosch_footing_trench() -> None:
    """Tall scalloped Bosch comb sidewall with deep dark shadow trench below bright footing peak must anchor accurately."""
    img = np.full((768, 1024), 0.25, dtype=np.float32)
    tilt = 0.50
    for y0 in (50, 310, 570):
        img[y0 : y0 + 36, 200:850] = 0.72
        ym = y0 + 50
        img[ym : ym + 42, 200:850] = 0.72
        # Top edge rim + oscillating Bosch sidewall for 68 px down to ym+42+68=ym+110
        for dy in range(68):
            img[ym + 42 + dy, 200:850] = 0.28 + 0.04 * math.sin(0.5 * dy)
        # Prominent bright footing spike (+0.40*dyn) right before dark trench at ym+110..ym+115
        img[ym + 109 : ym + 112, 200:850] = 0.62
        img[ym + 112 : ym + 118, 200:850] = 0.14
        # Floor scan hum near next finger
        img[ym + 185 : ym + 195, 200:850] = 0.34
    px_m = 8e-8
    res = measure_tilt_height(_u16(img), px_m, tilt_rad=tilt)
    assert res.diagnostics.get("method") == "comb_sidewall"
    expected = 68.0 * px_m / math.sin(tilt)
    assert abs(res.value - expected) / expected < 0.08


def test_tilt_height_bosch_striation_xstd_drop() -> None:
    """Tall flat-mean Bosch sidewall whose row intensity matches floor must anchor via horizontal striation drop."""
    rng = np.random.default_rng(12)
    h, w = 768, 1024
    tilt = 0.45
    img = np.full((h, w), 0.42, dtype=np.float32) + rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
    # Persistent vertical striations along Bosch sidewall (std ~0.040 -> ~2600 u16 counts) vs quiet floor (~1000 counts)
    cols_striation = (0.045 * np.sin(np.arange(w) * 0.31) + 0.030 * np.cos(np.arange(w) * 0.17)).astype(np.float32)
    for y0 in (40, 310, 580):
        img[y0 : y0 + 34, 150:880] = 0.72 + rng.normal(0.0, 0.015, size=(34, 730))
        ym = y0 + 52
        img[ym : ym + 38, 150:880] = 0.72 + rng.normal(0.0, 0.015, size=(38, 730))
        # Sidewall runs exactly 76 px down to ym+38+76, with identical 0.42 mean brightness as the floor + faint scallops
        for dy in range(76):
            row_val = 0.42 + 0.018 * math.sin(0.55 * dy) + cols_striation[150:880]
            img[ym + 38 + dy, 150:880] = row_val + rng.normal(0.0, 0.015, size=730)
    px_m = 8e-8
    res = measure_tilt_height(_u16(np.clip(img, 0.0, 1.0)), px_m, tilt_rad=tilt)
    assert res.diagnostics.get("method") == "comb_sidewall"
    expected = 76.0 * px_m / math.sin(tilt)
    assert abs(res.value - expected) / expected < 0.015


def test_measure_grating_offcenter_with_bright_wall() -> None:
    """Off-center grating in bottom-right with a stray bright vertical edge on the left must recover duty/pitch."""
    h, w = 768, 1024
    img = np.full((h, w), 0.30, dtype=np.float32)
    # Stray bright vertical waveguide/wall on left edge
    img[:, 30:36] = 0.92
    # Grating pad confined to bottom-right quadrant [460:768, 480:1024], pitch=46 px, duty=0.45 -> tooth~20.7 px
    pitch_px = 46.0
    duty_true = 0.45
    tooth_px = pitch_px * duty_true
    x_rel = np.arange(480, w, dtype=np.float32) - 480.0
    phase = np.mod(x_rel, pitch_px)
    tooth_row = np.where(phase < tooth_px, 0.72, 0.32).astype(np.float32)
    img[460:h, 480:w] = tooth_row[None, :]
    px_m = 2.25e-8
    res_d = measure_grating(_u16(img), px_m, mode="duty")
    assert abs(res_d.value - duty_true) / duty_true < 0.03
    res_p = measure_grating(_u16(img), px_m, mode="pitch")
    assert abs(res_p.value - pitch_px * px_m) / (pitch_px * px_m) < 0.02


def test_tilt_height_bosch_striation_spike_immune() -> None:
    """A sharp single-row x_std spike near the base must not bias Tier-2 50%-crossing Bosch height."""
    rng = np.random.default_rng(27)
    h, w = 768, 1024
    tilt = 0.45
    img = np.full((h, w), 0.42, dtype=np.float32) + rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
    cols_striation = (0.045 * np.sin(np.arange(w) * 0.31) + 0.030 * np.cos(np.arange(w) * 0.17)).astype(np.float32)
    for y0 in (40, 310, 580):
        img[y0 : y0 + 34, 150:880] = 0.72 + rng.normal(0.0, 0.015, size=(34, 730))
        ym = y0 + 52
        img[ym : ym + 38, 150:880] = 0.72 + rng.normal(0.0, 0.015, size=(38, 730))
        for dy in range(76):
            mult = 1.45 if dy == 70 else 1.0
            row_val = 0.42 + 0.018 * math.sin(0.55 * dy) + mult * cols_striation[150:880]
            img[ym + 38 + dy, 150:880] = row_val + rng.normal(0.0, 0.015, size=730)
    px_m = 8e-8
    res = measure_tilt_height(_u16(np.clip(img, 0.0, 1.0)), px_m, tilt_rad=tilt)
    assert res.diagnostics.get("method") == "comb_sidewall"
    expected = 76.0 * px_m / math.sin(tilt)
    assert abs(res.value - expected) / expected < 0.015


def test_measure_grating_pure_noise_low_confidence() -> None:
    """Bare noisy substrate with no periodic grating must report low confidence (<= 0.25)."""
    rng = np.random.default_rng(7)
    noise = rng.normal(0.5, 0.12, size=(768, 1024)).astype(np.float32)
    res = measure_grating(_u16(np.clip(noise, 0.0, 1.0)), 2.25e-8, mode="duty")
    assert res.confidence <= 0.25


def test_find_periodic_grating_roi_rejects_taper_ramp() -> None:
    """Noisy unetched taper ramp must score 0.0, while a periodic grating scores >= 5.0 at its center."""
    rng = np.random.default_rng(13)
    h, w = 768, 1024
    px_m = 0.127 / (1000.0 * 1024.0)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    # Sloped dark-to-bright taper edge without periodic teeth
    taper = np.where(yy - 0.15 * xx > 220.0, 0.65, 0.25).astype(np.float32)
    taper += rng.normal(0.0, 0.04, size=(h, w)).astype(np.float32)
    _, _, sc_ramp = UniversalSEMAgent._find_periodic_grating_roi(_u16(np.clip(taper, 0.0, 1.0)), px_m)
    assert sc_ramp == 0.0

    # Periodic grating patch around (640, 384), 0.90 um pitch
    grat = np.full((h, w), 0.28, dtype=np.float32) + rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
    pitch_px = 0.90e-6 / px_m
    x_rel = np.arange(480, 800, dtype=np.float32) - 480.0
    teeth = np.where(np.mod(x_rel, pitch_px) < 0.45 * pitch_px, 0.78, 0.30).astype(np.float32)
    grat[260:510, 480:800] = teeth[None, :]
    ug, vg, sc_grat = UniversalSEMAgent._find_periodic_grating_roi(_u16(np.clip(grat, 0.0, 1.0)), px_m)
    assert sc_grat >= 5.0
    assert abs(ug - 640.0) < 120.0
    assert abs(vg - 384.0) < 120.0


def test_find_mems_comb_banks_relaxed_small_bank() -> None:
    """Smaller single horizontal comb bank must still return banks_ok=True centered on the bank."""
    img = np.full((768, 1024), 0.15, dtype=np.float32)
    # 56x110 horizontal comb bank around (420, 360) -> below by>=140 & area>=10000 pair gate
    for y in range(306, 416, 10):
        img[y : min(416, y + 5), 392:448] = 0.85
    banks, ok = find_mems_comb_banks_checked(_u16(img))
    assert ok is True
    assert len(banks) >= 1
    cx = 0.5 * (banks[0][0] + banks[0][2])
    cy = 0.5 * (banks[0][1] + banks[0][3])
    assert abs(cx - 420.0) < 40.0
    assert abs(cy - 360.0) < 40.0


def test_mems_comb_wide_gap_floor_immune() -> None:
    """Deep-trench p10 + wide-gap floor (~0.30) must not pull i_plat off the bright silicon plateau."""
    img = np.full((768, 1024), 0.30, dtype=np.float32)
    # 6 fingers (w=41 px) with 3 narrow deep gaps (g_n=36 px at 0.16) and 2 wide gaps (g_w=165 px at 0.30)
    # Pitch = 41 + 36 + 41 + 165 = 283 px
    y_starts = [32, 109, 315, 392, 598, 675]
    for i, y0 in enumerate(y_starts):
        img[y0 : y0 + 41, :] = 0.64
        if i % 2 == 0 and i + 1 < len(y_starts):
            img[y0 + 41 : y_starts[i + 1], :] = 0.16
    px_m = 6.890190972222222e-08
    res = measure_mems_comb(_u16(img), px_m, mode="moving_pitch")
    assert res.diagnostics.get("transposed") is True
    assert res.diagnostics.get("n_fingers") == 6
    expected = 283.0 * px_m
    assert abs(res.value - expected) / expected < 0.005
