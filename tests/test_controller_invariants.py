"""Regression unit tests for scored-budget enforcement, observation provenance, safe submit, and detectors."""

from __future__ import annotations

import math

import cv2
import httpx
import numpy as np

from sem_agent.agent import UniversalSEMAgent, _make_obs
from sem_agent.alignment import MicroscopeAligner
from sem_agent.config import AgentConfig
from sem_agent.env_wrapper import SEMEnvWrapper
from sem_agent.perception.defect_detectors import (
    DefectDetection,
    _subpixel_edge_pos,
    detect_asic_track_defect,
    detect_particles,
    locate_asic_layer_band_with_margin,
    measure_pillar_cone_angle_rad,
    rank_pads_by_template_residual,
)
from sem_agent.sim.local_sem import LocalSEMSession, build_benchmark_suite


def test_scored_budget_enforcement_clamps_to_150(monkeypatch) -> None:
    """Practice 420-action budgets must clamp to 150 actions when enforce_scored_budget=True."""
    task = next(t for t in build_benchmark_suite(seed=101) if t.challenge["id"] == "hunt-particle")
    ch = dict(task.challenge)
    ch["budget"] = {"actions": 420, "time": 900.0}
    sess = LocalSEMSession(specimen=task.specimen, seed=task.seed, challenge=ch, truth=task.truth)
    seen_budgets: list[tuple[int, float]] = []
    orig_init = SEMEnvWrapper.__init__

    def _spy_init(self, session, budget_actions=180, budget_time_s=600.0, safety_fraction=0.85, timing="wall"):
        seen_budgets.append((int(budget_actions), float(budget_time_s)))
        return orig_init(self, session, budget_actions=budget_actions, budget_time_s=budget_time_s, safety_fraction=safety_fraction, timing=timing)

    monkeypatch.setattr(SEMEnvWrapper, "__init__", _spy_init)
    cfg = AgentConfig(llm_backend="rule", use_dinov2=False, enforce_scored_budget=True)
    agent = UniversalSEMAgent(config=cfg)
    res = agent.solve(sess, ch, dry_run=False)
    assert seen_budgets == [(150, 600.0)]
    assert res.actions_used <= 150
    assert res.submission_reply["correct"] is True


def test_frame_observation_provenance_no_double_centering() -> None:
    """Pairing a detection with its own frame prevents stage-shift double-counting."""
    sess = LocalSEMSession(specimen="asic", seed=1)
    env = SEMEnvWrapper(sess, budget_actions=150)
    img1 = np.zeros((768, 1024), dtype=np.uint16)
    ro1 = {"pixel": 1.0e-7, "mag": 1000.0, "stage": {"x": 10.0e-6, "y": 20.0e-6, "wd": 0.01, "tilt": 0.0}}
    det1 = DefectDetection(found=True, u_px=612.0, v_px=284.0, bbox=(590, 260, 634, 308), confidence=0.92)
    obs1 = _make_obs(det1, img1, ro1, env)
    # du = +100px -> dx = -100 * 1e-7 = -10um -> tx = 0um; dv = -100px -> dy = +10um -> ty = 30um
    assert abs(obs1.stage_xy_m[0] - 0.0) < 1e-12
    assert abs(obs1.stage_xy_m[1] - 30.0e-6) < 1e-12


class _TimeoutThenReconciledSession:
    def __init__(self) -> None:
        self.submit_calls = 0
        self.attempts_used = 0

    def schema(self):
        return {"controls": [], "actions": []}

    def state(self):
        return {
            "controls": {"res": "1024x768", "dwell": 1e-6},
            "readouts": {"t": 1.0, "frameTime": 0.2},
            "run": {"time_used": 1.5, "wall_used": 1.5, "sim_used": 0.1, "actions_used": 10, "attempts_used": self.attempts_used},
        }

    def submit(self, **_kwargs):
        self.submit_calls += 1
        self.attempts_used = 1
        raise httpx.ReadTimeout("timed out after server recorded submission")


def test_submit_does_not_double_submit_after_timeout_when_attempt_recorded() -> None:
    """Timeout after server counted attempt_used=1 must reconcile via state() rather than re-submitting."""
    sess = _TimeoutThenReconciledSession()
    env = SEMEnvWrapper(sess, budget_actions=150)
    reply = env.submit(x=1.0e-4, y=-2.0e-4)
    assert sess.submit_calls == 1
    assert reply["status"] == "reconciled_after_timeout"


def test_locate_asic_layer_band_matched_filter_synthetic() -> None:
    """5-column matched filter must localize M3 and M4 even when M1/M2 contrast is much higher."""
    img = np.full((768, 1024), 95, dtype=np.uint8)
    x0, s = 290, 96
    # M1 (very bright H stripes), M2 (bright V stripes), M3 (fainter H stripes), M4 (fainter V stripes)
    for y in range(60, 710, 10):
        img[y : y + 4, x0 + 6 : x0 + s - 6] = 220
        img[y : y + 4, x0 + 2 * s + 6 : x0 + 3 * s - 6] = 140
    for x in range(x0 + s + 6, x0 + 2 * s - 6, 10):
        img[60:710, x : x + 4] = 215
    for x in range(x0 + 3 * s + 6, x0 + 4 * s - 6, 10):
        img[60:710, x : x + 4] = 140
    # Stepped walls
    for k in range(6):
        cv2.line(img, (x0 + k * s, 55), (x0 + k * s, 715), 180 if k % 2 == 0 else 60, 2)

    m3_bbox, score, margin = locate_asic_layer_band_with_margin(img, target_layer="M3")
    m4_bbox, _, _ = locate_asic_layer_band_with_margin(img, target_layer="M4")
    assert score >= 3.5 and margin > 0.0
    assert abs(0.5 * (m3_bbox[0] + m3_bbox[2]) - (x0 + 2.5 * s)) <= 12
    assert abs(0.5 * (m4_bbox[0] + m4_bbox[2]) - (x0 + 3.5 * s)) <= 12


def test_rank_pads_by_template_residual_picks_cracked_pad() -> None:
    """Leave-one-out healthy-pad subtraction should rank the single cracked pad #1."""
    ro = {"pixel": 1e-7, "mag": 1500.0}
    rng = np.random.default_rng(11)
    pad_frames = []
    for i in range(5):
        img = np.full((768, 1024), 45, dtype=np.uint8)
        cv2.rectangle(img, (280, 180), (744, 588), 210, -1)
        # Nested healthy inner border present on all pads
        cv2.rectangle(img, (320, 220), (704, 548), 160, 4)
        if i == 3:
            cv2.line(img, (440, 320), (590, 430), 30, 5)
        noisy = np.clip(img.astype(np.int16) + rng.integers(-6, 7, size=img.shape), 0, 255).astype(np.uint8)
        pad_frames.append((noisy.astype(np.uint16) * 256, ro))

    ranked = rank_pads_by_template_residual(pad_frames)
    assert ranked[0][0] == 3
    assert ranked[0][1] > ranked[1][1]


def test_fast_focus_stig_calibrates_stig_before_focus(monkeypatch) -> None:
    """When refine_stig=True, stigX/stigY must be calibrated at wd+prior_df before sweeping focus."""
    sess = LocalSEMSession(specimen="asic", seed=3)
    env = SEMEnvWrapper(sess, budget_actions=150)
    aligner = MicroscopeAligner()
    wd = float((env._last_readouts.get("stage") or {}).get("wd", 0.01))
    prior_df = -8.5e-5
    f0 = wd + prior_df

    set_history: list[dict[str, float]] = []
    orig_measure = aligner._measure_sharpness_at

    def _fake_measure(env_arg, metric="comp", dwell=1e-6, **set_kw):
        if set_kw:
            env_arg.set(**{k: v for k, v in set_kw.items() if k != "dwell"})
        set_history.append({k: float(v) for k, v in set_kw.items() if isinstance(v, (int, float))})
        cur_f = float(env_arg._last_controls.get("focus", f0))
        cur_sx = float(env_arg._last_controls.get("stigX", 0.0))
        cur_sy = float(env_arg._last_controls.get("stigY", 0.0))
        # Plant a sagittal trap + isotropic peak around f0
        score = 10.0 - ((cur_sx - 0.35) ** 2 + (cur_sy + 0.45) ** 2) * 8.0 - ((cur_f - f0) * 1e5) ** 2
        return float(score), np.zeros((384, 512), dtype=np.uint16)

    monkeypatch.setattr(aligner, "_measure_sharpness_at", _fake_measure)
    _ = orig_measure
    aligner.fast_focus_stig_from_prior(
        env,
        coarse_mag=6000.0,
        fine_mag=12000.0,
        prior_df=prior_df,
        refine_stig=True,
        reuse_stig=False,
    )
    first_sx_idx = next(i for i, kw in enumerate(set_history) if "stigX" in kw)
    first_focus_sweep_idx = next(
        i for i, kw in enumerate(set_history) if "focus" in kw and abs(kw["focus"] - f0) > 1e-9
    )
    assert first_sx_idx < first_focus_sweep_idx
    assert abs(float(env.optical_cal["stigX"]) - 0.35) <= 0.1
    assert abs(float(env.optical_cal["stigY"]) + 0.45) <= 0.1


def test_coarse_focus_around_wd_expands_endpoint(monkeypatch) -> None:
    """coarse_focus_around_wd must expand past an endpoint when sharpness peaks outside initial offsets."""
    sess = LocalSEMSession(specimen="asic", seed=5)
    env = SEMEnvWrapper(sess, budget_actions=150)
    aligner = MicroscopeAligner()
    center_f = 0.009250
    true_peak_f = 0.009282  # outside (-20, -10, 0, +10, +20) um around 0.009250

    def _fake_measure(env_arg, metric="comp", dwell=1e-6, **set_kw):
        f_val = float(set_kw.get("focus", env_arg._last_controls.get("focus", center_f)))
        env_arg.set(focus=f_val)
        sc = 50.0 - ((f_val - true_peak_f) * 1e6) ** 2
        return float(sc), np.zeros((384, 512), dtype=np.uint16)

    monkeypatch.setattr(aligner, "_measure_sharpness_at", _fake_measure)
    bv = aligner.coarse_focus_around_wd(
        env,
        offsets=(-2.0e-5, -1.0e-5, 0.0, 1.0e-5, 2.0e-5),
        center_focus=center_f,
        expand_steps=2,
    )
    assert abs(bv - true_peak_f) < 3.0e-6


def test_fast_focus_stig_global_grid_recovers_high_astigmatism(monkeypatch) -> None:
    """5-point coarse stig grid must recover near-boundary astigmatism before focus sweep."""
    sess = LocalSEMSession(specimen="metalens", seed=12)
    env = SEMEnvWrapper(sess, budget_actions=150)
    aligner = MicroscopeAligner()
    wd = float((env._last_readouts.get("stage") or {}).get("wd", 0.01))
    prior_df = -8.2e-5
    f0 = wd + prior_df
    set_history: list[dict[str, float]] = []

    def _fake_measure(env_arg, metric="comp", dwell=1e-6, **set_kw):
        if set_kw:
            env_arg.set(**{k: v for k, v in set_kw.items() if k != "dwell"})
        set_history.append({k: float(v) for k, v in set_kw.items() if isinstance(v, (int, float))})
        cur_f = float(env_arg._last_controls.get("focus", f0))
        cur_sx = float(env_arg._last_controls.get("stigX", 0.0))
        cur_sy = float(env_arg._last_controls.get("stigY", 0.0))
        score = 25.0 - ((cur_sx - 0.46) ** 2 + (cur_sy + 0.46) ** 2) * 12.0 - ((cur_f - f0) * 1e5) ** 2
        return float(score), np.zeros((384, 512), dtype=np.uint16)

    monkeypatch.setattr(aligner, "_measure_sharpness_at", _fake_measure)
    aligner.fast_focus_stig_from_prior(
        env,
        coarse_mag=8000.0,
        fine_mag=20000.0,
        prior_df=prior_df,
        refine_stig=True,
        reuse_stig=False,
    )
    first_sx_idx = next(i for i, kw in enumerate(set_history) if "stigX" in kw)
    first_focus_sweep_idx = next(
        i for i, kw in enumerate(set_history) if "focus" in kw and abs(kw["focus"] - f0) > 1e-9
    )
    assert first_sx_idx < first_focus_sweep_idx
    assert abs(float(env.optical_cal["stigX"]) - 0.46) <= 0.08
    assert abs(float(env.optical_cal["stigY"]) + 0.46) <= 0.08


def test_fast_focus_stig_fine_polish_refines_interior_peak(monkeypatch) -> None:
    """Fine polish must keep interior quadratic peaks (not reset to center) and run 2.5um focus at >=15000x."""
    sess = LocalSEMSession(specimen="metalens", seed=14)
    env = SEMEnvWrapper(sess, budget_actions=150)
    aligner = MicroscopeAligner()
    wd = float((env._last_readouts.get("stage") or {}).get("wd", 0.01))
    prior_df = -8.2e-5
    f0 = wd + prior_df
    focus_probes_at_fine: list[float] = []

    def _fake_measure(env_arg, metric="comp", dwell=1e-6, **set_kw):
        if set_kw:
            env_arg.set(**{k: v for k, v in set_kw.items() if k != "dwell"})
        cur_mag = float(env_arg._last_controls.get("mag", 8000.0))
        cur_f = float(env_arg._last_controls.get("focus", f0))
        cur_sx = float(env_arg._last_controls.get("stigX", 0.0))
        cur_sy = float(env_arg._last_controls.get("stigY", 0.0))
        if cur_mag >= 15000.0:
            if "focus" in set_kw:
                focus_probes_at_fine.append(cur_f)
            # Peak near center (0.05, -0.04, f0 + 1.0e-6) so center wins discrete 3-pt sweep
            score = 30.0 - ((cur_sx - 0.05) ** 2 + (cur_sy + 0.04) ** 2) * 80.0 - ((cur_f - (f0 + 1.0e-6)) * 1e6) ** 2
        else:
            score = 25.0 - (cur_sx ** 2 + cur_sy ** 2) * 40.0 - ((cur_f - f0) * 1e5) ** 2
        return float(score), np.zeros((384, 512), dtype=np.uint16)

    monkeypatch.setattr(aligner, "_measure_sharpness_at", _fake_measure)
    aligner.fast_focus_stig_from_prior(
        env,
        coarse_mag=8000.0,
        fine_mag=20000.0,
        prior_df=prior_df,
        refine_stig=True,
        fine_stig=True,
        reuse_stig=False,
    )
    assert abs(float(env.optical_cal["stigX"]) - 0.05) <= 0.02
    assert abs(float(env.optical_cal["stigY"]) + 0.04) <= 0.02
    f_saved = float(next(iter(env.optical_cal["focus_by_mode"].values())))
    assert abs(f_saved - (f0 + 1.0e-6)) <= 0.8e-6
    assert len(focus_probes_at_fine) >= 6


def test_large_sphere_unclipped_remap_deconvolution() -> None:
    """Large-sphere 360-deg moat-foot + 18-gon estimator must recover radius tightly without rim saturation."""
    h, w = 768, 1024
    pixel_m = 3.2e-8
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx = xx - 512.0
    dy = yy - 384.0
    r = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    r_true = 150.0
    # 18-gon polygonal cross-section matching physical 3D mesh facets
    dth = (th % (2.0 * math.pi / 18.0)) - (math.pi / 18.0)
    r_poly = r_true * math.cos(math.pi / 18.0) / np.cos(dth)
    core = 20000.0 + 16000.0 * (1.0 / (1.0 + np.exp(np.clip((r - (r_poly - 2.0)) / 1.1, -50.0, 50.0))))
    rim = 30000.0 * np.exp(-0.5 * ((r - (r_poly - 3.5)) / 1.4) ** 2)
    moat = -3200.0 * np.exp(-0.5 * ((r - (r_poly + 1.0)) / 2.2) ** 2)
    img_f = cv2.GaussianBlur(np.clip(core + rim + moat, 0.0, 62000.0).astype(np.float32), (3, 3), 0.5)
    img_u16 = np.round(img_f).astype(np.uint16)

    det = detect_particles(img_u16, pixel_m, min_diam_m=2.5e-6)
    assert det.found is True
    assert float(det.diagnostics.get("sat_hi_frac", 1.0)) == 0.0
    assert int(det.diagnostics.get("unclipped_rays", 0)) >= 300
    assert abs((det.equiv_diameter_m / pixel_m) - (2.0 * r_true)) / (2.0 * r_true) <= 0.005


def test_subpixel_edge_pos_signed_ignores_adjacent_opposite_trench() -> None:
    """Directional gradient sign must lock onto the true step edge and ignore a stronger opposite-sign trench."""
    x = np.arange(400, dtype=np.float64)
    # Stronger negative drop at x=194 (-0.80 step) followed by true positive rising edge at x=200 (+0.35 step)
    neg_drop = 0.80 / (1.0 + np.exp(-(x - 194.0) / 1.0))
    pos_step = 0.35 / (1.0 + np.exp(-(x - 200.0) / 1.0))
    prof = 1.0 - neg_drop + pos_step

    pos_signed = _subpixel_edge_pos(prof, 198.0, 12, expected_sign=1.0)
    pos_abs = _subpixel_edge_pos(prof, 198.0, 12, expected_sign=0.0)
    assert pos_abs is not None and abs(pos_abs - 194.0) <= 0.6
    assert pos_signed is not None and abs(pos_signed - 200.0) <= 0.6


def test_m3_short_zoomed_bridge_exempt_and_symmetric_cy() -> None:
    """Zoomed M3 ETD bridge (bright top + dark lower face + below-bridge shadow) must not reject or skew cy."""
    h, w = 768, 1024
    pixel_m = 2.7e-8
    img = np.full((h, w), 0.30, dtype=np.float32)
    pitch = 36
    for y0 in range(72, 680, pitch):
        img[y0 : y0 + 20, 120:904] = 0.72
        img[y0 + 20 : y0 + pitch, 120:904] = 0.16
    y_gap_0, y_gap_1 = 360 + 20, 360 + pitch
    y_mid = (y_gap_0 + y_gap_1) // 2
    # Realistic ETD bridge contrast inside the gap + modest dark shadow just below it on the wire
    img[y_gap_0:y_mid, 496:528] = 0.80
    img[y_mid:y_gap_1, 496:528] = 0.56
    img[y_gap_1 : y_gap_1 + 6, 496:528] = 0.44
    img_blur = cv2.GaussianBlur(img, (5, 5), 1.0)
    rng = np.random.default_rng(7)
    noisy = np.clip(img_blur + rng.normal(0.0, 0.01, size=(h, w)).astype(np.float32), 0.0, 1.0)
    img_u16 = np.round(noisy * 65535.0).astype(np.uint16)

    det_zoom = detect_asic_track_defect(img_u16, pixel_m, mode="m3_short")
    assert det_zoom.found is True
    assert abs(det_zoom.v_px - (0.5 * (y_gap_0 + y_gap_1))) <= 1.5

    # Coarse strip pixel_m (>= 4e-8) with a gap-spanning bright bridge + below shadow must also be exempt
    det_strip = detect_asic_track_defect(img_u16, 5.5e-8, mode="m3_short")
    assert det_strip.found is True


def test_cone_angle_median_affine_fold_debris_immune() -> None:
    """Median 2D affine lattice folding must ignore bright debris corrupting outlier pillars."""
    h, w = 768, 1024
    pixel_m = 6.2e-9
    pitch = 72.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img_f = np.full((h, w), 12000.0, dtype=np.float32)
    centers: list[tuple[float, float]] = []
    for ky in range(1, 10):
        for kx in range(1, 14):
            cx = kx * pitch + 20.0
            cy = ky * pitch + 18.0
            if 50.0 < cx < w - 50.0 and 50.0 < cy < h - 50.0:
                centers.append((cx, cy))
                r = np.hypot(xx - cx, yy - cy)
                core = 16000.0 * (1.0 / (1.0 + np.exp(np.clip((r - 13.0) / 1.2, -50.0, 50.0))))
                ring = 28000.0 * np.exp(-0.5 * ((r - 17.5) / 2.6) ** 2)
                img_f = np.maximum(img_f, 12000.0 + core + ring)

    clean_u16 = np.round(np.clip(cv2.GaussianBlur(img_f, (3, 3), 0.7), 0.0, 62000.0)).astype(np.uint16)
    debris_f = img_f.copy()
    for dcx, dcy in (centers[3], centers[len(centers) // 2]):
        r_d = np.hypot(xx - (dcx + 6.0), yy - (dcy - 4.0))
        debris_f = np.where(r_d <= 18.0, 58000.0, debris_f)
    debris_u16 = np.round(np.clip(cv2.GaussianBlur(debris_f, (3, 3), 0.7), 0.0, 62000.0)).astype(np.uint16)

    det_clean = measure_pillar_cone_angle_rad(clean_u16, pixel_m, pillar_height_m=0.6e-6)
    det_debris = measure_pillar_cone_angle_rad(debris_u16, pixel_m, pillar_height_m=0.6e-6)
    assert det_clean.found is True and det_debris.found is True
    assert int(det_clean.diagnostics.get("folds", 0)) >= 20
    assert int(det_debris.diagnostics.get("folds", 0)) >= 20
    alpha_clean = float(det_clean.diagnostics["cone_angle_rad"])
    alpha_debris = float(det_debris.diagnostics["cone_angle_rad"])
    assert abs(alpha_clean - alpha_debris) <= 0.004


def test_low_mag_compact_sphere_beats_textured_pad() -> None:
    """At 140x wafer scan, a compact bright sphere must outscore a larger dim textured pad."""
    h, w = 768, 1024
    pixel_m = 8.65e-7
    rng = np.random.default_rng(19)
    img_f = rng.normal(22000.0, 2600.0, size=(h, w)).astype(np.float32)
    # Large textured dim calibration pad (60x60) at bottom-left
    pad_tex = rng.normal(12000.0, 5000.0, size=(60, 60)).astype(np.float32)
    img_f[640:700, 140:200] += pad_tex
    # Compact bright sphere (6 px diameter) near center
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r_sph = np.hypot(xx - 464.0, yy - 395.0)
    img_f += 38000.0 * np.exp(-0.5 * (r_sph / 2.2) ** 2)
    img_u16 = np.round(np.clip(img_f, 0.0, 65535.0)).astype(np.uint16)

    det = detect_particles(img_u16, pixel_m, min_diam_m=2.5e-6)
    assert det.found is True
    assert det.diagnostics.get("mode") == "low_mag_compact_sphere"
    assert abs(det.u_px - 464.0) <= 2.0 and abs(det.v_px - 395.0) <= 2.0


def test_fast_focus_stig_off_prior_resets_to_f0_and_recovers(monkeypatch) -> None:
    """Off-prior fallback must reset focus back to f0 (circle of least confusion) when re-bracketing stig."""
    sess = LocalSEMSession(specimen="asic", seed=17)
    env = SEMEnvWrapper(sess, budget_actions=150)
    aligner = MicroscopeAligner()
    wd = float((env._last_readouts.get("stage") or {}).get("wd", 0.01))
    prior_df = -8.5e-5
    f0 = wd + prior_df
    focus_at_offprior_stig: list[float] = []
    seen_f1_sweep = False

    def _fake_measure(env_arg, metric="comp", dwell=1e-6, **set_kw):
        nonlocal seen_f1_sweep
        if set_kw:
            env_arg.set(**{k: v for k, v in set_kw.items() if k != "dwell"})
        cur_f = float(env_arg._last_controls.get("focus", f0))
        cur_sx = float(env_arg._last_controls.get("stigX", 0.0))
        cur_sy = float(env_arg._last_controls.get("stigY", 0.0))
        if abs(cur_f - f0) > 2.2e-5 and "focus" in set_kw:
            seen_f1_sweep = True
        if seen_f1_sweep and ("stigX" in set_kw or "stigY" in set_kw) and abs(cur_f - f0) <= 1e-8:
            focus_at_offprior_stig.append(cur_f)
        # First focus sweep only sees a sagittal line-focus peak at f0 + 30 um; once off-prior stig resets to f0, peak returns to f0
        if not focus_at_offprior_stig:
            score = 18.0 - ((cur_sx - 0.35) ** 2 + (cur_sy + 0.25) ** 2) * 8.0 - ((cur_f - (f0 + 3.0e-5)) * 1e5) ** 2
        else:
            score = 30.0 - ((cur_sx - 0.35) ** 2 + (cur_sy + 0.25) ** 2) * 14.0 - ((cur_f - f0) * 1e5) ** 2
        return float(score), np.zeros((384, 512), dtype=np.uint16)

    monkeypatch.setattr(aligner, "_measure_sharpness_at", _fake_measure)
    aligner.fast_focus_stig_from_prior(
        env,
        coarse_mag=6000.0,
        fine_mag=12000.0,
        prior_df=prior_df,
        refine_stig=True,
        fine_stig=True,
        reuse_stig=False,
        recovery_thresh=1.2,
    )
    assert focus_at_offprior_stig
    f_saved = float(next(iter(env.optical_cal["focus_by_mode"].values())))
    assert abs(f_saved - f0) <= 1.0e-5
