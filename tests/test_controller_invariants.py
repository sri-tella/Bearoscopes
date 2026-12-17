"""Regression unit tests for scored-budget enforcement, observation provenance, safe submit, and detectors."""

from __future__ import annotations

import cv2
import httpx
import numpy as np

from sem_agent.agent import UniversalSEMAgent, _make_obs
from sem_agent.alignment import MicroscopeAligner
from sem_agent.config import AgentConfig
from sem_agent.env_wrapper import SEMEnvWrapper
from sem_agent.perception.defect_detectors import (
    DefectDetection,
    locate_asic_layer_band_with_margin,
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
