"""Controller safety, VLM contract, resume calibration, sharpness gate, and perturbation tests."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import cv2
import numpy as np
import pytest

from sem_agent.agent import UniversalSEMAgent
from sem_agent.alignment import MicroscopeAligner, fft_sharpness
from sem_agent.config import AgentConfig, EnvSecrets
from sem_agent.env_wrapper import SEMEnvWrapper, StreamFrameBuffer
from sem_agent.llm.base import ROIBox, Verification
from sem_agent.llm.claude_backend import ClaudeVisionLLM
from sem_agent.perception.defect_detectors import detect_asic_track_defect, detect_metalens_patch, detect_particles
from sem_agent.sim.local_sem import LocalSEMSession
from sem_agent.task_spec import TaskKind, TaskSpec


def test_poisoned_resume_does_not_mark_stig_calibrated() -> None:
    """Interrupted session with nonzero stigX/Y must NOT blindly set stig_calibrated=True on resume."""
    sess = LocalSEMSession(
        specimen="soimems",
        seed=5,
        truth={"gtX_target": 0.0, "gtY_target": 0.0, "apX_target": 0.0, "apY_target": 0.0, "scX_target": 0.0, "scY_target": 0.0},
        start_controls={
            "wd": 0.010,
            "focus": 0.009915,
            "stigX": 0.90716,
            "stigY": -0.27401,
            "rot": 0.0,
            "srot": 0.0,
            "tilt": 0.0,
            "bsX": 0.0,
            "bsY": 0.0,
            "gtX": 0.0,
            "gtY": 0.0,
            "apX": 0.0,
            "apY": 0.0,
            "scX": 0.0,
            "scY": 0.0,
            "brightness": 0.0,
            "contrast": 50.0,
        },
    )
    orig_state = sess.state

    def _resumed_state() -> dict[str, Any]:
        st = orig_state()
        st["run"] = {"actions_used": 69, "time_used": 45.0, "wall_used": 90.0, "sim_used": 2.0, "attempts_used": 0}
        ro = dict(st["readouts"])
        panel = dict(ro.get("panel") or {})
        panel["apMeta"] = "0.1 px"
        panel["scMeta"] = "0.1 px"
        ro["panel"] = panel
        ro["gunTransmission"] = 1.0
        st["readouts"] = ro
        return st

    sess.state = _resumed_state  # type: ignore[method-assign]
    env = SEMEnvWrapper(sess, budget_actions=150)
    spec = TaskSpec(
        challenge_id="hunt-gap-particle",
        track="defect_hunt",
        answer_type="locate",
        specimen="soimems",
        task_kind=TaskKind.DEFECT_PARTICLE,
        raw_brief="Find the tiny particle in the MEMS electrode gap.",
    )
    aligner = MicroscopeAligner()
    aligner.align(env, spec, preserve_stage=False, overview_mag=220.0)
    assert env.optical_cal.get("stig_calibrated") is False
    assert env.optical_cal.get("stig_verified", False) is False


def test_vlm_rescue_locate_contract_uses_locate_roi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forcing the VLM rescue branch at submit time must call VLM.locate_roi (not locate_defect) cleanly."""
    sess = LocalSEMSession(specimen="soimems", seed=17)
    cfg = AgentConfig(
        llm_backend="claude",
        use_dinov2=False,
        save_telemetry_dir=tmp_path,
        enforce_scored_budget=True,
    )
    mock_vlm = create_autospec(ClaudeVisionLLM, instance=True)
    mock_vlm.calls_used = 0
    mock_vlm.total_latency_s = 0.0
    mock_vlm.estimated_cost_usd = 0.0
    mock_vlm.parse_task.return_value = TaskSpec(
        challenge_id="hunt-particle-find",
        track="defect_hunt",
        answer_type="locate",
        specimen="soimems",
        task_kind=TaskKind.GENERIC_LOCATE,
        raw_brief="Locate generic defect.",
    )
    mock_vlm.can_call.return_value = True
    mock_vlm.locate_roi.return_value = ROIBox(u_px=512.0, v_px=384.0, confidence=0.88, rationale="mocked")
    mock_vlm.verify_result.return_value = Verification(approved=False, confidence=0.2, explanation="force_invalid")

    agent = UniversalSEMAgent(cfg, secrets=EnvSecrets(anthropic_api_key="dummy-key"))
    agent.vlm = mock_vlm
    # Force classical detector miss so answer_valid is False right before VLM rescue
    import sem_agent.agent as agent_mod
    from sem_agent.perception.defect_detectors import DefectDetection

    monkeypatch.setattr(
        agent_mod,
        "run_defect_detector",
        lambda *a, **kw: DefectDetection(
            False, 512.0, 384.0, (0, 0, 1024, 768), 0.1, annotated_rgb=np.zeros((768, 1024, 3), dtype=np.uint8)
        ),
    )

    res = agent.solve(sess, {"challenge_id": "hunt-particle-find", "specimen": "soimems", "answer": "locate", "brief": "Locate generic defect."}, dry_run=True)
    assert mock_vlm.locate_roi.call_count >= 1
    assert res.diagnostics.get("answer_valid") is True
    assert "vlm_rescue_locate" in res.diagnostics


def test_presubmit_sharpness_gate_triggers_recalibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blurry final locate HQ frame (geo4 < 1.0) must trigger reuse_stig=False recalibration before submit."""
    sess = LocalSEMSession(specimen="soimems", seed=11)
    cfg = AgentConfig(
        llm_backend="rule",
        use_dinov2=False,
        save_telemetry_dir=tmp_path,
        enforce_scored_budget=True,
    )
    agent = UniversalSEMAgent(cfg)
    import sem_agent.agent as agent_mod
    from sem_agent.perception.defect_detectors import DefectDetection

    calls: list[dict[str, Any]] = []
    orig_fast_stig = agent.aligner.fast_focus_stig_from_prior

    def _spy_fast_stig(env_arg: SEMEnvWrapper, **kw: Any) -> float:
        calls.append(dict(kw))
        env_arg.optical_cal["stig_calibrated"] = True
        env_arg.optical_cal["stig_verified"] = True
        return 12.0

    monkeypatch.setattr(agent.aligner, "fast_focus_stig_from_prior", _spy_fast_stig)

    # First HQ check returns heavily blurred / noisy image (geo4 < 1.0); after rescue returns crisp high-freq frame
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:768, 0:1024].astype(np.float32)
    ring = 28000.0 * np.exp(-0.5 * ((np.hypot(xx - 512.0, yy - 384.0) - 24.0) / 1.5) ** 2)
    tex = 12000.0 * np.sin(0.55 * xx) * np.cos(0.55 * yy)
    crisp_u16 = np.clip(20000.0 + ring + tex + rng.normal(0.0, 300.0, (768, 1024)), 0.0, 65000.0).astype(np.uint16)
    blur_u16 = np.clip(20000.0 + cv2.GaussianBlur(tex, (51, 51), 18.0) + rng.normal(0.0, 1200.0, (768, 1024)), 0.0, 65000.0).astype(np.uint16)

    state = {"rescued": False}
    orig_acq = sess.acquire

    def _patched_acquire(margin: float = 0.05) -> tuple[np.ndarray, dict[str, Any]]:
        im, ro = orig_acq(margin=margin)
        if float(ro.get("mag", 0.0)) >= 2000.0:
            rescued = any(not c.get("reuse_stig", True) for c in calls)
            return (crisp_u16 if rescued else blur_u16), ro
        return im, ro

    monkeypatch.setattr(sess, "acquire", _patched_acquire)
    # Use pad_crack or generic locate with high mag target
    monkeypatch.setattr(
        agent_mod,
        "run_defect_detector",
        lambda *a, **kw: DefectDetection(
            True, 512.0, 384.0, (480, 350, 544, 418), 0.9, annotated_rgb=np.zeros((768, 1024, 3), dtype=np.uint8)
        ),
    )

    res = agent.solve(
        sess,
        {"id": "hunt-particle-find", "specimen": "soimems", "answer": "locate", "brief": "Find large loose particle"},
        dry_run=True,
    )
    assert any(not c.get("reuse_stig", True) for c in calls), f"Expected reuse_stig=False call, got {calls}"
    assert res.diagnostics.get("pre_submit_sharpness_rescue") is True
    assert callable(orig_fast_stig)


def test_scale_invariance_m3_track_short() -> None:
    """M3 track-short detector must remain scale-invariant across 0.75x..1.4x resampling of sharp wires."""
    img_path = Path(__file__).resolve().parent.parent / "runs" / "scored_nick_hunt-track-short" / "hq_raw_u16.png"
    if not img_path.exists():
        pytest.skip("Nick track-short archive missing")
    base = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    base_px = 2.7560763888888887e-08
    for scale in (0.75, 1.0, 1.35):
        h_s, w_s = int(round(768 * scale)), int(round(1024 * scale))
        resz = cv2.resize(base, (w_s, h_s), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        det = detect_asic_track_defect(resz, base_px / scale, mode="m3_short")
        assert det.found is True, f"M3 detector failed at scale={scale}"
        assert abs(det.u_px / scale - 513.3) <= 8.0


def test_anisotropic_blur_and_fresnel_ring_unetched_square() -> None:
    """Anisotropically blurred unetched 21 um square with tangent Fresnel ring must measure <0.35% side error."""
    h, w = 768, 1024
    pixel_m = 6.5e-8
    side_px_true = 21.0e-6 / pixel_m  # ~323.08 px
    cx_t, cy_t = 512.0, 384.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    bg = 18000.0 + 4000.0 * np.sin(0.28 * np.hypot(xx - 512.0, yy - 80.0))
    inside_x = np.clip(0.5 + (side_px_true * 0.5 - np.abs(xx - cx_t)), 0.0, 1.0)
    inside_y = np.clip(0.5 + (side_px_true * 0.5 - np.abs(yy - cy_t)), 0.0, 1.0)
    in_sq = inside_x * inside_y
    img_f = bg * (1.0 - in_sq) + 46000.0 * in_sq
    # Anisotropic astigmatism (strong horizontal blur sigma_x=4.0, crisp vertical sigma_y=0.7)
    img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=4.0, sigmaY=0.7)
    rng = np.random.default_rng(21)
    img_u16 = np.round(np.clip(img_f + rng.normal(0.0, 450.0, (h, w)), 0.0, 65000.0)).astype(np.uint16)

    det = detect_metalens_patch(img_u16, pixel_m, mode="unetched")
    assert det.found is True
    side_meas_m = math.sqrt(det.area_m2)
    rel_err = abs(side_meas_m - 21.0e-6) / 21.0e-6
    assert rel_err <= 0.0035, f"Measured side={side_meas_m*1e6:.4f} um (err={rel_err*100:.3f}%)"
    assert math.hypot(det.u_px - cx_t, det.v_px - cy_t) <= 2.5


def test_reduced_area_sharpness_crops_to_stream_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reduced-area probe must crop to the active stream box and ignore stale periphery pixels."""
    sess = LocalSEMSession(specimen="soimems", seed=9)
    env = SEMEnvWrapper(sess, budget_actions=100)
    env._controls_meta["reduced"] = {"key": "reduced", "kind": "bool", "value": False}
    env._controls_meta["rsize"] = {"key": "rsize", "kind": "number", "min": 10, "max": 60, "value": 25}

    # Build sharp periphery (stale previous scan) and vary ONLY center focus
    yy, xx = np.mgrid[0:768, 0:1024].astype(np.float32)
    tex = 14000.0 * np.sin(0.6 * xx) * np.cos(0.6 * yy)
    rng = np.random.default_rng(7)
    base_sharp = np.clip(22000.0 + tex + rng.normal(0.0, 250.0, (768, 1024)), 0.0, 65000.0).astype(np.uint16)
    center_blur_only = base_sharp.copy()
    center_blur_only[288:480, 384:640] = np.clip(
        22000.0 + rng.normal(0.0, 250.0, (192, 256)), 0.0, 65000.0
    ).astype(np.uint16)

    cur_frame = {"img": base_sharp}

    def _fake_acquire_fast(res: str = "256x192", dwell: float = 3e-7, **extra: Any) -> tuple[np.ndarray, dict[str, Any]]:
        env.last_stream_box = (384, 288, 256, 192) if extra.get("reduced") else (0, 0, 1024, 768)
        return cur_frame["img"], {"pixel": 1e-8}

    monkeypatch.setattr(env, "acquire_fast", _fake_acquire_fast)
    aligner = MicroscopeAligner()

    aligner._active_reduced_rsize = 25
    cur_frame["img"] = base_sharp
    sc_red_sharp, img_red = aligner._measure_sharpness_at(env, metric="fft_geo4", dwell=5e-7)
    cur_frame["img"] = center_blur_only
    sc_red_blur, _ = aligner._measure_sharpness_at(env, metric="fft_geo4", dwell=5e-7)

    aligner._active_reduced_rsize = 0
    cur_frame["img"] = base_sharp
    sc_full_sharp, img_full = aligner._measure_sharpness_at(env, metric="fft_geo4", dwell=5e-7)
    cur_frame["img"] = center_blur_only
    sc_full_blur, _ = aligner._measure_sharpness_at(env, metric="fft_geo4", dwell=5e-7)

    assert img_red.shape == (192, 256)
    assert img_full.shape == (768, 1024)
    assert sc_red_sharp > 10.0 * max(sc_red_blur, 0.05)
    assert sc_full_blur > 0.5 * sc_full_sharp  # stale periphery masks center blur if uncropped!


def test_stream_frame_buffer_wraps_across_frame_ids_without_tear() -> None:
    """StreamFrameBuffer must assemble full 768-row frames across frame_id wraps without partial tears."""

    class _DummySess:
        base = "/v1/sessions/dummy"
        client = type("_C", (), {"url": "https://example.invalid", "key": "k"})()

    buf = StreamFrameBuffer(_DummySess())
    base_st = {"mag": 2500.0, "stageX": -4.2e-4, "stageY": 8.0e-5, "focus": 0.0094}

    # Pre-seed buffer with stale values (999) to detect any un-overwritten rows
    buf._work_buf.fill(999)
    buf.begin_frame(
        t_before=5.0,
        expected_reduced=False,
        expected_stage=(-4.2e-4, 8.0e-5, 2500.0),
        expected_focus=0.0094,
    )

    # Mismatched focus or stage chunk must be ignored and must not write into _work_buf
    bad_focus_hdr = {"t": 5.1, "frame": 5, "row0": 0, "rows": 32, "col0": 0, "width": 1024, "settings": {**base_st, "focus": 0.0093}}
    buf._ingest_chunk(bad_focus_hdr, np.full((32, 1024), 777, dtype=np.uint16))
    bad_stage_hdr = {"t": 5.1, "frame": 5, "row0": 0, "rows": 32, "col0": 0, "width": 1024, "settings": {**base_st, "stageX": 0.0}}
    buf._ingest_chunk(bad_stage_hdr, np.full((32, 1024), 888, dtype=np.uint16))
    assert buf.wait_frame(timeout=0.01) is None

    # Partial r=32..768 (736 rows) across chunks must NOT latch _ready (prevents 32-row tear!)
    for r0, rows in ((32, 256), (288, 256), (544, 224)):
        hdr = {"t": 5.2, "frame": 5, "row0": r0, "rows": rows, "col0": 0, "width": 1024, "settings": base_st}
        buf._ingest_chunk(hdr, np.full((rows, 1024), 4200, dtype=np.uint16))
    assert buf.wait_frame(timeout=0.01) is None

    # Completing wrap with f=6 r=0..32 must latch complete 100%-covered frame with zero stale 999 rows
    wrap_hdr = {"t": 5.3, "frame": 6, "row0": 0, "rows": 32, "col0": 0, "width": 1024, "settings": base_st}
    buf._ingest_chunk(wrap_hdr, np.full((32, 1024), 4200, dtype=np.uint16))
    got = buf.wait_frame(timeout=0.05)
    assert got is not None
    img, box = got
    assert box == (0, 0, 1024, 768)
    assert int(img.min()) == 4200 and int(img.max()) == 4200

    # Reduced rsize=25 requires full 192-row coverage (288..480) across wrap before latching
    buf.begin_frame(
        t_before=6.0,
        expected_reduced=True,
        rsize=25,
        expected_stage=(-4.2e-4, 8.0e-5, 2500.0),
        expected_focus=0.0094,
    )
    red_h1 = {"t": 6.1, "frame": 7, "row0": 288, "rows": 158, "col0": 384, "width": 256, "settings": base_st}
    buf._ingest_chunk(red_h1, np.full((158, 256), 5100, dtype=np.uint16))
    assert buf.wait_frame(timeout=0.01) is None
    red_h2 = {"t": 6.15, "frame": 8, "row0": 446, "rows": 34, "col0": 384, "width": 256, "settings": base_st}
    buf._ingest_chunk(red_h2, np.full((34, 256), 5100, dtype=np.uint16))
    got_red = buf.wait_frame(timeout=0.05)
    assert got_red is not None
    img_r, box_r = got_red
    assert box_r == (384, 288, 256, 192)
    assert int(img_r[288:480, 384:640].min()) == 5100


def test_fft_sharpness_undoes_2x2_block_repeat() -> None:
    """2x2 nearest-neighbor upsampled 512x384 frames must match native 512x384 geo4 SNR."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:384, 0:512].astype(np.float32)
    sig = 8000.0 * np.sin(0.5 * xx) * np.cos(0.5 * yy)
    sharp_512 = np.clip(30000.0 + sig + rng.normal(0.0, 1500.0, (384, 512)), 0.0, 65535.0).astype(np.uint16)
    blur_512 = np.clip(
        30000.0 + cv2.GaussianBlur(sig, (21, 21), 6.0) + rng.normal(0.0, 1500.0, (384, 512)),
        0.0,
        65535.0,
    ).astype(np.uint16)
    sharp_rep = np.repeat(np.repeat(sharp_512, 2, 0), 2, 1)
    blur_rep = np.repeat(np.repeat(blur_512, 2, 0), 2, 1)

    sc_sharp_nat = fft_sharpness(sharp_512, "geo4")
    sc_blur_nat = fft_sharpness(blur_512, "geo4")
    sc_sharp_rep = fft_sharpness(sharp_rep, "geo4")
    sc_blur_rep = fft_sharpness(blur_rep, "geo4")

    assert sc_sharp_rep == pytest.approx(sc_sharp_nat, rel=1e-6)
    assert sc_blur_rep == pytest.approx(sc_blur_nat, rel=1e-6)
    assert sc_sharp_rep / max(sc_blur_rep, 1e-6) > 20.0


def test_large_sphere_rejects_etched_square_pit() -> None:
    """Large-sphere detector must reject dark-interior square pits with bright bevel rims."""
    rng = np.random.default_rng(42)
    img = np.clip(36000.0 + rng.normal(0.0, 900.0, (768, 1024)), 0.0, 65000.0)
    # 150x150 dark-interior square pit (31000) surrounded by a 6px bright (62000) bevel border
    y0, y1, x0, x1 = 309, 459, 437, 587
    img[y0 - 6 : y1 + 6, x0 - 6 : x1 + 6] = 62000.0
    img[y0:y1, x0:x1] = 31000.0 + rng.normal(0.0, 500.0, (y1 - y0, x1 - x0))
    img_u16 = np.clip(np.round(img), 0.0, 65000.0).astype(np.uint16)

    det = detect_particles(img_u16, 5.1676e-8, min_diam_m=3e-6)
    assert det.found is False


def test_write_combining_and_acquire_hq_scan_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated remote sessions must coalesce back-to-back set() calls and enforce native HQ scan flags."""
    import sem_agent.env_wrapper as ew_mod

    set_calls: list[dict[str, Any]] = []
    controls_state = {
        "mag": 300.0,
        "focus": 0.01,
        "stageX": 0.0,
        "stageY": 0.0,
        "res": "512x384",
        "dwell": 4e-7,
        "reduced": True,
        "rsize": 40,
        "tvScan": True,
        "fastMove": True,
    }
    schema_payload = {
        "actions": [],
        "controls": [
            {"key": "mag", "kind": "number", "min": 50.0, "max": 50000.0},
            {"key": "focus", "kind": "number", "min": 0.001, "max": 0.05},
            {"key": "stageX", "kind": "number", "min": -0.001, "max": 0.001},
            {"key": "stageY", "kind": "number", "min": -0.001, "max": 0.001},
            {"key": "res", "kind": "select", "options": ["512x384", "1024x768"]},
            {"key": "dwell", "kind": "number", "min": 1e-8, "max": 1e-4},
            {"key": "reduced", "kind": "bool"},
            {"key": "rsize", "kind": "int", "min": 10, "max": 90},
            {"key": "tvScan", "kind": "bool"},
            {"key": "fastMove", "kind": "bool"},
        ],
    }

    class _SimRemoteStub:
        base = "/v1/sessions/stub"
        specimen = ""
        clock = {"mode": "simulated", "scale": 1.0}
        client = type("_C", (), {"url": "https://stub.invalid", "key": "k"})()

        def schema(self) -> dict[str, Any]:
            return schema_payload

        def state(self) -> dict[str, Any]:
            return {
                "controls": dict(controls_state),
                "readouts": {"t": 1.0, "mag": controls_state["mag"], "pixel": 1e-7, "frameTime": 0.25, "stage": {"x": 0.0, "y": 0.0, "wd": 0.01}},
                "run": {"actions_used": len(set_calls), "time_used": 0.5, "wall_used": 0.5},
            }

        def set(self, **kw: Any) -> dict[str, Any]:
            set_calls.append(dict(kw))
            controls_state.update(kw)
            return {"ok": True, "applied": dict(kw), "errors": {}}

        def readouts(self) -> dict[str, Any]:
            return {"t": 1.2, "mag": controls_state["mag"], "pixel": 1e-7, "frameTime": 0.25, "stage": {"x": 0.0, "y": 0.0, "wd": 0.01}}

        def wait(self, sec: float) -> dict[str, Any]:
            ro = self.readouts()
            ro["t"] = 1.0 + sec
            return {"readouts": ro, "controls": dict(controls_state)}

        def submit(self, **ans: Any) -> dict[str, Any]:
            return {"correct": True, "score": 990.0}

    monkeypatch.setattr(ew_mod.StreamFrameBuffer, "start", lambda self, wait_connect=False: None)
    monkeypatch.setattr(ew_mod.StreamFrameBuffer, "begin_frame", lambda self, *a, **kw: None)
    monkeypatch.setattr(
        ew_mod.StreamFrameBuffer,
        "wait_frame",
        lambda self, *a, **kw: (np.full((768, 1024), 1000, dtype=np.uint16), (0, 0, 1024, 768)),
    )

    env = SEMEnvWrapper(_SimRemoteStub(), budget_actions=50)
    # Three back-to-back set() calls coalesce into zero HTTP calls until wait/readouts/acquire
    env.set(mag=2400.0)
    env.set(focus=0.0099)
    env.set(stageX=1e-5, stageY=-2e-5)
    assert len(set_calls) == 0
    assert env.remaining_actions() == 49

    env.acquire_hq(res="1024x768", dwell=1.2e-6)
    assert len(set_calls) == 1
    assert set_calls[0]["mag"] == 2400.0
    assert set_calls[0]["focus"] == pytest.approx(0.0099)
    assert set_calls[0]["reduced"] is False
    assert set_calls[0]["tvScan"] is False
    assert set_calls[0]["fastMove"] is False


def test_stream_frame_buffer_zero_drain_and_dead_failfast() -> None:
    """StreamFrameBuffer must return immediately on fresh terminal tick and fail-fast when _dead=True."""
    import time

    class _DummySess:
        base = "/v1/sessions/dummy2"
        client = type("_C", (), {"url": "https://example.invalid", "key": "k"})()

    buf = StreamFrameBuffer(_DummySess())
    base_st = {"mag": 2000.0, "stageX": 0.0, "stageY": 0.0, "focus": 0.01}
    buf.begin_frame(t_before=1.0, expected_reduced=False, expected_stage=(0.0, 0.0, 2000.0), expected_focus=0.01)
    buf._ingest_chunk({"t": 1.35, "frame": 1, "row0": 0, "rows": 768, "col0": 0, "width": 1024, "settings": base_st}, np.full((768, 1024), 1234, dtype=np.uint16))

    t0 = time.monotonic()
    got = buf.wait_frame(timeout=0.5, min_t=1.35)
    dt = time.monotonic() - t0
    assert got is not None and dt < 0.015

    # Dead stream must return None immediately rather than blocking for full timeout
    buf.begin_frame(t_before=2.0, expected_reduced=False)
    buf._dead = True
    t1 = time.monotonic()
    got_dead = buf.wait_frame(timeout=0.8, min_t=2.2)
    dt_dead = time.monotonic() - t1
    assert got_dead is None and dt_dead < 0.05
