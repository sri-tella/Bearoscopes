"""Unified Universal SEM Agent supporting Challenge 3.3 (metrology) and 3.2 (defect hunt)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np

from sem_agent.alignment import AlignmentReport, MicroscopeAligner, compute_sharpness, fft_sharpness
from sem_agent.config import AgentConfig, EnvSecrets
from sem_agent.env_wrapper import SEMEnvWrapper, pixel_to_stage_delta
from sem_agent.llm import create_vision_llm
from sem_agent.llm.base import VisionLLM
from sem_agent.navigation import StageMap, center_pixel, spiral_tiles
from sem_agent.perception.anomaly_dino import AnomalyDINO
from sem_agent.perception.defect_detectors import (
    DefectDetection,
    _segment_gold_pad_interior,
    _true_runs_1d,
    detect_asic_track_defect,
    detect_mems_gap_particle,
    detect_metalens_patch,
    find_asic_stepped_window,
    find_mems_comb_banks_checked,
    find_metalens_test_area,
    locate_asic_layer_band,
    locate_asic_layer_band_with_margin,
    measure_pillar_cone_angle_rad,
    rank_pads_by_template_residual,
    run_defect_detector,
    segment_metalens_disk,
)
from sem_agent.perception.metrology import (
    MetrologyResult,
    _subpixel_peak_1d,
    measure_asic_single_layer_track,
    measure_bond_pad,
    measure_circle_diameter,
    measure_cladding_step_wall,
    measure_cladding_stereo_gap,
    measure_grating,
    measure_lattice_period,
    measure_mems_comb,
    measure_metalens_rim_edge,
    measure_periodic_pitch,
    measure_pillar_diameter,
    measure_tilt_height,
    run_metrology,
)
from sem_agent.task_spec import TaskKind, TaskSpec


@dataclass(frozen=True)
class FrameObservation:
    """Immutable binding of a detection to its originating frame, readouts, and physical XY."""

    det: DefectDetection
    img: np.ndarray
    ro: dict[str, Any]
    stage_xy_m: tuple[float, float]
    focus_m: float
    mag: float


def _make_obs(
    det: DefectDetection,
    img: np.ndarray,
    ro: dict[str, Any],
    env: SEMEnvWrapper,
) -> FrameObservation:
    """Compute world stage XY directly from the paired (det, ro) so frames never mix."""
    st = ro.get("stage") or {}
    tx = float(st.get("x", 0.0))
    ty = float(st.get("y", 0.0))
    if det.found:
        srot_cur = float(env._last_controls.get("srot", 0.0))
        tilt_cur = float(st.get("tilt", env._last_controls.get("tilt", 0.0)))
        dx_m, dy_m = pixel_to_stage_delta(
            det.u_px - 512.0,
            det.v_px - 384.0,
            float(ro.get("pixel", 1e-7)),
            srot=srot_cur,
            tilt=tilt_cur,
        )
        tx += dx_m
        ty += dy_m
    focus_m = float(env._last_controls.get("focus", st.get("wd", 0.011)))
    mag = float(ro.get("mag", env._last_controls.get("mag", 0.0)))
    return FrameObservation(det=det, img=img, ro=ro, stage_xy_m=(tx, ty), focus_m=focus_m, mag=mag)


def _json_safe(obj: Any) -> Any:
    """Convert numpy scalars/arrays into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return f"<ndarray shape={obj.shape} dtype={obj.dtype}>"
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


@dataclass
class SolveResult:
    """Outcome of a single episode."""

    challenge_id: str
    task_kind: str
    answer: dict[str, Any]
    submission_reply: dict[str, Any]
    confidence: float
    actions_used: int
    frames_acquired: int
    wall_elapsed_s: float
    sim_elapsed_s: float
    touch_alarms: int
    llm_calls: int
    llm_cost_usd: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _target_metrology_mag(kind: TaskKind) -> float:
    return {
        TaskKind.MEMS_ELECTRODE_WIDTH: 3200.0,
        TaskKind.MEMS_ELECTRODE_PITCH: 2000.0,
        TaskKind.MEMS_ELECTRODE_GAP: 3200.0,
        TaskKind.MEMS_ELECTRODE_HEIGHT: 1600.0,
        TaskKind.PIC_GRATING_PITCH: 5500.0,
        TaskKind.PIC_GRATING_DUTY: 5500.0,
        TaskKind.PIC_SPIRAL_PITCH: 3200.0,
        TaskKind.PIC_CLADDING_RATIO: 2200.0,
        TaskKind.ASIC_BOND_PAD: 1200.0,
        TaskKind.ASIC_M1_WIDTH: 750.0,
        TaskKind.ASIC_M2_WIDTH: 750.0,
        TaskKind.ASIC_M3_WIDTH: 750.0,
        TaskKind.ASIC_M4_WIDTH: 750.0,
        TaskKind.LENS_DIAMETER: 1100.0,
        TaskKind.LENS_LATTICE_PERIOD: 6500.0,
        TaskKind.LENS_PILLAR_DIAMETER: 11000.0,
    }.get(kind, 2500.0)


def _to_u8(img_u16: np.ndarray) -> np.ndarray:
    arr = img_u16.astype(np.float32)
    lo, hi = np.percentile(arr, (1.0, 99.0))
    return np.clip((arr - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)


def _render_forensic_4panel(
    raw_u16: np.ndarray,
    annotated_rgb: np.ndarray,
    heatmap: np.ndarray | None,
    focus_curve: list[tuple[float, float]],
    summary_lines: list[str],
) -> np.ndarray:
    """Render 2x2 post-submit forensic dashboard (raw, saliency, overlay, focus/telemetry)."""
    pw, ph = 512, 384
    raw_u8 = _to_u8(raw_u16)
    p1 = cv2.resize(cv2.cvtColor(raw_u8, cv2.COLOR_GRAY2RGB), (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.putText(p1, "1. RAW p1-p99", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    if heatmap is not None and float(np.max(heatmap)) > 1e-8:
        hm_n = np.clip(heatmap / float(np.max(heatmap)) * 255.0, 0, 255).astype(np.uint8)
    else:
        gx = cv2.Sobel(raw_u8.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(raw_u8.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        hm_n = np.clip(mag / max(float(np.max(mag)), 1.0) * 255.0, 0, 255).astype(np.uint8)
    cm = cv2.cvtColor(cv2.applyColorMap(cv2.resize(hm_n, (pw, ph)), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    p2 = cv2.addWeighted(p1, 0.45, cm, 0.55, 0.0)
    lbl_s = "2. DINOv2 ANOMALY" if heatmap is not None else "2. GRADIENT SALIENCY"
    cv2.putText(p2, lbl_s, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    p3 = cv2.resize(annotated_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.putText(p3, "3. MEASUREMENT / OVERLAY", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    p4 = np.full((ph, pw, 3), 24, dtype=np.uint8)
    cv2.putText(p4, "4. FOCUS CURVE & TELEMETRY", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
    if len(focus_curve) >= 2:
        pts_s = sorted(focus_curve, key=lambda x: x[0])
        xs = np.array([x[0] for x in pts_s], dtype=np.float64)
        ys = np.array([x[1] for x in pts_s], dtype=np.float64)
        xn = (xs - xs.min()) / max(float(xs.max() - xs.min()), 1e-12)
        yn = (ys - ys.min()) / max(float(ys.max() - ys.min()), 1e-12)
        poly = [(int(32 + xi * (pw - 64)), int(190 - yi * 130)) for xi, yi in zip(xn, yn)]
        for i in range(len(poly) - 1):
            cv2.line(p4, poly[i], poly[i + 1], (0, 255, 160), 2)
        for pt in poly:
            cv2.circle(p4, pt, 4, (255, 120, 0), -1)
    for idx_l, txt in enumerate(summary_lines[:6]):
        cv2.putText(p4, txt[:56], (14, 225 + idx_l * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)

    return np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])


def _locate_landmark_overview(img_u16: np.ndarray, spec: TaskSpec) -> tuple[float, float, float]:
    """Locate target landmark (u_px, v_px, confidence) in a wide overview frame."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    f = u8.astype(np.float32) / 255.0
    gx = np.abs(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3))

    if spec.specimen == "soimems":
        # Comb fingers have strong horizontal gradient (vertical edges)
        energy = cv2.GaussianBlur(gx, (0, 0), 15.0)
        if spec.task_kind == TaskKind.MEMS_ELECTRODE_HEIGHT:
            # Shift slightly toward bottom finger tips where tilted sidewall projects cleanly
            ys, xs = np.where(energy > 0.7 * float(np.max(energy)))
            if len(xs) > 10:
                return float(np.mean(xs)), float(np.percentile(ys, 88)), 0.90
        py, px = np.unravel_index(int(np.argmax(energy)), energy.shape)
        return float(px), float(py), 0.90

    if spec.specimen == "photonic":
        if spec.task_kind in (TaskKind.PIC_GRATING_PITCH, TaskKind.PIC_GRATING_DUTY):
            # High-frequency periodic vertical grating -> highest local Sobel X energy
            hp = cv2.GaussianBlur(gx, (0, 0), 12.0)
            # Suppress center spiral if weak/smooth, favor crisp high-freq grating
            py, px = np.unravel_index(int(np.argmax(hp)), hp.shape)
            return float(px), float(py), 0.88
        if spec.task_kind == TaskKind.PIC_SPIRAL_PITCH:
            # Spiral waveguide has smooth oscillatory contrast without sharp solid block edges
            # Segment active photonic regions and pick the smooth oscillatory region (high DoG / low gy-step)
            env_map = cv2.GaussianBlur(gx + gy, (0, 0), 16.0)
            _, bw_reg = cv2.threshold(
                np.clip(env_map / max(float(np.max(env_map)), 1e-6) * 255.0, 0, 255).astype(np.uint8),
                50, 255, cv2.THRESH_BINARY,
            )
            n_l, _, st_l, ct_l = cv2.connectedComponentsWithStats(bw_reg)
            best_pt = (w / 2.0, h / 2.0)
            best_sc = -1.0
            bp = np.abs(cv2.GaussianBlur(f, (0, 0), 1.5) - cv2.GaussianBlur(f, (0, 0), 8.0))
            for lbl in range(1, n_l):
                x0, y0, bwx, bwy, area = st_l[lbl]
                if area < 400:
                    continue
                patch_bp = float(np.mean(bp[y0 : y0 + bwy, x0 : x0 + bwx]))
                patch_gy = float(np.mean(gy[y0 : y0 + bwy, x0 : x0 + bwx]))
                # Favor mid-band oscillatory region over solid cladding blocks or ultra-sharp grating
                # Wait: grating has very high gx, cladding has high gy; spiral has moderate smooth contrast
                patch_gx = float(np.mean(gx[y0 : y0 + bwy, x0 : x0 + bwx]))
                sc = patch_bp / (0.01 + patch_gy + 0.35 * patch_gx)
                if sc > best_sc:
                    best_sc = sc
                    best_pt = (float(ct_l[lbl][0]), float(ct_l[lbl][1]))
            return best_pt[0], best_pt[1], 0.85
        if spec.task_kind == TaskKind.PIC_CLADDING_RATIO:
            # Find isolated block pair (cladding window) away from grating and spiral
            gy_s = cv2.GaussianBlur(gy, (0, 0), 14.0)
            gx_s = cv2.GaussianBlur(gx, (0, 0), 14.0)
            score_map = gy_s - 0.65 * gx_s
            py, px = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
            # Snap vertically near middle of block structures and horizontally to centroid of local gy region
            _, bw_gy = cv2.threshold(
                np.clip(score_map / max(float(np.max(score_map)), 1e-6) * 255.0, 0, 255).astype(np.uint8),
                120, 255, cv2.THRESH_BINARY,
            )
            n_l, lbl_m, st_l, ct_l = cv2.connectedComponentsWithStats(bw_gy)
            if n_l > 1:
                best_l = 0
                best_block_sc = -1.0
                for lbl_i in range(1, n_l):
                    _, _, bw_x, bw_y, area_i = st_l[lbl_i]
                    aspect_i = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
                    sc_i = float(area_i) * (aspect_i ** 1.5) * float(np.mean(score_map[lbl_m == lbl_i]))
                    if sc_i > best_block_sc:
                        best_block_sc = sc_i
                        best_l = lbl_i
                if best_l > 0:
                    return float(ct_l[best_l][0]), float(ct_l[best_l][1]), 0.86
            return float(px), float(py), 0.78

    if spec.specimen == "asic":
        _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw_closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(bw_closed)
        best_pad = None
        best_pad_area = 0
        for lbl in range(1, n_lbl):
            x, y, bw_x, bw_y, area = stats[lbl]
            aspect = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
            if area > best_pad_area and aspect > 0.75 and bw_x > 40:
                best_pad_area = int(area)
                best_pad = (float(centroids[lbl][0]), float(centroids[lbl][1]), int(x), int(y), int(x + bw_x), int(y + bw_y))

        if spec.task_kind == TaskKind.ASIC_BOND_PAD and best_pad is not None:
            return best_pad[0], best_pad[1], 0.92
        if spec.task_kind in (
            TaskKind.ASIC_M1_WIDTH,
            TaskKind.ASIC_M2_WIDTH,
            TaskKind.ASIC_M3_WIDTH,
            TaskKind.ASIC_M4_WIDTH,
        ):
            # Mask out the big square bond pad and find the center of ALL vertical track bands
            gx_masked = gx.copy()
            if best_pad is not None:
                _, _, x0, y0, x1, y1 = best_pad
                gx_masked[max(0, y0 - 20) : min(h, y1 + 20), max(0, x0 - 20) : min(w, x1 + 20)] = 0.0
            gx_s = cv2.GaussianBlur(gx_masked, (0, 0), 28.0)
            # Centroid of active band envelope (rather than single peak!) centers M1..M4 evenly
            band_mask = gx_s > 0.45 * float(np.max(gx_s))
            ys_b, xs_b = np.where(band_mask)
            if len(xs_b) > 20:
                return float(np.mean(xs_b)), float(np.mean(ys_b)), 0.90
            py, px = np.unravel_index(int(np.argmax(gx_s)), gx_s.shape)
            return float(px), float(py), 0.85

    if spec.specimen == "metalens":
        # Find circular metalens via texture envelope + circularity
        grad_env = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 6.0)
        u8_env = np.clip(grad_env / max(float(np.max(grad_env)), 1e-6) * 255.0, 0, 255).astype(np.uint8)
        _, mask = cv2.threshold(u8_env, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(mask)

        lens_cand = None
        best_circ_score = -1.0
        other_cands: list[tuple[float, float, float]] = []
        for lbl in range(1, n_lbl):
            x, y, bw_x, bw_y, area = stats[lbl]
            if area < 400:
                continue
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            other_cands.append((cx, cy, float(area)))
            # Measure radial fill fraction vs circle
            aspect = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
            fill = area / max(float(bw_x * bw_y), 1.0)
            # Circle fill ~ pi/4 = 0.785; square fill ~ 1.0
            circ_score = aspect * area * (1.0 - abs(fill - 0.785))
            if circ_score > best_circ_score:
                best_circ_score = circ_score
                lens_cand = (cx, cy, int(x), int(y), int(x + bw_x), int(y + bw_y))

        if spec.task_kind == TaskKind.LENS_DIAMETER and lens_cand is not None:
            return lens_cand[0], lens_cand[1], 0.92
        if spec.task_kind in (TaskKind.LENS_LATTICE_PERIOD, TaskKind.LENS_PILLAR_DIAMETER) and lens_cand is not None:
            # Pick the uniform test lattice beside the metalens (away from lens_cand)
            lx, ly = lens_cand[0], lens_cand[1]
            non_lens = [c for c in other_cands if math.hypot(c[0] - lx, c[1] - ly) > 80.0]
            if non_lens:
                best_lat = max(non_lens, key=lambda c: c[2])
                return best_lat[0], best_lat[1], 0.90

    return w / 2.0, h / 2.0, 0.45


class UniversalSEMAgent:
    """Hybrid hierarchical autonomous SEM agent for metrology and defect hunting."""

    def __init__(self, config: AgentConfig | None = None, secrets: EnvSecrets | None = None) -> None:
        self.config = config or AgentConfig()
        self.secrets = secrets or EnvSecrets.from_env()
        self.aligner = MicroscopeAligner()
        self.vlm: VisionLLM = create_vision_llm(self.config, self.secrets)
        self.anomaly_dino: AnomalyDINO | None = None

    def _get_dino(self) -> AnomalyDINO:
        if self.anomaly_dino is None:
            self.anomaly_dino = AnomalyDINO(use_dinov2=self.config.use_dinov2)
        return self.anomaly_dino

    def _should_vlm_verify(
        self,
        det_found: bool,
        confidence: float,
        n_cands: int = 1,
        used_fallback: bool = False,
    ) -> bool:
        """Call VLM gate when needed (always_verify_vlm, fallback, ambiguous <0.92 multi-cand, or <0.90)."""
        if self.config.llm_backend == "rule" or not det_found or not self.vlm.can_call():
            return False
        if self.config.always_verify_vlm:
            return True
        return used_fallback or (n_cands >= 2 and confidence < 0.92) or confidence < 0.90

    def _save_run_artifacts(
        self,
        cid: str,
        annotated_rgb: np.ndarray,
        summary: dict[str, Any],
        env: SEMEnvWrapper | None = None,
        raw_u16: np.ndarray | None = None,
        heatmap: np.ndarray | None = None,
        align_rep: AlignmentReport | None = None,
    ) -> Path:
        out_dir = self.config.save_telemetry_dir / (cid or "sandbox")
        out_dir.mkdir(parents=True, exist_ok=True)
        bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / "overlay.png"), bgr)
        cv2.imwrite(str(out_dir / "result_overlay.png"), bgr)
        (out_dir / "telemetry.json").write_text(json.dumps(summary, indent=2))
        if env is not None:
            trace_p = out_dir / "trace.jsonl"
            if trace_p.exists() and trace_p.stat().st_size > 0:
                prev_idx = 1
                while (out_dir / f"trace_prev_{prev_idx}.jsonl").exists():
                    prev_idx += 1
                trace_p.replace(out_dir / f"trace_prev_{prev_idx}.jsonl")
            env.flush_trace(trace_p)
        if raw_u16 is not None:
            cv2.imwrite(str(out_dir / "hq_raw_u16.png"), raw_u16)
            curve = align_rep.focus_curve if align_rep is not None else []
            lines = [
                f"Task: {summary.get('challenge_id')} ({summary.get('task_kind')})",
                f"Answer: {summary.get('answer')}",
                f"Conf: {summary.get('confidence', 0):.3f} | Acts: {summary.get('actions_used')} | Frames: {summary.get('frames_acquired')}",
                f"Wall: {summary.get('wall_elapsed_s', 0):.2f}s | Alarms: {summary.get('touch_alarms')}",
                f"LLM calls: {summary.get('llm_calls')} | Sub: {summary.get('submission')}",
            ]
            panel = _render_forensic_4panel(raw_u16, annotated_rgb, heatmap, curve, lines)
            cv2.imwrite(str(out_dir / "forensic_4panel.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        return out_dir

    def solve(
        self,
        session: Any,
        challenge_desc: dict[str, Any],
        dry_run: bool = False,
    ) -> SolveResult:
        """Run end-to-end alignment, navigation, perception, verification, and optional submit."""
        spec = self.vlm.parse_task(challenge_desc)
        budget = challenge_desc.get("budget", {})
        raw_actions = int(budget.get("actions", self.config.max_actions_default) or self.config.max_actions_default)
        raw_time_s = float(budget.get("time", self.config.max_time_default_s) or self.config.max_time_default_s)
        if self.config.enforce_scored_budget:
            raw_actions = min(raw_actions, 150)
            raw_time_s = min(raw_time_s, 600.0)
        env = SEMEnvWrapper(
            session,
            budget_actions=raw_actions,
            budget_time_s=raw_time_s,
            safety_fraction=self.config.budget_safety_fraction,
            timing=str(challenge_desc.get("timing", "wall")),
        )

        try:
            # Step 1: Deterministic 4-phase microscope alignment
            overview_mag = 300.0
            if spec.track == "metrology" and env.is_remote:
                if spec.specimen == "soimems":
                    overview_mag = 150.0
                elif spec.specimen == "photonic":
                    overview_mag = 100.0
                elif spec.specimen == "asic":
                    overview_mag = 120.0 if spec.task_kind == TaskKind.ASIC_BOND_PAD else 100.0
                elif spec.specimen == "metalens":
                    overview_mag = 180.0
            align_rep = self.aligner.align(env, spec, preserve_stage=False, overview_mag=overview_mag)
            stage_map = StageMap()

            if spec.track == "defect_hunt":
                return self._solve_defect_hunt(env, spec, align_rep, stage_map, dry_run=dry_run)
            return self._solve_metrology(env, spec, align_rep, stage_map, dry_run=dry_run)
        finally:
            env.close()

    def _solve_metrology(
        self,
        env: SEMEnvWrapper,
        spec: TaskSpec,
        align_rep: Any,
        stage_map: StageMap,
        dry_run: bool = False,
    ) -> SolveResult:
        if env.is_remote:
            return self._solve_metrology_remote(env, spec, align_rep, stage_map, dry_run=dry_run)

        # Acquire wide overview frame (LocalSEMSession path)
        img_ov, ro_ov = env.acquire_fast(res="512x384", dwell=5e-7)
        stage_map.record(ro_ov, sharpness=compute_sharpness(img_ov))

        u_roi, v_roi, roi_conf = _locate_landmark_overview(img_ov, spec)
        if self.config.llm_backend != "rule" and roi_conf < 0.85 and self.vlm.can_call():
            vlm_roi = self.vlm.locate_roi(_to_u8(img_ov), spec, {"mag": ro_ov.get("mag")})
            if vlm_roi.found and vlm_roi.confidence >= roi_conf:
                u_roi, v_roi, roi_conf = vlm_roi.u_px, vlm_roi.v_px, vlm_roi.confidence

        # Batch slew to ROI center + metrology magnification in ONE set() call
        target_mag = _target_metrology_mag(spec.task_kind)
        center_pixel(env, u_roi, v_roi, ro=ro_ov, mag=target_mag)

        # Micro-autofocus + Auto-BC refinement at high mag (micro_autofocus gates stig by remaining budget)
        if not env.budget_exhausted():
            self.aligner.micro_autofocus(env, refine_stig=True)
            self.aligner.auto_brightness_contrast(env, max_iters=1)

        # Acquire high-SNR full-resolution image for precision metrology
        img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=2.0e-6)
        tilt_rad = float(ro_hq.get("stage", {}).get("tilt", 0.0))
        res: MetrologyResult = run_metrology(spec.task_kind, img_hq, float(ro_hq["pixel"]), tilt_rad=tilt_rad)

        # For ASIC M1..M4: band identification ran at mag=1000 (all 4 bands in view).
        # If tracks are narrow (<20 px), slew to the chosen band and zoom 2.8x for subpixel precision!
        if spec.task_kind in (
            TaskKind.ASIC_M1_WIDTH,
            TaskKind.ASIC_M2_WIDTH,
            TaskKind.ASIC_M3_WIDTH,
            TaskKind.ASIC_M4_WIDTH,
        ) and res.diagnostics.get("val_px", 0.0) < 22.0 and not env.budget_exhausted():
            band_u = res.diagnostics.get("band_u_px")
            if band_u is not None:
                center_pixel(env, float(band_u), 384.0, ro=ro_hq, mag=3000.0)
                self.aligner.micro_autofocus(env, refine_stig=False)
                img_zoom, ro_zoom = env.acquire_hq(res="1024x768", dwell=2.0e-6)
                from sem_agent.perception.metrology import _to_norm, _find_subpixel_edges, _pair_alternating_edges
                norm_z = _to_norm(img_zoom)
                prof_z = norm_z[256:512, :].mean(axis=0)
                rz, fz = _find_subpixel_edges(prof_z, min_prominence_frac=0.18, min_distance=6)
                bz, _ = _pair_alternating_edges(rz, fz)
                wz = [b[1] - b[0] for b in bz if (b[1] - b[0]) >= 6.0]
                if wz:
                    res.value = float(np.median(wz)) * float(ro_zoom["pixel"])
                    res.diagnostics["zoom_widths_px"] = wz
                    res.diagnostics["zoom_val_m"] = res.value
                img_hq, ro_hq = img_zoom, ro_zoom

        # Pre-submit conditional Visual Self-Verification Gate
        if self._should_vlm_verify(True, res.confidence, n_cands=1):
            ver = self.vlm.verify_result(
                res.annotated_rgb,
                spec,
                {"value": res.value, "unit": res.unit, "confidence": res.confidence},
            )
            res.diagnostics["vlm_verification"] = ver.model_dump()
            if not ver.approved and ver.shift_px and len(ver.shift_px) >= 2 and not env.budget_exhausted():
                dx, dy = float(ver.shift_px[0]), float(ver.shift_px[1])
                if math.hypot(dx, dy) >= 4.0:
                    center_pixel(env, 512.0 + dx, 384.0 + dy, ro=ro_hq)
                    img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=2.0e-6)
                    tilt_rad = float(ro_hq.get("stage", {}).get("tilt", 0.0))
                    res = run_metrology(spec.task_kind, img_hq, float(ro_hq["pixel"]), tilt_rad=tilt_rad)
                    res.diagnostics["vlm_recentered_shift_px"] = [dx, dy]
        elif self.config.llm_backend != "rule":
            res.diagnostics["vlm_skipped_high_conf"] = True

        answer = {"value": float(res.value)}
        sub_reply: dict[str, Any] = {"dry_run": True}
        if not dry_run:
            sub_reply = env.submit(**answer)

        summary = {
            "challenge_id": spec.challenge_id,
            "specimen": spec.specimen,
            "brief": spec.raw_brief,
            "task_kind": spec.task_kind.value,
            "answer": answer,
            "submission": sub_reply,
            "confidence": res.confidence,
            "alignment": {
                "actions": align_rep.actions_spent,
                "gun_transmission": align_rep.gun_transmission,
                "ap_wobble_px": align_rep.ap_wobble_px,
                "sc_shift_px": align_rep.sc_shift_px,
            },
            "actions_used": env.telemetry.actions_used,
            "frames_acquired": env.telemetry.frames_acquired,
            "wall_elapsed_s": env.telemetry.wall_elapsed_s,
            "sim_elapsed_s": env.telemetry.sim_elapsed_s,
            "touch_alarms": env.telemetry.touch_alarms_seen,
            "llm_calls": self.vlm.calls_used,
            "llm_cost_usd": self.vlm.estimated_cost_usd,
            "timing_breakdown": env.telemetry.timing_summary(llm_latency_s=self.vlm.total_latency_s),
            "det_diagnostics": _json_safe(res.diagnostics),
        }
        self._save_run_artifacts(
            spec.challenge_id,
            res.annotated_rgb,
            summary,
            env=env,
            raw_u16=img_hq,
            align_rep=align_rep,
        )

        return SolveResult(
            challenge_id=spec.challenge_id,
            task_kind=spec.task_kind.value,
            answer=answer,
            submission_reply=sub_reply,
            confidence=res.confidence,
            actions_used=env.telemetry.actions_used,
            frames_acquired=env.telemetry.frames_acquired,
            wall_elapsed_s=env.telemetry.wall_elapsed_s,
            sim_elapsed_s=env.telemetry.sim_elapsed_s,
            touch_alarms=env.telemetry.touch_alarms_seen,
            llm_calls=self.vlm.calls_used,
            llm_cost_usd=self.vlm.estimated_cost_usd,
            diagnostics=res.diagnostics,
        )

    @staticmethod
    def _quick_bc_if_needed(env: SEMEnvWrapper, img: np.ndarray, aligner: MicroscopeAligner) -> np.ndarray:
        """Run 1-iter verified Auto-BC if clipping or low dynamic range is detected."""
        p1, p99 = np.percentile(img, (1.0, 99.0))
        sat_lo = float(np.mean(img <= 50))
        sat_hi = float(np.mean(img >= 65400))
        if sat_lo >= 0.015 or sat_hi >= 0.015 or float(p99 - p1) < 12000.0:
            return aligner.auto_brightness_contrast(env, max_iters=1, init_img=img, verify=True)
        return img

    @staticmethod
    def _compute_unclipped_bc(env: SEMEnvWrapper, img: np.ndarray) -> dict[str, float]:
        """Compute zero-cost proportional brightness/contrast correction from an existing probe image."""
        p1, p50, p99 = np.percentile(img, (1.0, 50.0, 99.0))
        sat_lo = float(np.mean(img <= 50))
        sat_hi = float(np.mean(img >= 65400))
        span = max(float(p99 - p1), 1.0)
        if sat_hi < 0.004 and sat_lo < 0.01 and p99 <= 62000.0 and p1 >= 2000.0 and span >= 12000.0:
            return {}
        br = float(env._last_controls.get("brightness", 0.0))
        ct = float(env._last_controls.get("contrast", 50.0))
        d_br = ((30000.0 - float(p50)) / 65535.0) * 58.0
        scale = float(np.clip(34000.0 / span, 0.45, 1.9))
        if sat_hi >= 0.004 or p99 > 62000.0:
            d_br -= 5.0
            scale = min(scale, 0.82)
        return {
            "brightness": float(np.clip(br + d_br, -50.0, 50.0)),
            "contrast": float(np.clip(ct * scale, 10.0, 90.0)),
        }

    @staticmethod
    def _ro_stage_xy(ro: dict[str, Any], u_px: float, v_px: float, srot: float = 0.0, tilt: float = 0.0) -> tuple[float, float]:
        st = ro.get("stage") or {}
        dx, dy = pixel_to_stage_delta(u_px - 512.0, v_px - 384.0, float(ro.get("pixel", 1e-7)), srot=srot, tilt=tilt)
        return float(st.get("x", 0.0)) + dx, float(st.get("y", 0.0)) + dy

    def _acquire_metrology_hq(
        self,
        env: SEMEnvWrapper,
        target_mag: float,
        *,
        stage_kw: dict[str, Any],
        metric: str = "fft_tot",
        do_stig: bool = True,
        focus_polish: bool = False,
        focus_span: float = 4.0e-6,
        stig_mag_cap: float = 5000.0,
        dwell_hq: float = 1.5e-6,
        prior_df: float = -8.3e-5,
        cal_offset_xy: tuple[float, float] = (0.0, 0.0),
        stig_y_min_gain: float = 0.02,
        stig_y_span: float = 0.25,
        fine_pass: bool = False,
        fine_mag: float | None = None,
        fine_dwell: float = 6e-7,
        coarse_5pt: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Focus-locked fast stig (+ optional focus polish) followed by unclipped 1024x768 HQ frame."""
        skw = dict(stage_kw)
        if skw.get("detector") == "bse" and "brightness" not in skw:
            skw["brightness"] = -4.0
            skw["contrast"] = 42.0
        cal_kw = dict(skw)
        if cal_offset_xy != (0.0, 0.0) and "stageX" in cal_kw and "stageY" in cal_kw:
            cal_kw["stageX"] = float(cal_kw["stageX"]) + float(cal_offset_xy[0])
            cal_kw["stageY"] = float(cal_kw["stageY"]) + float(cal_offset_xy[1])
        f_opt, sx_opt, sy_opt, last_probe = self.aligner.fast_stig_at_prior_focus(
            env,
            target_mag,
            metric=metric,
            do_stig=do_stig,
            focus_polish=focus_polish,
            focus_span=focus_span,
            stig_mag_cap=stig_mag_cap,
            prior_df=prior_df,
            dwell=4e-7,
            reduced_rsize=50,
            extra_set=cal_kw,
            stig_y_min_gain=stig_y_min_gain,
            stig_y_span=stig_y_span,
            fine_pass=fine_pass,
            fine_mag=fine_mag,
            fine_dwell=fine_dwell,
            coarse_5pt=coarse_5pt,
        )
        hq_kw: dict[str, Any] = dict(skw)
        hq_kw["mag"] = target_mag
        hq_kw["focus"] = f_opt
        if env.has_control("stigX"):
            hq_kw["stigX"] = sx_opt
        if env.has_control("stigY"):
            hq_kw["stigY"] = sy_opt
        if env.has_control("reduced"):
            hq_kw["reduced"] = False
        if last_probe is not None:
            hq_kw.update(self._compute_unclipped_bc(env, last_probe))
        img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=dwell_hq, **hq_kw)
        if (float(np.mean(img_hq >= 65400)) >= 0.01 or float(np.mean(img_hq <= 50)) >= 0.01) and not env.budget_exhausted():
            bc_fix = self._compute_unclipped_bc(env, img_hq)
            if bc_fix:
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=dwell_hq, **bc_fix)
        return img_hq, ro_hq

    @staticmethod
    def _find_periodic_grating_roi(img_u16: np.ndarray, px_m: float) -> tuple[float, float, float]:
        """Locate crisp periodic grating patch (u_px, v_px, snr) via sliding 1D FFT (period 0.35-2.2 um)."""
        arr = img_u16.astype(np.float64)
        h, w = arr.shape
        gx = np.abs(cv2.Sobel(arr.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
        p_min_px = max(3.5, 0.35e-6 / max(px_m, 1e-12))
        p_max_px = min(200.0, 2.2e-6 / max(px_m, 1e-12))
        best_sc = -1.0
        best_uv = (w / 2.0, h / 2.0)
        ac_cands: list[tuple[float, float, float]] = []
        lag_lo = max(3, int(round(p_min_px)))
        lag_hi = min(78, int(round(p_max_px)))
        for ry0 in range(max(16, h // 10), max(17, 9 * h // 10 - 96), 40):
            for rx0 in range(40, max(41, w - 200), 48):
                patch = arr[ry0 : ry0 + 96, rx0 : rx0 + 160]
                if float(np.mean(gx[ry0 : ry0 + 96, rx0 : rx0 + 160])) <= 1.0:
                    continue
                prof = patch.mean(axis=0)
                p0 = prof - float(np.mean(prof))
                spec = np.abs(np.fft.rfft(p0 * np.hanning(len(p0))))
                freqs = np.fft.rfftfreq(len(p0), d=1.0)
                mask = (freqs >= 1.0 / p_max_px) & (freqs <= 1.0 / p_min_px)
                if not np.any(mask):
                    continue
                band = spec[mask]
                med_b = max(float(np.median(band)), 1e-6)
                pk_v = float(np.max(band))
                sc = pk_v / med_b
                if pk_v > 5.0 * med_b:
                    if sc > best_sc:
                        best_sc = sc
                        best_uv = (rx0 + 80.0, ry0 + 48.0)
                    den_ac = float(np.dot(p0, p0))
                    if den_ac > 1e-6 and lag_hi > lag_lo:
                        ac = np.correlate(p0, p0, mode="full")[len(p0) - 1 :] / den_ac
                        pk_l = lag_lo + int(np.argmax(ac[lag_lo : lag_hi + 1]))
                        ac1 = float(ac[pk_l])
                        ac2 = float(ac[2 * pk_l]) if 2 * pk_l < len(ac) else 0.0
                        if ac1 > 0.25 and ac2 > 0.15:
                            ac_cands.append((sc, rx0 + 80.0, ry0 + 48.0))
        if ac_cands:
            top_ac_sc = max(c[0] for c in ac_cands)
            kept = [c for c in ac_cands if c[0] >= 0.70 * top_ac_sc]
            return (
                float(np.mean([c[1] for c in kept])),
                float(np.mean([c[2] for c in kept])),
                top_ac_sc,
            )
        return best_uv[0], best_uv[1], 0.0

    @staticmethod
    def _find_best_2d_corner_uv(
        img_u16: np.ndarray,
        roi: tuple[int, int, int, int] | None = None,
        margin: int = 40,
    ) -> tuple[float, float]:
        """Locate the strongest 90-deg 2D corner (u_px, v_px) via smoothed |Gx|*|Gy|."""
        arr = np.asarray(img_u16, dtype=np.float32)
        h, w = arr.shape[:2]
        m = min(int(margin), max(4, h // 6), max(4, w // 6))
        x0, y0, x1, y1 = (m, m, w - m, h - m)
        if roi is not None:
            rx0, ry0, rx1, ry1 = roi
            x0 = max(m, min(w - m - 1, int(rx0)))
            y0 = max(m, min(h - m - 1, int(ry0)))
            x1 = max(x0 + 1, min(w - m, int(rx1)))
            y1 = max(y0 + 1, min(h - m, int(ry1)))
        sm = cv2.GaussianBlur(arr, (3, 3), 0.8)
        gx = np.abs(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
        corner = cv2.GaussianBlur(gx * gy, (15, 15), 3.0)
        sub = corner[y0:y1, x0:x1]
        if sub.size == 0 or float(np.max(sub)) <= 0.0:
            return 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
        return float(x0 + ix), float(y0 + iy)

    def _solve_metrology_remote(
        self,
        env: SEMEnvWrapper,
        spec: TaskSpec,
        align_rep: Any,
        stage_map: StageMap,
        dry_run: bool = False,
    ) -> SolveResult:
        """Unified, physics-calibrated Fast Controller v2 for all 16 Challenge 3.3 tasks."""
        tk = spec.task_kind
        overview_mag = 300.0
        if spec.specimen == "soimems":
            overview_mag = 150.0
        elif spec.specimen == "photonic":
            overview_mag = 100.0
        elif spec.specimen == "asic":
            overview_mag = 120.0 if tk == TaskKind.ASIC_BOND_PAD else 100.0
        elif spec.specimen == "metalens":
            overview_mag = 180.0

        if spec.specimen == "soimems" or (
            spec.specimen == "metalens" and tk in (TaskKind.LENS_LATTICE_PERIOD, TaskKind.LENS_PILLAR_DIAMETER)
        ):
            ov_dwell = 6e-7 if spec.specimen == "soimems" else 1.0e-6
            img_ov, ro_ov = env.acquire_fast(res="1024x768", dwell=ov_dwell, mag=overview_mag)
        else:
            img_ov, ro_ov = env.acquire_fast(res="512x384", dwell=4e-7, mag=overview_mag)
        stage_map.record(ro_ov, sharpness=compute_sharpness(img_ov))
        img_ov = self._quick_bc_if_needed(env, img_ov, self.aligner)

        res: MetrologyResult | None = None
        img_hq: np.ndarray = img_ov
        ro_hq: dict[str, Any] = ro_ov

        if spec.specimen == "soimems":
            banks, banks_ok = find_mems_comb_banks_checked(img_ov)
            if banks:
                def _bank_comb_score(bb: tuple[int, int, int, int]) -> float:
                    x0b, y0b, x1b, y1b = bb
                    patch = img_ov[max(0, y0b) : min(768, y1b), max(0, x0b) : min(1024, x1b)].astype(np.float32)
                    if patch.size == 0:
                        return -1.0
                    gy_b = float(np.mean(np.abs(cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3))))
                    gx_b = float(np.mean(np.abs(cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3))))
                    return gy_b - 0.8 * gx_b

                ordered_banks = sorted(banks, key=_bank_comb_score, reverse=True)
                u_c = 0.5 * (ordered_banks[0][0] + ordered_banks[0][2])
                v_c = 0.5 * (ordered_banks[0][1] + ordered_banks[0][3])
                bx0, by0, bx1, by1 = ordered_banks[0]
                u_crn, v_crn = self._find_best_2d_corner_uv(img_ov, roi=(bx0 - 12, by0 - 12, bx1 + 12, by1 + 12), margin=24)
                cal_x, cal_y = self._ro_stage_xy(ro_ov, u_crn, v_crn)
                low_mag_soimems = tk == TaskKind.MEMS_ELECTRODE_PITCH
                self.aligner.fast_stig_at_prior_focus(
                    env,
                    6000.0,
                    metric="fft_geo4",
                    do_stig=True,
                    focus_polish=False,
                    stig_mag_cap=4000.0,
                    fine_pass=not low_mag_soimems,
                    fine_mag=6000.0,
                    fine_dwell=5e-7,
                    prior_df=-8.3e-5,
                    dwell=5e-7,
                    reduced_rsize=50,
                    extra_set={"stageX": cal_x, "stageY": cal_y, "detector": "etd", "hv": 5000, "spot": 2},
                    stig_x_min_gain=0.01,
                    stig_y_min_gain=0.01,
                )
            else:
                ordered_banks = []
                u_c, v_c, _ = _locate_landmark_overview(img_ov, spec)
            cx_m, cy_m = self._ro_stage_xy(ro_ov, u_c, v_c)

            if tk == TaskKind.MEMS_ELECTRODE_HEIGHT:
                tilt_v = 0.45
                img_hq, ro_hq = self._acquire_metrology_hq(
                    env,
                    1500.0,
                    stage_kw={
                        "stageX": cx_m,
                        "stageY": cy_m,
                        "rot": 0.0,
                        "srot": 0.0,
                        "tilt": tilt_v,
                        "detector": "etd",
                        "hv": 5000,
                        "spot": 2,
                    },
                    cal_offset_xy=(0.0, 0.0),
                    metric="fft_tot",
                    do_stig=False,
                    focus_polish=True,
                    focus_span=2.0e-5,
                    prior_df=-9.5e-5,
                    dwell_hq=1.5e-6,
                )
                t_final = float((ro_hq.get("stage") or {}).get("tilt", tilt_v))
                res = measure_tilt_height(img_hq, float(ro_hq["pixel"]), tilt_rad=t_final)
                if 0.0 < float(res.diagnostics.get("h_proj_px", 0.0)) < 22.0 and not env.budget_exhausted():
                    im_z, ro_z = env.acquire_hq(res="1024x768", dwell=1.5e-6, mag=2500.0)
                    t_z = float((ro_z.get("stage") or {}).get("tilt", t_final))
                    res_z = measure_tilt_height(im_z, float(ro_z["pixel"]), tilt_rad=t_z)
                    if res_z.confidence >= 0.85 and res_z.value > 0.0:
                        img_hq, ro_hq, res = im_z, ro_z, res_z
            else:
                target_mag = 1800.0 if tk == TaskKind.MEMS_ELECTRODE_PITCH else 3500.0
                mode = (
                    "moving_pitch"
                    if tk == TaskKind.MEMS_ELECTRODE_PITCH
                    else ("gap_narrow" if tk == TaskKind.MEMS_ELECTRODE_GAP else "width")
                )
                cand_xy: list[tuple[float, float]] = [
                    self._ro_stage_xy(ro_ov, 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
                    for b in ordered_banks[:4]
                ]
                if not cand_xy:
                    cand_xy.append((cx_m, cy_m))
                if not banks_ok or tk in (TaskKind.MEMS_ELECTRODE_PITCH, TaskKind.MEMS_ELECTRODE_GAP):
                    for fx, fy in ((110e-6, 40e-6), (-110e-6, 40e-6), (105e-6, -40e-6), (-105e-6, -40e-6)):
                        if all(math.hypot(fx - ex, fy - ey) >= 30e-6 for ex, ey in cand_xy):
                            cand_xy.append((fx, fy))

                def _mems_gap_valid(r: MetrologyResult) -> bool:
                    gp = list(r.diagnostics.get("gaps_px") or [])
                    return (
                        r.value > 0.0
                        and bool(r.diagnostics.get("transposed", False))
                        and len(gp) >= 2
                        and max(gp) > 1.5 * min(gp)
                    )

                res = None
                for bank_idx, (tx_c, ty_c) in enumerate(cand_xy):
                    cx_m, cy_m = tx_c, ty_c
                    img_hq, ro_hq = self._acquire_metrology_hq(
                        env,
                        target_mag,
                        stage_kw={"stageX": cx_m, "stageY": cy_m, "detector": "bse", "hv": 10000, "spot": 3},
                        cal_offset_xy=(20e-6, 0.0),
                        metric="fft_tot",
                        do_stig=False,
                        focus_polish=True,
                        focus_span=1.2e-5,
                        prior_df=-8.3e-5,
                        dwell_hq=1.5e-6,
                    )
                    res = measure_mems_comb(img_hq, float(ro_hq["pixel"]), mode=mode)
                    if tk == TaskKind.MEMS_ELECTRODE_PITCH:
                        if res.value > 0.0 and bool(res.diagnostics.get("transposed", False)) and int(res.diagnostics.get("n_fingers", 0)) >= 3:
                            break
                    elif tk == TaskKind.MEMS_ELECTRODE_GAP:
                        if _mems_gap_valid(res):
                            break
                        if (
                            bank_idx == 0
                            and bool(res.diagnostics.get("transposed", False))
                            and int(res.diagnostics.get("n_fingers", 0)) >= 2
                            and not env.budget_exhausted()
                        ):
                            im_g2, ro_g2 = env.acquire_hq(
                                res="1024x768",
                                dwell=1.5e-6,
                                mag=2500.0,
                                stageX=cx_m,
                                stageY=cy_m + 10e-6,
                            )
                            res_g2 = measure_mems_comb(im_g2, float(ro_g2["pixel"]), mode="gap_narrow")
                            if _mems_gap_valid(res_g2):
                                img_hq, ro_hq, res = im_g2, ro_g2, res_g2
                                break
                    elif res.value > 0.0 and bool(res.diagnostics.get("transposed", False)) and int(res.diagnostics.get("n_fingers", 0)) >= 2:
                        break
                if (
                    tk == TaskKind.MEMS_ELECTRODE_PITCH
                    and (
                        res is None
                        or res.value <= 0.0
                        or not bool(res.diagnostics.get("transposed", False))
                        or int(res.diagnostics.get("n_fingers", 0)) < 3
                    )
                    and not env.budget_exhausted()
                ):
                    for px_fb, py_fb in ((110e-6, 40e-6), (-110e-6, 40e-6)):
                        if env.budget_exhausted():
                            break
                        im_w, ro_w = env.acquire_hq(
                            res="1024x768",
                            dwell=1.5e-6,
                            mag=1000.0,
                            stageX=px_fb,
                            stageY=py_fb,
                            detector="bse",
                            hv=10000,
                            spot=3,
                            brightness=-4.0,
                            contrast=42.0,
                        )
                        res_w = measure_mems_comb(im_w, float(ro_w["pixel"]), mode="moving_pitch")
                        if res_w.value > 0.0 and bool(res_w.diagnostics.get("transposed", False)):
                            img_hq, ro_hq, res = im_w, ro_w, res_w
                            break

        elif spec.specimen == "photonic":
            f_ov = img_ov.astype(np.float32)
            col_p90 = np.percentile(f_ov[:320, :], 90.0, axis=0)
            bar_mask = col_p90 > float(np.percentile(col_p90, 80.0)) + 0.30 * max(float(np.max(col_p90) - np.percentile(col_p90, 80.0)), 1.0)
            bar_xs = 300 + np.where(bar_mask[300:680])[0]
            x_heat_r = int(np.percentile(bar_xs, 98.0)) if len(bar_xs) >= 10 else 580

            if tk in (TaskKind.PIC_GRATING_PITCH, TaskKind.PIC_GRATING_DUTY):
                # Left flare in [280:488, 40:320]: pick 25th-pct X (wide grating pad end, immune to bright spots)
                sub_lf = cv2.GaussianBlur(f_ov[280:488, 40:320], (5, 5), 1.5)
                p90_lf = float(np.percentile(sub_lf, 90.0))
                thr_lf = p90_lf + 0.35 * max(float(np.max(sub_lf)) - p90_lf, 1.0)
                yl_i, xl_i = np.where(sub_lf > thr_lf)
                if len(xl_i) >= 8:
                    ux_lf = 40.0 + float(np.percentile(xl_i, 12.0))
                    uy_lf = 280.0 + float(np.median(yl_i))
                else:
                    iy_l, ix_l = np.unravel_index(int(np.argmax(sub_lf)), sub_lf.shape)
                    ux_lf, uy_lf = float(40 + ix_l), float(280 + iy_l)
                lf_x, lf_y = self._ro_stage_xy(ro_ov, ux_lf, uy_lf)
                # Unaliased 1024x768 wide scout at 1000x (FOV=127 um)
                im_gs, ro_gs = env.acquire_fast(
                    res="1024x768",
                    dwell=4e-7,
                    stageX=lf_x,
                    stageY=lf_y,
                    detector="etd",
                    hv=5000,
                    spot=2,
                    mag=1000.0,
                )
                ug, vg, g_sc = self._find_periodic_grating_roi(im_gs, float(ro_gs["pixel"]))
                for dx_scout in (40e-6, -35e-6):
                    if g_sc >= 5.0 or env.budget_exhausted():
                        break
                    im_gs2, ro_gs2 = env.acquire_fast(
                        res="1024x768",
                        dwell=4e-7,
                        stageX=lf_x + dx_scout,
                        stageY=lf_y,
                        detector="etd",
                        hv=5000,
                        spot=2,
                        mag=1000.0,
                    )
                    ug2, vg2, g_sc2 = self._find_periodic_grating_roi(im_gs2, float(ro_gs2["pixel"]))
                    if g_sc2 > g_sc:
                        im_gs, ro_gs, ug, vg, g_sc = im_gs2, ro_gs2, ug2, vg2, g_sc2
                gx_m, gy_m = self._ro_stage_xy(ro_gs, ug, vg)
                u_cg, v_cg = self._find_best_2d_corner_uv(im_gs, margin=48)
                cg_x, cg_y = self._ro_stage_xy(ro_gs, u_cg, v_cg)
                self.aligner.fast_stig_at_prior_focus(
                    env,
                    8000.0,
                    metric="fft_geo4",
                    do_stig=True,
                    focus_polish=False,
                    stig_mag_cap=5000.0,
                    fine_pass=True,
                    fine_mag=8000.0,
                    fine_dwell=5e-7,
                    prior_df=-8.3e-5,
                    dwell=5e-7,
                    reduced_rsize=50,
                    extra_set={"stageX": cg_x, "stageY": cg_y, "detector": "etd", "hv": 5000, "spot": 2},
                    stig_x_min_gain=0.01,
                    stig_y_min_gain=0.01,
                )
                img_hq, ro_hq = self._acquire_metrology_hq(
                    env,
                    5500.0,
                    stage_kw={"stageX": gx_m, "stageY": gy_m, "detector": "etd", "hv": 5000, "spot": 2},
                    metric="fft_tot",
                    do_stig=False,
                    focus_polish=True,
                    focus_span=1.2e-5,
                    prior_df=-6.8e-5,
                    dwell_hq=1.5e-6,
                )
                g_mode = "duty" if tk == TaskKind.PIC_GRATING_DUTY else "pitch"
                res = measure_grating(img_hq, float(ro_hq["pixel"]), mode=g_mode)

                def _g_ok(r: MetrologyResult, px_m: float) -> bool:
                    p_m = float(r.diagnostics.get("pitch_px", 0.0)) * px_m
                    return (
                        r.value > 0.0
                        and float(r.diagnostics.get("ac_at_pitch", 0.0)) >= 0.45
                        and 0.35e-6 <= p_m <= 2.2e-6
                    )

                if not _g_ok(res, float(ro_hq["pixel"])) and not env.budget_exhausted():
                    gx_base, gy_base = gx_m, gy_m
                    for dx_rec in (12e-6, 24e-6, -12e-6, 36e-6, -24e-6):
                        if env.budget_exhausted():
                            break
                        im_gr, ro_gr = env.acquire_fast(
                            res="1024x768",
                            dwell=4e-7,
                            stageX=gx_base + dx_rec,
                            stageY=gy_base,
                            detector="etd",
                            hv=5000,
                            spot=2,
                            mag=2500.0,
                        )
                        ug_r, vg_r, sc_r = self._find_periodic_grating_roi(im_gr, float(ro_gr["pixel"]))
                        if sc_r >= 5.0:
                            cand_x, cand_y = self._ro_stage_xy(ro_gr, ug_r, vg_r)
                            im_r55, ro_r55 = self._acquire_metrology_hq(
                                env,
                                5500.0,
                                stage_kw={"stageX": cand_x, "stageY": cand_y, "detector": "etd", "hv": 5000, "spot": 2},
                                metric="fft_tot",
                                do_stig=False,
                                focus_polish=True,
                                focus_span=1.2e-5,
                                prior_df=-6.8e-5,
                                dwell_hq=1.5e-6,
                            )
                            res_r55 = measure_grating(im_r55, float(ro_r55["pixel"]), mode=g_mode)
                            if _g_ok(res_r55, float(ro_r55["pixel"])):
                                img_hq, ro_hq, res = im_r55, ro_r55, res_r55
                                gx_m, gy_m = cand_x, cand_y
                                break

                if (
                    _g_ok(res, float(ro_hq["pixel"]))
                    and float(res.diagnostics.get("pitch_px", 99.0)) < 24.0
                    and not env.budget_exhausted()
                ):
                    pitch_5500_m = float(res.diagnostics.get("pitch_px", 0.0)) * float(ro_hq["pixel"])
                    im_gz, ro_gz = env.acquire_hq(res="1024x768", dwell=1.5e-6, mag=10000.0)
                    res_gz = measure_grating(im_gz, float(ro_gz["pixel"]), mode=g_mode)
                    pitch_10k_m = float(res_gz.diagnostics.get("pitch_px", 0.0)) * float(ro_gz["pixel"])
                    if (
                        _g_ok(res_gz, float(ro_gz["pixel"]))
                        and res_gz.confidence >= 0.80
                        and float(res_gz.diagnostics.get("pitch_px", 999.0)) <= 160.0
                        and abs(pitch_10k_m - pitch_5500_m) / max(pitch_5500_m, 1e-12) <= 0.15
                    ):
                        img_hq, ro_hq, res = im_gz, ro_gz, res_gz

            elif tk == TaskKind.PIC_SPIRAL_PITCH:
                # Serpentine heater bbox center in ov100_bse [180:520, 340:684]
                sub_sp = cv2.GaussianBlur(f_ov[180:520, 340:684], (5, 5), 1.5)
                p92_sp = float(np.percentile(sub_sp, 92.0))
                thr_sp = p92_sp + 0.30 * max(float(np.max(sub_sp)) - p92_sp, 1.0)
                ys_s, xs_s = np.where(sub_sp > thr_sp)
                if len(xs_s) >= 16:
                    ux_sp = 340.0 + 0.5 * (float(np.min(xs_s)) + float(np.max(xs_s)))
                    uy_sp = 180.0 + 0.5 * (float(np.min(ys_s)) + float(np.max(ys_s)))
                else:
                    iy_s, ix_s = np.unravel_index(int(np.argmax(sub_sp)), sub_sp.shape)
                    ux_sp, uy_sp = float(340 + ix_s), float(180 + iy_s)
                sp_x, sp_y = self._ro_stage_xy(ro_ov, ux_sp, uy_sp)

                im_s4, ro_s4 = env.acquire_fast(
                    res="1024x768",
                    dwell=4e-7,
                    stageX=sp_x,
                    stageY=sp_y,
                    detector="bse",
                    hv=25000,
                    spot=4,
                    mag=400.0,
                )
                arr4 = im_s4.astype(np.float64)
                p50_4 = float(np.median(arr4))
                p995_4 = float(np.percentile(arr4, 99.5))
                heater_mask = arr4 > (p50_4 + 0.45 * max(p995_4 - p50_4, 1.0))
                hy_idx, hx_idx = np.where(heater_mask[:, 200:824])
                if len(hy_idx) >= 50:
                    y_top_bar = float(np.percentile(hy_idx, 2.0))
                    y_bot_bar = float(np.percentile(hy_idx, 98.0))
                    x_mid_h = 200.0 + float(np.median(hx_idx))
                else:
                    y_top_bar, y_bot_bar, x_mid_h = 120.0, 680.0, 512.0

                cm4 = np.median(arr4, axis=0)
                bad4 = cm4 > float(np.percentile(cm4, 70.0)) + 0.25 * max(float(np.max(cm4) - np.percentile(cm4, 70.0)), 1.0)
                bad4 = cv2.dilate(bad4.astype(np.uint8).reshape(1, -1), np.ones((1, 21), np.uint8)).ravel() > 0
                c_lo = max(16, int(round(x_mid_h - 180)))
                c_hi = min(1008, int(round(x_mid_h + 180)))
                clean4 = [c for c in range(c_lo, c_hi) if not bad4[c]]
                y_band_0 = max(20, int(round(y_top_bar + 6.0)))
                y_band_1 = min(748, max(y_band_0 + 40, int(round(y_top_bar + 0.28 * max(y_bot_bar - y_top_bar, 100.0)))))
                target_y_px = y_top_bar + 0.14 * max(y_bot_bar - y_top_bar, 100.0)
                if len(clean4) >= 16:
                    vp4 = arr4[:, clean4].mean(axis=1)
                    hp4 = (
                        cv2.GaussianBlur(vp4.reshape(-1, 1), (1, 3), 1.0).ravel()
                        - cv2.GaussianBlur(vp4.reshape(-1, 1), (1, 35), 9.0).ravel()
                    )
                    seg_hp = hp4[y_band_0:y_band_1]
                    max_seg = float(np.max(seg_hp)) if len(seg_hp) else 0.0
                    top_pks = [
                        y
                        for y in range(y_band_0 + 1, y_band_1 - 1)
                        if hp4[y] > hp4[y - 1] and hp4[y] >= hp4[y + 1] and hp4[y] > 0.30 * max_seg
                    ]
                    if len(top_pks) >= 2:
                        target_y_px = min(float(y_band_1 - 8), float(np.median(top_pks)) + 16.0)
                tx_sp, ty_sp = self._ro_stage_xy(ro_s4, x_mid_h, target_y_px)
                img_hq, ro_hq = self._acquire_metrology_hq(
                    env,
                    2000.0,
                    stage_kw={"stageX": tx_sp, "stageY": ty_sp},
                    metric="fft_tot",
                    do_stig=True,
                    focus_polish=False,
                    stig_y_min_gain=0.03,
                    dwell_hq=1.5e-6,
                )
                res = measure_periodic_pitch(img_hq, float(ro_hq["pixel"]))

            else:
                # PIC_CLADDING_RATIO: stereo parallax B(0) vs B(0.70) at 2kx ETD 2kV + H_ox at 4kx ETD 1kV
                u_min = min(900, max(600, x_heat_r + 25))
                sub_tr = cv2.GaussianBlur(f_ov[15:185, u_min:960], (9, 9), 2.5)
                iy_tr, ix_tr = np.unravel_index(int(np.argmax(sub_tr)), sub_tr.shape)
                tr_x, tr_y = self._ro_stage_xy(ro_ov, float(u_min + ix_tr), float(15 + iy_tr))

                im_fl, ro_fl = env.acquire_fast(
                    res="1024x768",
                    dwell=5e-7,
                    stageX=tr_x,
                    stageY=tr_y,
                    tilt=0.0,
                    detector="etd",
                    hv=5000,
                    spot=2,
                    mag=800.0,
                    brightness=0.0,
                    contrast=45.0,
                )
                nfl = (im_fl.astype(np.float32) - float(np.percentile(im_fl, 2.0))) / max(
                    float(np.percentile(im_fl, 98.0) - np.percentile(im_fl, 2.0)), 1.0
                )
                sm_fl = cv2.GaussianBlur(nfl, (15, 15), 4.0)
                med_fl = float(np.median(sm_fl[100:720, 40:980]))
                p98_fl = float(np.percentile(sm_fl[100:720, 40:980], 98.0))
                blk_sx = tr_x
                x0_p, x1_p = 350, 674
                for frac in (0.35, 0.50, 0.65):
                    thr_sin = med_fl + max(0.06, frac * max(p98_fl - med_fl, 1e-4))
                    bw_fl = np.zeros_like(nfl, dtype=np.uint8)
                    bw_fl[100:720, 40:980] = (sm_fl[100:720, 40:980] > thr_sin).astype(np.uint8) * 255
                    bw_fl = cv2.morphologyEx(bw_fl, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                    bw_fl = cv2.morphologyEx(bw_fl, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
                    n_fl, _, st_fl, _ = cv2.connectedComponentsWithStats(bw_fl)
                    cands = [
                        (int(st_fl[l][4]), int(st_fl[l][0]), int(st_fl[l][2]))
                        for l in range(1, n_fl)
                        if 50 <= st_fl[l][2] <= 420 and 35 <= st_fl[l][3] <= 300 and st_fl[l][4] >= 2000
                    ]
                    if cands:
                        _, xb0, wb0 = max(cands, key=lambda t: t[0])
                        x0_p = max(20, xb0 + 10)
                        x1_p = min(1004, xb0 + wb0 - 10)
                        blk_sx, _ = self._ro_stage_xy(ro_fl, float(xb0 + 0.5 * wb0), 384.0)
                        break

                p_fl = cv2.GaussianBlur(
                    im_fl.astype(np.float64)[:, x0_p:x1_p].mean(axis=1).reshape(-1, 1).astype(np.float32),
                    (1, 3),
                    0.7,
                ).ravel().astype(np.float64)
                g_fl = np.gradient(p_fl)
                i_ob0 = 384 + int(np.argmax(g_fl[384:735]))
                sb_lo0 = max(40, i_ob0 - 165)
                sb_hi0 = max(sb_lo0 + 10, i_ob0 - 60)
                i_sb0 = sb_lo0 + int(np.argmin(g_fl[sb_lo0:sb_hi0]))
                _, y_ob_f = self._ro_stage_xy(ro_fl, 512.0, _subpixel_peak_1d(g_fl, i_ob0))
                _, y_sb_f = self._ro_stage_xy(ro_fl, 512.0, _subpixel_peak_1d(-g_fl, i_sb0))
                y_mid_B = 0.5 * (y_sb_f + y_ob_f)

                u_c_fl, v_c_fl = self._find_best_2d_corner_uv(im_fl, margin=48)
                cl_sx, cl_sy = self._ro_stage_xy(ro_fl, u_c_fl, v_c_fl)
                _, sx_cl, sy_cl, _ = self.aligner.fast_stig_at_prior_focus(
                    env,
                    10000.0,
                    metric="fft_geo4",
                    do_stig=True,
                    focus_polish=False,
                    stig_mag_cap=5000.0,
                    fine_pass=True,
                    fine_mag=10000.0,
                    fine_dwell=5e-7,
                    prior_df=-8.3e-5,
                    dwell=5e-7,
                    reduced_rsize=50,
                    extra_set={
                        "stageX": cl_sx,
                        "stageY": cl_sy,
                        "tilt": 0.0,
                        "detector": "etd",
                        "hv": 5000,
                        "spot": 2,
                        "brightness": 0.0,
                        "contrast": 45.0,
                    },
                    stig_x_min_gain=0.01,
                    stig_y_min_gain=0.01,
                )

                # Refine flat OX_TOP at 2000x ETD 1kV centered near y_ob_f + 59.5 um
                wd_cur = float((ro_fl.get("stage") or {}).get("wd", 0.01))
                im_o0, ro_o0 = env.acquire_fast(
                    res="1024x768",
                    dwell=5e-7,
                    stageX=blk_sx,
                    stageY=y_ob_f + 59.5e-6,
                    tilt=0.0,
                    detector="etd",
                    hv=1000,
                    spot=2,
                    mag=2000.0,
                    focus=wd_cur - 8.3e-5,
                    stigX=sx_cl,
                    stigY=sy_cl,
                    reduced=False,
                    brightness=0.0,
                    contrast=45.0,
                )
                po0 = cv2.GaussianBlur(
                    im_o0.astype(np.float64)[:, 300:724].mean(axis=1).reshape(-1, 1).astype(np.float32),
                    (1, 5),
                    1.0,
                ).ravel()
                yo0 = 60 + int(np.argmin(np.gradient(po0)[60:-60]))
                _, y_ox_f = self._ro_stage_xy(ro_o0, 512.0, float(yo0))

                # 3-tilt LSQ stereo parallax B(0.35, 0.56, 0.78) at 2000x ETD 2kV
                bs_pts: list[tuple[float, float]] = []
                res_bs: list[MetrologyResult] = []
                for t_c in (0.35, 0.56, 0.78):
                    im_b, ro_b = self._acquire_metrology_hq(
                        env,
                        2000.0,
                        stage_kw={
                            "stageX": blk_sx,
                            "stageY": y_mid_B + 85e-6 * math.tan(t_c),
                            "tilt": t_c,
                            "detector": "etd",
                            "hv": 2000,
                            "spot": 2,
                            "brightness": 0.0,
                            "contrast": 45.0,
                        },
                        metric="fft_tot",
                        do_stig=False,
                        focus_polish=True,
                        focus_span=2.0e-5,
                        prior_df=-1.05e-4,
                        dwell_hq=1.2e-6,
                    )
                    t_act_b = float((ro_b.get("stage") or {}).get("tilt", t_c))
                    res_bi = measure_cladding_stereo_gap(im_b, float(ro_b["pixel"]))
                    bs_pts.append((t_act_b, float(res_bi.value)))
                    res_bs.append(res_bi)
                A_b = np.array([[math.cos(a), -math.sin(a)] for a, _ in bs_pts], dtype=np.float64)
                y_b = np.array([b for _, b in bs_pts], dtype=np.float64)
                sol_b, _, _, _ = np.linalg.lstsq(A_b, y_b, rcond=None)
                dh_m = float(sol_b[1])
                resid_nm = [round(float(rv), 1) for rv in (A_b @ sol_b - y_b) * 1e9]
                t2_c = 0.78
                t2_act = bs_pts[-1][0]

                # Step C: OX_TOP 3-tilt LSQ (0.54, 0.66, 0.78) at 4000x ETD 2kV + bounded W_slope fallback
                ox_pts: list[tuple[float, float, MetrologyResult, np.ndarray, dict[str, Any]]] = []
                for t_ox_c in (0.54, 0.66, 0.78):
                    im_oi, ro_oi = self._acquire_metrology_hq(
                        env,
                        4000.0,
                        stage_kw={
                            "stageX": blk_sx,
                            "stageY": y_ox_f + 85e-6 * math.tan(t_ox_c),
                            "tilt": t_ox_c,
                            "detector": "etd",
                            "hv": 2000,
                            "spot": 2,
                            "brightness": 0.0,
                            "contrast": 45.0,
                        },
                        metric="fft_tot",
                        do_stig=False,
                        focus_polish=True,
                        focus_span=1.5e-5,
                        prior_df=-8.3e-5,
                        dwell_hq=1.2e-6,
                    )
                    t_ox_act = float((ro_oi.get("stage") or {}).get("tilt", t_ox_c))
                    r_oi = measure_cladding_step_wall(im_oi, float(ro_oi["pixel"]), tilt_rad=t_ox_act, wall_kind="oxide")
                    span_oi = float(r_oi.diagnostics["span_px"]) * float(ro_oi["pixel"])
                    ox_pts.append((t_ox_act, span_oi, r_oi, im_oi, ro_oi))

                A_ox = np.array([[math.sin(a), math.cos(a)] for a, _, _, _, _ in ox_pts], dtype=np.float64)
                y_ox_spans = np.array([s for _, s, _, _, _ in ox_pts], dtype=np.float64)
                sol_ox, _, _, _ = np.linalg.lstsq(A_ox, y_ox_spans, rcond=None)
                h_ox_lsq, w_slope_ox = [float(v) for v in sol_ox]
                max_ox_resid = float(np.max(np.abs(A_ox @ sol_ox - y_ox_spans)))
                ox_resid_nm = [round(float(rv), 1) for rv in (A_ox @ sol_ox - y_ox_spans) * 1e9]
                t2_ox, span_78_m, res_ox, im_ox, ro_ox = ox_pts[-1]
                if 200e-9 <= h_ox_lsq <= 5.0e-6 and 0.0 <= w_slope_ox <= 120e-9 and max_ox_resid <= 20e-9:
                    h_ox = h_ox_lsq
                    h_ox_method = "3tilt_lsq"
                else:
                    h_ox = float(res_ox.value)
                    h_ox_method = "naive_78"
                h_sin = h_ox - dh_m
                ratio = h_ox / max(h_sin, 1e-12) if (h_ox > 0.0 and h_sin > 50e-9) else 1.0
                img_hq, ro_hq = im_ox, ro_ox
                vis_c = res_ox.annotated_rgb.copy()
                cv2.putText(
                    vis_c,
                    f"Ratio={ratio:.4f} (ox={h_ox*1e6:.3f}um, sin={h_sin*1e6:.3f}um)",
                    (20, 76),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                res = MetrologyResult(
                    value=ratio,
                    unit="ratio",
                    confidence=min([r.confidence for _, _, r, _, _ in ox_pts] + [rb.confidence for rb in res_bs]),
                    annotated_rgb=vis_c,
                    diagnostics={
                        "oxide": res_ox.diagnostics,
                        "h_ox_lsq_m": h_ox_lsq,
                        "w_slope_ox_m": w_slope_ox,
                        "ox_resid_nm": ox_resid_nm,
                        "h_ox_method": h_ox_method,
                        "h_ox_naive_78_m": float(res_ox.value),
                        "b_pts_um": [(round(a, 3), round(b * 1e6, 4)) for a, b in bs_pts],
                        "resid_nm": resid_nm,
                        "t2_act": t2_ox,
                        "dh_m": dh_m,
                        "h_ox_m": h_ox,
                        "h_sin_m": h_sin,
                        "ratio": ratio,
                    },
                )

        elif spec.specimen == "asic":
            if tk == TaskKind.ASIC_BOND_PAD:
                def _find_pads(im_r: np.ndarray) -> list[tuple[float, float, float]]:
                    u8_r = _to_u8(im_r)
                    _, bw_r = cv2.threshold(u8_r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    op_r = cv2.morphologyEx(bw_r, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
                    n_l, _, st_l, ct_l = cv2.connectedComponentsWithStats(op_r)
                    out: list[tuple[float, float, float]] = []
                    for lbl in range(1, n_l):
                        _, _, bw_x, bw_y, area = st_l[lbl]
                        if bw_x >= 36 and bw_y >= 36 and 0.75 <= bw_x / max(bw_y, 1) <= 1.33:
                            out.append((float(ct_l[lbl][0]), float(ct_l[lbl][1]), float(area)))
                    return out

                pads = _find_pads(img_ov)
                for sx_alt, sy_alt in ((0.0, -480e-6), (480e-6, 0.0), (-480e-6, 0.0)):
                    if pads:
                        break
                    img_ov, ro_ov = env.acquire_fast(res="512x384", dwell=4e-7, stageX=sx_alt, stageY=sy_alt)
                    pads = _find_pads(img_ov)
                if pads:
                    best_p = min(pads, key=lambda q: abs(q[0] - 512.0) + abs(q[1] - 384.0))
                    u_p, v_p = best_p[0], best_p[1]
                else:
                    u_p, v_p, _ = _locate_landmark_overview(img_ov, spec)
                px_m, py_m = self._ro_stage_xy(ro_ov, u_p, v_p)
                img_hq, ro_hq = self._acquire_metrology_hq(
                    env,
                    800.0,
                    stage_kw={"stageX": px_m, "stageY": py_m, "detector": "bse", "hv": 20000, "spot": 4},
                    metric="fft_tot",
                    do_stig=False,
                    focus_polish=False,
                    dwell_hq=1.5e-6,
                )
                res = measure_bond_pad(img_hq, float(ro_hq["pixel"]))
            else:
                layer_map = {
                    TaskKind.ASIC_M1_WIDTH: ("M1", 15000, 18000.0),
                    TaskKind.ASIC_M2_WIDTH: ("M2", 18000, 16000.0),
                    TaskKind.ASIC_M3_WIDTH: ("M3", 18000, 10000.0),
                    TaskKind.ASIC_M4_WIDTH: ("M4", 18000, 6000.0),
                }
                l_name, l_hv, l_mag = layer_map.get(tk, ("M4", 18000, 6000.0))
                wx0, wy0, wbx, wby = find_asic_stepped_window(img_ov)
                ws_x, ws_y = self._ro_stage_xy(ro_ov, wx0 + 0.5 * wbx, wy0 + 0.5 * wby)
                im_win, ro_win = env.acquire_fast(
                    res="512x384",
                    dwell=5e-7,
                    stageX=ws_x,
                    stageY=ws_y,
                    mag=250.0,
                    detector="etd",
                    hv=4000,
                    spot=2,
                )
                (lx0, ly0, lx1, ly1), _, _ = locate_asic_layer_band_with_margin(im_win, target_layer=l_name)
                bx_m, by_m = self._ro_stage_xy(ro_win, 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1))
                u_crn, v_crn = self._find_best_2d_corner_uv(im_win, margin=48)
                cx_w, cy_w = self._ro_stage_xy(ro_win, u_crn, v_crn)
                self.aligner.fast_stig_at_prior_focus(
                    env,
                    10000.0,
                    metric="fft_geo4",
                    do_stig=True,
                    focus_polish=False,
                    stig_mag_cap=5000.0,
                    fine_pass=True,
                    fine_mag=10000.0,
                    fine_dwell=5e-7,
                    prior_df=-8.3e-5,
                    dwell=5e-7,
                    reduced_rsize=50,
                    extra_set={"stageX": cx_w, "stageY": cy_w, "detector": "etd", "hv": 5000, "spot": 2},
                    stig_x_min_gain=0.01,
                    stig_y_min_gain=0.01,
                )
                dy_cal = -min(15e-6, 0.22 * max(float(ly1 - ly0), 20.0) * float(ro_win["pixel"]))
                img_hq, ro_hq = self._acquire_metrology_hq(
                    env,
                    l_mag,
                    stage_kw={"stageX": bx_m, "stageY": by_m, "detector": "bse", "hv": l_hv, "spot": 3},
                    cal_offset_xy=(0.0, dy_cal),
                    metric="fft_tot",
                    do_stig=False,
                    focus_polish=True,
                    focus_span=1.0e-5,
                    prior_df=-8.3e-5,
                    dwell_hq=1.5e-6,
                )
                res = measure_asic_single_layer_track(img_hq, float(ro_hq["pixel"]), layer_name=l_name)
                if fft_sharpness(img_hq, "tot") < 1.2 and not env.budget_exhausted():
                    env.optical_cal["stig_calibrated"] = False
                    img_hq, ro_hq = self._acquire_metrology_hq(
                        env,
                        l_mag,
                        stage_kw={"stageX": bx_m, "stageY": by_m, "detector": "bse", "hv": l_hv, "spot": 3},
                        cal_offset_xy=(0.0, dy_cal),
                        metric="fft_tot",
                        do_stig=True,
                        stig_mag_cap=5000.0,
                        fine_pass=True,
                        fine_mag=min(l_mag, 10000.0),
                        fine_dwell=6e-7,
                        focus_polish=True,
                        focus_span=1.2e-5,
                        prior_df=-8.3e-5,
                        dwell_hq=1.5e-6,
                    )
                    res = measure_asic_single_layer_track(img_hq, float(ro_hq["pixel"]), layer_name=l_name)

        elif spec.specimen == "metalens":
            if tk == TaskKind.LENS_DIAMETER:
                _, cx_d, cy_d, _ = segment_metalens_disk(img_ov)
                dx_m, dy_m = self._ro_stage_xy(ro_ov, cx_d, cy_d)
                img_hq, ro_hq = self._acquire_metrology_hq(
                    env,
                    180.0,
                    stage_kw={"stageX": dx_m, "stageY": dy_m, "detector": "etd", "hv": 5000, "spot": 2},
                    metric="fft_geo4",
                    do_stig=False,
                    focus_polish=False,
                    dwell_hq=1.2e-6,
                )
                res = measure_circle_diameter(img_hq, float(ro_hq["pixel"]))
            else:
                tx_c, ty_c, _ = find_metalens_test_area(img_ov)
                tx_m, ty_m = self._ro_stage_xy(ro_ov, tx_c, ty_c)
                if tk == TaskKind.LENS_LATTICE_PERIOD:
                    img_hq, ro_hq = self._acquire_metrology_hq(
                        env,
                        10000.0,
                        stage_kw={"stageX": tx_m, "stageY": ty_m, "detector": "etd", "hv": 5000, "spot": 2},
                        metric="fft_geo4",
                        do_stig=True,
                        focus_polish=False,
                        focus_span=6.0e-6,
                        stig_mag_cap=5000.0,
                        fine_pass=True,
                        fine_mag=10000.0,
                        fine_dwell=6e-7,
                        coarse_5pt=True,
                        stig_y_min_gain=0.01,
                        dwell_hq=1.5e-6,
                    )
                    res = measure_lattice_period(img_hq, float(ro_hq["pixel"]))
                else:
                    # LENS_PILLAR_DIAMETER: high-SNR 5kV 2-pass stig (10kx -> <=25kx),
                    # then step +10 um to fresh un-contaminated pillars at 5kV for uncharged accuracy.
                    f_10k, sx_opt, sy_opt, _ = self.aligner.fast_stig_at_prior_focus(
                        env,
                        10000.0,
                        metric="fft_geo4",
                        do_stig=True,
                        focus_polish=False,
                        stig_mag_cap=5000.0,
                        fine_pass=True,
                        fine_mag=10000.0,
                        fine_dwell=6e-7,
                        coarse_5pt=True,
                        prior_df=-8.3e-5,
                        dwell=5e-7,
                        reduced_rsize=50,
                        extra_set={
                            "stageX": tx_m,
                            "stageY": ty_m,
                            "detector": "etd",
                            "hv": 5000,
                            "spot": 2,
                            "brightness": 0.0,
                            "contrast": 45.0,
                        },
                        stig_x_min_gain=0.01,
                        stig_y_min_gain=0.01,
                        stig_y_span=0.25,
                    )
                    im_10k, ro_10k = env.acquire_fast(
                        res="1024x768",
                        dwell=4e-7,
                        mag=10000.0,
                        focus=f_10k,
                        stigX=sx_opt,
                        stigY=sy_opt,
                        reduced=False,
                    )
                    lat = measure_lattice_period(im_10k, float(ro_10k["pixel"]))
                    p_m = float(lat.value) if lat.confidence > 0.5 and lat.value > 50e-9 else 700e-9
                    target_mag = round(float(np.clip(0.127 / (1024.0 * (p_m / 95.0)), 14000.0, 40000.0)) / 100.0) * 100.0
                    self.aligner.polish_stig_at_mag(
                        env,
                        min(target_mag, 25000.0),
                        metric="fft_geo4",
                        prior_df=-8.3e-5,
                        dwell=5e-7,
                        reduced_rsize=50,
                        extra_set={
                            "stageX": tx_m,
                            "stageY": ty_m,
                            "detector": "etd",
                            "hv": 5000,
                            "spot": 2,
                            "brightness": 0.0,
                            "contrast": 45.0,
                        },
                    )
                    img_hq, ro_hq = self._acquire_metrology_hq(
                        env,
                        target_mag,
                        stage_kw={
                            "stageX": tx_m + 10e-6,
                            "stageY": ty_m,
                            "detector": "etd",
                            "hv": 5000,
                            "spot": 2,
                            "brightness": 0.0,
                            "contrast": 35.0,
                        },
                        cal_offset_xy=(-10e-6, 0.0),
                        metric="fft_geo4",
                        do_stig=False,
                        focus_polish=True,
                        focus_span=4.0e-6,
                        prior_df=-8.3e-5,
                        dwell_hq=1.5e-6,
                    )
                    res = measure_pillar_diameter(img_hq, float(ro_hq["pixel"]))

        if res is None:
            img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            res = run_metrology(tk, img_hq, float(ro_hq["pixel"]), tilt_rad=float((ro_hq.get("stage") or {}).get("tilt", 0.0)))

        answer = {"value": float(res.value)}
        sub_reply: dict[str, Any] = {"dry_run": True}
        if not dry_run:
            sub_reply = env.submit(**answer)

        summary = {
            "challenge_id": spec.challenge_id,
            "specimen": spec.specimen,
            "brief": spec.raw_brief,
            "task_kind": spec.task_kind.value,
            "answer": answer,
            "submission": sub_reply,
            "confidence": res.confidence,
            "alignment": {
                "actions": align_rep.actions_spent,
                "gun_transmission": align_rep.gun_transmission,
                "ap_wobble_px": align_rep.ap_wobble_px,
                "sc_shift_px": align_rep.sc_shift_px,
            },
            "actions_used": env.telemetry.actions_used,
            "frames_acquired": env.telemetry.frames_acquired,
            "wall_elapsed_s": env.telemetry.wall_elapsed_s,
            "sim_elapsed_s": env.telemetry.sim_elapsed_s,
            "touch_alarms": env.telemetry.touch_alarms_seen,
            "llm_calls": self.vlm.calls_used,
            "llm_cost_usd": self.vlm.estimated_cost_usd,
            "timing_breakdown": env.telemetry.timing_summary(llm_latency_s=self.vlm.total_latency_s),
            "det_diagnostics": _json_safe(res.diagnostics),
        }
        self._save_run_artifacts(
            spec.challenge_id,
            res.annotated_rgb,
            summary,
            env=env,
            raw_u16=img_hq,
            align_rep=align_rep,
        )
        return SolveResult(
            challenge_id=spec.challenge_id,
            task_kind=spec.task_kind.value,
            answer=answer,
            submission_reply=sub_reply,
            confidence=res.confidence,
            actions_used=env.telemetry.actions_used,
            frames_acquired=env.telemetry.frames_acquired,
            wall_elapsed_s=env.telemetry.wall_elapsed_s,
            sim_elapsed_s=env.telemetry.sim_elapsed_s,
            touch_alarms=env.telemetry.touch_alarms_seen,
            llm_calls=self.vlm.calls_used,
            llm_cost_usd=self.vlm.estimated_cost_usd,
            diagnostics=res.diagnostics,
        )

    def _solve_defect_hunt(
        self,
        env: SEMEnvWrapper,
        spec: TaskSpec,
        align_rep: Any,
        stage_map: StageMap,
        dry_run: bool = False,
    ) -> SolveResult:
        dino: AnomalyDINO | None = None

        def _ensure_dino() -> AnomalyDINO:
            nonlocal dino
            if dino is None:
                dino = self._get_dino()
                dino.reset_memory_bank()
            return dino

        deferred_imgs: list[tuple[Path, np.ndarray]] = []
        deferred_jsons: list[tuple[Path, str]] = []
        best_focus: float | None = None
        winning_obs: FrameObservation | None = None

        cid_low = spec.challenge_id.lower()
        brief_low = spec.raw_brief.lower()
        is_pad_crack = spec.task_kind == TaskKind.DEFECT_CRACK and "pad" in brief_low
        is_gap_particle = "gap-particle" in cid_low or "smaller than 1" in brief_low
        is_track_defect = "track-crack" in cid_low or "track-short" in cid_low
        is_cone_angle = "cone-angle" in cid_low or "cone angle" in brief_low
        is_metalens_patch = spec.task_kind == TaskKind.DEFECT_FABRICATION and spec.specimen == "metalens"
        is_large_particle = "particle-find" in cid_low or "particle-size" in cid_low
        min_diam_m = (
            1.5e-6
            if (
                spec.task_kind == TaskKind.DEFECT_PARTICLE
                and not is_gap_particle
                and not is_track_defect
                and ("large" in brief_low or is_large_particle)
            )
            else 0.0
        )

        has_specialized_pipeline = (
            is_pad_crack
            or is_metalens_patch
            or is_cone_angle
            or is_track_defect
            or is_gap_particle
            or is_large_particle
        )
        ov_mag = 110.0 if is_pad_crack else 220.0
        skip_ov_acq = (
            is_metalens_patch
            or is_cone_angle
            or is_track_defect
            or is_gap_particle
            or is_large_particle
        )
        ov_extra: dict[str, Any] = {}
        if not skip_ov_acq and (self.config.llm_backend != "rule" or has_specialized_pipeline):
            ov_mag = 110.0 if is_pad_crack else 220.0
            ov_extra["mag"] = ov_mag
            if is_pad_crack:
                ov_extra["detector"] = "bse"

        target_mag = 8000.0 if is_gap_particle else (4000.0 if is_track_defect else (20000.0 if is_cone_angle else (1500.0 if is_metalens_patch else 2400.0)))

        if not skip_ov_acq:
            img_ov, ro_ov = env.acquire_fast(res="512x384", dwell=5e-7, **ov_extra)
            stage_map.record(ro_ov, sharpness=compute_sharpness(img_ov))
        else:
            img_ov = np.zeros((768, 1024), dtype=np.uint16)
            ro_ov = env._last_readouts or {"pixel": 1e-7, "mag": ov_mag, "hfw": 0.127 / max(ov_mag, 1.0)}

        if self.config.llm_backend == "rule" and not has_specialized_pipeline:
            dino_inst = _ensure_dino() if self.config.use_dinov2 else None
            det: DefectDetection = run_defect_detector(
                spec.task_kind, img_ov, float(ro_ov["pixel"]), anomaly_dino=dino_inst, pad_only=is_pad_crack, min_diam_m=min_diam_m
            )
            if (not det.found or det.confidence < 0.5) and not env.budget_exhausted():
                tiles = spiral_tiles((0.0, 0.0), float(ro_ov["hfw"]), rings=1, overlap=0.15)
                extra_refs: list[np.ndarray] = [img_ov]
                best_det = det
                best_ro = ro_ov
                for tx, ty in tiles[1:5]:
                    if env.budget_exhausted():
                        break
                    im_t, ro_t = env.acquire_fast(res="512x384", dwell=4e-7, stageX=tx, stageY=ty)
                    extra_refs.append(im_t)
                    if len(extra_refs) >= 4 and self.config.use_dinov2:
                        _ensure_dino().fit_reference_tiles(extra_refs, outlier_trim_frac=0.10)
                    cand = run_defect_detector(spec.task_kind, im_t, float(ro_t["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
                    if cand.found and cand.confidence > best_det.confidence:
                        best_det, best_ro = cand, ro_t
                det, ro_ov = best_det, best_ro

            center_pixel(env, det.u_px, det.v_px, ro=ro_ov, mag=target_mag)
            if not env.budget_exhausted():
                self.aligner.micro_autofocus(env, refine_stig=False)

            img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
            det_hq = run_defect_detector(spec.task_kind, img_hq, float(ro_hq["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
            if det_hq.found:
                center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_hq)
                ro_hq = env.readouts()
                det = det_hq
            det.u_px = 512.0
            det.v_px = 384.0
        elif is_metalens_patch:
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            patch_mode = "unetched" if ("unetched" in cid_low or "unetched" in brief_low) else "etched"
            img_disk, ro_disk = env.acquire_hq(res="1024x768", dwell=8e-7, mag=180.0, stageX=0.0, stageY=0.0)
            disk_mask_ov, dcx, dcy, dr_px = segment_metalens_disk(img_disk)
            dx_d, dy_d = pixel_to_stage_delta(dcx - 512.0, dcy - 384.0, float(ro_disk["pixel"]))
            st_disk = ro_disk.get("stage", {})
            disk_x = float(st_disk.get("x", 0.0)) + dx_d
            disk_y = float(st_disk.get("y", 0.0)) + dy_d
            disk_r_m = dr_px * float(ro_disk["pixel"])

            ov_vis = cv2.cvtColor(_to_u8(img_disk), cv2.COLOR_GRAY2RGB)
            cv2.circle(ov_vis, (int(round(dcx)), int(round(dcy))), int(round(dr_px)), (0, 255, 0), 2)
            deferred_imgs.append((out_dir / "overview_sheet.png", cv2.cvtColor(ov_vis, cv2.COLOR_RGB2BGR)))

            eroded_ov = cv2.erode(disk_mask_ov.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            det_ov = detect_metalens_patch(img_disk, float(ro_disk["pixel"]), mode=patch_mode, disk_mask=eroded_ov)
            ov_aspect = (
                float(det_ov.bbox[2] - det_ov.bbox[0]) / max(float(det_ov.bbox[3] - det_ov.bbox[1]), 1.0)
                if det_ov.found
                else 0.0
            )
            ov_rect = float(det_ov.diagnostics.get("rect", 0.0))
            ov_clean = (
                det_ov.found
                and 0.80 <= ov_aspect <= 1.25
                and ov_rect >= 0.78
                and det_ov.equiv_diameter_m >= 5.0e-6
            )

            def _cand_xy_m(ro_c: dict[str, Any], u_px: float, v_px: float) -> tuple[float, float]:
                st_c = ro_c.get("stage", {})
                dx_c, dy_c = pixel_to_stage_delta(u_px - 512.0, v_px - 384.0, float(ro_c.get("pixel", 1e-7)))
                return float(st_c.get("x", 0.0)) + dx_c, float(st_c.get("y", 0.0)) + dy_c

            def _run_420_grid() -> list[tuple[DefectDetection, dict[str, Any], float]]:
                hfw_420 = float(ro_disk["hfw"]) * (float(ro_disk["mag"]) / 420.0)
                vfw_420 = hfw_420 * 0.75
                grid_pts = [
                    (disk_x - 0.31 * hfw_420, disk_y - 0.31 * vfw_420),
                    (disk_x + 0.31 * hfw_420, disk_y - 0.31 * vfw_420),
                    (disk_x - 0.31 * hfw_420, disk_y + 0.31 * vfw_420),
                    (disk_x + 0.31 * hfw_420, disk_y + 0.31 * vfw_420),
                ]
                grid_dwell = 6e-7 if patch_mode == "etched" else 8e-7
                grid_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
                for gx, gy in grid_pts:
                    if env.budget_exhausted():
                        break
                    im_m, ro_m = env.acquire_hq(res="1024x768", dwell=grid_dwell, mag=420.0, stageX=gx, stageY=gy)
                    grid_frames.append((im_m, ro_m))
                if grid_frames:
                    m_cells: list[np.ndarray] = []
                    for m_i, (im_g, _) in enumerate(grid_frames):
                        cell_g = cv2.resize(_to_u8(im_g), (512, 384), interpolation=cv2.INTER_AREA)
                        cell_rgb = cv2.cvtColor(cell_g, cv2.COLOR_GRAY2RGB)
                        cv2.putText(cell_rgb, f"M{m_i}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                        m_cells.append(cell_rgb)
                    while len(m_cells) < 4:
                        m_cells.append(np.zeros((384, 512, 3), dtype=np.uint8))
                    m_sheet = np.vstack([np.hstack(m_cells[:2]), np.hstack(m_cells[2:4])])
                    deferred_imgs.append((out_dir / "metalens_grid.png", cv2.cvtColor(m_sheet, cv2.COLOR_RGB2BGR)))

                ug = np.arange(1024, dtype=np.float32)[None, :] - 512.0
                vg = np.arange(768, dtype=np.float32)[:, None] - 384.0
                cands_g: list[tuple[DefectDetection, dict[str, Any], float]] = []
                for im_m, ro_m in grid_frames:
                    st_m = ro_m.get("stage", {})
                    mx_c = float(st_m.get("x", 0.0))
                    my_c = float(st_m.get("y", 0.0))
                    px_m = float(ro_m["pixel"])
                    sx_map = mx_c - ug * px_m
                    sy_map = my_c - vg * px_m
                    tile_disk_mask = ((sx_map - disk_x) ** 2 + (sy_map - disk_y) ** 2) <= (0.92 * disk_r_m) ** 2
                    det_m = detect_metalens_patch(im_m, px_m, mode=patch_mode, disk_mask=tile_disk_mask)
                    if det_m.found:
                        sc_m = float(det_m.diagnostics.get("rect", 0.8)) * float(det_m.confidence)
                        cands_g.append((det_m, ro_m, sc_m))
                if det_ov.found:
                    ov_sx, ov_sy = _cand_xy_m(ro_disk, det_ov.u_px, det_ov.v_px)
                    if all(math.hypot(ov_sx - _cand_xy_m(rc, dc.u_px, dc.v_px)[0], ov_sy - _cand_xy_m(rc, dc.u_px, dc.v_px)[1]) >= 25e-6 for dc, rc, _ in cands_g):
                        cands_g.append((det_ov, ro_disk, 0.75 * ov_rect * float(det_ov.confidence)))
                cands_g.sort(key=lambda item: item[2], reverse=True)
                return cands_g

            m_cands = [(det_ov, ro_disk, ov_rect * float(det_ov.confidence))] if ov_clean else _run_420_grid()

            def _inspect_metalens_cands(cands_in: list[tuple[DefectDetection, dict[str, Any], float]]) -> tuple[FrameObservation | None, float]:
                b_obs: FrameObservation | None = None
                b_rank = -1.0
                for det_c, ro_c, _ in cands_in[:2]:
                    if env.budget_exhausted():
                        break
                    hq_mag = max(
                        1200.0,
                        min(
                            1800.0 if patch_mode == "etched" else 2200.0,
                            1500.0
                            if not det_c.found
                            else (0.30 * 1024.0 * float(ro_c["pixel"]) * float(ro_c["mag"])) / max(det_c.equiv_diameter_m, 4e-6),
                        ),
                    )
                    hq_dwell = 8e-7 if patch_mode == "etched" else 1.2e-6
                    center_pixel(env, det_c.u_px, det_c.v_px, ro=ro_c, mag=hq_mag, res="1024x768", dwell=hq_dwell)
                    if not env.budget_exhausted():
                        wd_cur = float((ro_c.get("stage") or {}).get("wd", 0.01))
                        if patch_mode == "unetched":
                            self.aligner.fast_focus_stig_from_prior(
                                env,
                                coarse_mag=hq_mag,
                                fine_mag=hq_mag,
                                dwell=5e-7,
                                prior_df=-8.5e-5,
                                metric="fft_geo4",
                                fine_stig=False,
                                reuse_stig=False,
                                reduced_rsize=50,
                            )
                        else:
                            self.aligner.coarse_focus_around_wd(
                                env,
                                offsets=(-2.5e-5, 0.0, 2.5e-5),
                                dwell=6e-7,
                                metric="fft_tot",
                                center_focus=wd_cur - 8.5e-5,
                                expand_steps=0,
                            )
                    im_1, ro_1 = env.acquire_hq(res="1024x768", dwell=hq_dwell)
                    det_1 = detect_metalens_patch(im_1, float(ro_1["pixel"]), mode=patch_mode)
                    obs_cand = _make_obs(det_1, im_1, ro_1, env)
                    if det_1.found and math.hypot(det_1.u_px - 512.0, det_1.v_px - 384.0) > 12.0 and not env.budget_exhausted():
                        center_pixel(env, det_1.u_px, det_1.v_px, ro=ro_1)
                        im_2, ro_2 = env.acquire_hq(res="1024x768", dwell=hq_dwell)
                        det_2 = detect_metalens_patch(im_2, float(ro_2["pixel"]), mode=patch_mode)
                        if det_2.found:
                            obs_cand = _make_obs(det_2, im_2, ro_2, env)
                    det_cur = obs_cand.det
                    approved = False
                    should_break = False
                    if self._should_vlm_verify(det_cur.found, det_cur.confidence, n_cands=len(cands_in)):
                        ver = self.vlm.verify_result(
                            det_cur.annotated_rgb,
                            spec,
                            {"u_px": det_cur.u_px, "v_px": det_cur.v_px, "confidence": det_cur.confidence},
                        )
                        det_cur.diagnostics["vlm_verification"] = ver.model_dump()
                        if ver.approved:
                            approved = True
                            should_break = True
                    elif det_cur.found:
                        should_break = True
                        if self.config.llm_backend != "rule":
                            det_cur.diagnostics["vlm_skipped_high_conf"] = True
                    cand_rank = (2.0 if approved else 0.0) + (det_cur.confidence if det_cur.found else 0.0)
                    if cand_rank > b_rank:
                        b_obs = obs_cand
                        b_rank = cand_rank
                    if should_break:
                        break
                return b_obs, b_rank

            best_obs_m, best_rank = _inspect_metalens_cands(m_cands)
            if ov_clean and (best_obs_m is None or not best_obs_m.det.found) and not env.budget_exhausted():
                grid_cands = _run_420_grid()
                if grid_cands:
                    best_obs_m, best_rank = _inspect_metalens_cands(grid_cands)

            if best_obs_m is not None:
                winning_obs = best_obs_m
                det, img_hq, ro_hq = best_obs_m.det, best_obs_m.img, best_obs_m.ro
                best_focus = best_obs_m.focus_m
            else:
                det, img_hq, ro_hq = det_ov, img_disk, ro_disk
                winning_obs = _make_obs(det, img_hq, ro_hq, env)
        elif is_cone_angle:
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            m_h = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:µm|um)\s*tall", spec.raw_brief, re.I)
            pillar_h_m = float(m_h.group(1)) * 1e-6 if m_h else 0.6e-6

            img_c_ov, ro_c_ov = env.acquire_hq(res="1024x768", dwell=8e-7, mag=140.0, stageX=0.0, stageY=0.0)
            tx_c, ty_c, box_c = find_metalens_test_area(img_c_ov)
            ov_c_vis = cv2.cvtColor(_to_u8(img_c_ov), cv2.COLOR_GRAY2RGB)
            cv2.rectangle(ov_c_vis, (box_c[0], box_c[1]), (box_c[2], box_c[3]), (0, 255, 0), 2)
            deferred_imgs.append((out_dir / "cone_ov140.png", cv2.cvtColor(ov_c_vis, cv2.COLOR_RGB2BGR)))

            block_w_m = max(0.0, float(box_c[2] - box_c[0]) * float(ro_c_ov["pixel"]))
            shift_x = min(10e-6, 0.20 * block_w_m) if block_w_m >= 30e-6 else 8e-6
            center_pixel(env, tx_c, ty_c, ro=ro_c_ov, mag=2000.0)
            img_c_mid, ro_c_mid = env.acquire_fast(res="512x384", dwell=6e-7)
            deferred_imgs.append((out_dir / "cone_mid2000.png", _to_u8(img_c_mid)))
            u8_cm = _to_u8(img_c_mid)
            bl_cm = cv2.GaussianBlur(u8_cm.astype(np.float32), (11, 11), 3.0)
            med_cm = float(np.percentile(bl_cm, 20.0))
            hi_cm = float(np.percentile(bl_cm, 95.0))
            arr_mask = bl_cm > med_cm + 0.30 * max(hi_cm - med_cm, 1.0)
            frac_cm = float(np.mean(arr_mask))
            if 0.08 < frac_cm < 0.85:
                ys_cm, xs_cm = np.where(arr_mask)
                center_pixel(env, float(np.mean(xs_cm)), float(np.mean(ys_cm)), ro=ro_c_mid, mag=8000.0)
            cur_sx = float(env._last_controls.get("stageX", ro_c_mid.get("stage", {}).get("x", 0.0)))
            cur_sy = float(env._last_controls.get("stageY", ro_c_mid.get("stage", {}).get("y", 0.0)))
            env.set(mag=8000.0, stageX=cur_sx - shift_x)
            if not env.budget_exhausted():
                self.aligner.fast_focus_stig_from_prior(
                    env,
                    coarse_mag=8000.0,
                    fine_mag=20000.0,
                    dwell=6e-7,
                    prior_df=-8.2e-5,
                    fine_stig=True,
                    recovery_thresh=3.0,
                )
            # Step onto fresh unirradiated pillars with unclipped contrast/brightness in ONE acquire call
            if not env.budget_exhausted():
                img_hq, ro_hq = env.acquire_hq(
                    res="1024x768",
                    dwell=1.5e-6,
                    stageX=cur_sx + shift_x,
                    contrast=14.0,
                    brightness=-5.0,
                )
            else:
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            shift_y = min(12e-6, 0.20 * block_w_m) if block_w_m >= 30e-6 else 10e-6
            if float(np.mean(img_hq == 0)) > 0.03 and not env.budget_exhausted():
                img_hq, ro_hq = env.acquire_hq(
                    res="1024x768",
                    dwell=1.5e-6,
                    stageY=cur_sy + shift_y,
                    hv=1000,
                    contrast=14.0,
                    brightness=-5.0,
                )
            hq_geo4 = fft_sharpness(cv2.resize(img_hq, (512, 384), interpolation=cv2.INTER_AREA), mode="geo4")
            if hq_geo4 < 2.0 and env.remaining_actions() >= 35 and not env.budget_exhausted():
                self.aligner.fast_focus_stig_from_prior(
                    env,
                    coarse_mag=8000.0,
                    fine_mag=20000.0,
                    dwell=1.2e-6,
                    prior_df=-8.2e-5,
                    fine_stig=True,
                    reuse_stig=False,
                    recovery_thresh=0.0,
                )
                img_hq, ro_hq = env.acquire_hq(
                    res="1024x768",
                    dwell=1.5e-6,
                    stageY=cur_sy + shift_y,
                    contrast=14.0,
                    brightness=-5.0,
                )
            det = measure_pillar_cone_angle_rad(img_hq, float(ro_hq["pixel"]), pillar_height_m=pillar_h_m)
            if int(det.diagnostics.get("folds", 0)) < 16 and not env.budget_exhausted():
                img_fb, ro_fb = env.acquire_hq(
                    res="1024x768",
                    dwell=1.5e-6,
                    stageX=cur_sx,
                    stageY=cur_sy + shift_y,
                    contrast=14.0,
                    brightness=-5.0,
                )
                det_fb = measure_pillar_cone_angle_rad(img_fb, float(ro_fb["pixel"]), pillar_height_m=pillar_h_m)
                if int(det_fb.diagnostics.get("folds", 0)) > int(det.diagnostics.get("folds", 0)):
                    img_hq, ro_hq, det = img_fb, ro_fb, det_fb
            winning_obs = _make_obs(det, img_hq, ro_hq, env)
        elif is_track_defect:
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            is_m4 = "track-crack" in cid_low or "m4" in brief_low
            layer = "M4" if is_m4 else "M3"
            trk_mode = "m4_crack" if is_m4 else "m3_short"

            im100, ro100 = env.acquire_hq(res="1024x768", dwell=6e-7, mag=100.0, stageX=0.0, stageY=0.0)
            wx0, wy0, wbx, wby = find_asic_stepped_window(im100)
            ov100_vis = cv2.cvtColor(_to_u8(im100), cv2.COLOR_GRAY2RGB)
            cv2.rectangle(ov100_vis, (wx0, wy0), (wx0 + wbx, wy0 + wby), (0, 255, 0), 2)
            deferred_imgs.append((out_dir / "stepped_ov100.png", cv2.cvtColor(ov100_vis, cv2.COLOR_RGB2BGR)))
            px100 = float(ro100["pixel"])
            st100 = ro100.get("stage", {})
            dx_w, dy_w = pixel_to_stage_delta(wx0 + 0.5 * wbx - 512.0, wy0 + 0.5 * wby - 384.0, px100)
            win_x = float(st100.get("x", 0.0)) + dx_w
            win_y = float(st100.get("y", 0.0)) + dy_w

            im250, ro250 = env.acquire_hq(res="1024x768", dwell=8e-7, mag=250.0, stageX=win_x, stageY=win_y)
            (lx0, ly0, lx1, ly1), mf_score, mf_margin = locate_asic_layer_band_with_margin(im250, target_layer=layer)
            ov_vis = cv2.cvtColor(_to_u8(im250), cv2.COLOR_GRAY2RGB)
            cv2.rectangle(ov_vis, (lx0, ly0), (lx1, ly1), (0, 255, 0), 2)
            deferred_imgs.append((out_dir / "overview_sheet.png", cv2.cvtColor(ov_vis, cv2.COLOR_RGB2BGR)))

            px250 = float(ro250["pixel"])
            st250 = ro250.get("stage", {})
            band_cx = 0.5 * (lx0 + lx1)
            dx_b, dy_top = pixel_to_stage_delta(band_cx - 512.0, float(ly0) - 384.0, px250)
            _, dy_bot = pixel_to_stage_delta(band_cx - 512.0, float(ly1) - 384.0, px250)
            band_x = float(st250.get("x", 0.0)) + dx_b
            band_y_top = float(st250.get("y", 0.0)) + dy_top
            band_y_bot = float(st250.get("y", 0.0)) + dy_bot
            if ly0 <= 12 or ly1 >= im250.shape[0] - 12:
                _, dy100_top = pixel_to_stage_delta(wx0 + 0.5 * wbx - 512.0, float(wy0) - 384.0, px100)
                _, dy100_bot = pixel_to_stage_delta(wx0 + 0.5 * wbx - 512.0, float(wy0 + wby) - 384.0, px100)
                band_y_top = float(st100.get("y", 0.0)) + dy100_top
                band_y_bot = float(st100.get("y", 0.0)) + dy100_bot
            y_min, y_max = min(band_y_top, band_y_bot), max(band_y_top, band_y_bot)

            strip_mag = 2500.0 if is_m4 else 2000.0
            vfw_strip = float(ro250["hfw"]) * (float(ro250["mag"]) / strip_mag) * 0.75
            step_y = max(25e-6, 0.78 * vfw_strip)
            n_steps = max(4, min(16, int(math.ceil((y_max - y_min) / step_y)) + 1))
            ys = np.linspace(y_min + 12e-6, max(y_min + 14e-6, y_max - 12e-6), n_steps) if y_max - y_min > 32e-6 else np.linspace(y_min, y_max, 4)

            aligned_on_target = False
            wd_trk = float(st250.get("wd", 0.01))
            if is_m4:
                m3_x0, _, m3_x1, _ = locate_asic_layer_band(im250, target_layer="M3")
                dx_m3, _ = pixel_to_stage_delta(0.5 * (m3_x0 + m3_x1) - 512.0, 0.0, px250)
                m3_x = float(st250.get("x", 0.0)) + dx_m3
                env.set(detector="etd", hv=4000, spot=2, mag=6000.0, stageX=m3_x, stageY=float(ys[len(ys) // 2]))
                f_etd = wd_trk - 8.5e-5
                if not env.budget_exhausted():
                    self.aligner.fast_focus_stig_from_prior(
                        env,
                        coarse_mag=6000.0,
                        fine_mag=12000.0,
                        dwell=1e-6,
                        prior_df=-8.5e-5,
                        fine_stig=True,
                        recovery_thresh=1.2,
                    )
                    aligned_on_target = True
                    f_etd = float(env._last_controls.get("focus", f_etd))
                env.set(detector="bse", hv=20000, spot=2, mag=6000.0, stageX=band_x, stageY=float(ys[len(ys) // 2]))
                if not env.budget_exhausted():
                    self.aligner.auto_brightness_contrast(env, max_iters=1)
                if not env.budget_exhausted():
                    f_m4_center = f_etd + 8.0e-6 if abs(f_etd - (wd_trk - 8.5e-5)) <= 3.5e-5 else (wd_trk - 8.5e-5)
                    self.aligner.coarse_focus_around_wd(
                        env,
                        offsets=(-2.0e-5, -1.0e-5, 0.0, 1.0e-5, 2.0e-5),
                        dwell=1e-6,
                        metric="fft_tot",
                        center_focus=f_m4_center,
                        expand_steps=2,
                    )
                env.set(mag=strip_mag)
            else:
                env.set(mag=strip_mag, stageX=band_x, stageY=float(ys[len(ys) // 2]))
                if not env.budget_exhausted():
                    self.aligner.coarse_focus_around_wd(
                        env,
                        offsets=(-4.0e-5, 0.0, 4.0e-5),
                        dwell=8e-7,
                        metric="fft_geo4",
                        center_focus=wd_trk - 8.5e-5,
                    )

            strip_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
            trk_hits: list[tuple[DefectDetection, dict[str, Any], float, np.ndarray]] = []
            strip_scores: list[dict[str, Any]] = []
            for idx_s, y_val in enumerate(ys):
                if env.budget_exhausted() or env.remaining_actions() <= 14:
                    break
                im_s, ro_s = env.acquire_hq(res="1024x768", dwell=8e-7, mag=strip_mag, stageX=band_x, stageY=float(y_val))
                strip_frames.append((im_s, ro_s))
                det_s = detect_asic_track_defect(im_s, float(ro_s["pixel"]), mode=trk_mode)
                sc_s = float(det_s.diagnostics.get("score", 1.0)) if det_s.found else 0.0
                strip_scores.append({
                    "tile_idx": idx_s,
                    "stage_y_um": round(float(y_val) * 1e6, 2),
                    "found": bool(det_s.found),
                    "u_px": round(float(det_s.u_px), 1),
                    "v_px": round(float(det_s.v_px), 1),
                    "score": round(sc_s, 4),
                    "mf_score": round(mf_score, 2),
                    "mf_margin": round(mf_margin, 2),
                })
                if det_s.found:
                    trk_hits.append((det_s, ro_s, sc_s, im_s))
                    in_interior = 80.0 <= float(det_s.u_px) <= 944.0 and 80.0 <= float(det_s.v_px) <= 688.0
                    if in_interior and (((not is_m4) and sc_s >= 25.0) or (is_m4 and sc_s >= 90.0)):
                        break
            deferred_jsons.append((out_dir / "strip_scores.json", json.dumps(strip_scores, indent=2)))
            if trk_hits:
                trk_hits.sort(key=lambda item: item[2], reverse=True)
                deferred_imgs.append((out_dir / "top_strip_hit.png", _to_u8(trk_hits[0][3])))

            if strip_frames:
                cols_g = min(4, len(strip_frames))
                rows_g = math.ceil(len(strip_frames) / cols_g)
                g_rows: list[np.ndarray] = []
                for r_i in range(rows_g):
                    r_cells: list[np.ndarray] = []
                    for c_i in range(cols_g):
                        p_i = r_i * cols_g + c_i
                        if p_i < len(strip_frames):
                            sg_img = cv2.resize(_to_u8(strip_frames[p_i][0]), (320, 240), interpolation=cv2.INTER_AREA)
                            sg_rgb = cv2.cvtColor(sg_img, cv2.COLOR_GRAY2RGB)
                            cv2.putText(sg_rgb, f"S{p_i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
                        else:
                            sg_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
                        r_cells.append(sg_rgb)
                    g_rows.append(np.hstack(r_cells))
                deferred_imgs.append((out_dir / "asic_strip_gallery.png", cv2.cvtColor(np.vstack(g_rows), cv2.COLOR_RGB2BGR)))

            used_dino_fb = False
            if not trk_hits and strip_frames and self.config.use_dinov2:
                used_dino_fb = True
                wire_tiles = []
                for im_s, ro_s in strip_frames:
                    u8_s = _to_u8(im_s).astype(np.float32) / 255.0
                    fb_s = cv2.GaussianBlur(u8_s, (7, 7), 1.6)
                    if is_m4:
                        gx_s = np.abs(cv2.Sobel(fb_s, cv2.CV_32F, 1, 0, ksize=3))
                        cg = cv2.GaussianBlur(np.mean(gx_s[40:728, :], axis=0).reshape(1, -1), (101, 1), 25.0).ravel()
                        c_runs = _true_runs_1d(cg > max(0.04, 0.45 * float(np.percentile(cg, 95))))
                        if c_runs:
                            cx0, cx1 = max(c_runs, key=lambda r: r[1] - r[0])
                            ix0_d, ix1_d = max(20, cx0 + 18), min(1004, cx1 - 18)
                        else:
                            ix0_d, ix1_d = 160, 864
                        rs = cv2.GaussianBlur(np.std(fb_s[:, ix0_d:ix1_d], axis=1).reshape(1, -1), (31, 1), 6.0).ravel()
                        r_runs = _true_runs_1d(rs > max(0.04, 0.50 * float(np.percentile(rs, 90))))
                        if r_runs:
                            ry0_d, ry1_d = max(r_runs, key=lambda r: r[1] - r[0])
                            iy0_d, iy1_d = max(24, ry0_d + 40), min(744, ry1_d - 40)
                        else:
                            iy0_d, iy1_d = 48, 720
                    else:
                        ix0_d, ix1_d, iy0_d, iy1_d = 200, 824, 48, 720
                    if iy1_d - iy0_d >= 120 and ix1_d - ix0_d >= 80:
                        wire_tiles.append((im_s, ro_s, ix0_d, ix1_d, iy0_d, iy1_d))
                if wire_tiles:
                    dino_fb = _ensure_dino()
                    dino_fb.fit_reference_tiles([it[0] for it in wire_tiles], outlier_trim_frac=0.10)
                    for im_s, ro_s, ix0_d, ix1_d, iy0_d, iy1_d in wire_tiles:
                        dr_s = dino_fb.score(im_s)
                        hm_s = np.zeros_like(dr_s.heatmap)
                        hm_s[iy0_d:iy1_d, ix0_d:ix1_d] = dr_s.heatmap[iy0_d:iy1_d, ix0_d:ix1_d]
                        py_s, px_s = np.unravel_index(int(np.argmax(hm_s)), hm_s.shape)
                        pk_s = float(hm_s[py_s, px_s])
                        d_fb = DefectDetection(True, float(px_s), float(py_s), (max(0, int(px_s) - 24), max(0, int(py_s) - 24), min(1024, int(px_s) + 24), min(768, int(py_s) + 24)), 0.5, annotated_rgb=cv2.cvtColor(_to_u8(im_s), cv2.COLOR_GRAY2RGB))
                        trk_hits.append((d_fb, ro_s, pk_s, im_s))
                    if trk_hits:
                        trk_hits.sort(key=lambda item: item[2], reverse=True)
                        deferred_imgs.append((out_dir / "top_strip_hit.png", _to_u8(trk_hits[0][3])))

            trk_hits.sort(key=lambda item: item[2], reverse=True)
            best_obs_t: FrameObservation | None = None
            best_rank = -1.0

            max_cands = 3 if used_dino_fb else 2
            for det_c, ro_c, _sc_hit, _ in trk_hits[:max_cands]:
                if env.budget_exhausted():
                    break
                center_pixel(env, det_c.u_px, det_c.v_px, ro=ro_c, mag=4500.0, res="1024x768", dwell=1.2e-6)
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                det_hq = detect_asic_track_defect(img_hq, float(ro_hq["pixel"]), mode=trk_mode)
                obs_cand = _make_obs(det_hq, img_hq, ro_hq, env)
                if det_hq.found and not env.budget_exhausted():
                    center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_hq)
                    if not aligned_on_target:
                        self.aligner.fast_focus_stig_from_prior(
                            env,
                            coarse_mag=6000.0,
                            fine_mag=12000.0,
                            dwell=1e-6,
                            prior_df=-8.5e-5,
                            fine_stig=True,
                            reuse_stig=True,
                            recovery_thresh=(0.75 if is_m4 else 0.0),
                        )
                        aligned_on_target = True
                    final_mag = 6500.0 if 0.0 < det_hq.equiv_diameter_m < 0.55e-6 else 4500.0
                    acq_kw_trk: dict[str, Any] = {"res": "1024x768", "dwell": 1.2e-6}
                    if float(env._last_controls.get("mag", 0.0)) != final_mag:
                        acq_kw_trk["mag"] = final_mag
                    if is_m4 and not env.budget_exhausted():
                        if "mag" in acq_kw_trk:
                            env.set(mag=acq_kw_trk.pop("mag"))
                        cur_f_m4 = float(env._last_controls.get("focus", ro_hq.get("stage", {}).get("wd", 0.01)))
                        self.aligner.coarse_focus_around_wd(
                            env,
                            offsets=(-8.0e-6, 0.0, 8.0e-6),
                            dwell=1e-6,
                            metric="fft_tot",
                            center_focus=cur_f_m4,
                            expand_steps=2,
                        )
                    img_c1, ro_c1 = env.acquire_hq(**acq_kw_trk)
                    det_centered = detect_asic_track_defect(img_c1, float(ro_c1["pixel"]), mode=trk_mode)
                    if det_centered.found:
                        obs_cand = _make_obs(det_centered, img_c1, ro_c1, env)
                        if math.hypot(det_centered.u_px - 512.0, det_centered.v_px - 384.0) > 12.0 and not env.budget_exhausted():
                            center_pixel(env, det_centered.u_px, det_centered.v_px, ro=ro_c1, res="1024x768", dwell=1.2e-6)
                            img_c2, ro_c2 = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                            det_final = detect_asic_track_defect(img_c2, float(ro_c2["pixel"]), mode=trk_mode)
                            if det_final.found:
                                obs_cand = _make_obs(det_final, img_c2, ro_c2, env)
                    else:
                        # Preserve the sharp post-focus frame & coordinates even if the second detector pass misses
                        px_c1 = max(float(ro_c1.get("pixel", 1e-7)), 1e-12)
                        du_fb = (float((ro_c1.get("stage") or {}).get("x", 0.0)) - obs_cand.stage_xy_m[0]) / px_c1
                        dv_fb = (float((ro_c1.get("stage") or {}).get("y", 0.0)) - obs_cand.stage_xy_m[1]) / px_c1
                        u_fb = float(np.clip(512.0 + du_fb, 0.0, 1023.0))
                        v_fb = float(np.clip(384.0 + dv_fb, 0.0, 767.0))
                        vis_fb = cv2.cvtColor(_to_u8(img_c1), cv2.COLOR_GRAY2RGB)
                        cv2.drawMarker(vis_fb, (int(round(u_fb)), int(round(v_fb))), (255, 165, 0), cv2.MARKER_CROSS, 20, 2)
                        det_fb = DefectDetection(
                            found=True,
                            u_px=u_fb,
                            v_px=v_fb,
                            bbox=(max(0, int(round(u_fb)) - 20), max(0, int(round(v_fb)) - 20), min(1024, int(round(u_fb)) + 20), min(768, int(round(v_fb)) + 20)),
                            confidence=min(0.60, 0.75 * float(det_hq.confidence)),
                            equiv_diameter_m=det_hq.equiv_diameter_m,
                            length_m=det_hq.length_m,
                            annotated_rgb=vis_fb,
                            diagnostics={**det_hq.diagnostics, "sharp_fallback": True},
                        )
                        obs_cand = FrameObservation(
                            det=det_fb,
                            img=img_c1,
                            ro=ro_c1,
                            stage_xy_m=obs_cand.stage_xy_m,
                            focus_m=float((ro_c1.get("stage") or {}).get("wd", 0.01)),
                            mag=float(ro_c1.get("mag", final_mag)),
                        )
                else:
                    if not det_hq.found:
                        cv2.drawMarker(det_hq.annotated_rgb, (512, 384), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

                det_cur = obs_cand.det
                approved = False
                should_break = False
                m4_low_score = is_m4 and float(det_cur.diagnostics.get("score", 0.0)) < 60.0
                if self._should_vlm_verify(det_cur.found, det_cur.confidence, n_cands=len(trk_hits), used_fallback=(used_dino_fb or m4_low_score)):
                    ver = self.vlm.verify_result(
                        det_cur.annotated_rgb,
                        spec,
                        {"u_px": det_cur.u_px, "v_px": det_cur.v_px, "confidence": det_cur.confidence},
                    )
                    det_cur.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det_cur.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det_cur.diagnostics["vlm_skipped_high_conf"] = True
                cand_rank = (2.0 if approved else 0.0) + (det_cur.confidence if det_cur.found else 0.0)
                if cand_rank > best_rank:
                    best_obs_t = obs_cand
                    best_rank = cand_rank
                if should_break:
                    break
            if best_obs_t is not None:
                winning_obs = best_obs_t
                det, img_hq, ro_hq = best_obs_t.det, best_obs_t.img, best_obs_t.ro
                best_focus = best_obs_t.focus_m
            else:
                det = DefectDetection(False, 512.0, 384.0, (0, 0, 1024, 768), 0.1, annotated_rgb=ov_vis)
                img_hq, ro_hq = im250, ro250
                winning_obs = _make_obs(det, img_hq, ro_hq, env)
        elif is_gap_particle:
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            im220, ro220 = env.acquire_hq(res="1024x768", dwell=6e-7, mag=220.0, stageX=0.0, stageY=0.0)
            banks, banks_ok = find_mems_comb_banks_checked(im220)
            ov220_vis = cv2.cvtColor(_to_u8(im220), cv2.COLOR_GRAY2RGB)
            for bx0, by0, bx1, by1 in banks:
                cv2.rectangle(ov220_vis, (bx0, by0), (bx1, by1), (0, 255, 0), 2)
            deferred_imgs.append((out_dir / "overview_sheet.png", cv2.cvtColor(ov220_vis, cv2.COLOR_RGB2BGR)))

            px220 = float(ro220["pixel"])
            st220 = ro220.get("stage", {})
            stx0, sty0 = float(st220.get("x", 0.0)), float(st220.get("y", 0.0))
            scan_mag = 1400.0
            vfw_scan = float(ro220["hfw"]) * (float(ro220["mag"]) / scan_mag) * 0.75
            comb_tiles: list[tuple[float, float]] = []
            for bx0, by0, bx1, by1 in banks:
                dx_b, dy_top = pixel_to_stage_delta(0.5 * (bx0 + bx1) - 512.0, float(by0) - 384.0, px220)
                _, dy_bot = pixel_to_stage_delta(0.5 * (bx0 + bx1) - 512.0, float(by1) - 384.0, px220)
                bx_m = stx0 + dx_b
                y_a, y_b = min(sty0 + dy_top, sty0 + dy_bot), max(sty0 + dy_top, sty0 + dy_bot)
                span_y = max(1e-5, y_b - y_a)
                n_per_bank = max(4, min(6, int(math.ceil(span_y / max(0.80 * vfw_scan, 35e-6)))))
                margin_y = min(15e-6, 0.15 * span_y)
                for yv in np.linspace(y_a + margin_y, y_b - margin_y, n_per_bank):
                    comb_tiles.append((bx_m, float(yv)))

            if banks and not env.optical_cal.get("stig_verified") and not env.budget_exhausted():
                # Calibrate coarse focus + stigmation on comb bank edge (2D features) before scanning 1400x tiles
                bx0_e, by0_e, _, by1_e = banks[0]
                dx_edge, dy_edge = pixel_to_stage_delta(float(bx0_e) - 512.0, 0.5 * float(by0_e + by1_e) - 384.0, px220)
                env.set(mag=4000.0, stageX=stx0 + dx_edge, stageY=sty0 + dy_edge)
                self.aligner.fast_focus_stig_from_prior(
                    env,
                    coarse_mag=4000.0,
                    fine_mag=4000.0,
                    dwell=8e-7,
                    prior_df=-8.0e-5,
                    fine_stig=False,
                    reuse_stig=False,
                )
                env.set(mag=scan_mag)

            comb_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
            gap_hits: list[tuple[DefectDetection, dict[str, Any], float, np.ndarray]] = []
            comb_scores: list[dict[str, Any]] = []
            for idx_c, (cx_m, cy_m) in enumerate(comb_tiles):
                if env.budget_exhausted() or env.remaining_actions() <= 20:
                    break
                im_c, ro_c = env.acquire_hq(res="1024x768", dwell=8e-7, mag=scan_mag, stageX=cx_m, stageY=cy_m)
                comb_frames.append((im_c, ro_c))
                det_c = detect_mems_gap_particle(im_c, float(ro_c["pixel"]))
                sc_c = float(det_c.diagnostics.get("score", 1.0)) if det_c.found else 0.0
                comb_scores.append({
                    "tile_idx": idx_c,
                    "stage_x_um": round(cx_m * 1e6, 2),
                    "stage_y_um": round(cy_m * 1e6, 2),
                    "found": bool(det_c.found),
                    "u_px": round(float(det_c.u_px), 1),
                    "v_px": round(float(det_c.v_px), 1),
                    "score": round(sc_c, 4),
                    "banks_ok": banks_ok,
                    "eq_d_um": round(float(det_c.diagnostics.get("eq_d_um", 0.0)), 3) if det_c.found else 0.0,
                })
                if det_c.found:
                    gap_hits.append((det_c, ro_c, sc_c, im_c))
                    if sc_c >= 3.0:
                        break
            deferred_jsons.append((out_dir / "comb_scores.json", json.dumps(comb_scores, indent=2)))
            if gap_hits:
                gap_hits.sort(key=lambda item: item[2], reverse=True)
                deferred_imgs.append((out_dir / "top_comb_hit.png", _to_u8(gap_hits[0][3])))

            if comb_frames:
                cols_g = min(4, len(comb_frames))
                rows_g = math.ceil(len(comb_frames) / cols_g)
                g_rows: list[np.ndarray] = []
                for r_i in range(rows_g):
                    r_cells: list[np.ndarray] = []
                    for c_i in range(cols_g):
                        p_i = r_i * cols_g + c_i
                        if p_i < len(comb_frames):
                            cg_img = cv2.resize(_to_u8(comb_frames[p_i][0]), (320, 240), interpolation=cv2.INTER_AREA)
                            cg_rgb = cv2.cvtColor(cg_img, cv2.COLOR_GRAY2RGB)
                            cv2.putText(cg_rgb, f"C{p_i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
                        else:
                            cg_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
                        r_cells.append(cg_rgb)
                    g_rows.append(np.hstack(r_cells))
                deferred_imgs.append((out_dir / "mems_comb_gallery.png", cv2.cvtColor(np.vstack(g_rows), cv2.COLOR_RGB2BGR)))

            if not gap_hits and comb_frames:
                for im_c, ro_c in comb_frames:
                    det_r = detect_mems_gap_particle(im_c, float(ro_c["pixel"]), relaxed=True)
                    if det_r.found:
                        gap_hits.append((det_r, ro_c, float(det_r.diagnostics.get("score", 1.0)), im_c))

            used_gap_dino_fb = False
            if not gap_hits and comb_frames and self.config.use_dinov2:
                used_gap_dino_fb = True
                for idx_dump, (im_c, _) in enumerate(comb_frames):
                    deferred_imgs.append((out_dir / f"comb_tile_{idx_dump}.png", _to_u8(im_c)))
                comb_only = [
                    (im_c, ro_c)
                    for im_c, ro_c in comb_frames
                    if float(np.mean(np.abs(cv2.Sobel(_to_u8(im_c).astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))))
                    >= 1.15 * max(float(np.mean(np.abs(cv2.Sobel(_to_u8(im_c).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)))), 1.0)
                ]
                active_fb = comb_only if comb_only else comb_frames
                dino_gap = _ensure_dino()
                dino_gap.fit_reference_tiles([im for im, _ in active_fb], outlier_trim_frac=0.10)
                for im_c, ro_c in active_fb:
                    dr_c = dino_gap.score(im_c)
                    u8_c = _to_u8(im_c)
                    _, bw_c = cv2.threshold(u8_c, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    n_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(bw_c)
                    struct_c = np.zeros(u8_c.shape, dtype=bool)
                    px_c = max(float(ro_c["pixel"]), 1e-12)
                    for lbl_k in range(1, n_s):
                        xk, yk, bxk, byk, _ak = [int(v) for v in st_s[lbl_k]]
                        if xk <= 1 or yk <= 1 or xk + bxk >= 1023 or yk + byk >= 767 or max(bxk, byk) >= max(30, int(round(3.0e-6 / px_c))):
                            struct_c |= (lbl_s == lbl_k)
                    hm_c = np.where(~struct_c, dr_c.heatmap, 0.0)
                    hm_c[:24, :] = 0.0
                    hm_c[-24:, :] = 0.0
                    hm_c[:, :24] = 0.0
                    hm_c[:, -24:] = 0.0
                    py_c, px_g = np.unravel_index(int(np.argmax(hm_c)), hm_c.shape)
                    pk_c = float(hm_c[py_c, px_g])
                    d_fb = DefectDetection(
                        True,
                        float(px_g),
                        float(py_c),
                        (max(0, int(px_g) - 20), max(0, int(py_c) - 20), min(1024, int(px_g) + 20), min(768, int(py_c) + 20)),
                        0.45,
                        annotated_rgb=cv2.cvtColor(u8_c, cv2.COLOR_GRAY2RGB),
                    )
                    gap_hits.append((d_fb, ro_c, pk_c, im_c))

            gap_hits.sort(key=lambda item: item[2], reverse=True)
            best_obs_g: FrameObservation | None = None
            best_rank = -1.0

            for det_c, ro_c, _, _ in gap_hits[:2]:
                if env.budget_exhausted():
                    break
                center_pixel(env, det_c.u_px, det_c.v_px, ro=ro_c, mag=3500.0)
                im_mid, ro_mid = env.acquire_fast(res="512x384", dwell=5e-7)
                deferred_imgs.append((out_dir / "mid_comb_3500.png", _to_u8(im_mid)))
                det_mid = detect_mems_gap_particle(im_mid, float(ro_mid["pixel"]))
                mid_dist_m = math.hypot(det_mid.u_px - 512.0, det_mid.v_px - 384.0) * float(ro_mid["pixel"])
                if det_mid.found and mid_dist_m <= 3.5e-6:
                    center_pixel(env, det_mid.u_px, det_mid.v_px, ro=ro_mid, mag=target_mag)
                else:
                    env.set(mag=target_mag)
                if not env.budget_exhausted():
                    self.aligner.fast_focus_stig_from_prior(
                        env,
                        coarse_mag=5000.0,
                        fine_mag=10000.0,
                        dwell=8e-7,
                        prior_df=-8.0e-5,
                        fine_stig=True,
                        reuse_stig=True,
                    )
                    env.set(mag=target_mag)
                img_g1, ro_g1 = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                det_hq = detect_mems_gap_particle(img_g1, float(ro_g1["pixel"]))
                obs_cand = _make_obs(det_hq, img_g1, ro_g1, env)
                if det_hq.found and not env.budget_exhausted():
                    hq_off_px = math.hypot(det_hq.u_px - 512.0, det_hq.v_px - 384.0)
                    if 12.0 < hq_off_px < 360.0:
                        center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_g1)
                        img_g2, ro_g2 = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                        det_centered = detect_mems_gap_particle(img_g2, float(ro_g2["pixel"]))
                        if det_centered.found:
                            obs_cand = _make_obs(det_centered, img_g2, ro_g2, env)
                else:
                    if not det_hq.found:
                        cv2.drawMarker(det_hq.annotated_rgb, (512, 384), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

                det_cur = obs_cand.det
                approved = False
                should_break = False
                if self._should_vlm_verify(det_cur.found, det_cur.confidence, n_cands=len(gap_hits), used_fallback=used_gap_dino_fb):
                    ver = self.vlm.verify_result(
                        det_cur.annotated_rgb,
                        spec,
                        {"u_px": det_cur.u_px, "v_px": det_cur.v_px, "confidence": det_cur.confidence},
                    )
                    det_cur.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det_cur.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det_cur.diagnostics["vlm_skipped_high_conf"] = True
                cand_rank = (2.0 if approved else 0.0) + (det_cur.confidence if det_cur.found else 0.0)
                if cand_rank > best_rank:
                    best_obs_g = obs_cand
                    best_rank = cand_rank
                if should_break:
                    break
            if best_obs_g is not None:
                winning_obs = best_obs_g
                det, img_hq, ro_hq = best_obs_g.det, best_obs_g.img, best_obs_g.ro
                best_focus = best_obs_g.focus_m
            else:
                det = DefectDetection(False, 512.0, 384.0, (0, 0, 1024, 768), 0.1, annotated_rgb=ov220_vis)
                img_hq, ro_hq = im220, ro220
                winning_obs = _make_obs(det, img_hq, ro_hq, env)
        elif is_large_particle:
            out_dir_lp = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            lp_min_diam = 2.5e-6
            lp_tiles = [(-340e-6, -255e-6), (340e-6, -255e-6), (-340e-6, 255e-6), (340e-6, 255e-6)]
            lp_records: list[tuple[np.ndarray, dict[str, Any]]] = []
            raw_lp_cands: list[tuple[float, float, float, DefectDetection, dict[str, Any]]] = []
            for idx_lp, (tx, ty) in enumerate(lp_tiles):
                if env.budget_exhausted():
                    break
                im_t, ro_t = env.acquire_hq(res="1024x768", dwell=8e-7, mag=140.0, stageX=tx, stageY=ty)
                lp_records.append((im_t, ro_t))
                stage_map.record(ro_t, sharpness=compute_sharpness(im_t))
                det_t = run_defect_detector(spec.task_kind, im_t, float(ro_t["pixel"]), min_diam_m=lp_min_diam)
                deferred_imgs.append((out_dir_lp / f"lp_tile_{idx_lp}.png", det_t.annotated_rgb if det_t.found else _to_u8(im_t)))
                if det_t.found:
                    st_t = ro_t.get("stage", {})
                    dx_m, dy_m = pixel_to_stage_delta(det_t.u_px - 512.0, det_t.v_px - 384.0, float(ro_t["pixel"]))
                    sx_c = float(st_t.get("x", 0.0)) + dx_m
                    sy_c = float(st_t.get("y", 0.0)) + dy_m
                    rank_t = (
                        float(det_t.diagnostics["score"])
                        if "score" in det_t.diagnostics
                        else float(det_t.confidence) * (0.5 + 0.5 * float(det_t.diagnostics.get("aspect", 0.5)))
                    )
                    raw_lp_cands.append((rank_t, sx_c, sy_c, det_t, ro_t))

            used_lp_dino_fb = False
            if not raw_lp_cands and lp_records:
                used_lp_dino_fb = True
                dino = _ensure_dino()
                dino.fit_reference_tiles([im for im, _ in lp_records], outlier_trim_frac=0.10)
                for im_t, ro_t in lp_records:
                    dm = dino.score(im_t)
                    u_d: float | None = None
                    v_d: float | None = None
                    bbox_d = (0, 0, 1024, 768)
                    d_m = 5.0e-6
                    bsc = float(dm.max_score)
                    if dm.boxes and dm.max_score > 0.25:
                        bx0, by0, bx1, by1, box_sc = dm.boxes[0]
                        bsc = float(box_sc)
                        u_d = 0.5 * (bx0 + bx1)
                        v_d = 0.5 * (by0 + by1)
                        bbox_d = (int(bx0), int(by0), int(bx1), int(by1))
                        d_m = math.hypot(bx1 - bx0, by1 - by0) * float(ro_t["pixel"])
                    elif dm.max_score > 0.20:
                        py_d, px_d = np.unravel_index(int(np.argmax(dm.heatmap)), dm.heatmap.shape)
                        u_d = float(px_d)
                        v_d = float(py_d)
                        bbox_d = (max(0, int(px_d - 16)), max(0, int(py_d - 16)), min(1024, int(px_d + 16)), min(768, int(py_d + 16)))
                    if u_d is not None and v_d is not None:
                        vis_d = cv2.cvtColor(_to_u8(im_t), cv2.COLOR_GRAY2RGB)
                        cv2.rectangle(vis_d, (bbox_d[0], bbox_d[1]), (bbox_d[2], bbox_d[3]), (0, 255, 0), 2)
                        cv2.drawMarker(vis_d, (int(round(u_d)), int(round(v_d))), (255, 0, 0), cv2.MARKER_CROSS, 16, 2)
                        det_t = DefectDetection(
                            found=True,
                            u_px=u_d,
                            v_px=v_d,
                            bbox=bbox_d,
                            confidence=min(0.80, bsc),
                            equiv_diameter_m=d_m,
                            annotated_rgb=vis_d,
                        )
                        st_t = ro_t.get("stage", {})
                        dx_m, dy_m = pixel_to_stage_delta(u_d - 512.0, v_d - 384.0, float(ro_t["pixel"]))
                        sx_c = float(st_t.get("x", 0.0)) + dx_m
                        sy_c = float(st_t.get("y", 0.0)) + dy_m
                        raw_lp_cands.append((bsc, sx_c, sy_c, det_t, ro_t))

            raw_lp_cands.sort(key=lambda item: item[0], reverse=True)
            lp_cands: list[tuple[float, float, float, DefectDetection, dict[str, Any]]] = []
            for item in raw_lp_cands:
                if all(math.hypot(item[1] - kept[1], item[2] - kept[2]) >= 20e-6 for kept in lp_cands):
                    lp_cands.append(item)

            best_obs_lp: FrameObservation | None = None
            best_rank = -1.0

            for idx_c, (_, _, _, det_c, ro_c) in enumerate(lp_cands[:4]):
                if env.budget_exhausted():
                    break
                center_pixel(env, det_c.u_px, det_c.v_px, ro=ro_c, mag=800.0, res="512x384", dwell=5e-7)
                im_mid, ro_mid = env.acquire_fast(res="512x384", dwell=5e-7)
                det_mid = run_defect_detector(
                    spec.task_kind, im_mid, float(ro_mid["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                )
                deferred_imgs.append((out_dir_lp / f"lp_mid_{idx_c}.png", _to_u8(im_mid)))
                wd_lp = float((ro_mid.get("stage") or {}).get("wd", 0.01))
                prior_f_lp = wd_lp - 8.2e-5
                if det_mid.found:
                    center_pixel(env, det_mid.u_px, det_mid.v_px, ro=ro_mid, mag=2400.0, focus=prior_f_lp, res="1024x768", dwell=8e-7)
                else:
                    env.set(mag=2400.0, focus=prior_f_lp, res="1024x768", dwell=8e-7)
                img_l1, ro_l1 = env.acquire_hq(res="1024x768", dwell=8e-7)
                det_hq = run_defect_detector(
                    spec.task_kind, img_l1, float(ro_l1["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                )
                obs_cand = _make_obs(det_hq, img_l1, ro_l1, env)
                if det_hq.found and not env.budget_exhausted():
                    center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_l1)
                    self.aligner.fast_focus_stig_from_prior(
                        env,
                        coarse_mag=3000.0,
                        fine_mag=6000.0,
                        dwell=5e-7,
                        prior_df=-8.2e-5,
                        fine_stig=False,
                        reuse_stig=True,
                    )
                    if spec.answer_type == "measure":
                        opt_mag = float(
                            np.clip(
                                round((0.30 * float(ro_l1["hfw"]) * float(ro_l1["mag"])) / max(det_hq.equiv_diameter_m, 2e-6), -2),
                                2000.0,
                                4200.0,
                            )
                        )
                        img_l2, ro_l2 = env.acquire_hq(
                            res="1024x768",
                            dwell=1.0e-6,
                            mag=opt_mag,
                            contrast=22.0,
                            brightness=-2.0,
                        )
                    else:
                        img_l2, ro_l2 = env.acquire_hq(res="1024x768", dwell=8e-7, mag=2400.0)
                    det_centered = run_defect_detector(
                        spec.task_kind, img_l2, float(ro_l2["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                    )
                    if not det_centered.found and spec.answer_type == "measure" and not env.budget_exhausted():
                        img_fb_lp, ro_fb_lp = env.acquire_hq(
                            res="1024x768", dwell=1.0e-6, mag=2400.0, contrast=36.0, brightness=8.0
                        )
                        det_fb_lp = run_defect_detector(
                            spec.task_kind, img_fb_lp, float(ro_fb_lp["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                        )
                        if det_fb_lp.found:
                            img_l2, ro_l2, det_centered = img_fb_lp, ro_fb_lp, det_fb_lp
                    if (
                        spec.answer_type == "measure"
                        and det_centered.found
                        and float(det_centered.diagnostics.get("sat_hi_frac", 0.0)) > 0.0005
                        and not env.budget_exhausted()
                    ):
                        img_uc, ro_uc = env.acquire_hq(
                            res="1024x768",
                            dwell=1.0e-6,
                            contrast=14.0,
                            brightness=-8.0,
                        )
                        det_uc = run_defect_detector(
                            spec.task_kind, img_uc, float(ro_uc["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                        )
                        if det_uc.found and det_uc.equiv_diameter_m > 0.0:
                            img_l2, ro_l2, det_centered = img_uc, ro_uc, det_uc
                    if det_centered.found:
                        obs_cand = _make_obs(det_centered, img_l2, ro_l2, env)

                det_cur = obs_cand.det
                approved = False
                should_break = False
                if self._should_vlm_verify(det_cur.found, det_cur.confidence, n_cands=len(lp_cands), used_fallback=used_lp_dino_fb):
                    ver = self.vlm.verify_result(
                        det_cur.annotated_rgb,
                        spec,
                        {"u_px": det_cur.u_px, "v_px": det_cur.v_px, "confidence": det_cur.confidence},
                    )
                    det_cur.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det_cur.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det_cur.diagnostics["vlm_skipped_high_conf"] = True

                cand_rank = (2.0 if approved else 0.0) + (det_cur.confidence if det_cur.found else 0.0)
                if cand_rank > best_rank:
                    best_obs_lp = obs_cand
                    best_rank = cand_rank
                if should_break:
                    break

            if best_obs_lp is not None:
                winning_obs = best_obs_lp
                det, img_hq, ro_hq = best_obs_lp.det, best_obs_lp.img, best_obs_lp.ro
                best_focus = best_obs_lp.focus_m
            else:
                fb_img, fb_ro = lp_records[0] if lp_records else (img_ov, ro_ov)
                fb_det = run_defect_detector(
                    spec.task_kind, fb_img, float(fb_ro["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                )
                winning_obs = _make_obs(fb_det, fb_img, fb_ro, env)
                det, img_hq, ro_hq = fb_det, fb_img, fb_ro
        elif is_pad_crack:
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            tile_records: list[tuple[np.ndarray, dict[str, Any]]] = [(img_ov, ro_ov)]

            def _pad_stage_xy(ro_c: dict[str, Any], u_px: float, v_px: float) -> tuple[float, float]:
                st_c = ro_c.get("stage", {})
                dx_s, dy_s = pixel_to_stage_delta(u_px - 512.0, v_px - 384.0, float(ro_c.get("pixel", 1e-7)))
                return float(st_c.get("x", 0.0)) + dx_s, float(st_c.get("y", 0.0)) + dy_s

            def _extract_pads(recs: list[tuple[np.ndarray, dict[str, Any]]]) -> list[tuple[np.ndarray, dict[str, Any], float, float, float]]:
                p_cands: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
                p_fb: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
                for im_t, ro_t in recs:
                    is_wide = float(ro_t.get("mag", 220.0)) < 160.0
                    u8_t = _to_u8(im_t)
                    f_t = u8_t.astype(np.float32) / 255.0
                    f_sm = cv2.GaussianBlur(f_t, (7, 7) if is_wide else (9, 9), 1.5 if is_wide else 2.0)
                    bm_t = (f_sm > min(0.92, float(np.median(f_t)) + 0.16)).astype(np.uint8)
                    ok_sz = 17 if is_wide else 35
                    pad_bin = cv2.morphologyEx(bm_t, cv2.MORPH_OPEN, np.ones((ok_sz, ok_sz), np.uint8))
                    n_pads, lbl_pads, st_pads, ct_pads = cv2.connectedComponentsWithStats(pad_bin)
                    d_pad = run_defect_detector(spec.task_kind, im_t, float(ro_t["pixel"]), pad_only=True)
                    min_pa = 350 if is_wide else 1200
                    strict_pa = 1200 if is_wide else 5000
                    for plbl in range(1, n_pads):
                        px0, py0, pbx, pby, parea = st_pads[plbl]
                        if parea < min_pa:
                            continue
                        paspect = min(pbx, pby) / max(pbx, pby, 1)
                        if paspect < 0.55:
                            continue
                        comp_m = lbl_pads == plbl
                        pad_med = float(np.median(f_t[comp_m]))
                        pad_p5 = float(np.percentile(f_t[comp_m], 5.0))
                        pcx, pcy = float(ct_pads[plbl][0]), float(ct_pads[plbl][1])
                        d_pad_hit = d_pad.found and (px0 <= d_pad.u_px <= px0 + pbx) and (py0 <= d_pad.v_px <= py0 + pby)
                        pick_u = d_pad.u_px if d_pad_hit else pcx
                        pick_v = d_pad.v_px if d_pad_hit else pcy
                        is_strict = parea >= strict_pa and paspect >= 0.72
                        sc_pad = 1.0 + (1.0 if d_pad_hit else 0.0) + max(0.0, pad_med - pad_p5) + (0.5 if is_strict else 0.0)
                        entry = (im_t, ro_t, pick_u, pick_v, sc_pad)
                        if is_strict:
                            p_cands.append(entry)
                        else:
                            p_fb.append(entry)
                act = p_cands if len(p_cands) >= 6 else (p_cands + p_fb)
                act.sort(key=lambda item: item[4], reverse=True)
                dedup: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
                for item in act:
                    sx_p, sy_p = _pad_stage_xy(item[1], item[2], item[3])
                    if all(math.hypot(sx_p - _pad_stage_xy(er, eu, ev)[0], sy_p - _pad_stage_xy(er, eu, ev)[1]) >= 50e-6 for _, er, eu, ev, _ in dedup):
                        dedup.append(item)
                    if len(dedup) >= 16:
                        break
                return dedup

            candidates_pad = _extract_pads(tile_records)
            if len(candidates_pad) < 4 and not env.budget_exhausted():
                # Fallback to 220x 3x3 spiral if 110x overview saw fewer than 4 distinct pads
                hfw_220 = float(ro_ov["hfw"]) * (float(ro_ov["mag"]) / 220.0)
                tiles = spiral_tiles((0.0, 0.0), hfw_220, rings=1, overlap=0.15)
                tile_records = []
                for tx_t, ty_t in tiles[:9]:
                    if env.budget_exhausted() or env.remaining_actions() <= 30:
                        break
                    im_t, ro_t = env.acquire_fast(res="512x384", dwell=4e-7, mag=220.0, stageX=tx_t, stageY=ty_t)
                    tile_records.append((im_t, ro_t))
                    stage_map.record(ro_t, sharpness=compute_sharpness(im_t))
                candidates_pad = _extract_pads(tile_records)

            if tile_records:
                w_cells = [341, 341, 342]
                h_cell = 256
                rows_rgb: list[np.ndarray] = []
                for row_i in range(3):
                    row_cells: list[np.ndarray] = []
                    for col_i in range(3):
                        idx_cell = row_i * 3 + col_i
                        wc = w_cells[col_i]
                        cell = cv2.resize(_to_u8(tile_records[idx_cell][0]), (wc, h_cell), interpolation=cv2.INTER_AREA) if idx_cell < len(tile_records) else np.zeros((h_cell, wc), dtype=np.uint8)
                        cell_rgb = cv2.cvtColor(cell, cv2.COLOR_GRAY2RGB)
                        cv2.putText(cell_rgb, f"T{idx_cell}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
                        cv2.rectangle(cell_rgb, (0, 0), (wc - 1, h_cell - 1), (60, 60, 60), 1)
                        row_cells.append(cell_rgb)
                    rows_rgb.append(np.hstack(row_cells))
                deferred_imgs.append((out_dir / "overview_sheet.png", cv2.cvtColor(np.vstack(rows_rgb), cv2.COLOR_RGB2BGR)))

            pad_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
            for idx_p, (_, c_ro, u_c, v_c, _) in enumerate(candidates_pad):
                if env.budget_exhausted() or env.remaining_actions() <= 24:
                    break
                sx_p, sy_p = _pad_stage_xy(c_ro, u_c, v_c)
                if idx_p == 0 and not env.budget_exhausted():
                    wd_p = float((c_ro.get("stage") or {}).get("wd", 0.01))
                    env.set(mag=1500.0, stageX=sx_p, stageY=sy_p)
                    self.aligner.coarse_focus_around_wd(
                        env,
                        offsets=(-4.0e-5, 0.0, 4.0e-5),
                        dwell=5e-7,
                        metric="comp",
                        center_focus=wd_p - 8.5e-5,
                        reduced_rsize=50,
                    )
                im_p, ro_p = env.acquire_fast(res="512x384", dwell=4e-7, mag=1500.0, stageX=sx_p, stageY=sy_p)
                pad_frames.append((im_p, ro_p))
                if len(pad_frames) >= 5:
                    ranked_pre = rank_pads_by_template_residual(pad_frames)
                    top1_sc_pre = ranked_pre[0][1] if ranked_pre else 0.0
                    top2_sc_pre = ranked_pre[1][1] if len(ranked_pre) > 1 else 0.0
                    if ranked_pre and ranked_pre[0][3].found and top1_sc_pre >= 5.0 and top1_sc_pre >= 1.8 * max(top2_sc_pre, 0.25):
                        break

            margin_ratio = 2.0
            ranked_inspect: list[tuple[dict[str, Any], float, float]] = []
            if pad_frames:
                cols_g = min(4, len(pad_frames))
                rows_g = math.ceil(len(pad_frames) / cols_g)
                g_rows: list[np.ndarray] = []
                for r_i in range(rows_g):
                    r_cells: list[np.ndarray] = []
                    for c_i in range(cols_g):
                        p_i = r_i * cols_g + c_i
                        if p_i < len(pad_frames):
                            pc_img = cv2.resize(_to_u8(pad_frames[p_i][0]), (320, 240), interpolation=cv2.INTER_AREA)
                            pc_rgb = cv2.cvtColor(pc_img, cv2.COLOR_GRAY2RGB)
                            cv2.putText(pc_rgb, f"P{p_i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
                        else:
                            pc_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
                        r_cells.append(pc_rgb)
                    g_rows.append(np.hstack(r_cells))
                deferred_imgs.append((out_dir / "pad_gallery.png", cv2.cvtColor(np.vstack(g_rows), cv2.COLOR_RGB2BGR)))

                ranked_tpl = rank_pads_by_template_residual(pad_frames)
                top1_sc = ranked_tpl[0][1] if ranked_tpl else 0.0
                top2_sc = ranked_tpl[1][1] if len(ranked_tpl) > 1 else 0.0
                margin_ratio = top1_sc / max(top2_sc, 0.25)
                cand_debug_pad = [
                    {
                        "rank": r_k,
                        "pad_idx": p_idx,
                        "template_score": round(t_sc, 4),
                        "det_found": bool(d_i.found),
                        "u_px": round(float(uv[0]), 1),
                        "v_px": round(float(uv[1]), 1),
                    }
                    for r_k, (p_idx, t_sc, uv, d_i) in enumerate(ranked_tpl)
                ]
                deferred_jsons.append((out_dir / "candidates_debug.json", json.dumps(cand_debug_pad, indent=2)))
                for p_idx, _t_sc, (pu, pv), _d_i in ranked_tpl[:2]:
                    ranked_inspect.append((pad_frames[p_idx][1], pu, pv))
            elif candidates_pad:
                for _, c_ro, u_c, v_c, _ in candidates_pad[:2]:
                    ranked_inspect.append((c_ro, u_c, v_c))

            best_obs_p: FrameObservation | None = None
            best_rank = -1.0
            for c_ro, u_c, v_c in ranked_inspect:
                if env.budget_exhausted() or env.remaining_actions() <= 8:
                    break
                center_pixel(env, u_c, v_c, ro=c_ro, mag=target_mag)
                if not env.budget_exhausted():
                    self.aligner.fast_focus_stig_from_prior(
                        env,
                        coarse_mag=5000.0,
                        fine_mag=10000.0,
                        dwell=8e-7,
                        prior_df=-9.0e-5,
                        fine_stig=True,
                        reuse_stig=True,
                    )
                    env.set(mag=target_mag)
                img_p1, ro_p1 = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                det_hq = run_defect_detector(spec.task_kind, img_p1, float(ro_p1["pixel"]), pad_only=True)
                obs_cand = _make_obs(det_hq, img_p1, ro_p1, env)
                if det_hq.found and math.hypot(det_hq.u_px - 512.0, det_hq.v_px - 384.0) > 12.0 and not env.budget_exhausted():
                    center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_p1)
                    img_p2, ro_p2 = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                    det_centered = run_defect_detector(spec.task_kind, img_p2, float(ro_p2["pixel"]), pad_only=True)
                    if det_centered.found:
                        obs_cand = _make_obs(det_centered, img_p2, ro_p2, env)
                elif not det_hq.found:
                    cv2.drawMarker(det_hq.annotated_rgb, (512, 384), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

                det_cur = obs_cand.det
                approved = False
                should_break = False
                ambiguous = (not det_cur.found) or (margin_ratio < 1.35)
                if det_cur.found and not ambiguous:
                    should_break = True
                    det_cur.diagnostics["vlm_skipped_clear_margin"] = round(margin_ratio, 3)
                elif det_cur.found and self.config.llm_backend != "rule" and self.vlm.can_call():
                    ver = self.vlm.verify_result(
                        det_cur.annotated_rgb,
                        spec,
                        {"u_px": det_cur.u_px, "v_px": det_cur.v_px, "confidence": det_cur.confidence},
                    )
                    det_cur.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det_cur.found:
                    should_break = True

                cand_rank = (2.0 if approved else 0.0) + (det_cur.confidence if det_cur.found else 0.0)
                if cand_rank > best_rank:
                    best_obs_p = obs_cand
                    best_rank = cand_rank
                if should_break:
                    break

            if best_obs_p is not None:
                winning_obs = best_obs_p
                det, img_hq, ro_hq = best_obs_p.det, best_obs_p.img, best_obs_p.ro
                best_focus = best_obs_p.focus_m
            else:
                det = DefectDetection(False, 512.0, 384.0, (0, 0, 1024, 768), 0.1, annotated_rgb=_to_u8(img_ov))
                if det.annotated_rgb.ndim == 2:
                    det.annotated_rgb = cv2.cvtColor(det.annotated_rgb, cv2.COLOR_GRAY2RGB)
                img_hq, ro_hq = img_ov, ro_ov
                winning_obs = _make_obs(det, img_hq, ro_hq, env)
        else:
            # Whole-die 3x3 scan at overview mag, specimen-wide DINOv2 reference bank, and 1024x768 contact-sheet VLM routing
            dino = _ensure_dino()
            tiles = spiral_tiles((0.0, 0.0), float(ro_ov["hfw"]), rings=1, overlap=0.15)
            tile_records_g: list[tuple[np.ndarray, dict[str, Any]]] = [(img_ov, ro_ov)]
            for tx_g, ty_g in tiles[1:9]:
                if env.budget_exhausted():
                    break
                im_t, ro_t = env.acquire_fast(res="512x384", dwell=4e-7, stageX=tx_g, stageY=ty_g)
                tile_records_g.append((im_t, ro_t))
                stage_map.record(ro_t, sharpness=compute_sharpness(im_t))

            dino.fit_reference_tiles([im for im, _ in tile_records_g], outlier_trim_frac=0.10)

            def _cand_stage_xy(ro_c: dict[str, Any], u_px: float, v_px: float) -> tuple[float, float]:
                st_c = ro_c.get("stage", {})
                px_m = float(ro_c.get("pixel", 1e-7))
                dx_s, dy_s = pixel_to_stage_delta(u_px - 512.0, v_px - 384.0, px_m)
                return float(st_c.get("x", 0.0)) + dx_s, float(st_c.get("y", 0.0)) + dy_s

            def _nms_insert(
                pool: list[tuple[np.ndarray, dict[str, Any], float, float, float]],
                item: tuple[np.ndarray, dict[str, Any], float, float, float],
                min_dist_m: float = 35e-6,
            ) -> None:
                sx, sy = _cand_stage_xy(item[1], item[2], item[3])
                for _, er, eu, ev, _ in pool:
                    ex, ey = _cand_stage_xy(er, eu, ev)
                    if math.hypot(sx - ex, sy - ey) < min_dist_m:
                        return
                pool.append(item)

            scored_cands: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
            for im_t, ro_t in tile_records_g:
                dino_res = dino.score(im_t)
                hm = dino_res.heatmap.copy()
                if hm.shape[0] > 48 and hm.shape[1] > 48:
                    hm[:24, :] = 0.0
                    hm[-24:, :] = 0.0
                    hm[:, :24] = 0.0
                    hm[:, -24:] = 0.0
                d_t = run_defect_detector(spec.task_kind, im_t, float(ro_t["pixel"]), anomaly_dino=dino, min_diam_m=min_diam_m)
                if d_t.found:
                    scored_cands.append((im_t, ro_t, d_t.u_px, d_t.v_px, float(dino_res.max_score) + 0.45 * float(d_t.confidence)))
                hm_work = hm.copy()
                for peak_idx in range(2):
                    py, px = np.unravel_index(int(np.argmax(hm_work)), hm_work.shape)
                    pk_val = float(hm_work[py, px])
                    if peak_idx > 0 and pk_val < 0.30:
                        break
                    scored_cands.append((im_t, ro_t, float(px), float(py), pk_val))
                    y0m, y1m = max(0, py - 80), min(hm_work.shape[0], py + 80)
                    x0m, x1m = max(0, px - 80), min(hm_work.shape[1], px + 80)
                    hm_work[y0m:y1m, x0m:x1m] = 0.0

            scored_cands.sort(key=lambda item: item[4], reverse=True)
            candidates_g: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
            for item in scored_cands:
                _nms_insert(candidates_g, item, min_dist_m=35e-6)
                if len(candidates_g) >= 6:
                    break

            best_obs_g2: FrameObservation | None = None
            best_rank = -1.0
            for _, c_ro, u_c, v_c, _ in candidates_g[:4]:
                if env.budget_exhausted():
                    break
                center_pixel(env, u_c, v_c, ro=c_ro, mag=target_mag)
                if not env.budget_exhausted():
                    self.aligner.fast_focus_stig_from_prior(
                        env,
                        coarse_mag=5000.0,
                        fine_mag=10000.0,
                        dwell=8e-7,
                        prior_df=-8.5e-5,
                        fine_stig=True,
                        reuse_stig=True,
                    )
                    env.set(mag=target_mag)
                img_g1, ro_g1 = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                det_hq = run_defect_detector(spec.task_kind, img_g1, float(ro_g1["pixel"]), anomaly_dino=dino, min_diam_m=min_diam_m)
                obs_cand = _make_obs(det_hq, img_g1, ro_g1, env)
                if det_hq.found and math.hypot(det_hq.u_px - 512.0, det_hq.v_px - 384.0) > 12.0 and not env.budget_exhausted():
                    center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_g1)
                    img_g2, ro_g2 = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                    det_centered = run_defect_detector(spec.task_kind, img_g2, float(ro_g2["pixel"]), anomaly_dino=dino, min_diam_m=min_diam_m)
                    if det_centered.found:
                        obs_cand = _make_obs(det_centered, img_g2, ro_g2, env)
                det_cur = obs_cand.det
                approved = False
                should_break = False
                if self._should_vlm_verify(det_cur.found, det_cur.confidence, n_cands=len(candidates_g)):
                    ver = self.vlm.verify_result(
                        det_cur.annotated_rgb,
                        spec,
                        {"u_px": det_cur.u_px, "v_px": det_cur.v_px, "confidence": det_cur.confidence},
                    )
                    det_cur.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det_cur.found:
                    should_break = True
                cand_rank = (2.0 if approved else 0.0) + (det_cur.confidence if det_cur.found else 0.0)
                if cand_rank > best_rank:
                    best_obs_g2 = obs_cand
                    best_rank = cand_rank
                if should_break:
                    break

            if best_obs_g2 is not None:
                winning_obs = best_obs_g2
                det, img_hq, ro_hq = best_obs_g2.det, best_obs_g2.img, best_obs_g2.ro
                best_focus = best_obs_g2.focus_m
            else:
                det = run_defect_detector(spec.task_kind, img_ov, float(ro_ov["pixel"]), anomaly_dino=dino, min_diam_m=min_diam_m)
                img_hq, ro_hq = img_ov, ro_ov
                winning_obs = _make_obs(det, img_hq, ro_hq, env)

        if winning_obs is None:
            winning_obs = _make_obs(det, img_hq, ro_hq, env)
        det, img_hq, ro_hq = winning_obs.det, winning_obs.img, winning_obs.ro

        if spec.answer_type == "locate":
            tx, ty = winning_obs.stage_xy_m
            cur_ro = env._last_readouts or ro_hq
            cur_st = cur_ro.get("stage", {})
            cur_x = float(cur_st.get("x", 0.0))
            cur_y = float(cur_st.get("y", 0.0))
            cur_mag = float(cur_ro.get("mag", 0.0))
            cur_hfw = float(cur_ro.get("hfw", 0.127 / max(cur_mag, 1.0)))
            t_mag = float(ro_hq.get("mag", target_mag))
            # Only reposition at final submit if target slipped out of central view or mag drifted materially
            if (math.hypot(cur_x - tx, cur_y - ty) > 0.25 * cur_hfw or abs(cur_mag - t_mag) > max(100.0, 0.15 * t_mag)) and not env.budget_exhausted():
                back_ctrl: dict[str, Any] = {"stageX": tx, "stageY": ty, "mag": t_mag}
                if best_focus is not None:
                    back_ctrl["focus"] = best_focus
                if env.optical_cal.get("stig_calibrated"):
                    back_ctrl["stigX"] = float(env.optical_cal["stigX"])
                    back_ctrl["stigY"] = float(env.optical_cal["stigY"])
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=8e-7, **back_ctrl)
            # Pre-submit sharpness gate for high-magnification locate challenges (excluding flat BSE gold pads)
            if (is_gap_particle or is_track_defect or is_large_particle) and env.remaining_actions() >= 14 and not env.budget_exhausted():
                hq_geo4_gate = fft_sharpness(img_hq, mode="geo4")
                is_m4_gate = is_track_defect and ("track-crack" in cid_low or "m4" in brief_low)
                gate_thresh = 1.05 if is_m4_gate else (0.9 if is_track_defect else 1.5)
                if hq_geo4_gate < gate_thresh:
                    env.optical_cal["stig_calibrated"] = False
                    env.optical_cal["stig_verified"] = False
                    env.set(stageX=tx, stageY=ty, mag=t_mag)
                    self.aligner.fast_focus_stig_from_prior(
                        env,
                        coarse_mag=min(5000.0, max(1500.0, t_mag)),
                        fine_mag=max(8000.0, t_mag),
                        dwell=1e-6,
                        prior_df=-8.0e-5,
                        fine_stig=True,
                        reuse_stig=False,
                    )
                    env.set(mag=t_mag, stageX=tx, stageY=ty)
                    img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                    if is_gap_particle:
                        det_gate = detect_mems_gap_particle(img_hq, float(ro_hq["pixel"]))
                    elif is_track_defect:
                        gate_mode = "m4_crack" if ("track-crack" in cid_low or "m4" in brief_low) else "m3_short"
                        det_gate = detect_asic_track_defect(img_hq, float(ro_hq["pixel"]), mode=gate_mode)
                    else:
                        det_gate = run_defect_detector(spec.task_kind, img_hq, float(ro_hq["pixel"]), anomaly_dino=dino, min_diam_m=min_diam_m)
                    if det_gate.found:
                        det = det_gate
                        winning_obs = _make_obs(det, img_hq, ro_hq, env)
                        tx, ty = winning_obs.stage_xy_m
                    det.diagnostics["pre_submit_sharpness_rescue"] = True
                    det.diagnostics["pre_submit_geo4_before"] = round(hq_geo4_gate, 4)
            answer: dict[str, Any] = {"x": tx, "y": ty}
            answer_valid = bool(det.found and math.isfinite(tx) and math.isfinite(ty))
        else:
            if is_cone_angle and "cone_angle_rad" in det.diagnostics:
                val = float(det.diagnostics["cone_angle_rad"])
            elif ("side length" in brief_low or "square" in brief_low) and det.area_m2 > 0:
                val = math.sqrt(det.area_m2)
            else:
                val = det.equiv_diameter_m or det.length_m or det.gap_m or det.area_m2
            answer = {"value": float(val)}
            answer_valid = bool(det.found and math.isfinite(val) and val > 0.0)

        if (
            not answer_valid
            and self.config.llm_backend != "rule"
            and env.remaining_actions() >= 5
            and spec.answer_type == "locate"
            and not env.budget_exhausted()
        ):
            vlm_loc = self.vlm.locate_roi(_to_u8(img_hq), spec)
            if vlm_loc.found:
                st_r = ro_hq.get("stage") or {}
                dx_r, dy_r = pixel_to_stage_delta(vlm_loc.u_px - 512.0, vlm_loc.v_px - 384.0, float(ro_hq.get("pixel", 1e-7)))
                tx, ty = float(st_r.get("x", 0.0)) + dx_r, float(st_r.get("y", 0.0)) + dy_r
                answer = {"x": tx, "y": ty}
                answer_valid = math.isfinite(tx) and math.isfinite(ty)
                det.diagnostics["vlm_rescue_locate"] = {"u_px": vlm_loc.u_px, "v_px": vlm_loc.v_px, "confidence": vlm_loc.confidence}
                if env.remaining_actions() >= 5 and not env.budget_exhausted():
                    center_pixel(env, vlm_loc.u_px, vlm_loc.v_px, ro=ro_hq, res="1024x768", dwell=8e-7)
                    img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=8e-7)

        det.diagnostics["answer_valid"] = answer_valid
        sub_reply: dict[str, Any] = {"dry_run": True}
        if not dry_run:
            sub_reply = env.submit(**answer)

        # Flush deferred diagnostic files AFTER submit() so disk I/O never affects scored time
        for img_path, img_arr in deferred_imgs:
            img_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_path), img_arr)
        for json_path, json_txt in deferred_jsons:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json_txt)

        summary = {
            "challenge_id": spec.challenge_id,
            "specimen": spec.specimen,
            "brief": spec.raw_brief,
            "task_kind": spec.task_kind.value,
            "answer": answer,
            "submission": sub_reply,
            "confidence": det.confidence,
            "alignment": {
                "actions": align_rep.actions_spent,
                "gun_transmission": align_rep.gun_transmission,
                "ap_wobble_px": align_rep.ap_wobble_px,
                "sc_shift_px": align_rep.sc_shift_px,
            },
            "actions_used": env.telemetry.actions_used,
            "frames_acquired": env.telemetry.frames_acquired,
            "wall_elapsed_s": env.telemetry.wall_elapsed_s,
            "sim_elapsed_s": env.telemetry.sim_elapsed_s,
            "touch_alarms": env.telemetry.touch_alarms_seen,
            "llm_calls": self.vlm.calls_used,
            "llm_cost_usd": self.vlm.estimated_cost_usd,
            "timing_breakdown": env.telemetry.timing_summary(llm_latency_s=self.vlm.total_latency_s),
            "det_diagnostics": _json_safe(det.diagnostics),
            "readouts_final": {
                "charging": bool(ro_hq.get("charging", False)),
                "stageMeta": str((ro_hq.get("panel") or {}).get("stageMeta", "")),
                "hv": ro_hq.get("hv"),
                "spot": ro_hq.get("spot"),
                "detector": ro_hq.get("detector"),
            },
        }
        heatmap = dino.score(img_hq).heatmap if (self.config.use_dinov2 and dino is not None) else None
        self._save_run_artifacts(
            spec.challenge_id,
            det.annotated_rgb,
            summary,
            env=env,
            raw_u16=img_hq,
            heatmap=heatmap,
            align_rep=align_rep,
        )

        return SolveResult(
            challenge_id=spec.challenge_id,
            task_kind=spec.task_kind.value,
            answer=answer,
            submission_reply=sub_reply,
            confidence=det.confidence,
            actions_used=env.telemetry.actions_used,
            frames_acquired=env.telemetry.frames_acquired,
            wall_elapsed_s=env.telemetry.wall_elapsed_s,
            sim_elapsed_s=env.telemetry.sim_elapsed_s,
            touch_alarms=env.telemetry.touch_alarms_seen,
            llm_calls=self.vlm.calls_used,
            llm_cost_usd=self.vlm.estimated_cost_usd,
            diagnostics=det.diagnostics,
        )
