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

from sem_agent.alignment import AlignmentReport, MicroscopeAligner, compute_sharpness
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
    find_mems_comb_banks,
    find_metalens_test_area,
    locate_asic_layer_band,
    measure_pillar_cone_angle_rad,
    run_defect_detector,
    segment_metalens_disk,
)
from sem_agent.perception.metrology import MetrologyResult, run_metrology
from sem_agent.task_spec import TaskKind, TaskSpec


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
        """Call VLM gate only when needed (fallback, ambiguous <0.92 multi-cand, or <0.90 confidence)."""
        if self.config.llm_backend == "rule" or not det_found or not self.vlm.can_call():
            return False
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
            env.flush_trace(out_dir / "trace.jsonl")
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
        env = SEMEnvWrapper(
            session,
            budget_actions=int(budget.get("actions", self.config.max_actions_default) or self.config.max_actions_default),
            budget_time_s=float(budget.get("time", self.config.max_time_default_s) or self.config.max_time_default_s),
            safety_fraction=self.config.budget_safety_fraction,
            timing=str(challenge_desc.get("timing", "wall")),
        )

        # Step 1: Deterministic 4-phase microscope alignment
        overview_mag = 300.0
        align_rep = self.aligner.align(env, spec, preserve_stage=False, overview_mag=overview_mag)
        stage_map = StageMap()

        if spec.track == "defect_hunt":
            return self._solve_defect_hunt(env, spec, align_rep, stage_map, dry_run=dry_run)
        return self._solve_metrology(env, spec, align_rep, stage_map, dry_run=dry_run)

    def _solve_metrology(
        self,
        env: SEMEnvWrapper,
        spec: TaskSpec,
        align_rep: Any,
        stage_map: StageMap,
        dry_run: bool = False,
    ) -> SolveResult:
        # Acquire wide overview frame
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
        ov_mag = 220.0
        skip_ov_acq = (
            is_metalens_patch
            or is_cone_angle
            or is_track_defect
            or is_gap_particle
            or is_large_particle
        )
        if not skip_ov_acq and (self.config.llm_backend != "rule" or has_specialized_pipeline):
            ov_mag = 220.0
            ov_ctrls: dict[str, Any] = {"mag": ov_mag}
            if is_pad_crack:
                ov_ctrls["detector"] = "bse"
            env.set(**ov_ctrls)

        target_mag = 8000.0 if is_gap_particle else (4000.0 if is_track_defect else (20000.0 if is_cone_angle else (1500.0 if is_metalens_patch else 2400.0)))

        if not skip_ov_acq:
            img_ov, ro_ov = env.acquire_fast(res="512x384", dwell=5e-7)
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
            env.set(mag=180.0, stageX=0.0, stageY=0.0)
            img_disk, ro_disk = env.acquire_hq(res="1024x768", dwell=8e-7)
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

            def _cand_xy_m(ro_c: dict[str, Any], u_px: float, v_px: float) -> tuple[float, float]:
                st_c = ro_c.get("stage", {})
                dx_c, dy_c = pixel_to_stage_delta(u_px - 512.0, v_px - 384.0, float(ro_c.get("pixel", 1e-7)))
                return float(st_c.get("x", 0.0)) + dx_c, float(st_c.get("y", 0.0)) + dy_c

            ug = np.arange(1024, dtype=np.float32)[None, :] - 512.0
            vg = np.arange(768, dtype=np.float32)[:, None] - 384.0
            m_cands: list[tuple[DefectDetection, dict[str, Any], float]] = []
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
                    m_cands.append((det_m, ro_m, sc_m))
            if det_ov.found:
                ov_sx, ov_sy = _cand_xy_m(ro_disk, det_ov.u_px, det_ov.v_px)
                if all(math.hypot(ov_sx - _cand_xy_m(rc, dc.u_px, dc.v_px)[0], ov_sy - _cand_xy_m(rc, dc.u_px, dc.v_px)[1]) >= 25e-6 for dc, rc, _ in m_cands):
                    m_cands.append((det_ov, ro_disk, 0.75 * float(det_ov.diagnostics.get("rect", 0.8)) * float(det_ov.confidence)))
            m_cands.sort(key=lambda item: item[2], reverse=True)

            det = det_ov
            img_hq, ro_hq = img_disk, ro_disk
            best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, -1.0
            for det_c, ro_c, _ in m_cands[:2]:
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
                center_pixel(env, det_c.u_px, det_c.v_px, ro=ro_c, mag=hq_mag)
                if not env.budget_exhausted():
                    self.aligner.micro_autofocus(
                        env,
                        span_m=1.2e-4 if patch_mode == "etched" else None,
                        refine_stig=False,
                    )
                hq_dwell = 8e-7 if patch_mode == "etched" else 1.2e-6
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=hq_dwell)
                det_hq = detect_metalens_patch(img_hq, float(ro_hq["pixel"]), mode=patch_mode)
                if det_hq.found and not env.budget_exhausted():
                    center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_hq)
                    img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=hq_dwell)
                    det_centered = detect_metalens_patch(img_hq, float(ro_hq["pixel"]), mode=patch_mode)
                    det = det_centered if det_centered.found else det_hq
                else:
                    det = det_hq

                approved = False
                should_break = False
                if self._should_vlm_verify(det.found, det.confidence, n_cands=len(m_cands)):
                    ver = self.vlm.verify_result(
                        det.annotated_rgb,
                        spec,
                        {"u_px": det.u_px, "v_px": det.v_px, "confidence": det.confidence},
                    )
                    det.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det.diagnostics["vlm_skipped_high_conf"] = True
                cand_rank = (2.0 if approved else 0.0) + (det.confidence if det.found else 0.0)
                if cand_rank > best_rank:
                    best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, cand_rank
                    best_focus = float(env._last_controls.get("focus", ro_hq.get("stage", {}).get("wd", 0.011)))
                if should_break:
                    break
            det, img_hq, ro_hq = best_det, best_img_hq, best_ro_hq
        elif is_cone_angle:
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            m_h = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:µm|um)\s*tall", spec.raw_brief, re.I)
            pillar_h_m = float(m_h.group(1)) * 1e-6 if m_h else 0.6e-6

            env.set(mag=140.0, stageX=0.0, stageY=0.0)
            img_c_ov, ro_c_ov = env.acquire_hq(res="1024x768", dwell=8e-7)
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
                self.aligner.align_focus_stig_on_target(env, coarse_mag=8000.0, fine_mag=20000.0, dwell=6e-7)
            # Step onto fresh unirradiated pillars with unclipped contrast/brightness before HQ scan
            if not env.budget_exhausted():
                env.set(stageX=cur_sx + shift_x, contrast=14.0, brightness=-5.0)
                env.wait(0.1)
            img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            if float(np.mean(img_hq == 0)) > 0.03 and not env.budget_exhausted():
                shift_y = min(12e-6, 0.20 * block_w_m) if block_w_m >= 30e-6 else 10e-6
                env.set(stageY=cur_sy + shift_y, hv=1000, contrast=14.0, brightness=-5.0)
                env.wait(0.1)
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.5e-6)
            det = measure_pillar_cone_angle_rad(img_hq, float(ro_hq["pixel"]), pillar_height_m=pillar_h_m)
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
            lx0, ly0, lx1, ly1 = locate_asic_layer_band(im250, target_layer=layer)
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

            n_steps = max(4, min(14, int(math.ceil((y_max - y_min) / 36e-6)) + 1))
            ys = np.linspace(y_min + 14e-6, max(y_min + 15e-6, y_max - 14e-6), n_steps) if y_max - y_min > 36e-6 else np.linspace(y_min, y_max, 4)

            aligned_on_target = False
            strip_mag = 2500.0 if is_m4 else 2000.0
            if is_m4:
                m3_x0, _, m3_x1, _ = locate_asic_layer_band(im250, target_layer="M3")
                dx_m3, _ = pixel_to_stage_delta(0.5 * (m3_x0 + m3_x1) - 512.0, 0.0, px250)
                m3_x = float(st250.get("x", 0.0)) + dx_m3
                env.set(detector="etd", hv=4000, spot=2, mag=6000.0, stageX=m3_x, stageY=float(ys[len(ys) // 2]))
                f_etd = float(ro250.get("stage", {}).get("wd", 0.01))
                if not env.budget_exhausted():
                    self.aligner.align_focus_stig_on_target(
                        env,
                        coarse_mag=6000.0,
                        fine_mag=12000.0,
                        dwell=1.0e-6,
                        recovery_thresh=1.2,
                    )
                    aligned_on_target = True
                    f_etd = float(env._last_controls.get("focus", f_etd))
                env.set(detector="bse", hv=20000, spot=2, mag=6000.0, stageX=band_x, stageY=float(ys[len(ys) // 2]))
                if not env.budget_exhausted():
                    self.aligner.auto_brightness_contrast(env, max_iters=2)
                if not env.budget_exhausted():
                    self.aligner.coarse_focus_around_wd(
                        env,
                        offsets=(-2.5e-5, -1.5e-5, -5.0e-6, 5.0e-6, 1.5e-5, 2.5e-5),
                        dwell=1.0e-6,
                        metric="fft_tot",
                        center_focus=f_etd,
                    )
                env.set(mag=strip_mag)
            else:
                env.set(mag=strip_mag, stageX=band_x, stageY=float(ys[len(ys) // 2]))
                if not env.budget_exhausted():
                    self.aligner.coarse_focus_around_wd(
                        env,
                        offsets=(-1.8e-4, -1.2e-4, -6.0e-5, 0.0, 6.0e-5, 1.2e-4),
                        dwell=1.0e-6,
                        metric="fft_geo4",
                    )

            strip_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
            trk_hits: list[tuple[DefectDetection, dict[str, Any], float, np.ndarray]] = []
            strip_scores: list[dict[str, Any]] = []
            strip_budget_frac = 0.80 if aligned_on_target else 0.65
            for idx_s, y_val in enumerate(ys):
                if env.budget_exhausted() or env.telemetry.actions_used >= int(strip_budget_frac * max(env.budget_actions, 1)):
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
                })
                if det_s.found:
                    trk_hits.append((det_s, ro_s, sc_s, im_s))
                    if (not is_m4) and sc_s >= 25.0:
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
            det = DefectDetection(False, 512.0, 384.0, (0, 0, 1024, 768), 0.1, annotated_rgb=ov_vis)
            img_hq, ro_hq = im250, ro250
            best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, -1.0

            max_cands = 3 if used_dino_fb else 2
            for idx_c, (det_c, ro_c, _, _) in enumerate(trk_hits[:max_cands]):
                if env.budget_exhausted():
                    break
                center_pixel(env, det_c.u_px, det_c.v_px, ro=ro_c, mag=4500.0)
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                det_hq = detect_asic_track_defect(img_hq, float(ro_hq["pixel"]), mode=trk_mode)
                if det_hq.found and not env.budget_exhausted():
                    center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_hq)
                    if not aligned_on_target:
                        self.aligner.align_focus_stig_on_target(
                            env,
                            coarse_mag=6000.0,
                            fine_mag=12000.0,
                            dwell=(1.0e-6 if is_m4 else 1.5e-6),
                            recovery_thresh=(0.75 if is_m4 else 0.0),
                        )
                        aligned_on_target = True
                    final_mag = 6500.0 if 0.0 < det_hq.equiv_diameter_m < 0.55e-6 else 4500.0
                    env.set(mag=final_mag)
                    if is_m4 and not env.budget_exhausted():
                        cur_f_m4 = float(env._last_controls.get("focus", ro_hq.get("stage", {}).get("wd", 0.01)))
                        self.aligner.coarse_focus_around_wd(
                            env,
                            offsets=(-8.0e-6, 0.0, 8.0e-6),
                            dwell=8e-7,
                            metric="fft_tot",
                            center_focus=cur_f_m4,
                        )
                    img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                    det_centered = detect_asic_track_defect(img_hq, float(ro_hq["pixel"]), mode=trk_mode)
                    if (
                        det_centered.found
                        and math.hypot(det_centered.u_px - 512.0, det_centered.v_px - 384.0) > 6.0
                        and not env.budget_exhausted()
                    ):
                        center_pixel(env, det_centered.u_px, det_centered.v_px, ro=ro_hq)
                        img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                        det_final = detect_asic_track_defect(img_hq, float(ro_hq["pixel"]), mode=trk_mode)
                        det = det_final if det_final.found else det_centered
                    else:
                        det = det_centered if det_centered.found else det_hq
                else:
                    det = det_hq
                    if not det.found:
                        cv2.drawMarker(det.annotated_rgb, (512, 384), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

                approved = False
                should_break = False
                m4_low_score = is_m4 and float(det.diagnostics.get("score", 0.0)) < 60.0
                if self._should_vlm_verify(det.found, det.confidence, n_cands=len(trk_hits), used_fallback=(used_dino_fb or m4_low_score)):
                    ver = self.vlm.verify_result(
                        det.annotated_rgb,
                        spec,
                        {"u_px": det.u_px, "v_px": det.v_px, "confidence": det.confidence},
                    )
                    det.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det.diagnostics["vlm_skipped_high_conf"] = True
                cand_rank = (2.0 if approved else 0.0) + (det.confidence if det.found else 0.0)
                if cand_rank > best_rank:
                    best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, cand_rank
                    best_focus = float(env._last_controls.get("focus", ro_hq.get("stage", {}).get("wd", 0.011)))
                if should_break:
                    break
            det, img_hq, ro_hq = best_det, best_img_hq, best_ro_hq
        elif is_gap_particle:
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            im220, ro220 = env.acquire_hq(res="1024x768", dwell=6e-7, mag=220.0, stageX=0.0, stageY=0.0)
            banks = find_mems_comb_banks(im220)
            ov220_vis = cv2.cvtColor(_to_u8(im220), cv2.COLOR_GRAY2RGB)
            for bx0, by0, bx1, by1 in banks:
                cv2.rectangle(ov220_vis, (bx0, by0), (bx1, by1), (0, 255, 0), 2)
            deferred_imgs.append((out_dir / "overview_sheet.png", cv2.cvtColor(ov220_vis, cv2.COLOR_RGB2BGR)))

            px220 = float(ro220["pixel"])
            st220 = ro220.get("stage", {})
            stx0, sty0 = float(st220.get("x", 0.0)), float(st220.get("y", 0.0))
            scan_mag = 1150.0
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

            if comb_tiles and not env.budget_exhausted():
                env.set(mag=scan_mag, stageX=comb_tiles[0][0], stageY=comb_tiles[0][1])
                self.aligner.coarse_focus_around_wd(
                    env,
                    offsets=(-1.6e-4, -8.0e-5, 0.0, 8.0e-5, 1.6e-4),
                    dwell=6e-7,
                    metric="comp",
                )

            comb_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
            gap_hits: list[tuple[DefectDetection, dict[str, Any], float, np.ndarray]] = []
            comb_scores: list[dict[str, Any]] = []
            for idx_c, (cx_m, cy_m) in enumerate(comb_tiles):
                if env.budget_exhausted() or env.telemetry.actions_used >= int(0.65 * max(env.budget_actions, 1)):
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
                        xk, yk, bxk, byk, ak = [int(v) for v in st_s[lbl_k]]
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
            det = DefectDetection(False, 512.0, 384.0, (0, 0, 1024, 768), 0.1, annotated_rgb=ov220_vis)
            img_hq, ro_hq = im220, ro220
            best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, -1.0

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
                    self.aligner.align_focus_stig_on_target(
                        env,
                        coarse_mag=5000.0,
                        fine_mag=10000.0,
                        dwell=8e-7,
                        recovery_thresh=0.0,
                    )
                    env.set(mag=target_mag)
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                det_hq = detect_mems_gap_particle(img_hq, float(ro_hq["pixel"]))
                if det_hq.found and not env.budget_exhausted():
                    hq_off_px = math.hypot(det_hq.u_px - 512.0, det_hq.v_px - 384.0)
                    if 6.0 < hq_off_px < 360.0:
                        center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_hq)
                        img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                        det_centered = detect_mems_gap_particle(img_hq, float(ro_hq["pixel"]))
                        if det_centered.found:
                            det = det_centered
                        else:
                            det = det_hq
                            det.u_px = 512.0
                            det.v_px = 384.0
                    else:
                        det = det_hq
                else:
                    det = det_hq
                    if not det.found:
                        cv2.drawMarker(det.annotated_rgb, (512, 384), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

                approved = False
                should_break = False
                if self._should_vlm_verify(det.found, det.confidence, n_cands=len(gap_hits), used_fallback=used_gap_dino_fb):
                    ver = self.vlm.verify_result(
                        det.annotated_rgb,
                        spec,
                        {"u_px": det.u_px, "v_px": det.v_px, "confidence": det.confidence},
                    )
                    det.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det.diagnostics["vlm_skipped_high_conf"] = True
                cand_rank = (2.0 if approved else 0.0) + (det.confidence if det.found else 0.0)
                if cand_rank > best_rank:
                    best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, cand_rank
                    best_focus = float(env._last_controls.get("focus", ro_hq.get("stage", {}).get("wd", 0.011)))
                if should_break:
                    break
            det, img_hq, ro_hq = best_det, best_img_hq, best_ro_hq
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
                    rank_t = float(det_t.confidence) * (0.5 + 0.5 * float(det_t.diagnostics.get("aspect", 0.5)))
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

            if lp_records:
                best_img_hq, best_ro_hq = lp_records[0]
            else:
                best_img_hq, best_ro_hq = img_ov, ro_ov
            best_det = run_defect_detector(
                spec.task_kind, best_img_hq, float(best_ro_hq["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
            )
            best_rank = -1.0

            for idx_c, (_, _, _, det_c, ro_c) in enumerate(lp_cands[:4]):
                if env.budget_exhausted():
                    break
                center_pixel(env, det_c.u_px, det_c.v_px, ro=ro_c, mag=800.0)
                im_mid, ro_mid = env.acquire_fast(res="512x384", dwell=5e-7)
                det_mid = run_defect_detector(
                    spec.task_kind, im_mid, float(ro_mid["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                )
                deferred_imgs.append((out_dir_lp / f"lp_mid_{idx_c}.png", _to_u8(im_mid)))
                if det_mid.found:
                    center_pixel(env, det_mid.u_px, det_mid.v_px, ro=ro_mid, mag=2400.0)
                else:
                    env.set(mag=2400.0)
                if not env.budget_exhausted():
                    if det_mid.found:
                        self.aligner.coarse_focus_around_wd(
                            env,
                            offsets=(-1.5e-4, -1.0e-4, -5.0e-5, 0.0, 5.0e-5),
                            dwell=6e-7,
                            metric="fft_geo4",
                        )
                    else:
                        self.aligner.micro_autofocus(env, span_m=3.0e-4, refine_stig=False)
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=8e-7)
                det_hq = run_defect_detector(
                    spec.task_kind, img_hq, float(ro_hq["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                )
                if det_hq.found and not env.budget_exhausted():
                    center_pixel(env, det_hq.u_px, det_hq.v_px, ro=ro_hq)
                    self.aligner.align_focus_stig_on_target(
                        env,
                        coarse_mag=3000.0,
                        fine_mag=6000.0,
                        dwell=6e-7,
                        recovery_thresh=0.0,
                    )
                    env.set(mag=2400.0)
                    img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=8e-7)
                    det_centered = run_defect_detector(
                        spec.task_kind, img_hq, float(ro_hq["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                    )
                    det = det_centered if det_centered.found else det_hq
                else:
                    det = det_hq

                approved = False
                should_break = False
                if self._should_vlm_verify(det.found, det.confidence, n_cands=len(lp_cands), used_fallback=used_lp_dino_fb):
                    ver = self.vlm.verify_result(
                        det.annotated_rgb,
                        spec,
                        {"u_px": det.u_px, "v_px": det.v_px, "confidence": det.confidence},
                    )
                    det.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                elif det.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det.diagnostics["vlm_skipped_high_conf"] = True

                cand_rank = (2.0 if approved else 0.0) + (det.confidence if det.found else 0.0)
                if cand_rank > best_rank:
                    best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, cand_rank
                    best_focus = float(env._last_controls.get("focus", ro_hq.get("stage", {}).get("wd", 0.011)))
                if should_break:
                    break

            det, img_hq, ro_hq = best_det, best_img_hq, best_ro_hq
            if (
                spec.answer_type == "measure"
                and det.found
                and 0.0 < det.equiv_diameter_m < 5.5e-6
                and not env.budget_exhausted()
            ):
                center_pixel(env, det.u_px, det.v_px, ro=ro_hq, mag=4000.0)
                img_sz, ro_sz = env.acquire_hq(res="1024x768", dwell=8.0e-7)
                det_sz = run_defect_detector(
                    spec.task_kind, img_sz, float(ro_sz["pixel"]), anomaly_dino=dino, min_diam_m=lp_min_diam
                )
                if det_sz.found and det_sz.equiv_diameter_m > 0.0:
                    det, img_hq, ro_hq = det_sz, img_sz, ro_sz
        else:
            # Whole-die 3x3 scan at overview mag, specimen-wide DINOv2 reference bank, and 1024x768 contact-sheet VLM routing
            dino = _ensure_dino()
            tiles = spiral_tiles((0.0, 0.0), float(ro_ov["hfw"]), rings=1, overlap=0.15)
            tile_records: list[tuple[np.ndarray, dict[str, Any]]] = [(img_ov, ro_ov)]
            for tx, ty in tiles[1:9]:
                if env.budget_exhausted():
                    break
                im_t, ro_t = env.acquire_fast(res="512x384", dwell=4e-7, stageX=tx, stageY=ty)
                tile_records.append((im_t, ro_t))
                stage_map.record(ro_t, sharpness=compute_sharpness(im_t))

            dino.fit_reference_tiles([im for im, _ in tile_records], outlier_trim_frac=0.10)

            def _cand_stage_xy(ro_c: dict[str, Any], u_px: float, v_px: float) -> tuple[float, float]:
                st_c = ro_c.get("stage", {})
                px_m = float(ro_c.get("pixel", 1e-7))
                dx_s, dy_s = pixel_to_stage_delta(u_px - 512.0, v_px - 384.0, px_m)
                return float(st_c.get("x", 0.0)) + dx_s, float(st_c.get("y", 0.0)) + dy_s

            def _nms_insert(
                pool: list[tuple[np.ndarray, dict[str, Any], float, float, float]],
                item: tuple[np.ndarray, dict[str, Any], float, float, float],
                min_dist_m: float = 35e-6,
                front: bool = False,
            ) -> None:
                sx, sy = _cand_stage_xy(item[1], item[2], item[3])
                for _, er, eu, ev, _ in pool:
                    ex, ey = _cand_stage_xy(er, eu, ev)
                    if math.hypot(sx - ex, sy - ey) < min_dist_m:
                        return
                if front:
                    pool.insert(0, item)
                else:
                    pool.append(item)

            scored_cands: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
            pad_cands: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
            pad_cands_fb: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
            for im_t, ro_t in tile_records:
                dino_res = dino.score(im_t)
                hm = dino_res.heatmap.copy()
                if hm.shape[0] > 48 and hm.shape[1] > 48:
                    hm[:24, :] = 0.0
                    hm[-24:, :] = 0.0
                    hm[:, :24] = 0.0
                    hm[:, -24:] = 0.0

                if is_pad_crack:
                    u8_t = _to_u8(im_t)
                    is_half = im_t.shape[1] < 800
                    open_k = 19 if is_half else 35
                    min_parea = 500 if is_half else 1200
                    strict_parea = 1600 if is_half else 5000
                    f_t = u8_t.astype(np.float32) / 255.0
                    f_sm = cv2.GaussianBlur(f_t, (7, 7) if is_half else (9, 9), 1.5 if is_half else 2.0)
                    bm_t = (f_sm > min(0.92, float(np.median(f_t)) + 0.16)).astype(np.uint8)
                    pad_bin = cv2.morphologyEx(bm_t, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
                    n_pads, lbl_pads, st_pads, ct_pads = cv2.connectedComponentsWithStats(pad_bin)
                    d_pad = run_defect_detector(spec.task_kind, im_t, float(ro_t["pixel"]), anomaly_dino=dino, pad_only=True)
                    for plbl in range(1, n_pads):
                        px0, py0, pbx, pby, parea = st_pads[plbl]
                        if parea < min_parea:
                            continue
                        paspect = min(pbx, pby) / max(pbx, pby, 1)
                        if paspect < 0.55:
                            continue
                        comp_m = lbl_pads == plbl
                        pad_med = float(np.median(f_t[comp_m]))
                        pad_p5 = float(np.percentile(f_t[comp_m], 5.0))
                        pad_dino_pk = float(np.max(hm[comp_m]))
                        pcx, pcy = float(ct_pads[plbl][0]), float(ct_pads[plbl][1])
                        d_pad_hit = d_pad.found and (px0 <= d_pad.u_px <= px0 + pbx) and (py0 <= d_pad.v_px <= py0 + pby)
                        pick_u = d_pad.u_px if d_pad_hit else pcx
                        pick_v = d_pad.v_px if d_pad_hit else pcy
                        is_strict = parea >= strict_parea and paspect >= 0.70
                        sc_pad = 1.0 + pad_dino_pk + (1.0 if d_pad_hit else 0.0) + max(0.0, pad_med - pad_p5) + (0.5 if is_strict else 0.0)
                        entry = (im_t, ro_t, pick_u, pick_v, sc_pad)
                        if is_strict:
                            pad_cands.append(entry)
                        else:
                            pad_cands_fb.append(entry)

                d_t = run_defect_detector(spec.task_kind, im_t, float(ro_t["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
                if d_t.found:
                    scored_cands.append((im_t, ro_t, d_t.u_px, d_t.v_px, float(dino_res.max_score) + 0.45 * float(d_t.confidence)))

                # Extract up to 2 distinct DINOv2 heatmap peaks per tile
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

            pad_selected = pad_cands + pad_cands_fb
            active_pool = pad_selected if (is_pad_crack and pad_selected) else scored_cands
            active_pool.sort(key=lambda item: item[4], reverse=True)
            max_cands = 10 if is_pad_crack else 6
            nms_dist = 50e-6 if is_pad_crack else 35e-6
            candidates: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
            for item in active_pool:
                _nms_insert(candidates, item, min_dist_m=nms_dist)
                if len(candidates) >= max_cands:
                    break

            # Save 1024x768 3x3 overview contact sheet & candidate coordinates for forensic debugging
            out_dir = self.config.save_telemetry_dir / (spec.challenge_id or "sandbox")
            if len(tile_records) >= 1:
                w_cells = [341, 341, 342]
                h_cell = 256
                rows_rgb: list[np.ndarray] = []
                for row_i in range(3):
                    row_cells: list[np.ndarray] = []
                    for col_i in range(3):
                        idx_cell = row_i * 3 + col_i
                        wc = w_cells[col_i]
                        if idx_cell < len(tile_records):
                            cell = cv2.resize(_to_u8(tile_records[idx_cell][0]), (wc, h_cell), interpolation=cv2.INTER_AREA)
                        else:
                            cell = np.zeros((h_cell, wc), dtype=np.uint8)
                        cell_rgb = cv2.cvtColor(cell, cv2.COLOR_GRAY2RGB)
                        cv2.putText(cell_rgb, f"T{idx_cell}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
                        cv2.rectangle(cell_rgb, (0, 0), (wc - 1, h_cell - 1), (60, 60, 60), 1)
                        row_cells.append(cell_rgb)
                    rows_rgb.append(np.hstack(row_cells))
                sheet = np.vstack(rows_rgb)
                deferred_imgs.append((out_dir / "overview_sheet.png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)))
            cand_debug = []
            for idx_dbg, (_, cr, cu, cv_p, cs) in enumerate(candidates):
                csx, csy = _cand_stage_xy(cr, cu, cv_p)
                cand_debug.append({"rank": idx_dbg, "stage_x_um": round(csx * 1e6, 2), "stage_y_um": round(csy * 1e6, 2), "score": round(float(cs), 4), "u_px": round(float(cu), 1), "v_px": round(float(cv_p), 1)})
            deferred_jsons.append((out_dir / "candidates_debug.json", json.dumps(cand_debug, indent=2)))

            det = run_defect_detector(spec.task_kind, img_ov, float(ro_ov["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
            img_hq, ro_hq = img_ov, ro_ov
            best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, -1.0

            candidates_to_inspect = list(candidates[:max_cands])
            if is_pad_crack and candidates_to_inspect:
                pad_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
                for idx_p, (_, c_ro, u_c, v_c, _) in enumerate(candidates_to_inspect):
                    if env.budget_exhausted() or env.telemetry.actions_used >= int(0.65 * max(env.budget_actions, 1)):
                        break
                    center_pixel(env, u_c, v_c, ro=c_ro, mag=1500.0)
                    if idx_p == 0 and not env.budget_exhausted():
                        self.aligner.coarse_focus_around_wd(env, offsets=(-1.5e-4, -7.5e-5, 0.0, 7.5e-5, 1.5e-4), dwell=8e-7)
                    im_p, ro_p = env.acquire_hq(res="1024x768", dwell=8e-7)
                    pad_frames.append((im_p, ro_p))
                if pad_frames:
                    # Save labeled contact gallery of all screened pads for forensics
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

                    if len(pad_frames) >= 2 and self.config.use_dinov2:
                        dino.reset_memory_bank()
                        dino.fit_reference_tiles([im for im, _ in pad_frames], outlier_trim_frac=0.10)

                    ranked_pads: list[tuple[np.ndarray, dict[str, Any], float, float, float]] = []
                    for im_p, ro_p in pad_frames:
                        u8_p = _to_u8(im_p)
                        f_p = u8_p.astype(np.float32) / 255.0
                        pad_int = _segment_gold_pad_interior(f_p)
                        det_p = run_defect_detector(spec.task_kind, im_p, float(ro_p["pixel"]), anomaly_dino=dino, pad_only=True)
                        pk_p = 0.0
                        du_p, dv_p = 512.0, 384.0
                        if self.config.use_dinov2:
                            dino_p = dino.score(im_p)
                            hm_pad = np.where(pad_int, dino_p.heatmap, 0.0) if np.any(pad_int) else dino_p.heatmap
                            py_p, px_p = np.unravel_index(int(np.argmax(hm_pad)), hm_pad.shape)
                            pk_p = float(hm_pad[py_p, px_p])
                            du_p, dv_p = float(px_p), float(py_p)
                        sc_p = (2.0 if det_p.found else 0.0) + pk_p
                        pick_u_p = det_p.u_px if det_p.found else du_p
                        pick_v_p = det_p.v_px if det_p.found else dv_p
                        ranked_pads.append((im_p, ro_p, pick_u_p, pick_v_p, sc_p))
                    ranked_pads.sort(key=lambda item: item[4], reverse=True)
                    candidates_to_inspect = ranked_pads[:2]

            for _, c_ro, u_c, v_c, _ in candidates_to_inspect:
                if env.budget_exhausted() or env.telemetry.actions_used >= int(0.75 * max(env.budget_actions, 1)):
                    break
                if is_pad_crack:
                    center_pixel(env, u_c, v_c, ro=c_ro, mag=target_mag)
                elif spec.task_kind == TaskKind.DEFECT_CRACK and spec.specimen == "soimems":
                    center_pixel(env, u_c, v_c, ro=c_ro, mag=1000.0)
                    im_mid, ro_mid = env.acquire_fast(res="512x384", dwell=5e-7)
                    det_mid = run_defect_detector(spec.task_kind, im_mid, float(ro_mid["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
                    if det_mid.found:
                        center_pixel(env, det_mid.u_px, det_mid.v_px, ro=ro_mid, mag=target_mag)
                    else:
                        env.set(mag=target_mag)
                else:
                    if ov_mag <= 300.0 and target_mag >= 2000.0 and not is_pad_crack:
                        center_pixel(env, u_c, v_c, ro=c_ro, mag=800.0)
                        im_mid, ro_mid = env.acquire_fast(res="512x384", dwell=5e-7)
                        det_mid = run_defect_detector(spec.task_kind, im_mid, float(ro_mid["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
                        if det_mid.found:
                            center_pixel(env, det_mid.u_px, det_mid.v_px, ro=ro_mid, mag=target_mag)
                        elif self.config.use_dinov2:
                            dm = dino.score(im_mid)
                            if dm.boxes and dm.max_score > 0.30:
                                bx0, by0, bx1, by1, _ = dm.boxes[0]
                                center_pixel(env, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), ro=ro_mid, mag=target_mag)
                            else:
                                env.set(mag=target_mag)
                        else:
                            env.set(mag=target_mag)
                    else:
                        center_pixel(env, u_c, v_c, ro=c_ro, mag=target_mag)
                if not env.budget_exhausted():
                    self.aligner.align_focus_stig_on_target(
                        env,
                        coarse_mag=5000.0,
                        fine_mag=10000.0,
                        dwell=8e-7,
                        recovery_thresh=0.0,
                    )
                    env.set(mag=target_mag)
                img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                det_hq = run_defect_detector(spec.task_kind, img_hq, float(ro_hq["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)

                recenter_xy: tuple[float, float] | None = None
                if det_hq.found:
                    recenter_xy = (det_hq.u_px, det_hq.v_px)
                elif self.config.use_dinov2:
                    dino_hq = dino.score(img_hq)
                    if is_pad_crack:
                        u8_hq = _to_u8(img_hq)
                        f_hq = u8_hq.astype(np.float32) / 255.0
                        pad_hq_int = _segment_gold_pad_interior(f_hq)
                        hm_hq = np.where(pad_hq_int, dino_hq.heatmap, 0.0) if np.any(pad_hq_int) else dino_hq.heatmap
                        py_hq, px_hq = np.unravel_index(int(np.argmax(hm_hq)), hm_hq.shape)
                        if float(hm_hq[py_hq, px_hq]) > 0.20:
                            recenter_xy = (float(px_hq), float(py_hq))
                    elif dino_hq.boxes and dino_hq.max_score > 0.35:
                        x0, y0, x1, y1, _ = dino_hq.boxes[0]
                        recenter_xy = (0.5 * (x0 + x1), 0.5 * (y0 + y1))

                if recenter_xy is not None and not env.budget_exhausted():
                    center_pixel(env, recenter_xy[0], recenter_xy[1], ro=ro_hq)
                    img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                    det_centered = run_defect_detector(spec.task_kind, img_hq, float(ro_hq["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
                    det = det_centered if det_centered.found else det_hq
                    if not det.found:
                        cv2.drawMarker(det.annotated_rgb, (512, 384), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)
                else:
                    det = det_hq
                    cv2.drawMarker(det.annotated_rgb, (512, 384), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

                approved = False
                should_break = False
                if self._should_vlm_verify(det.found, det.confidence, n_cands=len(candidates_to_inspect)):
                    ver = self.vlm.verify_result(
                        det.annotated_rgb,
                        spec,
                        {"u_px": det.u_px, "v_px": det.v_px, "confidence": det.confidence},
                    )
                    det.diagnostics["vlm_verification"] = ver.model_dump()
                    if ver.approved:
                        approved = True
                        should_break = True
                    elif ver.shift_px and len(ver.shift_px) >= 2 and not env.budget_exhausted():
                        dx, dy = float(ver.shift_px[0]), float(ver.shift_px[1])
                        if 4.0 <= math.hypot(dx, dy) < 200.0:
                            center_pixel(env, 512.0 + dx, 384.0 + dy, ro=ro_hq)
                            img_hq, ro_hq = env.acquire_hq(res="1024x768", dwell=1.2e-6)
                            det_retry = run_defect_detector(spec.task_kind, img_hq, float(ro_hq["pixel"]), anomaly_dino=dino, pad_only=is_pad_crack, min_diam_m=min_diam_m)
                            if det_retry.found:
                                det = det_retry
                            det.diagnostics["vlm_recentered_shift_px"] = [dx, dy]
                            if self._should_vlm_verify(det.found, det.confidence, n_cands=len(candidates_to_inspect)):
                                ver_retry = self.vlm.verify_result(
                                    det.annotated_rgb,
                                    spec,
                                    {"u_px": det.u_px, "v_px": det.v_px, "confidence": det.confidence},
                                )
                                det.diagnostics["vlm_verification_retry"] = ver_retry.model_dump()
                                if ver_retry.approved:
                                    approved = True
                                    should_break = True
                elif det.found:
                    should_break = True
                    if self.config.llm_backend != "rule":
                        det.diagnostics["vlm_skipped_high_conf"] = True

                cand_rank = (2.0 if approved else 0.0) + (det.confidence if det.found else 0.0)
                if cand_rank > best_rank:
                    best_det, best_img_hq, best_ro_hq, best_rank = det, img_hq, ro_hq, cand_rank
                    best_focus = float(env._last_controls.get("focus", ro_hq.get("stage", {}).get("wd", 0.011)))
                if should_break:
                    break

            det, img_hq, ro_hq = best_det, best_img_hq, best_ro_hq

            if (
                spec.answer_type == "measure"
                and spec.task_kind == TaskKind.DEFECT_PARTICLE
                and det.found
                and 0.0 < det.equiv_diameter_m < 14e-6
                and not env.budget_exhausted()
            ):
                env.set(mag=4000.0)
                self.aligner.micro_autofocus(env, refine_stig=False)
                img_sz, ro_sz = env.acquire_hq(res="1024x768", dwell=1.5e-6)
                det_sz = run_defect_detector(
                    spec.task_kind,
                    img_sz,
                    float(ro_sz["pixel"]),
                    anomaly_dino=dino,
                    min_diam_m=min_diam_m,
                )
                if det_sz.found and det_sz.equiv_diameter_m > 0.0:
                    det, img_hq, ro_hq = det_sz, img_sz, ro_sz

        if spec.answer_type == "locate":
            st = ro_hq.get("stage", {})
            tx = float(st.get("x", 0.0))
            ty = float(st.get("y", 0.0))
            if det.found:
                srot_cur = float(env._last_controls.get("srot", 0.0))
                tilt_cur = float(st.get("tilt", env._last_controls.get("tilt", 0.0)))
                dx_m, dy_m = pixel_to_stage_delta(
                    det.u_px - 512.0,
                    det.v_px - 384.0,
                    float(ro_hq.get("pixel", 1e-7)),
                    srot=srot_cur,
                    tilt=tilt_cur,
                )
                tx += dx_m
                ty += dy_m
            cur_ro = env._last_readouts or ro_hq
            cur_st = cur_ro.get("stage", {})
            cur_x = float(cur_st.get("x", 0.0))
            cur_y = float(cur_st.get("y", 0.0))
            cur_mag = float(cur_ro.get("mag", 0.0))
            t_mag = float(ro_hq.get("mag", target_mag))
            if (math.hypot(cur_x - tx, cur_y - ty) > 0.15e-6 or abs(cur_mag - t_mag) > 50.0) and not env.budget_exhausted():
                back_ctrl: dict[str, Any] = {"stageX": tx, "stageY": ty, "mag": t_mag}
                if best_focus is not None:
                    back_ctrl["focus"] = best_focus
                env.set(**back_ctrl)
                env.wait(0.1)
            answer: dict[str, Any] = {"x": tx, "y": ty}
        else:
            if is_cone_angle and "cone_angle_rad" in det.diagnostics:
                val = float(det.diagnostics["cone_angle_rad"])
            elif ("side length" in brief_low or "square" in brief_low) and det.area_m2 > 0:
                val = math.sqrt(det.area_m2)
            else:
                val = det.equiv_diameter_m or det.length_m or det.gap_m or det.area_m2
            answer = {"value": float(val)}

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
