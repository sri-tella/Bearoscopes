"""Deterministic 4-phase SEM alignment, Auto-BC, and micro-autofocus."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable

import cv2
import numpy as np

from sem_agent.env_wrapper import SEMEnvWrapper
from sem_agent.task_spec import TaskSpec


@dataclass
class AlignmentReport:
    """Summary of alignment outcome and actions spent."""

    actions_spent: int
    initial_sharpness: float
    final_sharpness: float
    gun_transmission: float
    ap_wobble_px: float
    sc_shift_px: float
    final_focus: float
    final_stig_x: float
    final_stig_y: float
    blank_escapes: int = 0
    focus_curve: list[tuple[float, float]] = field(default_factory=list)


def smoothed_tenengrad(img_u16: np.ndarray, sigma: float = 1.2) -> float:
    """Gaussian-smoothed Tenengrad gradient energy ignoring border & saturated pixels."""
    arr = np.asarray(img_u16, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 32 or arr.shape[1] < 32:
        return 0.0
    blur = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    energy = gx * gx + gy * gy

    margin = 16
    interior = energy[margin:-margin, margin:-margin]
    raw_int = arr[margin:-margin, margin:-margin]
    valid = (raw_int > 15.0) & (raw_int < 65520.0)
    if np.count_nonzero(valid) < 64:
        return 0.0
    return float(np.mean(interior[valid]))


def _valid_interior(img_u16: np.ndarray, margin: int = 16) -> tuple[np.ndarray, np.ndarray, float]:
    arr = np.asarray(img_u16, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 2 * margin + 4 or arr.shape[1] <= 2 * margin + 4:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=bool), 0.0
    raw = arr[margin:-margin, margin:-margin]
    valid = (raw > 15.0) & (raw < 65500.0)
    if np.count_nonzero(valid) < 64:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=bool), 0.0
    return raw, valid, float(np.mean(raw[valid]))


def masked_normalized_variance(img_u16: np.ndarray) -> float:
    """Normalized interior variance (var / mean) ignoring border & saturated pixels."""
    raw, valid, mean_v = _valid_interior(img_u16)
    if raw.size == 0:
        return 0.0
    return float(np.var(raw[valid])) / max(mean_v, 1.0)


def masked_autocorr_sharpness(img_u16: np.ndarray) -> float:
    """Noise-immune SEM edge sharpness: (Cov_lag1 - Cov_lag2) / mean on unsaturated pixels."""
    raw, valid, mean_v = _valid_interior(img_u16)
    if raw.size == 0:
        return 0.0
    z = raw - mean_v
    vh1 = valid[:, :-1] & valid[:, 1:]
    vv1 = valid[:-1, :] & valid[1:, :]
    vh2 = valid[:, :-2] & valid[:, 2:]
    vv2 = valid[:-2, :] & valid[2:, :]
    if not (np.any(vh1) and np.any(vv1) and np.any(vh2) and np.any(vv2)):
        return 0.0
    cov1 = 0.5 * (float(np.mean(z[:, :-1][vh1] * z[:, 1:][vh1])) + float(np.mean(z[:-1, :][vv1] * z[1:, :][vv1])))
    cov2 = 0.5 * (float(np.mean(z[:, :-2][vh2] * z[:, 2:][vh2])) + float(np.mean(z[:-2, :][vv2] * z[2:, :][vv2])))
    return max(0.0, cov1 - cov2) / max(mean_v, 1.0)


def masked_autocov_lag1(img_u16: np.ndarray) -> float:
    """Lag-1 correlated signal contrast (Cov_lag1 / mean), suppressing white shot noise."""
    raw, valid, mean_v = _valid_interior(img_u16)
    if raw.size == 0:
        return 0.0
    z = raw - mean_v
    vh1 = valid[:, :-1] & valid[:, 1:]
    vv1 = valid[:-1, :] & valid[1:, :]
    if not (np.any(vh1) and np.any(vv1)):
        return 0.0
    cov1 = 0.5 * (float(np.mean(z[:, :-1][vh1] * z[:, 1:][vh1])) + float(np.mean(z[:-1, :][vv1] * z[1:, :][vv1])))
    return max(0.0, cov1) / max(mean_v, 1.0)


def hybrid_sem_sharpness(img_u16: np.ndarray) -> float:
    """Geometric mean of saturation-masked Tenengrad and lag-1/2 autocorr sharpness."""
    t = smoothed_tenengrad(img_u16, sigma=1.2)
    a = masked_autocorr_sharpness(img_u16)
    if t <= 0.0 or a <= 0.0:
        return max(t, a, 0.0)
    return math.sqrt(t * a)


def compute_sharpness(img_u16: np.ndarray) -> float:
    """Default SEM sharpness metric combining Tenengrad curvature and autocorr noise immunity."""
    return hybrid_sem_sharpness(img_u16)


def quadratic_peak(x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> float | None:
    """Fit parabola through 3 points and return peak x if concave down and finite."""
    denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
    if abs(denom) < 1e-24:
        return None
    a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denom
    b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denom
    if a >= -1e-18:
        return None
    x_peak = -b / (2.0 * a)
    if not np.isfinite(x_peak):
        return None
    return float(x_peak)


def _parse_px_metric(text: str) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*px", text or "")
    return float(m.group(1)) if m else 0.0


def _image_edge_activity(img_u16: np.ndarray) -> float:
    """Measure spatially correlated variance ratio var(blur)/var(raw) to detect blank noise."""
    arr = img_u16.astype(np.float32)
    p1, p99 = np.percentile(arr, (1.0, 99.0))
    if float(p99 - p1) < 500.0:
        return 0.0
    v_raw = float(np.var(arr))
    if v_raw < 1.0:
        return 0.0
    smooth = cv2.GaussianBlur(arr, (0, 0), 2.0)
    return float(np.var(smooth)) / v_raw


class MicroscopeAligner:
    """Training-free deterministic alignment cascade for severely misaligned SEMs."""

    def _optimize_1d_scalar(
        self,
        env: SEMEnvWrapper,
        key: str,
        step_size: float,
        eval_fn: Callable[[], float],
        maximize: bool = True,
        iters: int = 2,
    ) -> None:
        """Bounded 1D 3-point parabolic optimization on a single control key."""
        if not env.has_control(key) or env.budget_exhausted():
            return
        bounds = env.control_bounds(key)
        cur = float(env.get().get(key, 0.0))

        def score_at(val: float) -> tuple[float, float]:
            if bounds:
                val = float(np.clip(val, bounds[0], bounds[1]))
            env.set(**{key: val})
            return val, eval_fn()

        s0 = eval_fn()
        span = step_size
        last_set = cur
        for _ in range(iters):
            if env.budget_exhausted():
                break
            x_lo, s_lo = score_at(cur - span)
            x_hi, s_hi = score_at(cur + span)
            last_set = x_hi
            pts = [(cur, s0), (x_lo, s_lo), (x_hi, s_hi)]
            best_x, best_s = max(pts, key=lambda p: p[1]) if maximize else min(pts, key=lambda p: p[1])

            # Fit parabola (negate if minimizing)
            y1, y2, y3 = (s_lo, s0, s_hi) if maximize else (-s_lo, -s0, -s_hi)
            xp = quadratic_peak(x_lo, y1, cur, y2, x_hi, y3)
            if xp is not None and x_lo <= xp <= x_hi:
                x_cand, s_cand = score_at(xp)
                last_set = x_cand
                better = (s_cand > best_s) if maximize else (s_cand < best_s)
                if better:
                    best_x, best_s = x_cand, s_cand
            if abs(best_x - last_set) > 1e-12:
                env.set(**{key: best_x})
                last_set = best_x
            cur, s0 = best_x, best_s
            span *= 0.45

    def _align_column_readouts(self, env: SEMEnvWrapper) -> tuple[float, float, float]:
        """Phase 1: Align gun, aperture wobble, and stigmator centering via live readouts."""
        ro = env.readouts()
        gun = float(ro.get("gunTransmission", 1.0))
        if gun < 0.985:
            for key, step in (("gtX", 0.25), ("gtY", 0.25), ("gsX", 0.25), ("gsY", 0.25)):
                if float(env.readouts().get("gunTransmission", 1.0)) >= 0.992:
                    break
                self._optimize_1d_scalar(
                    env,
                    key,
                    step,
                    lambda: (float(env.readouts().get("gunTransmission", 1.0))),
                    maximize=True,
                    iters=1,
                )

        panel = env.readouts().get("panel", {}) or {}
        ap_px = _parse_px_metric(str(panel.get("apMeta", "")))
        if ap_px > 0.5:
            for key in ("apX", "apY"):
                if _parse_px_metric(str((env.readouts().get("panel") or {}).get("apMeta", ""))) <= 0.4:
                    break
                # Minimize squared error (exact parabola -> 1 pass!)
                self._optimize_1d_scalar(
                    env,
                    key,
                    0.25,
                    lambda: _parse_px_metric(str((env.readouts().get("panel") or {}).get("apMeta", ""))) ** 2,
                    maximize=False,
                    iters=1,
                )

        panel = env.readouts().get("panel", {}) or {}
        sc_px = _parse_px_metric(str(panel.get("scMeta", "")))
        if sc_px > 0.5:
            for key in ("scX", "scY"):
                if _parse_px_metric(str((env.readouts().get("panel") or {}).get("scMeta", ""))) <= 0.4:
                    break
                self._optimize_1d_scalar(
                    env,
                    key,
                    0.25,
                    lambda: _parse_px_metric(str((env.readouts().get("panel") or {}).get("scMeta", ""))) ** 2,
                    maximize=False,
                    iters=1,
                )

        ro_final = env.readouts()
        panel_final = ro_final.get("panel", {}) or {}
        return (
            float(ro_final.get("gunTransmission", 1.0)),
            _parse_px_metric(str(panel_final.get("apMeta", ""))),
            _parse_px_metric(str(panel_final.get("scMeta", ""))),
        )

    def auto_brightness_contrast(self, env: SEMEnvWrapper, max_iters: int = 2) -> np.ndarray:
        """Phase 2: Histogram-locked proportional brightness & contrast calibration."""
        img, _ = env.acquire_fast(res="512x384", dwell=4e-7)
        for _ in range(max_iters):
            br = float(env._last_controls.get("brightness", 0.0))
            ct = float(env._last_controls.get("contrast", 50.0))
            p1, p50, p99 = np.percentile(img, (1.0, 50.0, 99.0))
            span = max(float(p99 - p1), 1.0)
            sat_low = float(np.mean(img <= 50))
            sat_high = float(np.mean(img >= 65485))

            target_span = 42000.0
            target_mid = 32768.0
            if 24000.0 <= p50 <= 41000.0 and 28000.0 <= span <= 58000.0 and sat_low < 0.02 and sat_high < 0.02:
                break

            # Adjust brightness to center median and contrast to target span
            d_br = ((target_mid - p50) / 65535.0) * 60.0
            scale = np.clip(target_span / span, 0.45, 2.2)
            new_ct = float(np.clip(ct * scale, 10.0, 95.0))
            new_br = float(np.clip(br + d_br, -50.0, 50.0))
            img, _ = env.acquire_fast(res="512x384", dwell=4e-7, brightness=new_br, contrast=new_ct)
        return img

    def blank_region_escape(self, env: SEMEnvWrapper) -> int:
        """Zoom out and step in a compact spiral if the FOV is empty noise."""
        escapes = 0
        img, ro = env.acquire_fast(res="512x384", dwell=4e-7)
        if _image_edge_activity(img) >= 0.08:
            return 0
        img, ro = env.acquire_fast(res="512x384", dwell=4e-7, mag=120)
        if _image_edge_activity(img) >= 0.08:
            return 1

        hfw = float(ro.get("hfw", 0.0006))
        step = 0.65 * hfw
        offsets = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        for ix, iy in offsets:
            if env.budget_exhausted():
                break
            escapes += 1
            img, _ = env.acquire_fast(res="512x384", dwell=4e-7, stageX=ix * step, stageY=iy * step)
            if _image_edge_activity(img) >= 0.08:
                break
        return escapes

    def _measure_sharpness_at(self, env: SEMEnvWrapper, **controls: Any) -> tuple[float, np.ndarray]:
        img, _ = env.acquire_fast(res="512x384", dwell=6e-7, **controls)
        return compute_sharpness(img), img

    def micro_autofocus(
        self,
        env: SEMEnvWrapper,
        span_m: float | None = None,
        refine_stig: bool = True,
    ) -> float:
        """Fast 3-5 step local focus (+ optional micro-stig) refinement at current mag."""
        ro = env._last_readouts or env.readouts()
        mag = float(env._last_controls.get("mag", ro.get("mag", 1000)))
        cur_f = float(env._last_controls.get("focus", ro.get("stage", {}).get("wd", 0.01)))
        wd = float(ro.get("stage", {}).get("wd", cur_f))
        if abs(cur_f - wd) > 2.5e-4:
            cur_f = wd
        if span_m is None:
            # Depth of field scales inversely with magnification
            span_m = float(np.clip(0.25 / max(mag, 100.0), 4e-5, 4e-4))

        _, img0 = self._measure_sharpness_at(env, focus=cur_f)
        s0 = compute_sharpness(img0)
        s_lo, _ = self._measure_sharpness_at(env, focus=cur_f - span_m)
        s_hi, _ = self._measure_sharpness_at(env, focus=cur_f + span_m)
        pts = [(cur_f - span_m, s_lo), (cur_f, s0), (cur_f + span_m, s_hi)]
        best_f, best_s = max(pts, key=lambda p: p[1])
        xp = quadratic_peak(cur_f - span_m, s_lo, cur_f, s0, cur_f + span_m, s_hi)
        if xp is not None and (cur_f - 1.5 * span_m) <= xp <= (cur_f + 1.5 * span_m):
            s_p, _ = self._measure_sharpness_at(env, focus=xp)
            if s_p > best_s:
                best_f, best_s = xp, s_p
        env.set(focus=best_f)

        if refine_stig and not env.budget_exhausted() and env.telemetry.actions_used < int(env.budget_actions * 0.65):
            for sk in ("stigX", "stigY"):
                if not env.has_control(sk):
                    continue
                cur_sv = float(env._last_controls.get(sk, 0.0))
                d = 0.012
                sl, _ = self._measure_sharpness_at(env, **{sk: cur_sv - d})
                sh, _ = self._measure_sharpness_at(env, **{sk: cur_sv + d})
                spts = [(cur_sv - d, sl), (cur_sv, best_s), (cur_sv + d, sh)]
                bsx, bss = max(spts, key=lambda p: p[1])
                sxp = quadratic_peak(cur_sv - d, sl, cur_sv, best_s, cur_sv + d, sh)
                if sxp is not None and (cur_sv - 1.5 * d) <= sxp <= (cur_sv + 1.5 * d):
                    sp, _ = self._measure_sharpness_at(env, **{sk: sxp})
                    if sp > bss:
                        bsx, bss = sxp, sp
                env.set(**{sk: bsx})
                best_s = bss
        return best_s

    def align(
        self,
        env: SEMEnvWrapper,
        spec: TaskSpec,
        preserve_stage: bool = False,
        overview_mag: float = 400.0,
    ) -> AlignmentReport:
        """Execute full 4-phase alignment from severely misaligned initial state."""
        start_actions = env.telemetry.actions_used
        ro0 = env.readouts()
        wd = float(ro0.get("stage", {}).get("wd", 0.01))

        # Phase 0: Kinematic & imaging baseline reset in 1 batched set()
        baseline: dict[str, Any] = {
            "rot": 0.0,
            "srot": 0.0,
            "tilt": spec.preferred_tilt_rad if spec.requires_tilt else 0.0,
            "bsX": 0.0,
            "bsY": 0.0,
            "stigX": 0.0,
            "stigY": 0.0,
            "focus": wd,
            "mag": overview_mag,
            "spot": 4 if spec.requires_bse_high_hv else 3,
            "hv": 25000 if spec.requires_bse_high_hv else 10000,
            "detector": "bse" if spec.requires_bse_high_hv else "etd",
            "res": "512x384",
            "dwell": 4e-7,
        }
        if not preserve_stage:
            baseline["stageX"] = 0.0
            baseline["stageY"] = 0.0
        env.set(**baseline)

        # Phase 1: Column alignment from live readout meters
        gun_t, ap_px, sc_px = self._align_column_readouts(env)

        # Phase 2: Blank region escape + Auto-BC at 512x384 (no redundant resolution flips)
        blank_escapes = self.blank_region_escape(env)
        if blank_escapes > 0:
            env.set(mag=overview_mag)
        img_bc = self.auto_brightness_contrast(env, max_iters=2)
        init_sharpness = compute_sharpness(img_bc)

        # Phase 3a: Coarse 5-point global focus sweep (batch mag=focus_mag into first point)
        focus_mag = max(overview_mag, 800.0)
        center_f = wd
        offsets = np.linspace(-8e-4, 8e-4, 5)
        scores: list[tuple[float, float]] = []
        edge_acts: list[float] = []
        for idx_o, df in enumerate(offsets):
            if env.budget_exhausted():
                break
            f_val = center_f + float(df)
            kw = {"focus": f_val, **({"mag": focus_mag} if idx_o == 0 else {})}
            sc, img_c = self._measure_sharpness_at(env, **kw)
            scores.append((f_val, sc))
            edge_acts.append(_image_edge_activity(img_c))

        skip_phase_3b = False
        if scores:
            best_idx = int(np.argmax([s for _, s in scores]))
            best_f, best_s = scores[best_idx]
            max_ea = max(edge_acts) if edge_acts else 0.0
            s_ratio = best_s / max(min(s for _, s in scores), 1e-9)
            if max_ea < 0.12 or (best_idx in (0, len(scores) - 1) and s_ratio < 1.35):
                best_f = wd
                best_s = init_sharpness
                env.set(focus=wd)
                skip_phase_3b = True
            else:
                if 0 < best_idx < len(scores) - 1:
                    xp = quadratic_peak(
                        scores[best_idx - 1][0],
                        scores[best_idx - 1][1],
                        scores[best_idx][0],
                        scores[best_idx][1],
                        scores[best_idx + 1][0],
                        scores[best_idx + 1][1],
                    )
                    if xp is not None and scores[0][0] <= xp <= scores[-1][0]:
                        s_xp, _ = self._measure_sharpness_at(env, focus=xp)
                        scores.append((xp, s_xp))
                        if s_xp > best_s:
                            best_f, best_s = xp, s_xp
                env.set(focus=best_f)
        else:
            best_f = center_f
            best_s = init_sharpness
            skip_phase_3b = True

        # Phase 3b: Alternating parabolic refinement (focus -> stigX -> stigY -> focus)
        prev_s = best_s
        param_schedule: list[tuple[str, float]] = [
            ("focus", 1.8e-4),
            ("stigX", 0.025),
            ("stigY", 0.025),
            ("focus", 6e-5),
            ("stigX", 0.010),
            ("stigY", 0.010),
        ]
        if not skip_phase_3b:
            for idx, (pkey, pspan) in enumerate(param_schedule):
                if env.budget_exhausted() or not env.has_control(pkey):
                    break
                cur_v = float(env._last_controls.get(pkey, 0.0))
                s_lo, _ = self._measure_sharpness_at(env, **{pkey: cur_v - pspan})
                s_hi, _ = self._measure_sharpness_at(env, **{pkey: cur_v + pspan})
                last_v = cur_v + pspan
                pts = [(cur_v - pspan, s_lo), (cur_v, prev_s), (cur_v + pspan, s_hi)]
                bv, bs = max(pts, key=lambda p: p[1])
                xp = quadratic_peak(cur_v - pspan, s_lo, cur_v, prev_s, cur_v + pspan, s_hi)
                if xp is not None and (cur_v - 1.5 * pspan) <= xp <= (cur_v + 1.5 * pspan):
                    s_xp, _ = self._measure_sharpness_at(env, **{pkey: xp})
                    last_v = xp
                    if s_xp > bs:
                        bv, bs = xp, s_xp
                if abs(bv - last_v) > 1e-12:
                    env.set(**{pkey: bv})
                gain = (bs - prev_s) / max(prev_s, 1e-6)
                prev_s = bs
                if idx >= 3 and gain < 0.02 and pkey == "stigY":
                    break

        # Restore overview mag if changed
        if float(env._last_controls.get("mag", overview_mag)) != overview_mag:
            env.set(mag=overview_mag)

        ctrl_final = env._last_controls
        return AlignmentReport(
            actions_spent=env.telemetry.actions_used - start_actions,
            initial_sharpness=init_sharpness,
            final_sharpness=prev_s,
            gun_transmission=gun_t,
            ap_wobble_px=ap_px,
            sc_shift_px=sc_px,
            final_focus=float(ctrl_final.get("focus", best_f)),
            final_stig_x=float(ctrl_final.get("stigX", 0.0)),
            final_stig_y=float(ctrl_final.get("stigY", 0.0)),
            blank_escapes=blank_escapes,
            focus_curve=sorted(scores, key=lambda p: p[0]),
        )
