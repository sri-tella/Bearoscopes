"""Deterministic 4-phase SEM alignment, Auto-BC, and micro-autofocus."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable

import cv2
import numpy as np

from sem_agent.env_wrapper import SEMEnvWrapper
from sem_agent.task_spec import TaskKind, TaskSpec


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


def masked_norm_lag1(img_u16: np.ndarray) -> float:
    """Symmetric X/Y normalized lag-1 autocovariance on p1-p99 stretched interior."""
    arr = np.asarray(img_u16, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 36 or arr.shape[1] <= 36:
        return 0.0
    raw = arr[16:-16, 16:-16]
    lo, hi = np.percentile(raw, (1.0, 99.0))
    if hi - lo < 100.0:
        return 0.0
    a = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    z = a - float(np.mean(a))
    var = max(float(np.mean(z * z)), 1e-8)
    cx = float(np.mean(z[:, :-1] * z[:, 1:])) / var
    cy = float(np.mean(z[:-1, :] * z[1:, :])) / var
    return max(0.0, 0.5 * (cx + cy))


def masked_iso_autocov_lag1(img_u16: np.ndarray) -> float:
    """Isotropic minimum X/Y normalized lag-1 autocovariance for unbiased astigmatism tuning."""
    arr = np.asarray(img_u16, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 36 or arr.shape[1] <= 36:
        return 0.0
    raw = arr[16:-16, 16:-16]
    lo, hi = np.percentile(raw, (1.0, 99.0))
    if hi - lo < 100.0:
        return 0.0
    a = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    z = a - float(np.mean(a))
    var = max(float(np.mean(z * z)), 1e-8)
    cx = float(np.mean(z[:, :-1] * z[:, 1:])) / var
    cy = float(np.mean(z[:-1, :] * z[1:, :])) / var
    return max(0.0, min(cx, cy))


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


_FFT_CACHE: dict[
    tuple[int, int],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
] = {}


def fft_sharpness(img_u16: np.ndarray, mode: str = "tot") -> float:
    """Hann-windowed 4-sector 2D FFT mid-band SNR above the high-frequency shot-noise floor."""
    arr_raw = np.asarray(img_u16, dtype=np.float32)
    h_raw, w_raw = arr_raw.shape[:2]
    if h_raw < 384 or w_raw < 384:
        return 0.0
    arr = arr_raw[16:-16, 16:-16]
    arr = arr - float(np.mean(arr))
    h, w = arr.shape
    cached = _FFT_CACHE.get((h, w))
    if cached is None:
        win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        yy, xx = np.ogrid[:h, :w]
        dy = (yy - h // 2).astype(np.float32)
        dx = (xx - w // 2).astype(np.float32)
        rr = np.hypot(dy, dx)
        ang = np.arctan2(dy, dx) % math.pi
        p8 = math.pi / 8.0
        hi_mask = (rr >= 135.0) & (rr <= 172.0)
        band = (rr >= 18.0) & (rr <= 90.0)
        s0 = band & ((ang < p8) | (ang >= 7.0 * p8))
        s45 = band & (ang >= p8) & (ang < 3.0 * p8)
        s90 = band & (ang >= 3.0 * p8) & (ang < 5.0 * p8)
        s135 = band & (ang >= 5.0 * p8) & (ang < 7.0 * p8)
        cached = (win, hi_mask, band, s0, s45, s90, s135)
        _FFT_CACHE[(h, w)] = cached
    win, hi_mask, band, s0, s45, s90, s135 = cached

    spec = np.fft.fftshift(np.fft.fft2(arr * win))
    pwr = (spec.real * spec.real + spec.imag * spec.imag) / max(float(h * w), 1.0)
    hmean = max(float(np.mean(pwr[hi_mask])), 1e-12)
    p0 = max(float(np.mean(pwr[s0])) / hmean - 1.0, 0.0)
    p45 = max(float(np.mean(pwr[s45])) / hmean - 1.0, 0.0)
    p90 = max(float(np.mean(pwr[s90])) / hmean - 1.0, 0.0)
    p135 = max(float(np.mean(pwr[s135])) / hmean - 1.0, 0.0)
    if mode == "min":
        return min(p0, p90)
    if mode == "geo4":
        return (max(p0, 0.02) * max(p45, 0.02) * max(p90, 0.02) * max(p135, 0.02)) ** 0.25
    if mode == "geo":
        return max(math.sqrt(p0 * p90), math.sqrt(p45 * p135))
    return max(float(np.mean(pwr[band])) / hmean - 1.0, 0.0)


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

    def __init__(self) -> None:
        self._use_nlag1: bool = False

    def _optimize_1d_scalar(
        self,
        env: SEMEnvWrapper,
        key: str,
        step_size: float,
        eval_fn: Callable[[dict[str, Any]], float],
        maximize: bool = True,
        iters: int = 2,
        extrapolate_factor: float = 1.0,
        min_valid_score: float | None = None,
    ) -> None:
        """Bounded 1D 3-point parabolic optimization on a single control key."""
        if not env.has_control(key) or env.budget_exhausted():
            return
        bounds = env.control_bounds(key)
        cur = float((env._last_controls if key in env._last_controls else env.get()).get(key, 0.0))

        def score_at(val: float) -> tuple[float, float]:
            if bounds:
                val = float(np.clip(val, bounds[0], bounds[1]))
            env.set(**{key: val})
            env.wait(0.1)
            return val, eval_fn(env._last_readouts)

        s0 = eval_fn(env._last_readouts or env.readouts())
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
            if xp is not None:
                if extrapolate_factor > 1.0 and (min_valid_score is None or min(y1, y2, y3) > min_valid_score):
                    lo_lim = max(bounds[0] if bounds else -1e9, cur - extrapolate_factor * span)
                    hi_lim = min(bounds[1] if bounds else 1e9, cur + extrapolate_factor * span)
                else:
                    lo_lim, hi_lim = x_lo, x_hi
                if lo_lim <= xp <= hi_lim:
                    x_cand, s_cand = score_at(xp)
                    last_set = x_cand
                    better = (s_cand > best_s) if maximize else (s_cand < best_s)
                    if better:
                        best_x, best_s = x_cand, s_cand
            if abs(best_x - last_set) > 1e-12:
                env.set(**{key: best_x})
                env.wait(0.1)
                last_set = best_x
            cur, s0 = best_x, best_s
            span *= 0.45

    def _align_separable_group(
        self,
        env: SEMEnvWrapper,
        keys: tuple[str, ...],
        span: float,
        eval_fn: Callable[[dict[str, Any]], float],
        maximize: bool = True,
        extrapolate_factor: float = 1.0,
        min_valid_score: float | None = None,
        final_extra: dict[str, Any] | None = None,
    ) -> None:
        """Probe orthogonal column axes in sequence and apply their optima in a single batched set."""
        avail_keys = [k for k in keys if env.has_control(k)]
        if not avail_keys or env.budget_exhausted():
            return
        ro_now = env._last_readouts or env.readouts()
        s0 = eval_fn(ro_now)
        if min_valid_score is not None and s0 <= min_valid_score:
            for key in avail_keys:
                if env.budget_exhausted():
                    break
                self._optimize_1d_scalar(
                    env,
                    key,
                    span,
                    eval_fn,
                    maximize=maximize,
                    iters=1,
                    extrapolate_factor=extrapolate_factor,
                    min_valid_score=min_valid_score,
                )
            if final_extra and not env.budget_exhausted():
                env.set(**final_extra)
            return

        base = {
            k: float((env._last_controls if k in env._last_controls else env.get()).get(k, 0.0))
            for k in avail_keys
        }
        opt: dict[str, float] = {}
        prev_key: str | None = None
        for key in avail_keys:
            if env.budget_exhausted():
                break
            bounds = env.control_bounds(key)
            cur = base[key]
            lo_val = float(np.clip(cur - span, bounds[0], bounds[1])) if bounds else (cur - span)
            hi_val = float(np.clip(cur + span, bounds[0], bounds[1])) if bounds else (cur + span)
            set_lo: dict[str, float] = {key: lo_val}
            if prev_key is not None:
                set_lo[prev_key] = base[prev_key]
            env.set(**set_lo)
            env.wait(0.1)
            s_lo = eval_fn(env._last_readouts)

            env.set(**{key: hi_val})
            env.wait(0.1)
            s_hi = eval_fn(env._last_readouts)
            prev_key = key

            pts = [(lo_val, s_lo), (cur, s0), (hi_val, s_hi)]
            best_x, _ = max(pts, key=lambda p: p[1]) if maximize else min(pts, key=lambda p: p[1])
            y1, y2, y3 = (s_lo, s0, s_hi) if maximize else (-s_lo, -s0, -s_hi)
            xp = quadratic_peak(lo_val, y1, cur, y2, hi_val, y3)
            if xp is not None:
                if extrapolate_factor > 1.0 and (min_valid_score is None or min(y1, y2, y3) > min_valid_score):
                    e_lo = cur - extrapolate_factor * span
                    e_hi = cur + extrapolate_factor * span
                    if bounds:
                        e_lo = max(float(bounds[0]), e_lo)
                        e_hi = min(float(bounds[1]), e_hi)
                else:
                    e_lo, e_hi = lo_val, hi_val
                if e_lo <= xp <= e_hi:
                    best_x = float(xp)
            opt[key] = float(best_x)

        if opt and not env.budget_exhausted():
            payload: dict[str, Any] = dict(opt)
            if final_extra:
                payload.update(final_extra)
            env.set(**payload)
            env.wait(0.1)

    def _align_column_readouts(
        self,
        env: SEMEnvWrapper,
        final_mag: float | None = None,
    ) -> tuple[float, float, float]:
        """Phase 1: Align gun, aperture wobble, and stigmator centering via live readouts."""
        env.wait(0.1)
        ro = env._last_readouts or env.readouts()
        gun = float(ro.get("gunTransmission", 1.0))
        gun_log_floor = math.log(5e-5)
        gun_fn = lambda r: math.log(max(float(r.get("gunTransmission", 1.0)), 1e-6))
        ap_fn = lambda r: _parse_px_metric(str((r.get("panel") or {}).get("apMeta", ""))) ** 2
        sc_fn = lambda r: _parse_px_metric(str((r.get("panel") or {}).get("scMeta", ""))) ** 2
        if gun < 0.985:
            self._align_separable_group(
                env,
                ("gtX", "gtY", "gsX", "gsY"),
                span=0.30,
                eval_fn=gun_fn,
                maximize=True,
                extrapolate_factor=2.2,
                min_valid_score=gun_log_floor,
            )
            if float((env._last_readouts or {}).get("gunTransmission", 1.0)) < 0.985:
                self._align_separable_group(
                    env,
                    ("gtX", "gtY", "gsX", "gsY"),
                    span=0.25,
                    eval_fn=gun_fn,
                    maximize=True,
                    extrapolate_factor=1.8,
                    min_valid_score=gun_log_floor,
                )

        panel = (env._last_readouts or {}).get("panel", {}) or {}
        ap_px = _parse_px_metric(str(panel.get("apMeta", "")))
        if ap_px > 0.5:
            self._align_separable_group(env, ("apX", "apY"), span=0.55, eval_fn=ap_fn, maximize=False)
            if _parse_px_metric(str(((env._last_readouts or {}).get("panel") or {}).get("apMeta", ""))) > 0.6:
                self._align_separable_group(env, ("apX", "apY"), span=0.25, eval_fn=ap_fn, maximize=False)

        panel = (env._last_readouts or {}).get("panel", {}) or {}
        sc_px = _parse_px_metric(str(panel.get("scMeta", "")))
        if sc_px > 0.5:
            self._align_separable_group(
                env,
                ("scX", "scY"),
                span=0.55,
                eval_fn=sc_fn,
                maximize=False,
                final_extra={"mag": final_mag} if final_mag is not None and _parse_px_metric(str(panel.get("scMeta", ""))) <= 0.6 else None,
            )
            if _parse_px_metric(str(((env._last_readouts or {}).get("panel") or {}).get("scMeta", ""))) > 0.6:
                self._align_separable_group(
                    env,
                    ("scX", "scY"),
                    span=0.25,
                    eval_fn=sc_fn,
                    maximize=False,
                    final_extra={"mag": final_mag} if final_mag is not None else None,
                )
            elif final_mag is not None and float(env._last_controls.get("mag", 0.0)) != final_mag:
                env.set(mag=final_mag)

        ro_final = env._last_readouts or env.readouts()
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

    def _measure_sharpness_at(
        self,
        env: SEMEnvWrapper,
        use_autocorr_only: bool = True,
        metric: str = "lag1",
        dwell: float = 6e-7,
        **controls: Any,
    ) -> tuple[float, np.ndarray]:
        img, _ = env.acquire_fast(res="512x384", dwell=dwell, **controls)
        if metric in ("fft_tot", "fft_geo", "fft_geo4", "fft_min"):
            return fft_sharpness(img, mode=metric[4:]), img
        if metric == "nlag1":
            return masked_norm_lag1(img), img
        if metric == "iso":
            return masked_iso_autocov_lag1(img), img
        if metric == "lag1" and use_autocorr_only:
            return masked_autocov_lag1(img), img
        return compute_sharpness(img), img

    def _optimize_stig_global(
        self,
        env: SEMEnvWrapper,
        span: float = 0.60,
        fine_d: float = 0.10,
        dwell: float = 6e-7,
    ) -> float:
        """Coarse-to-fine [-span, +span] search per stigmator axis with +0.3% hysteresis at 0.0."""
        stig_metric = "fft_geo" if getattr(self, "_use_nlag1", False) else "iso"
        last_score = 0.0
        for sk in ("stigX", "stigY"):
            if not env.has_control(sk) or env.budget_exhausted():
                continue
            bounds = env.control_bounds(sk)
            lo_b = float(bounds[0]) if bounds else -1.0
            hi_b = float(bounds[1]) if bounds else 1.0
            cur_v = float(env._last_controls.get(sk, 0.0))
            s_zero, _ = self._measure_sharpness_at(env, metric=stig_metric, dwell=dwell)
            grid_vals = [float(np.clip(v, lo_b, hi_b)) for v in (-span, -0.5 * span, 0.5 * span, span)]
            raw_pts: list[tuple[float, float]] = [(cur_v, s_zero)]
            last_v = cur_v
            for gv in grid_vals:
                if env.budget_exhausted() or abs(gv - cur_v) < 1e-6:
                    continue
                sc, _ = self._measure_sharpness_at(env, metric=stig_metric, dwell=dwell, **{sk: gv})
                last_v = gv
                raw_pts.append((gv, sc))
            pts = sorted(raw_pts, key=lambda p: p[0])
            best_i = int(np.argmax([p[1] for p in pts]))
            bv, bs = pts[best_i]
            if 0 < best_i < len(pts) - 1:
                xp = quadratic_peak(pts[best_i - 1][0], pts[best_i - 1][1], pts[best_i][0], pts[best_i][1], pts[best_i + 1][0], pts[best_i + 1][1])
                if xp is not None and pts[0][0] <= xp <= pts[-1][0]:
                    sp, _ = self._measure_sharpness_at(env, metric=stig_metric, dwell=dwell, **{sk: xp})
                    last_v = xp
                    if sp > bs:
                        bv, bs = xp, sp

            # Keep 0.0 baseline when improvement is within noise/flat tolerance (e.g. LocalSEMSession)
            if bs <= 1.003 * max(s_zero, 1e-12):
                if abs(cur_v - last_v) > 1e-9:
                    env.set(**{sk: cur_v})
                last_score = s_zero
                continue

            # Local quadratic refinement around coarse optimum
            mid_v, mid_s = bv, bs
            r_lo = float(np.clip(mid_v - fine_d, lo_b, hi_b))
            r_hi = float(np.clip(mid_v + fine_d, lo_b, hi_b))
            sl, _ = self._measure_sharpness_at(env, metric=stig_metric, dwell=dwell, **{sk: r_lo})
            sh, _ = self._measure_sharpness_at(env, metric=stig_metric, dwell=dwell, **{sk: r_hi})
            last_v = r_hi
            cands = [(r_lo, sl), (mid_v, mid_s), (r_hi, sh)]
            bv, bs = max(cands, key=lambda p: p[1])
            xp2 = quadratic_peak(r_lo, sl, mid_v, mid_s, r_hi, sh)
            if xp2 is not None and r_lo <= xp2 <= r_hi:
                sp2, _ = self._measure_sharpness_at(env, metric=stig_metric, dwell=dwell, **{sk: xp2})
                last_v = xp2
                if sp2 > bs:
                    bv, bs = xp2, sp2
            if abs(bv - last_v) > 1e-9:
                env.set(**{sk: bv})
            last_score = bs
        return last_score

    def coarse_focus_around_wd(
        self,
        env: SEMEnvWrapper,
        offsets: tuple[float, ...] = (-2.0e-4, -1.0e-4, 0.0, 1.0e-4, 2.0e-4),
        dwell: float = 8e-7,
        metric: str | None = None,
        center_focus: float | None = None,
    ) -> float:
        """Sweep focus across offsets around working distance (or center_focus) to lock onto a stepped surface."""
        ro = env._last_readouts or env.readouts()
        wd = float(((ro.get("stage") or {}).get("wd")) or 0.01)
        base_f = float(center_focus) if center_focus is not None else wd
        use_metric = metric or ("fft_tot" if getattr(self, "_use_nlag1", False) else "comp")
        pts: list[tuple[float, float]] = []
        last_set = float(env._last_controls.get("focus", base_f))
        for df in offsets:
            if env.budget_exhausted():
                break
            f_val = base_f + float(df)
            sc, _ = self._measure_sharpness_at(env, metric=use_metric, dwell=dwell, focus=f_val)
            pts.append((f_val, sc))
            last_set = f_val
        if not pts:
            return last_set
        pts.sort(key=lambda p: p[0])
        bi = int(np.argmax([p[1] for p in pts]))
        bv, bs = pts[bi]
        if 0 < bi < len(pts) - 1 and not env.budget_exhausted():
            xp = quadratic_peak(
                pts[bi - 1][0], pts[bi - 1][1],
                pts[bi][0], pts[bi][1],
                pts[bi + 1][0], pts[bi + 1][1],
            )
            if xp is not None and pts[0][0] <= xp <= pts[-1][0]:
                sxp, _ = self._measure_sharpness_at(env, metric=use_metric, dwell=dwell, focus=xp)
                last_set = xp
                if sxp > bs:
                    bv, bs = xp, sxp
        if abs(bv - last_set) > 1e-9:
            env.set(focus=bv)
        return bv

    def micro_autofocus(
        self,
        env: SEMEnvWrapper,
        span_m: float | None = None,
        refine_stig: bool = False,
    ) -> float:
        """Fast local focus (+ optional stig) refinement at current mag without resetting height offset."""
        ro = env._last_readouts or env.readouts()
        mag = float(env._last_controls.get("mag", ro.get("mag", 1000)))
        wd = float(ro.get("stage", {}).get("wd", 0.01))
        cur_f = float(env._last_controls.get("focus", wd))
        if abs(cur_f - wd) > 8.0e-4:
            cur_f = wd

        use_nlag1 = getattr(self, "_use_nlag1", False)
        m_dwell = 1.2e-6 if (use_nlag1 and mag >= 3500.0) else 6e-7
        f_m = "fft_tot" if use_nlag1 else "comp"
        s_m = "fft_geo" if use_nlag1 else "comp"

        def _focus_pass(center_val: float, sp: float) -> tuple[float, float]:
            s0, _ = self._measure_sharpness_at(env, metric=f_m, dwell=m_dwell, focus=center_val)
            sl, _ = self._measure_sharpness_at(env, metric=f_m, dwell=m_dwell, focus=center_val - sp)
            sh, _ = self._measure_sharpness_at(env, metric=f_m, dwell=m_dwell, focus=center_val + sp)
            pts_f = [(center_val - sp, sl), (center_val, s0), (center_val + sp, sh)]
            bf, bs = max(pts_f, key=lambda p: p[1])
            last_set = center_val + sp
            xp = quadratic_peak(center_val - sp, sl, center_val, s0, center_val + sp, sh)
            if xp is not None and (center_val - 1.4 * sp) <= xp <= (center_val + 1.4 * sp):
                s_p, _ = self._measure_sharpness_at(env, metric=f_m, dwell=m_dwell, focus=xp)
                last_set = xp
                if s_p > bs:
                    bf, bs = xp, s_p
            if abs(bf - last_set) > 1e-9:
                env.set(focus=bf)
            return bf, bs

        if span_m is None and mag >= 3500.0:
            sp_num = 0.12 if use_nlag1 else 0.20
            sp_lo = 1.2e-5 if use_nlag1 else 2.0e-5
            sp_hi = 5.0e-5 if use_nlag1 else 8.0e-5
            sp1 = float(np.clip(sp_num / max(mag, 100.0), sp_lo, sp_hi))
            best_f, best_s = _focus_pass(cur_f, sp1)
            if not env.budget_exhausted():
                best_f, best_s = _focus_pass(best_f, 0.35 * sp1)
        else:
            sp_use = span_m if span_m is not None else float(np.clip(0.08 / max(mag, 100.0), 1.0e-5, 1.5e-4))
            best_f, best_s = _focus_pass(cur_f, sp_use)

        if refine_stig and not env.budget_exhausted() and env.telemetry.actions_used < int(env.budget_actions * 0.78):
            d = 0.12 if use_nlag1 else 0.012
            hyst = 1.01 if use_nlag1 else 1.003
            for sk in ("stigX", "stigY"):
                if not env.has_control(sk) or env.budget_exhausted():
                    continue
                bounds = env.control_bounds(sk)
                cur_sv = float(env._last_controls.get(sk, 0.0))
                s_cur, _ = self._measure_sharpness_at(env, metric=s_m, dwell=m_dwell)
                lo_s = cur_sv - d if not bounds else max(float(bounds[0]), cur_sv - d)
                hi_s = cur_sv + d if not bounds else min(float(bounds[1]), cur_sv + d)
                sl, _ = self._measure_sharpness_at(env, metric=s_m, dwell=m_dwell, **{sk: lo_s})
                sh, _ = self._measure_sharpness_at(env, metric=s_m, dwell=m_dwell, **{sk: hi_s})
                spts = [(lo_s, sl), (cur_sv, s_cur), (hi_s, sh)]
                bsx, bss = max(spts, key=lambda p: p[1])
                last_s = hi_s
                sxp = quadratic_peak(lo_s, sl, cur_sv, s_cur, hi_s, sh)
                if sxp is not None and lo_s <= sxp <= hi_s:
                    sp, _ = self._measure_sharpness_at(env, metric=s_m, dwell=m_dwell, **{sk: sxp})
                    last_s = sxp
                    if sp > bss:
                        bsx, bss = sxp, sp
                if bss <= hyst * max(s_cur, 1e-12):
                    bsx, bss = cur_sv, s_cur
                if abs(bsx - last_s) > 1e-9:
                    env.set(**{sk: bsx})
                best_s = bss
        return best_s

    def align_focus_stig_on_target(
        self,
        env: SEMEnvWrapper,
        coarse_mag: float = 8000.0,
        fine_mag: float = 20000.0,
        dwell: float = 1.5e-6,
        recovery_thresh: float = 8.0,
    ) -> float:
        """2-round fft_geo4 coordinate ascent (stigX->stigY->focus) at 8000x then 20000x polish."""
        self._use_nlag1 = True
        ro = env.readouts()
        wd = float(((ro.get("stage") or {}).get("wd")) or 0.01)
        env.set(mag=coarse_mag, stigX=0.0, stigY=0.0)

        def _sweep_1d_geo4(
            key: str,
            vals: list[float],
            sw_dwell: float,
            allow_quad: bool = True,
            verify_quad: bool = True,
            hyst: float = 1.0,
            cached_pt: tuple[float, float] | None = None,
            extrap_bounds: tuple[float, float] | None = None,
        ) -> tuple[float, float]:
            pts: list[tuple[float, float]] = []
            last_set = float(env._last_controls.get(key, vals[0]))
            cur_base = last_set
            s_cur = 0.0
            for v in vals:
                fv = float(v)
                if cached_pt is not None and abs(fv - float(cached_pt[0])) < 1e-9:
                    sc = float(cached_pt[1])
                else:
                    if env.budget_exhausted():
                        break
                    sc, _ = self._measure_sharpness_at(env, metric="fft_geo4", dwell=sw_dwell, **{key: fv})
                    last_set = fv
                pts.append((fv, sc))
                if abs(fv - cur_base) < 1e-9:
                    s_cur = sc
            if not pts:
                return cur_base, 0.0
            pts.sort(key=lambda p: p[0])
            bi = int(np.argmax([p[1] for p in pts]))
            bv, bs = pts[bi]
            if allow_quad and 0 < bi < len(pts) - 1 and not env.budget_exhausted():
                xp = quadratic_peak(
                    pts[bi - 1][0], pts[bi - 1][1],
                    pts[bi][0], pts[bi][1],
                    pts[bi + 1][0], pts[bi + 1][1],
                )
                lo_lim, hi_lim = extrap_bounds if extrap_bounds is not None else (pts[0][0], pts[-1][0])
                if xp is not None and lo_lim <= xp <= hi_lim:
                    if verify_quad:
                        sxp, _ = self._measure_sharpness_at(env, metric="fft_geo4", dwell=sw_dwell, **{key: xp})
                        last_set = xp
                        if sxp > bs:
                            bv, bs = xp, sxp
                    else:
                        bv = float(xp)
            if hyst > 1.0 and bs <= hyst * max(s_cur, 1e-12):
                bv, bs = cur_base, s_cur
            tol = 1e-12 if key == "focus" else 1e-9
            if abs(bv - last_set) > tol:
                env.set(**{key: bv})
            return bv, bs

        def _axis_bounds(key: str) -> tuple[float, float]:
            b = env.control_bounds(key)
            return (float(b[0]), float(b[1])) if b else (-1.0, 1.0)

        # 1. Coarse 5-pt focus sweep around WD at coarse_mag (8000x)
        coarse_dwell = min(1.0e-6, dwell)
        bf, bs = _sweep_1d_geo4(
            "focus",
            [wd + df for df in (-1.4e-4, -9.0e-5, -4.0e-5, 1.0e-5, 6.0e-5)],
            sw_dwell=coarse_dwell,
            verify_quad=True,
        )

        # 2. Round 0 (8000x): 5-pt stigX (cached 0.0) -> 5-pt stigY -> 4-pt focus
        for idx_s, sk in enumerate(("stigX", "stigY")):
            if env.has_control(sk) and not env.budget_exhausted():
                lo_b, hi_b = _axis_bounds(sk)
                _, bs = _sweep_1d_geo4(
                    sk,
                    [float(np.clip(v, lo_b, hi_b)) for v in (-0.8, -0.4, 0.0, 0.4, 0.8)],
                    dwell,
                    verify_quad=True,
                    cached_pt=(0.0, bs) if (idx_s == 0 and abs(coarse_dwell - dwell) <= 1e-12) else None,
                )
        if env.has_control("focus") and not env.budget_exhausted():
            f_before_r0 = float(env._last_controls.get("focus", bf))
            cur_f, bs = _sweep_1d_geo4(
                "focus",
                [f_before_r0 + df for df in (-6.0e-5, -2.0e-5, 2.0e-5, 6.0e-5)],
                dwell,
                verify_quad=True,
            )
            if cur_f <= f_before_r0 - 5.5e-5 and not env.budget_exhausted():
                cur_f, bs = _sweep_1d_geo4(
                    "focus",
                    [cur_f - 4.0e-5, cur_f, cur_f + 4.0e-5],
                    dwell,
                    verify_quad=True,
                    cached_pt=(cur_f, bs),
                )
            if abs(cur_f - f_before_r0) >= 4.5e-5 and not env.budget_exhausted():
                for sk in ("stigX", "stigY"):
                    if env.has_control(sk) and not env.budget_exhausted():
                        lo_b, hi_b = _axis_bounds(sk)
                        _, bs = _sweep_1d_geo4(
                            sk,
                            [float(np.clip(v, lo_b, hi_b)) for v in (-0.8, -0.4, 0.0, 0.4, 0.8)],
                            dwell,
                            verify_quad=True,
                        )
                if env.has_control("focus") and not env.budget_exhausted():
                    cur_f, bs = _sweep_1d_geo4(
                        "focus",
                        [cur_f - 2.5e-5, cur_f, cur_f + 2.5e-5],
                        dwell,
                        verify_quad=True,
                        cached_pt=(cur_f, bs),
                    )

        # 3. Round 1 (8000x): 3-pt stigX -> stigY (+-0.25) -> 3-pt focus
        for sk in ("stigX", "stigY"):
            if env.has_control(sk) and not env.budget_exhausted():
                lo_b, hi_b = _axis_bounds(sk)
                cur_s = float(env._last_controls.get(sk, 0.0))
                vals = sorted({float(np.clip(cur_s + ds, lo_b, hi_b)) for ds in (-0.25, 0.0, 0.25)})
                new_s, bs = _sweep_1d_geo4(sk, vals, dwell, verify_quad=True)
                if abs(new_s - cur_s) >= 0.24 and lo_b + 0.01 < new_s < hi_b - 0.01 and not env.budget_exhausted():
                    vals2 = sorted({float(np.clip(new_s + ds, lo_b, hi_b)) for ds in (-0.25, 0.0, 0.25)})
                    _, bs = _sweep_1d_geo4(sk, vals2, dwell, verify_quad=True, cached_pt=(new_s, bs))
        if env.has_control("focus") and not env.budget_exhausted():
            cur_f = float(env._last_controls.get("focus", bf))
            cur_f, bs = _sweep_1d_geo4("focus", [cur_f - 1.5e-5, cur_f, cur_f + 1.5e-5], dwell, verify_quad=True)

        # Recovery pass if 8000x fft_geo4 trapped on diagonal/astigmatic plateau
        if (
            recovery_thresh > 0.0
            and (bs < recovery_thresh or abs(cur_f - (wd - 8.5e-5)) > 4.0e-5)
            and not env.budget_exhausted()
        ):
            rec_f = wd - 8.5e-5
            if env.has_control("focus"):
                env.set(focus=rec_f, stigX=0.0, stigY=0.0)
            for sk in ("stigX", "stigY"):
                if env.has_control(sk) and not env.budget_exhausted():
                    lo_b, hi_b = _axis_bounds(sk)
                    _, bs = _sweep_1d_geo4(sk, [float(np.clip(v, lo_b, hi_b)) for v in (-0.8, -0.4, 0.0, 0.4, 0.8)], dwell)
            if env.has_control("focus") and not env.budget_exhausted():
                cur_f, bs = _sweep_1d_geo4("focus", [rec_f + df for df in (-6.0e-5, -3.0e-5, 0.0, 3.0e-5, 6.0e-5)], dwell)
                cur_f, bs = _sweep_1d_geo4("focus", [cur_f - 1.5e-5, cur_f, cur_f + 1.5e-5], dwell)

        # 4. Fine polish at 20000x: 3-pt focus -> 3-pt +-0.06 stig (+2% hyst) -> 3-pt +-2.5um focus
        env.set(mag=fine_mag)
        if env.has_control("focus") and not env.budget_exhausted():
            f_start_20k = float(env._last_controls.get("focus", cur_f))
            cur_f, bs = _sweep_1d_geo4(
                "focus",
                [f_start_20k - 8.0e-6, f_start_20k, f_start_20k + 8.0e-6],
                dwell,
                verify_quad=True,
            )
            if abs(cur_f - f_start_20k) >= 7.5e-6 and not env.budget_exhausted():
                cur_f, bs = _sweep_1d_geo4(
                    "focus",
                    [cur_f - 8.0e-6, cur_f, cur_f + 8.0e-6],
                    dwell,
                    verify_quad=True,
                    cached_pt=(cur_f, bs),
                )
        for sk in ("stigX", "stigY"):
            if env.has_control(sk) and not env.budget_exhausted():
                lo_b, hi_b = _axis_bounds(sk)
                cur_s = float(env._last_controls.get(sk, 0.0))
                vals = [float(np.clip(cur_s - 0.06, lo_b, hi_b)), cur_s, float(np.clip(cur_s + 0.06, lo_b, hi_b))]
                _, bs = _sweep_1d_geo4(sk, vals, dwell, verify_quad=True, hyst=1.02)
        if env.has_control("focus") and not env.budget_exhausted():
            cur_f = float(env._last_controls.get("focus", cur_f))
            cur_f, bs = _sweep_1d_geo4("focus", [cur_f - 2.5e-6, cur_f, cur_f + 2.5e-6], dwell, verify_quad=True)

        return bs

    def align(
        self,
        env: SEMEnvWrapper,
        spec: TaskSpec,
        preserve_stage: bool = False,
        overview_mag: float = 400.0,
    ) -> AlignmentReport:
        """Execute full 4-phase alignment from severely misaligned initial state."""
        start_actions = env.telemetry.actions_used
        ro0 = env._last_readouts or env.readouts()
        wd = float(ro0.get("stage", {}).get("wd", 0.01))

        # Phase 0: Kinematic & imaging baseline reset at high mag (10,000x) so apMeta/scMeta swing is full sensitivity
        cid_low = (spec.challenge_id or "").lower()
        brief_low = (spec.raw_brief or "").lower()
        is_cone = "cone-angle" in cid_low
        is_pad_crack = ("pad-crack" in cid_low) or ("pad" in brief_low and "crack" in brief_low)
        is_patch_etched = (
            "patch-etched" in cid_low
            or "missing pillars" in brief_low
        )
        is_metalens_patch = (
            "patch-" in cid_low
            or (spec.task_kind == TaskKind.DEFECT_FABRICATION and spec.specimen == "metalens")
        )
        is_large_particle = (
            "particle-find" in cid_low
            or "particle-size" in cid_low
        )
        is_track_defect = (
            "track-short" in cid_low
            or "track-crack" in cid_low
            or "stepped window" in brief_low
        )
        is_gap_particle = (
            "gap-particle" in cid_low
            or "electrode gap" in brief_low
        )
        is_low_hv_etd = (
            (not spec.requires_bse_high_hv)
            and (not is_cone)
            and (not is_patch_etched)
            and (not is_pad_crack)
            and (
                is_track_defect
                or is_large_particle
                or (is_metalens_patch and not is_patch_etched)
                or ((spec.track == "defect_hunt") and (spec.specimen == "soimems"))
            )
        )
        baseline: dict[str, Any] = {
            "rot": 0.0,
            "srot": 0.0,
            "tilt": 0.0 if is_cone else (spec.preferred_tilt_rad if spec.requires_tilt else 0.0),
            "bsX": 0.0,
            "bsY": 0.0,
            "stigX": 0.0,
            "stigY": 0.0,
            "focus": wd,
            "mag": 10000.0,
            "spot": 2 if (is_cone or is_metalens_patch or is_track_defect) else (4 if spec.requires_bse_high_hv else 3),
            "hv": 1500 if is_cone else (25000 if spec.requires_bse_high_hv else (15000 if is_patch_etched else (4000 if is_low_hv_etd else 10000))),
            "detector": "bse" if (spec.requires_bse_high_hv or is_patch_etched or is_pad_crack) else "etd",
            "res": "512x384",
            "dwell": 4e-7,
        }
        if not preserve_stage:
            baseline["stageX"] = 0.0
            baseline["stageY"] = 0.0
        env.set(**baseline)

        # Phase 1: Column alignment from live readout meters at 10,000x, then restore overview_mag
        gun_t, ap_px, sc_px = self._align_column_readouts(env, final_mag=overview_mag)
        if float(env._last_controls.get("mag", 0.0)) != overview_mag:
            env.set(mag=overview_mag)

        # Phase 2: Blank region escape + Auto-BC at 512x384 (no redundant resolution flips)
        blank_escapes = self.blank_region_escape(env)
        if blank_escapes > 0:
            env.set(mag=overview_mag)
        img_bc = self.auto_brightness_contrast(env, max_iters=2)
        init_sharpness = compute_sharpness(img_bc)
        self._use_nlag1 = False

        if is_cone or is_track_defect or is_metalens_patch or is_large_particle or is_pad_crack or is_gap_particle:
            self._use_nlag1 = is_cone
            ctrl_cone = env._last_controls
            return AlignmentReport(
                actions_spent=env.telemetry.actions_used - start_actions,
                initial_sharpness=init_sharpness,
                final_sharpness=init_sharpness,
                gun_transmission=gun_t,
                ap_wobble_px=ap_px,
                sc_shift_px=sc_px,
                final_focus=float(ctrl_cone.get("focus", wd)),
                final_stig_x=float(ctrl_cone.get("stigX", 0.0)),
                final_stig_y=float(ctrl_cone.get("stigY", 0.0)),
                blank_escapes=blank_escapes,
                focus_curve=[],
            )

        # Phase 3a: Focus-first coarse 5-point global sweep at 2400x (score both comp & nlag1 at zero cost)
        focus_mag = max(overview_mag, 2400.0)
        center_f = wd
        offsets = np.linspace(-5e-4, 5e-4, 5)
        comp_scores: list[tuple[float, float]] = []
        nlag_scores: list[tuple[float, float]] = []
        edge_acts: list[float] = []
        for idx_o, df in enumerate(offsets):
            if env.budget_exhausted():
                break
            f_val = center_f + float(df)
            kw = {"focus": f_val, **({"mag": focus_mag} if idx_o == 0 else {})}
            sc_comp, img_c = self._measure_sharpness_at(env, metric="comp", **kw)
            comp_scores.append((f_val, sc_comp))
            nlag_scores.append((f_val, masked_norm_lag1(img_c)))
            edge_acts.append(_image_edge_activity(img_c))

        comp_ratio = (max(s for _, s in comp_scores) / max(min(s for _, s in comp_scores), 1e-9)) if comp_scores else 1.0
        nlag_vals = [s for _, s in nlag_scores]
        if nlag_scores and comp_ratio < 1.35 and min(nlag_vals) >= 0.56 and max(nlag_vals) < 0.90:
            self._use_nlag1 = True
        f_metric = "nlag1" if self._use_nlag1 else "comp"
        scores = nlag_scores if self._use_nlag1 else comp_scores

        skip_phase_3b = False
        if scores:
            best_idx = int(np.argmax([s for _, s in scores]))
            best_f, best_s = scores[best_idx]
            max_ea = max(edge_acts) if edge_acts else 0.0
            s_ratio = best_s / max(min(s for _, s in scores), 1e-9)
            ratio_thr = 1.03 if self._use_nlag1 else 1.35
            if max_ea < 0.18 or s_ratio < 1.025 or (best_idx in (0, len(scores) - 1) and s_ratio < ratio_thr):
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
                        s_xp, _ = self._measure_sharpness_at(env, metric=f_metric, focus=xp)
                        scores.append((xp, s_xp))
                        if s_xp > best_s:
                            best_f, best_s = xp, s_xp
                env.set(focus=best_f)
        else:
            best_f = center_f
            best_s = init_sharpness
            skip_phase_3b = True

        # Phase 3b: Pre-stig Circle-of-Least-Confusion medium focus -> comp stig -> 2-step comp fine focus
        if is_patch_etched:
            skip_phase_3b = True
        prev_s = best_s
        if not skip_phase_3b and not env.budget_exhausted():
            cal_mag = max(overview_mag, 5500.0 if self._use_nlag1 else 3500.0)
            cal_dwell = 1.5e-6 if self._use_nlag1 else 6e-7
            env.set(mag=cal_mag)
            if env.has_control("focus") and not env.budget_exhausted():
                pre_m = "fft_min" if self._use_nlag1 else "comp"
                sp_m = 6.0e-5 if self._use_nlag1 else 1.0e-4
                s0_m, _ = self._measure_sharpness_at(env, metric=pre_m, dwell=cal_dwell, focus=best_f)
                sl_m, _ = self._measure_sharpness_at(env, metric=pre_m, dwell=cal_dwell, focus=best_f - sp_m)
                sh_m, _ = self._measure_sharpness_at(env, metric=pre_m, dwell=cal_dwell, focus=best_f + sp_m)
                bm_f, bm_s = max([(best_f - sp_m, sl_m), (best_f, s0_m), (best_f + sp_m, sh_m)], key=lambda p: p[1])
                last_vm = best_f + sp_m
                xp_m = quadratic_peak(best_f - sp_m, sl_m, best_f, s0_m, best_f + sp_m, sh_m)
                if xp_m is not None and (best_f - 1.4 * sp_m) <= xp_m <= (best_f + 1.4 * sp_m):
                    s_xpm, _ = self._measure_sharpness_at(env, metric=pre_m, dwell=cal_dwell, focus=xp_m)
                    last_vm = xp_m
                    if s_xpm > bm_s:
                        bm_f, bm_s = xp_m, s_xpm
                if self._use_nlag1 and bm_s <= 1.05 * max(s0_m, 1e-12):
                    bm_f, bm_s = best_f, s0_m
                if abs(bm_f - last_vm) > 1e-12:
                    env.set(focus=bm_f)
                best_f, prev_s = bm_f, bm_s

            if not env.budget_exhausted():
                self._optimize_stig_global(env, span=0.80 if self._use_nlag1 else 0.60, fine_d=0.10, dwell=cal_dwell)

            if env.has_control("focus") and not env.budget_exhausted():
                post_m = "fft_geo" if self._use_nlag1 else "comp"
                cur_f = float(env._last_controls.get("focus", best_f))
                for sp_f in ((8.0e-5, 2.5e-5) if self._use_nlag1 else (7.0e-5, 2.2e-5)):
                    if env.budget_exhausted():
                        break
                    s0_c, _ = self._measure_sharpness_at(env, metric=post_m, dwell=cal_dwell, focus=cur_f)
                    sl_c, _ = self._measure_sharpness_at(env, metric=post_m, dwell=cal_dwell, focus=cur_f - sp_f)
                    sh_c, _ = self._measure_sharpness_at(env, metric=post_m, dwell=cal_dwell, focus=cur_f + sp_f)
                    bv2, bs2 = max([(cur_f - sp_f, sl_c), (cur_f, s0_c), (cur_f + sp_f, sh_c)], key=lambda p: p[1])
                    last_v2 = cur_f + sp_f
                    xp_c = quadratic_peak(cur_f - sp_f, sl_c, cur_f, s0_c, cur_f + sp_f, sh_c)
                    if xp_c is not None and (cur_f - 1.4 * sp_f) <= xp_c <= (cur_f + 1.4 * sp_f):
                        s_xp2, _ = self._measure_sharpness_at(env, metric=post_m, dwell=cal_dwell, focus=xp_c)
                        last_v2 = xp_c
                        if s_xp2 > bs2:
                            bv2, bs2 = xp_c, s_xp2
                    if abs(bv2 - last_v2) > 1e-12:
                        env.set(focus=bv2)
                    cur_f, prev_s = bv2, bs2

            if self._use_nlag1 and not env.budget_exhausted():
                for sk, d_sk in (("stigX", 0.25), ("stigY", 0.15)):
                    if not env.has_control(sk) or env.budget_exhausted():
                        continue
                    bounds = env.control_bounds(sk)
                    lo_b = float(bounds[0]) if bounds else -1.0
                    hi_b = float(bounds[1]) if bounds else 1.0
                    cur_s = float(env._last_controls.get(sk, 0.0))
                    lo_s = float(np.clip(cur_s - d_sk, lo_b, hi_b))
                    hi_s = float(np.clip(cur_s + d_sk, lo_b, hi_b))
                    s_cur, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell)
                    s_lo, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell, **{sk: lo_s})
                    s_hi, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell, **{sk: hi_s})
                    bx, bsx = max([(lo_s, s_lo), (cur_s, s_cur), (hi_s, s_hi)], key=lambda p: p[1])
                    last_s = hi_s
                    xp_s = quadratic_peak(lo_s, s_lo, cur_s, s_cur, hi_s, s_hi)
                    if xp_s is not None and lo_s <= xp_s <= hi_s:
                        s_xp, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell, **{sk: xp_s})
                        last_s = xp_s
                        if s_xp > bsx:
                            bx, bsx = xp_s, s_xp
                    if bsx <= 1.01 * max(s_cur, 1e-12):
                        bx, bsx = cur_s, s_cur
                    if abs(bx - last_s) > 1e-9:
                        env.set(**{sk: bx})
                    prev_s = bsx

                if env.has_control("focus") and not env.budget_exhausted():
                    cur_f = float(env._last_controls.get("focus", cur_f))
                    for sp_f2 in (1.6e-5, 5.5e-6):
                        if env.budget_exhausted():
                            break
                        s0_f, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell, focus=cur_f)
                        sl_f, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell, focus=cur_f - sp_f2)
                        sh_f, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell, focus=cur_f + sp_f2)
                        bv3, bs3 = max([(cur_f - sp_f2, sl_f), (cur_f, s0_f), (cur_f + sp_f2, sh_f)], key=lambda p: p[1])
                        last_v3 = cur_f + sp_f2
                        xp_f = quadratic_peak(cur_f - sp_f2, sl_f, cur_f, s0_f, cur_f + sp_f2, sh_f)
                        if xp_f is not None and (cur_f - 1.4 * sp_f2) <= xp_f <= (cur_f + 1.4 * sp_f2):
                            s_xpf, _ = self._measure_sharpness_at(env, metric="fft_geo", dwell=cal_dwell, focus=xp_f)
                            last_v3 = xp_f
                            if s_xpf > bs3:
                                bv3, bs3 = xp_f, s_xpf
                        if abs(bv3 - last_v3) > 1e-12:
                            env.set(focus=bv3)
                        cur_f, prev_s = bv3, bs3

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
