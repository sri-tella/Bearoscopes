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


def fft_sector_stats(img_u16: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Return (tot, geo4, p0, p45, p90, p135) 2D FFT mid-band SNR above high-frequency shot noise."""
    arr_raw = np.asarray(img_u16, dtype=np.float32)
    h_raw, w_raw = arr_raw.shape[:2]
    if h_raw == 768 and w_raw == 1024:
        for _ in range(2):
            if np.array_equal(arr_raw[0::2, 0::2], arr_raw[1::2, 0::2]) and np.array_equal(arr_raw[0::2, 0::2], arr_raw[0::2, 1::2]):
                arr_raw = arr_raw[::2, ::2]
                h_raw, w_raw = arr_raw.shape[:2]
            else:
                break
    if h_raw < 96 or w_raw < 96:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    margin = 16 if (h_raw >= 256 and w_raw >= 256) else 8
    arr = arr_raw[margin:-margin, margin:-margin]
    arr = arr - float(np.mean(arr))
    h, w = arr.shape
    scale = min(h, w) / 352.0
    cached = _FFT_CACHE.get((h, w))
    if cached is None:
        win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        yy, xx = np.ogrid[:h, :w]
        dy = (yy - h // 2).astype(np.float32)
        dx = (xx - w // 2).astype(np.float32)
        rr = np.hypot(dy, dx)
        ang = np.arctan2(dy, dx) % math.pi
        p8 = math.pi / 8.0
        hi_mask = (rr >= 135.0 * scale) & (rr <= 172.0 * scale)
        band = (rr >= 18.0 * scale) & (rr <= 90.0 * scale)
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
    tot = max(float(np.mean(pwr[band])) / hmean - 1.0, 0.0)
    geo4 = (max(p0, 0.02) * max(p45, 0.02) * max(p90, 0.02) * max(p135, 0.02)) ** 0.25
    return tot, geo4, p0, p45, p90, p135


def directional_fft_quality(img_u16: np.ndarray) -> tuple[float, float, float]:
    """Return (geo4, p_min_ortho, p_max) checking both 2D sharpness and orthogonal spectral support."""
    _, geo4, p0, p45, p90, p135 = fft_sector_stats(img_u16)
    p_min_ortho = max(min(p0, p90), min(p45, p135))
    p_max = max(p0, p45, p90, p135)
    return geo4, p_min_ortho, p_max


def fft_sharpness(img_u16: np.ndarray, mode: str = "tot") -> float:
    """Hann-windowed 4-sector 2D FFT mid-band SNR above the high-frequency shot-noise floor."""
    arr_raw = np.asarray(img_u16, dtype=np.float32)
    h_raw, w_raw = arr_raw.shape[:2]
    if h_raw < 96 or w_raw < 96:
        return 0.0
    tot, geo4, p0, p45, p90, p135 = fft_sector_stats(arr_raw)
    if mode == "min":
        return min(p0, p90)
    if mode == "geo4":
        return geo4
    if mode == "geo":
        return max(math.sqrt(p0 * p90), math.sqrt(p45 * p135))
    return tot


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
        self._active_reduced_rsize: int = 0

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

    @staticmethod
    def _solve_3pt_opt(
        x_lo: float,
        y_lo: float,
        x0: float,
        y0: float,
        x_hi: float,
        y_hi: float,
        maximize: bool = True,
        bounds: tuple[float, float] | None = None,
        extrap_lim: tuple[float, float] | None = None,
    ) -> float:
        """Fit a quadratic through 3 probes (or pick best endpoint) within bounds."""
        pts = [(x_lo, y_lo), (x0, y0), (x_hi, y_hi)]
        best_x, _ = max(pts, key=lambda p: p[1]) if maximize else min(pts, key=lambda p: p[1])
        a, b, c = (y_lo, y0, y_hi) if maximize else (-y_lo, -y0, -y_hi)
        xp = quadratic_peak(x_lo, a, x0, b, x_hi, c)
        if xp is not None:
            e_lo, e_hi = extrap_lim if extrap_lim is not None else (x_lo, x_hi)
            if bounds:
                e_lo = max(float(bounds[0]), e_lo)
                e_hi = min(float(bounds[1]), e_hi)
            if e_lo <= xp <= e_hi:
                best_x = float(xp)
        return float(best_x)

    def _align_column_readouts(
        self,
        env: SEMEnvWrapper,
        final_mag: float | None = None,
    ) -> tuple[float, float, float]:
        """Phase 1: Multiplexed alignment of gun, aperture wobble, and stigmator centering via live readouts."""
        env.wait(0.1)
        ro0 = env._last_readouts or env.readouts()
        gun = float(ro0.get("gunTransmission", 1.0))
        panel0 = ro0.get("panel") or {}
        ap_px = _parse_px_metric(str(panel0.get("apMeta", "")))
        sc_px = _parse_px_metric(str(panel0.get("scMeta", "")))
        gun_log_floor = math.log(1e-12)
        gun_fn = lambda r: math.log(max(float(r.get("gunTransmission", 1.0)), 1e-12))
        ap_fn = lambda r: _parse_px_metric(str((r.get("panel") or {}).get("apMeta", ""))) ** 2
        sc_fn = lambda r: _parse_px_metric(str((r.get("panel") or {}).get("scMeta", ""))) ** 2

        mux_keys = ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")
        if (
            gun > 1e-12
            and (gun < 0.985 or ap_px > 0.5 or sc_px > 0.5)
            and all(env.has_control(k) for k in mux_keys)
            and not env.budget_exhausted()
        ):
            ctrl_now = env._last_controls
            base = {k: float(ctrl_now.get(k, 0.0)) for k in mux_keys}
            s0_gun = gun_fn(ro0)
            s0_ap = ap_fn(ro0)
            s0_sc = sc_fn(ro0)
            need_gun = gun < 0.985
            need_ap = ap_px > 0.5
            need_sc = sc_px > 0.5

            def _probe_pair(span_gt: float, span_ap: float, span_sc: float, axis: str) -> dict[str, float]:
                updates_lo: dict[str, float] = {}
                updates_hi: dict[str, float] = {}
                b_map: dict[str, tuple[float, float, float, float | None, bool, tuple[float, float] | None]] = {}
                if need_gt := need_gun:
                    gk = f"gt{axis}"
                    gb = env.control_bounds(gk)
                    g0 = base[gk]
                    glo = float(np.clip(g0 - span_gt, gb[0], gb[1])) if gb else (g0 - span_gt)
                    ghi = float(np.clip(g0 + span_gt, gb[0], gb[1])) if gb else (g0 + span_gt)
                    updates_lo[gk] = glo
                    updates_hi[gk] = ghi
                    b_map[gk] = (glo, g0, ghi, gb[0] if gb else None, True, (g0 - 2.2 * span_gt, g0 + 2.2 * span_gt))
                if need_ap:
                    ak = f"ap{axis}"
                    ab = env.control_bounds(ak)
                    a0 = base[ak]
                    alo = float(np.clip(a0 - span_ap, ab[0], ab[1])) if ab else (a0 - span_ap)
                    ahi = float(np.clip(a0 + span_ap, ab[0], ab[1])) if ab else (a0 + span_ap)
                    updates_lo[ak] = alo
                    updates_hi[ak] = ahi
                    b_map[ak] = (alo, a0, ahi, ab[0] if ab else None, False, (a0 - 2.2 * span_ap, a0 + 2.2 * span_ap))
                if need_sc:
                    sk = f"sc{axis}"
                    sb = env.control_bounds(sk)
                    c0 = base[sk]
                    clo = float(np.clip(c0 - span_sc, sb[0], sb[1])) if sb else (c0 - span_sc)
                    chi = float(np.clip(c0 + span_sc, sb[0], sb[1])) if sb else (c0 + span_sc)
                    updates_lo[sk] = clo
                    updates_hi[sk] = chi
                    b_map[sk] = (clo, c0, chi, sb[0] if sb else None, False, (c0 - 2.2 * span_sc, c0 + 2.2 * span_sc))
                if axis == "Y":
                    for xk in ("gtX", "apX", "scX"):
                        if xk in updates_lo or need_gt or need_ap or need_sc:
                            if (xk.startswith("gt") and need_gun) or (xk.startswith("ap") and need_ap) or (xk.startswith("sc") and need_sc):
                                updates_lo[xk] = base[xk]
                env.set(**updates_lo)
                w_lo = env.wait(0.1)
                ro_lo = (w_lo.get("readouts") if isinstance(w_lo, dict) else None) or env._last_readouts or env.readouts()
                env.set(**updates_hi)
                w_hi = env.wait(0.1)
                ro_hi = (w_hi.get("readouts") if isinstance(w_hi, dict) else None) or env._last_readouts or env.readouts()
                sol: dict[str, float] = {}
                if need_gt and f"gt{axis}" in b_map:
                    g_lo_y, g_hi_y = gun_fn(ro_lo), gun_fn(ro_hi)
                    if min(g_lo_y, s0_gun, g_hi_y) > gun_log_floor:
                        glo, g0, ghi, _, _, elim = b_map[f"gt{axis}"]
                        sol[f"gt{axis}"] = self._solve_3pt_opt(
                            glo, g_lo_y, g0, s0_gun, ghi, g_hi_y,
                            maximize=True, bounds=env.control_bounds(f"gt{axis}"), extrap_lim=elim,
                        )
                if need_ap and f"ap{axis}" in b_map:
                    alo, a0, ahi, _, _, elim = b_map[f"ap{axis}"]
                    sol[f"ap{axis}"] = self._solve_3pt_opt(
                        alo, ap_fn(ro_lo), a0, s0_ap, ahi, ap_fn(ro_hi),
                        maximize=False, bounds=env.control_bounds(f"ap{axis}"), extrap_lim=elim,
                    )
                if need_sc and f"sc{axis}" in b_map:
                    clo, c0, chi, _, _, elim = b_map[f"sc{axis}"]
                    sol[f"sc{axis}"] = self._solve_3pt_opt(
                        clo, sc_fn(ro_lo), c0, s0_sc, chi, sc_fn(ro_hi),
                        maximize=False, bounds=env.control_bounds(f"sc{axis}"), extrap_lim=elim,
                    )
                return sol

            sol_all: dict[str, Any] = {}
            sol_x = _probe_pair(0.30, 0.55, 0.55, "X")
            sol_all.update(sol_x)
            if not env.budget_exhausted():
                sol_y = _probe_pair(0.30, 0.55, 0.55, "Y")
                sol_all.update(sol_y)

            # Gun-shift probes using immediate readouts (no wait needed); apply solved ap/sc & reset gtY simultaneously
            if need_gun and not env.budget_exhausted():
                restore_base = {k: sol_all[k] for k in ("apX", "apY", "scX", "scY") if k in sol_all}
                restore_base["gtY"] = base["gtY"]
                for idx_gs, gsk in enumerate(("gsX", "gsY")):
                    if env.budget_exhausted():
                        break
                    gb = env.control_bounds(gsk)
                    c0 = base[gsk]
                    glo = float(np.clip(c0 - 0.30, gb[0], gb[1])) if gb else (c0 - 0.30)
                    ghi = float(np.clip(c0 + 0.30, gb[0], gb[1])) if gb else (c0 + 0.30)
                    req_lo = {gsk: glo}
                    if idx_gs == 0:
                        req_lo.update(restore_base)
                    else:
                        req_lo["gsX"] = base["gsX"]
                    env.set(**req_lo)
                    y_lo = gun_fn(env.readouts())
                    env.set(**{gsk: ghi})
                    y_hi = gun_fn(env.readouts())
                    if min(y_lo, s0_gun, y_hi) > gun_log_floor:
                        sol_all[gsk] = self._solve_3pt_opt(
                            glo, y_lo, c0, s0_gun, ghi, y_hi,
                            maximize=True, bounds=gb, extrap_lim=(c0 - 0.66, c0 + 0.66),
                        )

            if sol_all and not env.budget_exhausted():
                if final_mag is not None and len(sol_all) >= 4:
                    sol_all["mag"] = final_mag
                env.set(**sol_all)
                w_fin = env.wait(0.1)
                if isinstance(w_fin, dict) and isinstance(w_fin.get("readouts"), dict):
                    env._last_readouts = w_fin["readouts"]

        # Verify convergence and run targeted sequential fallback ONLY on any remaining misaligned group
        ro_chk = env._last_readouts or env.readouts()
        gun = float(ro_chk.get("gunTransmission", 1.0))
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
        if ap_px > 0.6:
            self._align_separable_group(env, ("apX", "apY"), span=0.45 if ap_px > 1.2 else 0.25, eval_fn=ap_fn, maximize=False)
            if _parse_px_metric(str(((env._last_readouts or {}).get("panel") or {}).get("apMeta", ""))) > 0.6:
                self._align_separable_group(env, ("apX", "apY"), span=0.20, eval_fn=ap_fn, maximize=False)

        panel = (env._last_readouts or {}).get("panel", {}) or {}
        sc_px = _parse_px_metric(str(panel.get("scMeta", "")))
        if sc_px > 0.6:
            self._align_separable_group(
                env,
                ("scX", "scY"),
                span=0.45 if sc_px > 1.2 else 0.25,
                eval_fn=sc_fn,
                maximize=False,
                final_extra={"mag": final_mag} if final_mag is not None and _parse_px_metric(str(panel.get("scMeta", ""))) <= 0.6 else None,
            )
            if _parse_px_metric(str(((env._last_readouts or {}).get("panel") or {}).get("scMeta", ""))) > 0.6:
                self._align_separable_group(
                    env,
                    ("scX", "scY"),
                    span=0.20,
                    eval_fn=sc_fn,
                    maximize=False,
                    final_extra={"mag": final_mag} if final_mag is not None else None,
                )
        if final_mag is not None and float(env._last_controls.get("mag", 0.0)) != final_mag:
            env.set(mag=final_mag)

        ro_final = env._last_readouts or env.readouts()
        panel_final = ro_final.get("panel", {}) or {}
        return (
            float(ro_final.get("gunTransmission", 1.0)),
            _parse_px_metric(str(panel_final.get("apMeta", ""))),
            _parse_px_metric(str(panel_final.get("scMeta", ""))),
        )

    def align_column_analytic(
        self,
        env: SEMEnvWrapper,
        final_mag: float | None = None,
    ) -> tuple[float, float, float]:
        """Fast 1-pass closed-form analytic column solver (gun + aperture + stig-centre)."""
        w0 = env.wait(0.15)
        ro0 = (w0.get("readouts") if isinstance(w0, dict) else None) or env._last_readouts or env.readouts()
        T0 = float(ro0.get("gunTransmission", 1.0))
        panel0 = ro0.get("panel", {}) or {}
        ap0_str = str(panel0.get("apMeta", ""))
        sc0_str = str(panel0.get("scMeta", ""))
        ap0 = _parse_px_metric(ap0_str) if "px" in ap0_str else 999.0
        sc0 = _parse_px_metric(sc0_str) if "px" in sc0_str else 999.0

        if T0 >= 0.985 and ap0 <= 0.5 and sc0 <= 0.5:
            if final_mag is not None and float(env._last_controls.get("mag", 0.0)) != final_mag:
                env.set(mag=final_mag)
            return T0, ap0, sc0

        mux_keys = ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")
        if T0 <= 1e-12 or not all(env.has_control(k) for k in mux_keys) or env.budget_exhausted():
            return self._align_column_readouts(env, final_mag=final_mag)

        if not all(k in env._last_controls for k in mux_keys):
            env.get()
        ctrl = env._last_controls
        base = {k: float(ctrl.get(k, 0.0)) for k in mux_keys}

        def _ro_vals(w_reply: Any) -> tuple[float, float, float]:
            r = (w_reply.get("readouts") if isinstance(w_reply, dict) else None) or env._last_readouts or env.readouts()
            p = r.get("panel", {}) or {}
            ap_s = str(p.get("apMeta", ""))
            sc_s = str(p.get("scMeta", ""))
            return (
                float(r.get("gunTransmission", 1.0)),
                _parse_px_metric(ap_s) if "px" in ap_s else 999.0,
                _parse_px_metric(sc_s) if "px" in sc_s else 999.0,
            )

        T_cur, ap_cur, sc_cur = T0, ap0, sc0
        for d_nom in (0.20, 0.10):
            if env.budget_exhausted():
                break
            d_map: dict[str, float] = {}
            for k in ("gtX", "gtY", "gsX", "gsY"):
                bnds = env.control_bounds(k)
                lo_b, hi_b = (float(bnds[0]), float(bnds[1])) if bnds else (-1.0, 1.0)
                prefer_neg = base[k] > 0.0
                if prefer_neg and base[k] - d_nom >= lo_b:
                    d_map[k] = -d_nom
                elif not prefer_neg and base[k] + d_nom <= hi_b:
                    d_map[k] = d_nom
                elif base[k] - d_nom >= lo_b:
                    d_map[k] = -d_nom
                elif base[k] + d_nom <= hi_b:
                    d_map[k] = d_nom
                else:
                    return self._align_column_readouts(env, final_mag=final_mag)
            for k in ("apX", "apY", "scX", "scY"):
                bnds = env.control_bounds(k)
                lo_b, hi_b = (float(bnds[0]), float(bnds[1])) if bnds else (-1.0, 1.0)
                d_sym = min(d_nom, hi_b - base[k], base[k] - lo_b)
                if d_sym < 0.04:
                    return self._align_column_readouts(env, final_mag=final_mag)
                d_map[k] = float(d_sym)

            env.set(gtX=base["gtX"] + d_map["gtX"], apX=base["apX"] + d_map["apX"], scX=base["scX"] + d_map["scX"])
            T1, ap1, sc1 = _ro_vals(env.wait(0.15))

            env.set(
                gtX=base["gtX"],
                gtY=base["gtY"] + d_map["gtY"],
                apX=base["apX"],
                apY=base["apY"] + d_map["apY"],
                scX=base["scX"],
                scY=base["scY"] + d_map["scY"],
            )
            T2, ap2, sc2 = _ro_vals(env.wait(0.15))

            env.set(
                gtY=base["gtY"],
                gsX=base["gsX"] + d_map["gsX"],
                apY=base["apY"],
                apX=base["apX"] - d_map["apX"],
                scY=base["scY"],
                scX=base["scX"] - d_map["scX"],
            )
            T3, ap3, sc3 = _ro_vals(env.wait(0.15))

            env.set(
                gsX=base["gsX"],
                gsY=base["gsY"] + d_map["gsY"],
                apX=base["apX"],
                apY=base["apY"] - d_map["apY"],
                scX=base["scX"],
                scY=base["scY"] - d_map["scY"],
            )
            T4, ap4, sc4 = _ro_vals(env.wait(0.15))

            sol: dict[str, float] = {k: base[k] for k in mux_keys}
            if T_cur > 1e-12 and T1 > 1e-12:
                sol["gtX"] = base["gtX"] + 0.5 * d_map["gtX"] + (0.06 / (2.0 * d_map["gtX"])) * math.log(T1 / T_cur)
            if T_cur > 1e-12 and T2 > 1e-12:
                sol["gtY"] = base["gtY"] + 0.5 * d_map["gtY"] + (0.06 / (2.0 * d_map["gtY"])) * math.log(T2 / T_cur)
            if T_cur > 1e-12 and T3 > 1e-12:
                sol["gsX"] = base["gsX"] + 0.5 * d_map["gsX"] + (0.10 / (2.0 * d_map["gsX"])) * math.log(T3 / T_cur)
            if T_cur > 1e-12 and T4 > 1e-12:
                sol["gsY"] = base["gsY"] + 0.5 * d_map["gsY"] + (0.10 / (2.0 * d_map["gsY"])) * math.log(T4 / T_cur)

            k2_apx = (ap1 * ap1 + ap3 * ap3 - 2.0 * ap_cur * ap_cur) / (2.0 * d_map["apX"] * d_map["apX"])
            k2_apy = (ap2 * ap2 + ap4 * ap4 - 2.0 * ap_cur * ap_cur) / (2.0 * d_map["apY"] * d_map["apY"])
            ks_ap = [v for v in (k2_apx, k2_apy) if v > 1.0]
            if ks_ap:
                k2_ap = sum(ks_ap) / len(ks_ap)
                sol["apX"] = base["apX"] - (ap1 * ap1 - ap3 * ap3) / (4.0 * d_map["apX"] * k2_ap)
                sol["apY"] = base["apY"] - (ap2 * ap2 - ap4 * ap4) / (4.0 * d_map["apY"] * k2_ap)

            k2_scx = (sc1 * sc1 + sc3 * sc3 - 2.0 * sc_cur * sc_cur) / (2.0 * d_map["scX"] * d_map["scX"])
            k2_scy = (sc2 * sc2 + sc4 * sc4 - 2.0 * sc_cur * sc_cur) / (2.0 * d_map["scY"] * d_map["scY"])
            ks_sc = [v for v in (k2_scx, k2_scy) if v > 0.25]
            if ks_sc:
                k2_sc = sum(ks_sc) / len(ks_sc)
                sol["scX"] = base["scX"] - (sc1 * sc1 - sc3 * sc3) / (4.0 * d_map["scX"] * k2_sc)
                sol["scY"] = base["scY"] - (sc2 * sc2 - sc4 * sc4) / (4.0 * d_map["scY"] * k2_sc)

            for k in mux_keys:
                bnds = env.control_bounds(k)
                if bnds:
                    sol[k] = float(np.clip(sol[k], bnds[0], bnds[1]))

            env.set(**sol)
            T_cur, ap_cur, sc_cur = _ro_vals(env.wait(0.15))
            base = dict(sol)
            if T_cur >= 0.985 and ap_cur <= 0.6 and sc_cur <= 0.6:
                if final_mag is not None and float(env._last_controls.get("mag", 0.0)) != final_mag:
                    env.set(mag=final_mag)
                return T_cur, ap_cur, sc_cur

        return self._align_column_readouts(env, final_mag=final_mag)

    def auto_brightness_contrast(
        self,
        env: SEMEnvWrapper,
        max_iters: int = 2,
        init_img: np.ndarray | None = None,
        verify: bool = True,
    ) -> np.ndarray:
        """Phase 2: Histogram-locked proportional brightness & contrast calibration."""
        if init_img is not None:
            img = init_img
        else:
            img, _ = env.acquire_fast(res="512x384", dwell=4e-7)
        for it_bc in range(max_iters):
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
            if (not verify) and it_bc == max_iters - 1:
                if not env.budget_exhausted():
                    env.set(brightness=new_br, contrast=new_ct)
                break
            img, _ = env.acquire_fast(res="512x384", dwell=4e-7, brightness=new_br, contrast=new_ct)
        return img

    def blank_region_escape_with_frame(self, env: SEMEnvWrapper) -> tuple[int, np.ndarray]:
        """Zoom out and step in a compact spiral if the FOV is empty noise, returning (escapes, last_img)."""
        escapes = 0
        img, ro = env.acquire_fast(res="512x384", dwell=4e-7)
        if _image_edge_activity(img) >= 0.08:
            return 0, img
        img, ro = env.acquire_fast(res="512x384", dwell=4e-7, mag=120)
        if _image_edge_activity(img) >= 0.08:
            return 1, img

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
        return escapes, img

    def blank_region_escape(self, env: SEMEnvWrapper) -> int:
        """Zoom out and step in a compact spiral if the FOV is empty noise."""
        escapes, _ = self.blank_region_escape_with_frame(env)
        return escapes

    def _measure_sharpness_at(
        self,
        env: SEMEnvWrapper,
        use_autocorr_only: bool = True,
        metric: str = "lag1",
        dwell: float = 6e-7,
        **controls: Any,
    ) -> tuple[float, np.ndarray]:
        rsize = int(getattr(self, "_active_reduced_rsize", 0) or 0)
        use_red = rsize > 0 and env.has_control("reduced") and env.has_control("rsize")
        if use_red:
            probe_dwell = min(float(dwell), 5e-7)
            img, _ = env.acquire_fast(res="1024x768", dwell=probe_dwell, reduced=True, rsize=rsize, **controls)
            bx0, by0, bw, bh = getattr(env, "last_stream_box", (0, 0, 1024, 768))
            if bw >= 1024 or bh >= 768:
                cw = max(96, int(round(1024 * rsize / 100.0)))
                ch = max(96, int(round(768 * rsize / 100.0)))
                bx0, by0, bw, bh = (1024 - cw) // 2, (768 - ch) // 2, cw, ch
            eval_img = img[by0 : by0 + bh, bx0 : bx0 + bw] if (bw >= 96 and bh >= 96) else img
        else:
            img, _ = env.acquire_fast(res="512x384", dwell=dwell, **controls)
            eval_img = img
        if metric in ("fft_tot", "fft_geo", "fft_geo4", "fft_min"):
            return fft_sharpness(eval_img, mode=metric[4:]), eval_img
        if metric == "nlag1":
            return masked_norm_lag1(eval_img), eval_img
        if metric == "iso":
            return masked_iso_autocov_lag1(eval_img), eval_img
        if metric == "lag1" and use_autocorr_only:
            return masked_autocov_lag1(eval_img), eval_img
        return compute_sharpness(eval_img), eval_img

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
        expand_steps: int = 2,
        reduced_rsize: int = 0,
    ) -> float:
        """Sweep focus across offsets around working distance (or center_focus) to lock onto a stepped surface."""
        ro = env._last_readouts or env.readouts()
        wd = float(((ro.get("stage") or {}).get("wd")) or 0.01)
        base_f = float(center_focus) if center_focus is not None else wd
        use_metric = metric or ("fft_tot" if getattr(self, "_use_nlag1", False) else "comp")
        pts: list[tuple[float, float]] = []
        last_set = float(env._last_controls.get("focus", base_f))
        lo_f = max(0.0015, wd - 1e-3)
        hi_f = min(0.04, wd + 1e-3)
        prev_rsize = int(getattr(self, "_active_reduced_rsize", 0) or 0)
        self._active_reduced_rsize = int(reduced_rsize)
        try:
            for df in offsets:
                if env.budget_exhausted():
                    break
                f_val = float(np.clip(base_f + float(df), lo_f, hi_f))
                sc, _ = self._measure_sharpness_at(env, metric=use_metric, dwell=dwell, focus=f_val)
                pts.append((f_val, sc))
                last_set = f_val
            if not pts:
                return last_set
            pts.sort(key=lambda p: p[0])
            bi = int(np.argmax([p[1] for p in pts]))
            rem_exp = int(max(0, expand_steps))
            while rem_exp > 0 and len(pts) >= 2 and (bi == 0 or bi == len(pts) - 1) and not env.budget_exhausted():
                if bi == 0:
                    step = max(pts[1][0] - pts[0][0], 1e-6)
                    f_ex = max(lo_f, pts[0][0] - step)
                else:
                    step = max(pts[-1][0] - pts[-2][0], 1e-6)
                    f_ex = min(hi_f, pts[-1][0] + step)
                if abs(f_ex - pts[bi][0]) <= 1e-9:
                    break
                sc_ex, _ = self._measure_sharpness_at(env, metric=use_metric, dwell=dwell, focus=f_ex)
                last_set = f_ex
                pts.append((f_ex, sc_ex))
                pts.sort(key=lambda p: p[0])
                bi = int(np.argmax([p[1] for p in pts]))
                rem_exp -= 1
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
                set_kw: dict[str, Any] = {"focus": bv}
                if reduced_rsize > 0 and env.has_control("reduced") and env._last_controls.get("reduced"):
                    set_kw["reduced"] = False
                env.set(**set_kw)
            elif reduced_rsize > 0 and env.has_control("reduced") and env._last_controls.get("reduced") and not env.budget_exhausted():
                env.set(reduced=False)
            return bv
        finally:
            self._active_reduced_rsize = prev_rsize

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
        cur_f = bf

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

    def fast_focus_stig_from_prior(
        self,
        env: SEMEnvWrapper,
        coarse_mag: float = 6000.0,
        fine_mag: float = 12000.0,
        dwell: float = 1.0e-6,
        prior_df: float = -8.5e-5,
        metric: str = "fft_geo4",
        refine_stig: bool = True,
        fine_stig: bool = True,
        reuse_stig: bool = True,
        recovery_thresh: float = 0.0,
        reduced_rsize: int = 0,
        coarse_stig_grid: tuple[float, ...] = (-0.8, -0.4, 0.0, 0.4, 0.8),
    ) -> float:
        """Low-dose WD-prior adaptive focus & stigmation calibration with session caching."""
        prev_rsize = int(getattr(self, "_active_reduced_rsize", 0) or 0)
        self._active_reduced_rsize = int(reduced_rsize)
        try:
            return self._fast_focus_stig_impl(
                env,
                coarse_mag=coarse_mag,
                fine_mag=fine_mag,
                dwell=dwell,
                prior_df=prior_df,
                metric=metric,
                refine_stig=refine_stig,
                fine_stig=fine_stig,
                reuse_stig=reuse_stig,
                recovery_thresh=recovery_thresh,
                coarse_stig_grid=coarse_stig_grid,
            )
        finally:
            self._active_reduced_rsize = prev_rsize
            if reduced_rsize > 0 and env.has_control("reduced") and env._last_controls.get("reduced") and not env.budget_exhausted():
                env.set(reduced=False)

    def _fast_focus_stig_impl(
        self,
        env: SEMEnvWrapper,
        *,
        coarse_mag: float,
        fine_mag: float,
        dwell: float,
        prior_df: float,
        metric: str,
        refine_stig: bool,
        fine_stig: bool,
        reuse_stig: bool,
        recovery_thresh: float,
        coarse_stig_grid: tuple[float, ...] = (-0.8, -0.4, 0.0, 0.4, 0.8),
    ) -> float:
        ro = env._last_readouts or env.readouts()
        wd = float(((ro.get("stage") or {}).get("wd")) or 0.01)
        det_k = str(env._last_controls.get("detector", ro.get("detector", "etd")))
        hv_k = int(round(float(env._last_controls.get("hv", ro.get("hv", 4000)))))
        mode_k = (det_k, hv_k)
        cal = env.optical_cal

        def _bounds(key: str) -> tuple[float, float]:
            b = env.control_bounds(key)
            return (float(b[0]), float(b[1])) if b else (-1.0, 1.0)

        def _bracket_3pt(
            key: str,
            center_v: float,
            step_v: float,
            sw_dwell: float,
            mag_v: float | None = None,
            extra_set: dict[str, Any] | None = None,
            expand: bool = True,
            max_expand: int = 1,
            hyst: float = 1.0,
            apply_final: bool = True,
        ) -> tuple[float, float]:
            lo_b, hi_b = _bounds(key) if key != "focus" else (max(0.0015, wd - 1e-3), min(0.04, wd + 1e-3))
            vals = sorted({float(np.clip(center_v + dv, lo_b, hi_b)) for dv in (-step_v, 0.0, step_v)})
            pts: list[tuple[float, float]] = []
            cur_v = float(env._last_controls.get(key, center_v))
            s_cur = 0.0
            for idx_v, fv in enumerate(vals):
                if env.budget_exhausted():
                    break
                kw: dict[str, Any] = {key: fv}
                if idx_v == 0:
                    if mag_v is not None and float(env._last_controls.get("mag", 0.0)) != mag_v:
                        kw["mag"] = mag_v
                    if extra_set:
                        kw.update(extra_set)
                sc, _ = self._measure_sharpness_at(env, metric=metric, dwell=sw_dwell, **kw)
                pts.append((fv, sc))
                if abs(fv - cur_v) < 1e-9:
                    s_cur = sc
            if not pts:
                return center_v, 0.0
            pts.sort(key=lambda p: p[0])
            bi = int(np.argmax([p[1] for p in pts]))
            rem_exp = int(max(0, max_expand))
            while expand and rem_exp > 0 and len(pts) >= 3 and (bi == 0 or bi == len(pts) - 1) and not env.budget_exhausted():
                if bi == 0:
                    fv_ex = float(np.clip(pts[0][0] - step_v, lo_b, hi_b))
                else:
                    fv_ex = float(np.clip(pts[-1][0] + step_v, lo_b, hi_b))
                if abs(fv_ex - pts[bi][0]) <= 1e-9:
                    break
                sc_ex, _ = self._measure_sharpness_at(env, metric=metric, dwell=sw_dwell, **{key: fv_ex})
                pts.append((fv_ex, sc_ex))
                pts.sort(key=lambda p: p[0])
                bi = int(np.argmax([p[1] for p in pts]))
                rem_exp -= 1
            bv, bs_loc = pts[bi]
            used_quad = False
            if 0 < bi < len(pts) - 1:
                xp = quadratic_peak(
                    pts[bi - 1][0], pts[bi - 1][1],
                    pts[bi][0], pts[bi][1],
                    pts[bi + 1][0], pts[bi + 1][1],
                )
                if xp is not None and pts[0][0] <= xp <= pts[-1][0]:
                    bv = float(xp)
                    used_quad = True
            if (not used_quad) and hyst > 1.0 and s_cur > 0.0 and bs_loc <= hyst * s_cur:
                bv, bs_loc = cur_v, s_cur
            tol = 1e-12 if key == "focus" else 1e-9
            if apply_final and abs(float(env._last_controls.get(key, bv)) - bv) > tol and not env.budget_exhausted():
                env.set(**{key: bv})
            return bv, bs_loc

        def _grid_1d(
            key: str,
            grid_vals: tuple[float, ...],
            sw_dwell: float,
            mag_v: float | None = None,
            extra_set: dict[str, Any] | None = None,
            apply_final: bool = True,
            allow_expand: bool = False,
        ) -> tuple[float, float]:
            lo_b, hi_b = _bounds(key) if key != "focus" else (max(0.0015, wd - 1e-3), min(0.04, wd + 1e-3))
            vals = sorted({float(np.clip(v, lo_b, hi_b)) for v in grid_vals})
            pts: list[tuple[float, float]] = []
            for idx_v, fv in enumerate(vals):
                if env.budget_exhausted():
                    break
                kw: dict[str, Any] = {key: fv}
                if idx_v == 0:
                    if mag_v is not None and float(env._last_controls.get("mag", 0.0)) != mag_v:
                        kw["mag"] = mag_v
                    if extra_set:
                        kw.update(extra_set)
                sc, _ = self._measure_sharpness_at(env, metric=metric, dwell=sw_dwell, **kw)
                pts.append((fv, sc))
            if not pts:
                return float(env._last_controls.get(key, 0.0)), 0.0
            pts.sort(key=lambda p: p[0])
            bi = int(np.argmax([p[1] for p in pts]))
            if allow_expand and len(pts) == 3 and bi in (0, 2) and not env.budget_exhausted():
                step_g = max(abs(pts[1][0] - pts[0][0]), abs(pts[2][0] - pts[1][0]), 0.1)
                fv_ex = float(np.clip(pts[0][0] - step_g if bi == 0 else pts[-1][0] + step_g, lo_b, hi_b))
                if abs(fv_ex - pts[bi][0]) > 1e-6:
                    sc_ex, _ = self._measure_sharpness_at(env, metric=metric, dwell=sw_dwell, **{key: fv_ex})
                    pts.append((fv_ex, sc_ex))
                    pts.sort(key=lambda p: p[0])
                    bi = int(np.argmax([p[1] for p in pts]))
            bv, bs_loc = pts[bi]
            if 0 < bi < len(pts) - 1:
                xp = quadratic_peak(
                    pts[bi - 1][0], pts[bi - 1][1],
                    pts[bi][0], pts[bi][1],
                    pts[bi + 1][0], pts[bi + 1][1],
                )
                if xp is not None and pts[0][0] <= xp <= pts[-1][0]:
                    bv = float(xp)
            tol = 1e-12 if key == "focus" else 1e-9
            if apply_final and abs(float(env._last_controls.get(key, bv)) - bv) > tol and not env.budget_exhausted():
                env.set(**{key: bv})
            return bv, bs_loc

        has_fx = env.has_control("focus")
        has_sx = env.has_control("stigX")
        has_sy = env.has_control("stigY")

        # Fast path: reuse verified stigmation across targets/candidates; run fine stig polish if requested
        if reuse_stig and cal.get("stig_verified") and has_fx:
            f_prior = float(cal.get("focus_by_mode", {}).get(mode_k, wd + prior_df))
            sx_cal = float(cal.get("stigX", 0.0))
            sy_cal = float(cal.get("stigY", 0.0))
            f_opt, bs = _bracket_3pt(
                "focus",
                f_prior,
                1.2e-5,
                dwell,
                mag_v=fine_mag,
                extra_set={"stigX": sx_cal, "stigY": sy_cal},
                expand=True,
                max_expand=2,
            )
            if refine_stig and fine_stig and not env.budget_exhausted():
                if has_sx and not env.budget_exhausted():
                    sx_cal, bs = _bracket_3pt("stigX", sx_cal, 0.12, dwell, mag_v=fine_mag, expand=True, max_expand=1, hyst=1.0, apply_final=not (has_sy or has_fx))
                if has_sy and not env.budget_exhausted():
                    sy_cal, bs = _bracket_3pt("stigY", sy_cal, 0.12, dwell, extra_set=({"stigX": sx_cal} if has_sx else None), expand=True, max_expand=1, hyst=1.0, apply_final=not has_fx)
                if has_fx and not env.budget_exhausted():
                    fx_p_extra = {"stigY": sy_cal} if has_sy else ({"stigX": sx_cal} if has_sx else None)
                    f_opt, bs = _bracket_3pt("focus", f_opt, 6.0e-6, dwell, extra_set=fx_p_extra, expand=True, max_expand=1)
                cal["stigX"] = float(env._last_controls.get("stigX", sx_cal))
                cal["stigY"] = float(env._last_controls.get("stigY", sy_cal))
            cal.setdefault("focus_by_mode", {})[mode_k] = f_opt
            return bs

        # First-time calibration: place focus at WD + prior_df (circle of least confusion),
        # calibrate stigX/stigY FIRST to avoid sagittal/tangential line-focus trapping, then sweep focus.
        f0 = wd + prior_df
        coarse_dwell = min(1.0e-6, dwell)
        f1 = f0
        sx1, sy1 = 0.0, 0.0
        bs = 0.0
        coarse_stig_grid_eff = tuple(coarse_stig_grid) if coarse_stig_grid else (-0.8, -0.4, 0.0, 0.4, 0.8)
        expand_grid = len(coarse_stig_grid_eff) == 3
        if refine_stig and (has_sx or has_sy):
            init_ctx: dict[str, Any] = {}
            if has_fx:
                init_ctx["focus"] = f0
            if has_sx and not env.budget_exhausted():
                ctx_sx = dict(init_ctx)
                if has_sy:
                    ctx_sx["stigY"] = 0.0
                sx1, bs = _grid_1d(
                    "stigX",
                    coarse_stig_grid_eff,
                    coarse_dwell,
                    mag_v=coarse_mag,
                    extra_set=ctx_sx,
                    apply_final=not (has_sy or has_fx),
                    allow_expand=expand_grid,
                )
            if has_sy and not env.budget_exhausted():
                ctx_sy = dict(init_ctx) if not has_sx else {"stigX": sx1}
                sy1, bs = _grid_1d(
                    "stigY",
                    coarse_stig_grid_eff,
                    coarse_dwell,
                    mag_v=(None if has_sx else coarse_mag),
                    extra_set=ctx_sy,
                    apply_final=not has_fx,
                    allow_expand=expand_grid,
                )
            if has_fx and not env.budget_exhausted():
                fx_extra = {"stigY": sy1} if has_sy else ({"stigX": sx1} if has_sx else None)
                f1, bs = _bracket_3pt("focus", f0, 2.5e-5, coarse_dwell, extra_set=fx_extra, expand=True, max_expand=2)
            # Off-prior safety fallback if true focus was far from prior_df: reset to f0 (circle of least confusion)
            if abs(f1 - f0) > 2.2e-5 and not env.budget_exhausted():
                if has_sx and not env.budget_exhausted():
                    sx1, bs = _bracket_3pt(
                        "stigX",
                        sx1,
                        0.35,
                        coarse_dwell,
                        extra_set=({"focus": f0} if has_fx else None),
                        expand=True,
                        max_expand=1,
                        apply_final=not (has_sy or has_fx),
                    )
                if has_sy and not env.budget_exhausted():
                    sy_ext: dict[str, Any] = {}
                    if has_sx:
                        sy_ext["stigX"] = sx1
                    elif has_fx:
                        sy_ext["focus"] = f0
                    sy1, bs = _bracket_3pt(
                        "stigY",
                        sy1,
                        0.35,
                        coarse_dwell,
                        extra_set=(sy_ext or None),
                        expand=True,
                        max_expand=1,
                        apply_final=not has_fx,
                    )
                if has_fx and not env.budget_exhausted():
                    fx_extra2 = {"stigY": sy1} if has_sy else ({"stigX": sx1} if has_sx else None)
                    f1, bs = _bracket_3pt("focus", f0, 2.0e-5, dwell, extra_set=fx_extra2, expand=True, max_expand=1)
        elif has_fx:
            init_extra: dict[str, Any] = {}
            if has_sx:
                init_extra["stigX"] = 0.0
            if has_sy:
                init_extra["stigY"] = 0.0
            f1, bs = _bracket_3pt("focus", f0, 2.5e-5, coarse_dwell, mag_v=coarse_mag, extra_set=init_extra, expand=True, max_expand=2)

        # Fine polish at fine_mag
        f_final = f1
        sx2, sy2 = sx1, sy1
        if fine_mag != coarse_mag and not env.budget_exhausted():
            if refine_stig and fine_stig:
                if has_sx and not env.budget_exhausted():
                    sx2, bs = _bracket_3pt("stigX", sx1, 0.12, dwell, mag_v=fine_mag, expand=True, max_expand=1, hyst=1.0, apply_final=not (has_sy or has_fx))
                if has_sy and not env.budget_exhausted():
                    sy2, bs = _bracket_3pt("stigY", sy1, 0.12, dwell, mag_v=(None if has_sx else fine_mag), extra_set=({"stigX": sx2} if has_sx else None), expand=True, max_expand=1, hyst=1.0, apply_final=not has_fx)
                if has_fx and not env.budget_exhausted():
                    fx_fine_extra = {"stigY": sy2} if has_sy else ({"stigX": sx2} if has_sx else None)
                    f_final, bs = _bracket_3pt("focus", f1, 6.0e-6, dwell, mag_v=(None if (has_sx or has_sy) else fine_mag), extra_set=fx_fine_extra, expand=True, max_expand=1)
            elif has_fx and not env.budget_exhausted():
                f_final, bs = _bracket_3pt("focus", f1, 6.0e-6, dwell, mag_v=fine_mag, expand=True, max_expand=1)
            if fine_mag >= 15000.0 and has_fx and not env.budget_exhausted():
                f_final, bs = _bracket_3pt("focus", f_final, 2.5e-6, dwell, mag_v=fine_mag, expand=False, max_expand=0)

        # Bounded recovery only if quality score is poor or focus trapped far off-prior AND plenty of actions remain
        if recovery_thresh > 0.0 and (bs < recovery_thresh or abs(f_final - f0) > 2.8e-5) and env.remaining_actions() >= 45 and not env.budget_exhausted():
            if env.budget_exhausted():
                f_rec = wd + prior_df
            else:
                f_rec = wd + prior_df
            rec_ctx: dict[str, Any] = {}
            if has_fx:
                rec_ctx["focus"] = f_rec
            if has_sx and not env.budget_exhausted():
                ctx_rec_sx = dict(rec_ctx)
                if has_sy:
                    ctx_rec_sx["stigY"] = 0.0
                sx2, bs = _grid_1d("stigX", coarse_stig_grid_eff, dwell, mag_v=coarse_mag, extra_set=ctx_rec_sx, apply_final=not (has_sy or has_fx), allow_expand=expand_grid)
            if has_sy and not env.budget_exhausted():
                ctx_rec_sy = dict(rec_ctx) if not has_sx else {"stigX": sx2}
                sy2, bs = _grid_1d("stigY", coarse_stig_grid_eff, dwell, mag_v=(None if has_sx else coarse_mag), extra_set=ctx_rec_sy, apply_final=not has_fx, allow_expand=expand_grid)
            if has_fx and not env.budget_exhausted():
                fx_rec_extra = {"stigY": sy2} if has_sy else ({"stigX": sx2} if has_sx else None)
                f_rec, bs = _bracket_3pt("focus", f_rec, 3.0e-5, dwell, extra_set=fx_rec_extra, expand=True, max_expand=2, apply_final=False)
            if has_fx and not env.budget_exhausted():
                f_final, bs = _bracket_3pt("focus", f_rec, 1.0e-5, dwell, mag_v=fine_mag, expand=True, max_expand=1)

        # Only cache calibrated stigmation when refine_stig actually ran and quality is valid.
        bs_ok = (bs >= 0.8) if metric == "fft_geo4" else (bs > 0.0)
        cal["stig_calibrated"] = bool(refine_stig and bs_ok)
        cal["stig_verified"] = bool(refine_stig and bs_ok)
        cal["stigX"] = float(env._last_controls.get("stigX", sx2))
        cal["stigY"] = float(env._last_controls.get("stigY", sy2))
        cal.setdefault("focus_by_mode", {})[mode_k] = float(env._last_controls.get("focus", f_final))
        return bs

    def fast_stig_at_prior_focus(
        self,
        env: SEMEnvWrapper,
        target_mag: float,
        *,
        metric: str = "fft_tot",
        do_stig: bool = True,
        focus_polish: bool = False,
        focus_span: float = 4.0e-6,
        stig_mag_cap: float = 5000.0,
        prior_df: float = -8.3e-5,
        dwell: float = 4e-7,
        reduced_rsize: int = 50,
        extra_set: dict[str, Any] | None = None,
        stig_x_min_gain: float = 0.02,
        stig_y_min_gain: float = 0.02,
        stig_y_span: float = 0.25,
        fine_pass: bool = False,
        fine_mag: float | None = None,
        fine_dwell: float = 6e-7,
        coarse_5pt: bool = False,
    ) -> tuple[float, float, float, np.ndarray | None]:
        """Optimize stigX/stigY at fixed WD+prior_df circle of least confusion; optional 3-pt focus polish."""
        ro = env._last_readouts or env.readouts()
        wd = float(((ro.get("stage") or {}).get("wd")) or 0.01)
        lo_f, hi_f = max(0.0015, wd - 1e-3), min(0.04, wd + 1e-3)
        f0 = float(np.clip(wd + prior_df, lo_f, hi_f))
        cal = env.optical_cal

        need_stig = bool(do_stig and target_mag > 1200.0 and not cal.get("stig_calibrated"))
        if not need_stig and not focus_polish:
            sx_c = float(cal.get("stigX", env._last_controls.get("stigX", 0.0)))
            sy_c = float(cal.get("stigY", env._last_controls.get("stigY", 0.0)))
            return f0, sx_c, sy_c, None

        has_fx = env.has_control("focus")
        has_sx = env.has_control("stigX")
        has_sy = env.has_control("stigY")

        def _bounds(key: str) -> tuple[float, float]:
            if key == "focus":
                return lo_f, hi_f
            b = env.control_bounds(key)
            return (float(b[0]), float(b[1])) if b else (-1.0, 1.0)

        last_img: np.ndarray | None = None
        prev_rsize = int(getattr(self, "_active_reduced_rsize", 0) or 0)
        self._active_reduced_rsize = int(reduced_rsize)
        try:
            def _probe_axis(
                key: str,
                vals: list[float],
                init_kw: dict[str, Any],
                exp_lo: float | None = None,
                exp_hi: float | None = None,
                min_gain: float = 0.0,
                probe_dwell: float | None = None,
                max_expand: int = 1,
            ) -> tuple[float, float]:
                nonlocal last_img
                use_dwell = dwell if probe_dwell is None else float(probe_dwell)
                lo_b, hi_b = _bounds(key)
                pts: list[tuple[float, float]] = []
                for idx_v, raw_v in enumerate(vals):
                    if env.budget_exhausted():
                        break
                    kw = dict(init_kw) if idx_v == 0 else {}
                    v_c = float(np.clip(raw_v, lo_b, hi_b))
                    kw[key] = v_c
                    sc, im_p = self._measure_sharpness_at(env, metric=metric, dwell=use_dwell, **kw)
                    last_img = im_p
                    pts.append((v_c, sc))
                if not pts:
                    return float(env._last_controls.get(key, 0.0)), 0.0
                v0, s0 = pts[0]
                pts.sort(key=lambda p: p[0])
                bi = int(np.argmax([p[1] for p in pts]))
                rem_exp = int(max(0, max_expand))
                if len(pts) >= 3:
                    step_f = abs(pts[1][0] - pts[0][0])
                    while rem_exp > 0 and bi in (0, len(pts) - 1) and not env.budget_exhausted():
                        nbr_s = max(pts[1 if bi == 0 else -2][1], 1e-12)
                        if pts[bi][1] <= 1.04 * nbr_s:
                            break
                        if len(pts) == 3 and ((bi == 0 and exp_lo is not None) or (bi == len(pts) - 1 and exp_hi is not None)):
                            v_ex = exp_lo if bi == 0 else exp_hi
                        else:
                            v_ex = (pts[0][0] - step_f) if bi == 0 else (pts[-1][0] + step_f)
                        v_ex = float(np.clip(v_ex, lo_b, hi_b))
                        if abs(v_ex - pts[bi][0]) <= (1e-9 if key == "focus" else 1e-5):
                            break
                        sc_ex, im_ex = self._measure_sharpness_at(env, metric=metric, dwell=use_dwell, **{key: v_ex})
                        last_img = im_ex
                        pts.append((v_ex, sc_ex))
                        pts.sort(key=lambda p: p[0])
                        bi = int(np.argmax([p[1] for p in pts]))
                        rem_exp -= 1
                s_min = min(p[1] for p in pts)
                s_max = pts[bi][1]
                if min_gain > 0.0 and s_max < (1.0 + float(min_gain)) * max(s0, 1e-12) and s_max < (1.0 + float(min_gain)) * max(s_min, 1e-12):
                    return float(np.clip(v0, lo_b, hi_b)), s_max
                if s_max <= 1.005 * max(s_min, 1e-12):
                    return float(np.clip(v0, lo_b, hi_b)), s_max
                bv = pts[bi][0]
                if 0 < bi < len(pts) - 1:
                    xp = quadratic_peak(
                        pts[bi - 1][0], pts[bi - 1][1],
                        pts[bi][0], pts[bi][1],
                        pts[bi + 1][0], pts[bi + 1][1],
                    )
                    if xp is not None and pts[0][0] <= xp <= pts[-1][0]:
                        bv = float(xp)
                return float(np.clip(bv, lo_b, hi_b)), s_max

            stig_mag = min(float(target_mag), float(stig_mag_cap)) if need_stig else float(target_mag)
            first_kw = dict(extra_set or {})
            first_kw["mag"] = stig_mag
            if has_fx:
                first_kw["focus"] = f0

            if need_stig and (has_sx or has_sy):
                max_stig_score = 0.0
                use_5pt = bool(coarse_5pt)
                if use_5pt:
                    x_grid = [0.0, -0.30, 0.30, -0.60, 0.60]
                    x_elo, x_ehi = -0.85, 0.85
                    y_grid = [0.0, -0.30, 0.30, -0.60, 0.60]
                    y_elo, y_ehi = -0.85, 0.85
                else:
                    y_sp = float(abs(stig_y_span))
                    x_grid = [0.0, -0.35, 0.35]
                    x_elo, x_ehi = -0.70, 0.70
                    y_grid = [0.0, -y_sp, y_sp]
                    y_elo, y_ehi = -2.0 * y_sp, 2.0 * y_sp

                if has_sx:
                    if has_sy:
                        first_kw["stigY"] = 0.0
                    sx_opt, sc_sx = _probe_axis(
                        "stigX",
                        x_grid,
                        first_kw,
                        exp_lo=x_elo,
                        exp_hi=x_ehi,
                        min_gain=stig_x_min_gain,
                    )
                    max_stig_score = max(max_stig_score, sc_sx)
                    kw_y: dict[str, Any] = {"stigX": sx_opt}
                else:
                    sx_opt = float(cal.get("stigX", 0.0))
                    kw_y = first_kw

                if has_sy and not env.budget_exhausted():
                    sy_opt, sc_sy = _probe_axis(
                        "stigY",
                        y_grid,
                        kw_y,
                        exp_lo=y_elo,
                        exp_hi=y_ehi,
                        min_gain=stig_y_min_gain,
                    )
                    max_stig_score = max(max_stig_score, sc_sy)
                    kw_f: dict[str, Any] = {"stigY": sy_opt}
                else:
                    sy_opt = float(cal.get("stigY", 0.0))
                    kw_f = {"stigX": sx_opt} if has_sx else {}

                eff_mag = stig_mag
                if fine_pass and not env.budget_exhausted():
                    f_mag = float(fine_mag) if fine_mag is not None else float(target_mag)
                    eff_mag = f_mag
                    if has_sx and not env.budget_exhausted():
                        kw_p2x: dict[str, Any] = {"mag": f_mag}
                        if has_sy:
                            kw_p2x["stigY"] = sy_opt
                        sx_opt, sc_p2x = _probe_axis(
                            "stigX",
                            [sx_opt, sx_opt - 0.12, sx_opt + 0.12],
                            kw_p2x,
                            exp_lo=sx_opt - 0.24,
                            exp_hi=sx_opt + 0.24,
                            min_gain=0.0,
                            probe_dwell=fine_dwell,
                        )
                        max_stig_score = max(max_stig_score, sc_p2x)
                    if has_sy and not env.budget_exhausted():
                        kw_p2y: dict[str, Any] = {"stigX": sx_opt} if has_sx else {"mag": f_mag}
                        sy_opt, sc_p2y = _probe_axis(
                            "stigY",
                            [sy_opt, sy_opt - 0.10, sy_opt + 0.10],
                            kw_p2y,
                            exp_lo=sy_opt - 0.20,
                            exp_hi=sy_opt + 0.20,
                            min_gain=0.0,
                            probe_dwell=fine_dwell,
                        )
                        max_stig_score = max(max_stig_score, sc_p2y)
                    kw_f = {"stigY": sy_opt} if has_sy else ({"stigX": sx_opt} if has_sx else {})

                if max_stig_score < 0.8 and has_sx and has_sy and not env.budget_exhausted():
                    rec_mag = min(float(stig_mag), 5000.0)
                    rec_dwell = max(float(dwell), 6e-7)
                    best_g: tuple[float, float, float] | None = None
                    grid_2d = (
                        (-0.5, -0.5), (-0.5, 0.0), (-0.5, 0.5),
                        (0.0, -0.5), (0.0, 0.0), (0.0, 0.5),
                        (0.5, -0.5), (0.5, 0.0), (0.5, 0.5),
                    )
                    for idx_g, (gx_v, gy_v) in enumerate(grid_2d):
                        if env.budget_exhausted():
                            break
                        g_kw: dict[str, Any] = {"stigX": gx_v, "stigY": gy_v}
                        if idx_g == 0:
                            g_kw["mag"] = rec_mag
                            if has_fx:
                                g_kw["focus"] = f0
                        sc_g, im_g = self._measure_sharpness_at(env, metric=metric, dwell=rec_dwell, **g_kw)
                        last_img = im_g
                        if best_g is None or sc_g > best_g[0]:
                            best_g = (sc_g, gx_v, gy_v)
                    if best_g is not None and best_g[0] > max(1.35 * max_stig_score, 1.5):
                        max_stig_score, sx_opt, sy_opt = best_g
                        f_mag = float(fine_mag) if fine_mag is not None else float(target_mag)
                        eff_mag = f_mag
                        sx_opt, sc_rx = _probe_axis(
                            "stigX",
                            [sx_opt, sx_opt - 0.15, sx_opt + 0.15],
                            {"mag": f_mag, **({"focus": f0} if has_fx else {}), "stigY": sy_opt},
                            exp_lo=sx_opt - 0.30,
                            exp_hi=sx_opt + 0.30,
                            min_gain=0.0,
                            probe_dwell=max(float(fine_dwell), 6e-7),
                        )
                        sy_opt, sc_ry = _probe_axis(
                            "stigY",
                            [sy_opt, sy_opt - 0.15, sy_opt + 0.15],
                            {"stigX": sx_opt},
                            exp_lo=sy_opt - 0.30,
                            exp_hi=sy_opt + 0.30,
                            min_gain=0.0,
                            probe_dwell=max(float(fine_dwell), 6e-7),
                        )
                        max_stig_score = max(max_stig_score, sc_rx, sc_ry)
                        kw_f = {"stigY": sy_opt}

                if focus_polish and float(target_mag) != eff_mag:
                    kw_f["mag"] = target_mag
                cal["stigX"] = sx_opt
                cal["stigY"] = sy_opt
                cal["stig_calibrated"] = bool(max_stig_score > (0.5 if metric == "fft_geo4" else 0.0))
            else:
                sx_opt = float(cal.get("stigX", env._last_controls.get("stigX", 0.0)))
                sy_opt = float(cal.get("stigY", env._last_controls.get("stigY", 0.0)))
                kw_f = dict(extra_set or {})
                kw_f["mag"] = target_mag
                if has_sx:
                    kw_f["stigX"] = sx_opt
                if has_sy:
                    kw_f["stigY"] = sy_opt

            if focus_polish and has_fx and not env.budget_exhausted():
                f_opt, _ = _probe_axis(
                    "focus",
                    [f0, f0 - focus_span, f0 + focus_span],
                    kw_f,
                    exp_lo=f0 - 2.0 * focus_span,
                    exp_hi=f0 + 2.0 * focus_span,
                    max_expand=2,
                )
            else:
                f_opt = f0

            return f_opt, sx_opt, sy_opt, last_img
        finally:
            self._active_reduced_rsize = prev_rsize

    def polish_stig_at_mag(
        self,
        env: SEMEnvWrapper,
        fine_mag: float,
        *,
        metric: str = "fft_geo4",
        prior_df: float = -8.3e-5,
        dwell: float = 6e-7,
        reduced_rsize: int = 50,
        extra_set: dict[str, Any] | None = None,
        span_x: float = 0.045,
        span_y: float = 0.045,
        max_expand: int = 2,
    ) -> tuple[float, float, float, np.ndarray | None]:
        """Run fine stigX & stigY polish around cached optical_cal at fine_mag using log-quadratic peak."""
        ro = env._last_readouts or env.readouts()
        wd = float(((ro.get("stage") or {}).get("wd")) or 0.01)
        lo_f, hi_f = max(0.0015, wd - 1e-3), min(0.04, wd + 1e-3)
        f0 = float(np.clip(wd + prior_df, lo_f, hi_f))
        cal = env.optical_cal
        sx_opt = float(cal.get("stigX", env._last_controls.get("stigX", 0.0)))
        sy_opt = float(cal.get("stigY", env._last_controls.get("stigY", 0.0)))
        has_fx = env.has_control("focus")
        has_sx = env.has_control("stigX")
        has_sy = env.has_control("stigY")
        if not (has_sx or has_sy):
            return f0, sx_opt, sy_opt, None

        last_img: np.ndarray | None = None
        prev_rsize = int(getattr(self, "_active_reduced_rsize", 0) or 0)
        self._active_reduced_rsize = int(reduced_rsize)
        try:
            def _polish_axis(key: str, c0: float, span: float, init_kw: dict[str, Any]) -> tuple[float, float]:
                nonlocal last_img
                b = env.control_bounds(key)
                lo_b, hi_b = (float(b[0]), float(b[1])) if b else (-1.0, 1.0)
                c0_c = float(np.clip(c0, lo_b, hi_b))
                probe_vals: list[float] = []
                for raw_v in (c0_c, c0_c - span, c0_c + span):
                    vc = float(np.clip(raw_v, lo_b, hi_b))
                    if all(abs(vc - pv) > 1e-5 for pv in probe_vals):
                        probe_vals.append(vc)
                pts: list[tuple[float, float]] = []
                for idx_v, v_c in enumerate(probe_vals):
                    if env.budget_exhausted():
                        break
                    kw = dict(init_kw) if idx_v == 0 else {}
                    kw[key] = v_c
                    sc, im_p = self._measure_sharpness_at(env, metric=metric, dwell=dwell, **kw)
                    last_img = im_p
                    pts.append((v_c, sc))
                if not pts:
                    return c0_c, 0.0
                pts.sort(key=lambda p: p[0])
                bi = int(np.argmax([p[1] for p in pts]))
                rem_exp = int(max(0, max_expand))
                while rem_exp > 0 and len(pts) >= 3 and bi in (0, len(pts) - 1) and not env.budget_exhausted():
                    nbr_s = max(pts[1 if bi == 0 else -2][1], 1e-12)
                    if pts[bi][1] <= 1.03 * nbr_s:
                        break
                    v_ex = float(np.clip(pts[0][0] - span if bi == 0 else pts[-1][0] + span, lo_b, hi_b))
                    if abs(v_ex - pts[bi][0]) <= 1e-5:
                        break
                    sc_ex, im_ex = self._measure_sharpness_at(env, metric=metric, dwell=dwell, **{key: v_ex})
                    last_img = im_ex
                    pts.append((v_ex, sc_ex))
                    pts.sort(key=lambda p: p[0])
                    bi = int(np.argmax([p[1] for p in pts]))
                    rem_exp -= 1
                s_min = min(p[1] for p in pts)
                s_max = pts[bi][1]
                if s_max <= 1.005 * max(s_min, 1e-12):
                    return c0_c, s_max
                bv = pts[bi][0]
                if 0 < bi < len(pts) - 1:
                    xp = quadratic_peak(
                        pts[bi - 1][0],
                        math.log(max(pts[bi - 1][1], 1e-6)),
                        pts[bi][0],
                        math.log(max(pts[bi][1], 1e-6)),
                        pts[bi + 1][0],
                        math.log(max(pts[bi + 1][1], 1e-6)),
                    )
                    if xp is None or not (pts[0][0] <= xp <= pts[-1][0]):
                        xp = quadratic_peak(
                            pts[bi - 1][0],
                            pts[bi - 1][1],
                            pts[bi][0],
                            pts[bi][1],
                            pts[bi + 1][0],
                            pts[bi + 1][1],
                        )
                    if xp is not None and pts[0][0] <= xp <= pts[-1][0]:
                        bv = float(xp)
                return float(np.clip(bv, lo_b, hi_b)), s_max

            init_x = dict(extra_set or {})
            init_x["mag"] = float(fine_mag)
            if has_fx:
                init_x["focus"] = f0
            if has_sy:
                init_x["stigY"] = sy_opt
            max_pol_score = 0.0
            if has_sx and not env.budget_exhausted():
                sx_opt, sc_px = _polish_axis("stigX", sx_opt, float(span_x), init_x)
                max_pol_score = max(max_pol_score, sc_px)
                init_y: dict[str, Any] = {"stigX": sx_opt}
            else:
                init_y = init_x
            if has_sy and not env.budget_exhausted():
                sy_opt, sc_py = _polish_axis("stigY", sy_opt, float(span_y), init_y)
                max_pol_score = max(max_pol_score, sc_py)

            cal["stigX"] = sx_opt
            cal["stigY"] = sy_opt
            if max_pol_score > 0.0:
                cal["stig_calibrated"] = bool(max_pol_score > (0.05 if metric == "fft_geo4" else 0.0))
            return f0, sx_opt, sy_opt, last_img
        finally:
            self._active_reduced_rsize = prev_rsize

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
        gun0 = float(ro0.get("gunTransmission", 0.0) or 0.0)
        panel0 = ro0.get("panel") or {}
        ap_txt0 = str(panel0.get("apMeta", ""))
        sc_txt0 = str(panel0.get("scMeta", ""))
        ap0 = _parse_px_metric(ap_txt0)
        sc0 = _parse_px_metric(sc_txt0)
        cur_sx0 = float(env._last_controls.get("stigX", 0.0) or 0.0)
        cur_sy0 = float(env._last_controls.get("stigY", 0.0) or 0.0)
        cur_f0 = float(env._last_controls.get("focus", wd) or wd)
        resumed_calibrated = (
            env.telemetry.server_actions_used > 0
            and gun0 >= 0.985
            and ("px" in ap_txt0 and ap0 <= 0.5)
            and ("px" in sc_txt0 and sc0 <= 0.5)
            and (abs(cur_sx0) > 0.05 or abs(cur_sy0) > 0.05)
        )
        # Fast remote Challenge 3.3 metrology path: optimal imaging mode + column alignment,
        # skipping slow (0, 0) blank-escape / Auto-BC / Phase 3a+3b sweeps.
        fast_metrology = (spec.track == "metrology" and env.is_remote)
        if fast_metrology:
            tk = spec.task_kind
            if tk in (
                TaskKind.MEMS_ELECTRODE_WIDTH,
                TaskKind.MEMS_ELECTRODE_PITCH,
                TaskKind.MEMS_ELECTRODE_GAP,
                TaskKind.MEMS_ELECTRODE_HEIGHT,
            ):
                # ETD 5 kV overview gives clean edge contrast for find_mems_comb_banks_checked;
                # comb measurements then switch to BSE 10 kV!
                m_det, m_hv, m_spot, m_sx, m_sy = "etd", 5000, 3, 0.0, 0.0
            elif tk in (
                TaskKind.PIC_GRATING_PITCH,
                TaskKind.PIC_GRATING_DUTY,
                TaskKind.PIC_SPIRAL_PITCH,
                TaskKind.PIC_CLADDING_RATIO,
            ):
                m_det, m_hv, m_spot, m_sx, m_sy = "bse", 25000, 4, 0.0, 0.0
            elif tk == TaskKind.ASIC_BOND_PAD:
                m_det, m_hv, m_spot, m_sx, m_sy = "bse", 20000, 4, 0.0, 480e-6
            elif tk in (
                TaskKind.ASIC_M1_WIDTH,
                TaskKind.ASIC_M2_WIDTH,
                TaskKind.ASIC_M3_WIDTH,
                TaskKind.ASIC_M4_WIDTH,
            ):
                m_det, m_hv, m_spot, m_sx, m_sy = "etd", 4000, 2, 0.0, 0.0
            else:
                # metalens and generic metrology
                m_det, m_hv, m_spot, m_sx, m_sy = "etd", 5000, 2, 0.0, 0.0

            baseline_m: dict[str, Any] = {
                "lowVac": False,
                "bdOn": False,
                "wobble": False,
                "tvScan": False,
                "smodX": False,
                "smodY": False,
                "xover": False,
                "rot": 0.0,
                "srot": 0.0,
                "tilt": 0.0,
                "bsX": 0.0,
                "bsY": 0.0,
                "stigX": cur_sx0 if resumed_calibrated else 0.0,
                "stigY": cur_sy0 if resumed_calibrated else 0.0,
                "focus": cur_f0 if resumed_calibrated else (wd - 8.3e-5),
                "mag": overview_mag if resumed_calibrated else 10000.0,
                "spot": m_spot,
                "hv": m_hv,
                "detector": m_det,
                "brightness": -4.0 if m_det == "bse" else 0.0,
                "contrast": 45.0 if m_det == "bse" else 50.0,
                "res": "512x384",
                "dwell": 4e-7,
                "reduced": False,
                "fastMove": False,
            }
            if not preserve_stage:
                baseline_m["stageX"] = m_sx
                baseline_m["stageY"] = m_sy
            if not resumed_calibrated and env.has_control("wd"):
                wd_b = env.control_bounds("wd")
                wd_min = float((ro0.get("stage") or {}).get("wdMin", 0.005))
                if 0.010 >= wd_min + 0.001 and (wd_b is None or wd_b[0] <= 0.010 <= wd_b[1]):
                    baseline_m["wd"] = 0.010
                    baseline_m["focus"] = 0.010 - 8.3e-5
            env.set(**baseline_m)
            gun_t, ap_px, sc_px = self.align_column_analytic(env, final_mag=None)
            ctrl_m = env._last_controls
            return AlignmentReport(
                actions_spent=env.telemetry.actions_used - start_actions,
                initial_sharpness=0.0,
                final_sharpness=0.0,
                gun_transmission=gun_t,
                ap_wobble_px=ap_px,
                sc_shift_px=sc_px,
                final_focus=float(ctrl_m.get("focus", wd - 8.3e-5)),
                final_stig_x=float(ctrl_m.get("stigX", 0.0)),
                final_stig_y=float(ctrl_m.get("stigY", 0.0)),
                blank_escapes=0,
                focus_curve=[],
            )

        baseline: dict[str, Any] = {
            "lowVac": False,
            "bdOn": False,
            "wobble": False,
            "tvScan": False,
            "smodX": False,
            "smodY": False,
            "xover": False,
            "rot": 0.0,
            "srot": 0.0,
            "tilt": 0.0 if is_cone else (spec.preferred_tilt_rad if spec.requires_tilt else 0.0),
            "bsX": 0.0,
            "bsY": 0.0,
            "stigX": cur_sx0 if resumed_calibrated else 0.0,
            "stigY": cur_sy0 if resumed_calibrated else 0.0,
            "focus": cur_f0 if resumed_calibrated else wd,
            "mag": overview_mag if resumed_calibrated else 10000.0,
            "spot": 2 if (is_cone or is_metalens_patch or is_track_defect) else (4 if spec.requires_bse_high_hv else 3),
            "hv": 1500 if is_cone else (25000 if spec.requires_bse_high_hv else (15000 if is_patch_etched else (4000 if is_low_hv_etd else 10000))),
            "detector": "bse" if (spec.requires_bse_high_hv or is_patch_etched or is_pad_crack) else "etd",
            "res": "512x384",
            "dwell": 4e-7,
            "reduced": False,
            "fastMove": False,
        }
        if resumed_calibrated:
            # Preserve prior settings as unverified hints only; never mark stig calibrated without live sharpness verification.
            env.optical_cal["stig_calibrated"] = False
            env.optical_cal["stig_verified"] = False
            env.optical_cal["stig_prior"] = (cur_sx0, cur_sy0)
            env.optical_cal["stigX"] = cur_sx0
            env.optical_cal["stigY"] = cur_sy0
            env.optical_cal.setdefault("focus_by_mode", {})[(str(baseline["detector"]), int(baseline["hv"]))] = cur_f0
        if not preserve_stage:
            baseline["stageX"] = 0.0
            baseline["stageY"] = 0.0
        env.set(**baseline)

        # Phase 1: Column alignment from live readout meters at 10,000x, then restore overview_mag
        gun_t, ap_px, sc_px = self._align_column_readouts(env, final_mag=overview_mag)
        if float(env._last_controls.get("mag", 0.0)) != overview_mag:
            env.set(mag=overview_mag)

        # Phase 2: Blank region escape + Auto-BC at 512x384 (reuse frame when no escape was needed)
        blank_escapes, img_esc = self.blank_region_escape_with_frame(env)
        if blank_escapes > 0:
            env.set(mag=overview_mag)
            img_esc = None
        fast_bc_task = is_cone or is_track_defect or is_metalens_patch or is_large_particle or is_pad_crack or is_gap_particle
        img_bc = self.auto_brightness_contrast(
            env,
            max_iters=(1 if fast_bc_task else 2),
            init_img=img_esc,
            verify=(not fast_bc_task),
        )
        init_sharpness = compute_sharpness(img_bc)
        self._use_nlag1 = False

        if fast_bc_task:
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
