"""Subpixel quantitative SEM metrology algorithms for all 16 Challenge 3.3 tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import numpy as np
from scipy.signal import find_peaks

from sem_agent.task_spec import TaskKind


@dataclass
class MetrologyResult:
    """Output of a metrology routine with confidence and diagnostic overlay."""

    value: float
    unit: str
    confidence: float
    annotated_rgb: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _to_u8(img_u16: np.ndarray) -> np.ndarray:
    arr = img_u16.astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    return np.clip((arr - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)


def _make_rgb(img_u16: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(_to_u8(img_u16), cv2.COLOR_GRAY2RGB)


def _to_norm(img_u16: np.ndarray) -> np.ndarray:
    arr = img_u16.astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    return np.clip((arr - float(lo)) / max(float(hi - lo), 1.0), 0.0, 1.0).astype(np.float32)


def _dominant_line_angle_deg(img_f: np.ndarray) -> float:
    """Return angle [deg] to rotate image so dominant linear features become vertical."""
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    # Dominant gradient direction (normal to stripes)
    theta = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
    # Rotate by -theta so gradient is along X (stripes along Y)
    deg = -math.degrees(theta)
    # Keep within [-45, 45] if stripes are nearly vertical or horizontal
    while deg > 45.0:
        deg -= 90.0
    while deg < -45.0:
        deg += 90.0
    return deg


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.2:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _subpixel_peak_1d(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    y1, y2, y3 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = y1 - 2.0 * y2 + y3
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (y1 - y3) / denom
    return float(idx) + float(np.clip(delta, -0.5, 0.5))


def _find_subpixel_edges(
    profile: np.ndarray,
    min_prominence_frac: float = 0.15,
    min_distance: int = 4,
) -> tuple[list[float], list[float]]:
    """Return (rising_edges_px, falling_edges_px) via Gaussian-smoothed gradient + 50% crossing."""
    p = profile.astype(np.float64)
    # Light smoothing only if noisy
    k = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    ps = np.convolve(p, k, mode="same")
    g = np.gradient(ps)
    g_scale = max(float(np.max(np.abs(g))), 1e-9)
    prom = min_prominence_frac * g_scale

    pos_peaks, _ = find_peaks(g, height=prom, prominence=prom, distance=min_distance)
    neg_peaks, _ = find_peaks(-g, height=prom, prominence=prom, distance=min_distance)

    def refine_edge(idx: int, sign: int) -> float:
        # Refine with 50% level crossing between local plateau levels if monotonic, else parabolic peak
        lo_win = max(0, idx - 6)
        hi_win = min(len(p), idx + 7)
        left_lvl = float(np.median(p[lo_win : max(lo_win + 1, idx - 1)]))
        right_lvl = float(np.median(p[min(len(p) - 1, idx + 2) : hi_win]))
        mid = 0.5 * (left_lvl + right_lvl)
        if abs(right_lvl - left_lvl) > 0.1 * (float(np.max(p)) - float(np.min(p)) + 1e-9):
            a = max(0, idx - 2)
            b = min(len(p) - 1, idx + 2)
            for j in range(a, b):
                if (sign > 0 and p[j] <= mid <= p[j + 1]) or (sign < 0 and p[j] >= mid >= p[j + 1]):
                    dv = p[j + 1] - p[j]
                    if abs(dv) > 1e-12:
                        return float(j) + float((mid - p[j]) / dv)
        return _subpixel_peak_1d(g if sign > 0 else -g, int(idx))

    rising = [refine_edge(int(i), +1) for i in pos_peaks]
    falling = [refine_edge(int(i), -1) for i in neg_peaks]
    return rising, falling


def _pair_alternating_edges(rising: list[float], falling: list[float]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Pair ordered rising/falling edges into bright intervals (r->f) and dark intervals (f->r)."""
    events = [(x, "R") for x in rising] + [(x, "F") for x in falling]
    events.sort(key=lambda e: e[0])
    bright: list[tuple[float, float]] = []
    dark: list[tuple[float, float]] = []
    for i in range(len(events) - 1):
        x0, t0 = events[i]
        x1, t1 = events[i + 1]
        if t0 == "R" and t1 == "F":
            bright.append((x0, x1))
        elif t0 == "F" and t1 == "R":
            dark.append((x0, x1))
    return bright, dark


def _extract_comb_profile(img_u16: np.ndarray, n_strips: int = 25) -> tuple[np.ndarray, float, int]:
    """Rotate MEMS comb vertical and take median across 25 parallel orthogonal strips."""
    norm = _to_norm(img_u16)
    ang = _dominant_line_angle_deg(norm)
    rot = _rotate_image(norm, ang)
    h, _ = rot.shape
    # Find row band with strongest horizontal gradient energy (the interdigitated fingers)
    gx = np.abs(cv2.Sobel(rot, cv2.CV_32F, 1, 0, ksize=3))
    row_energy = gx.mean(axis=1)
    active_rows = np.where(row_energy > 0.5 * float(np.max(row_energy)))[0]
    if len(active_rows) > 20:
        y0 = int(np.percentile(active_rows, 20))
        y1 = int(np.percentile(active_rows, 80))
    else:
        y0, y1 = h // 4, 3 * h // 4
    band = rot[y0:max(y0 + 25, y1), :]
    k = min(n_strips, max(1, band.shape[0]))
    strips = [s.mean(axis=0) for s in np.array_split(band, k, axis=0) if len(s) > 0]
    profile = np.median(np.stack(strips, axis=0), axis=0)
    y_mid = (y0 + max(y0 + 25, y1)) // 2
    return profile, ang, y_mid


def measure_mems_comb(img_u16: np.ndarray, pixel_m: float, mode: str = "width") -> MetrologyResult:
    """Measure MEMS comb finger width, narrow gap, or moving-to-moving pitch."""
    profile, ang, y_mid = _extract_comb_profile(img_u16)
    rising, falling = _find_subpixel_edges(profile, min_prominence_frac=0.18, min_distance=4)
    bright, dark = _pair_alternating_edges(rising, falling)

    widths_px = [b[1] - b[0] for b in bright if (b[1] - b[0]) > 2.0]
    gaps_px = [d[1] - d[0] for d in dark if (d[1] - d[0]) > 2.0]
    centers_px = [0.5 * (b[0] + b[1]) for b in bright if (b[1] - b[0]) > 2.0]

    vis = _make_rgb(img_u16)
    h, w = vis.shape[:2]
    for b in bright:
        cv2.line(vis, (int(round(b[0])), h // 3), (int(round(b[0])), 2 * h // 3), (0, 255, 0), 1)
        cv2.line(vis, (int(round(b[1])), h // 3), (int(round(b[1])), 2 * h // 3), (255, 160, 0), 1)

    caliper: tuple[float, float] | None = None
    if mode == "width":
        valid_b = [b for b in bright if (b[1] - b[0]) > 2.0]
        val_px = float(np.median(widths_px)) if widths_px else 0.0
        if valid_b:
            caliper = min(valid_b, key=lambda b: abs((b[1] - b[0]) - val_px))
        conf = min(0.98, 0.5 + 0.08 * len(widths_px))
    elif mode == "gap_narrow":
        valid_d = [d for d in dark if (d[1] - d[0]) > 2.0]
        if len(gaps_px) >= 2:
            med = float(np.median(gaps_px))
            low_g = [g for g in gaps_px if g <= med * 1.05]
            high_g = [g for g in gaps_px if g > med * 1.05]
            if high_g and (np.median(high_g) - np.median(low_g)) > 0.12 * med:
                val_px = float(np.median(low_g))
            else:
                val_px = float(np.min(gaps_px)) if len(gaps_px) <= 3 else float(np.percentile(gaps_px, 25))
        elif gaps_px:
            val_px = float(gaps_px[0])
        else:
            val_px = 0.0
        if valid_d:
            caliper = min(valid_d, key=lambda d: abs((d[1] - d[0]) - val_px))
        conf = min(0.96, 0.45 + 0.08 * len(gaps_px))
    elif mode == "moving_pitch":
        if len(centers_px) >= 3:
            p2 = [centers_px[i + 2] - centers_px[i] for i in range(len(centers_px) - 2)]
            val_px = float(np.median(p2))
            caliper = (centers_px[0], centers_px[2])
            conf = min(0.98, 0.55 + 0.07 * len(p2))
        elif len(centers_px) == 2 and len(gaps_px) >= 2:
            val_px = 2.0 * (centers_px[1] - centers_px[0])
            caliper = (centers_px[0], centers_px[1])
            conf = 0.70
        else:
            val_px = 0.0
            conf = 0.2
    else:
        raise ValueError(f"Unknown MEMS mode: {mode}")

    if caliper is not None:
        c0, c1 = int(round(caliper[0])), int(round(caliper[1]))
        cv2.line(vis, (c0, y_mid), (c1, y_mid), (255, 0, 0), 3)
        cv2.line(vis, (c0, y_mid - 16), (c0, y_mid + 16), (255, 0, 0), 2)
        cv2.line(vis, (c1, y_mid - 16), (c1, y_mid + 16), (255, 0, 0), 2)

    val_m = val_px * pixel_m
    cv2.putText(
        vis,
        f"MEMS {mode}: {val_m * 1e6:.3f} um ({val_px:.2f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=val_m,
        unit="m",
        confidence=conf if val_m > 0 else 0.1,
        annotated_rgb=vis,
        diagnostics={
            "angle_deg": ang,
            "n_fingers": len(widths_px),
            "n_gaps": len(gaps_px),
            "val_px": val_px,
        },
    )


def measure_tilt_height(img_u16: np.ndarray, pixel_m: float, tilt_rad: float) -> MetrologyResult:
    """Measure true vertical height of MEMS finger from tilted sidewall projection."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    # Sample individual columns (with 5-px horizontal averaging to suppress shot noise)
    # so staggered moving/fixed fingers never overlap in a single 1D profile.
    sidewall_spans: list[float] = []
    for x in range(max(4, w // 10), min(w - 4, 9 * w // 10), 8):
        col = cv2.GaussianBlur(norm[:, x - 3 : x + 4].mean(axis=1).reshape(-1, 1), (1, 5), 1.0).ravel()
        if float(np.max(col) - np.min(col)) < 0.25:
            continue
        rising, falling = _find_subpixel_edges(col, min_prominence_frac=0.15, min_distance=4)
        events = sorted([(y, "R") for y in rising] + [(y, "F") for y in falling], key=lambda e: e[0])
        for i in range(len(events) - 1):
            y0, t0 = events[i]
            y1, t1 = events[i + 1]
            span = y1 - y0
            if 6.0 <= span <= 0.65 * h and t0 == t1:
                sidewall_spans.append(span)

    h_proj_px = float(np.median(sidewall_spans)) if sidewall_spans else 0.0
    sin_t = max(abs(math.sin(tilt_rad)), 0.1)
    height_m = (h_proj_px * pixel_m) / sin_t

    vis = _make_rgb(img_u16)
    cv2.putText(
        vis,
        f"Tilt H: {height_m * 1e6:.3f} um (proj={h_proj_px:.2f} px, tilt={math.degrees(tilt_rad):.1f} deg)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=height_m,
        unit="m",
        confidence=0.90 if len(sidewall_spans) >= 4 else 0.25,
        annotated_rgb=vis,
        diagnostics={"h_proj_px": h_proj_px, "tilt_rad": tilt_rad, "n_cols": len(sidewall_spans)},
    )


def measure_grating(img_u16: np.ndarray, pixel_m: float, mode: str = "pitch") -> MetrologyResult:
    """Measure photonic grating coupler pitch [m] or duty cycle (tooth_width / pitch)."""
    norm = _to_norm(img_u16)
    ang = _dominant_line_angle_deg(norm)
    rot = _rotate_image(norm, ang)
    h, w = rot.shape
    profile = rot[h // 4 : 3 * h // 4, :].mean(axis=0)

    # 1D FFT pitch with Hann window + zero padding for high-precision frequency peak
    p0 = profile - float(np.mean(profile))
    win = np.hanning(len(p0))
    n_fft = len(p0) * 8
    mag = np.abs(np.fft.rfft(p0 * win, n=n_fft))
    min_bin = int(3 * 8)
    mag[:min_bin] = 0.0
    pk_bin = int(np.argmax(mag))
    pk_sub = _subpixel_peak_1d(np.log(mag + 1e-12), pk_bin)
    pitch_px = float(n_fft / max(pk_sub, 1.0))

    # Measure raised-tooth width: if strong SEM edge-brightening spikes exist above the interior
    # tooth plateau, use gradient-peak edges directly (immune to outer edge-halo widening).
    p_lo, p_hi = np.percentile(profile, (15.0, 82.0))
    has_edge_halo = float(np.percentile(profile, 98.0)) > float(p_hi) + 0.12 * max(float(p_hi - p_lo), 1e-6)
    rising, falling = _find_subpixel_edges(profile, min_prominence_frac=0.20, min_distance=4)
    bright, _ = _pair_alternating_edges(rising, falling)

    if has_edge_halo:
        # Use forward difference np.diff so sharp edge-brightening rims do not shift peaks outward
        g_p = np.diff(profile.astype(np.float64))
        g_sc = max(float(np.max(np.abs(g_p))), 1e-9)
        min_d = max(4, int(0.60 * pitch_px))
        rp, _ = find_peaks(g_p, height=0.25 * g_sc, prominence=0.25 * g_sc, distance=min_d)
        fp, _ = find_peaks(-g_p, height=0.25 * g_sc, prominence=0.25 * g_sc, distance=min_d)
        r_pk = [_subpixel_peak_1d(g_p, int(i)) + 0.5 for i in rp]
        f_pk = [_subpixel_peak_1d(-g_p, int(i)) + 0.5 for i in fp]
        b_pk, _ = _pair_alternating_edges(r_pk, f_pk)
        widths_px = [b[1] - b[0] for b in b_pk if 1.5 < (b[1] - b[0]) < pitch_px * 0.95]
    else:
        widths_px = [b[1] - b[0] for b in bright if 2.0 < (b[1] - b[0]) < pitch_px * 0.95]
    if len(bright) >= 3:
        centers = [0.5 * (b[0] + b[1]) for b in bright]
        edge_pitch = float(np.median(np.diff(centers)))
        if abs(edge_pitch - pitch_px) / max(pitch_px, 1.0) < 0.08:
            pitch_px = 0.5 * (pitch_px + edge_pitch)

    tooth_px = float(np.median(widths_px)) if widths_px else 0.5 * pitch_px
    duty = float(np.clip(tooth_px / max(pitch_px, 1e-6), 0.05, 0.95))
    pitch_m = pitch_px * pixel_m

    vis = _make_rgb(img_u16)
    for b in bright[:12]:
        cv2.line(vis, (int(round(b[0])), h // 3), (int(round(b[0])), 2 * h // 3), (0, 255, 0), 1)
        cv2.line(vis, (int(round(b[1])), h // 3), (int(round(b[1])), 2 * h // 3), (255, 160, 0), 1)

    if mode == "pitch":
        val, unit = pitch_m, "m"
        label = f"Grating pitch: {val * 1e9:.1f} nm ({pitch_px:.2f} px)"
    else:
        val, unit = duty, "ratio"
        label = f"Grating duty: {val:.4f} (tooth={tooth_px:.2f}, pitch={pitch_px:.2f})"
    cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return MetrologyResult(
        value=val,
        unit=unit,
        confidence=0.95 if len(widths_px) >= 3 else 0.65,
        annotated_rgb=vis,
        diagnostics={"pitch_px": pitch_px, "tooth_px": tooth_px, "duty": duty, "angle_deg": ang},
    )


def measure_periodic_pitch(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure turn-to-turn spacing of buried photonic spiral waveguide under metal heater."""
    norm = _to_norm(img_u16)
    low = cv2.GaussianBlur(norm, (0, 0), 15.0)
    hi = cv2.GaussianBlur(norm, (0, 0), 1.2)
    bp = (hi - low).astype(np.float32)

    h, w = bp.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    patch = bp[y0 : y0 + side, x0 : x0 + side]
    patch = patch - float(np.mean(patch))
    win2d = np.outer(np.hanning(side), np.hanning(side))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(patch * win2d)))

    cy, cx = side // 2, side // 2
    yy, xx = np.ogrid[:side, :side]
    rad = np.hypot(xx - cx, yy - cy)
    spec_masked = spec.copy()
    spec_masked[rad < 3.0] = 0.0
    max_val = float(np.max(spec_masked))
    cand_y, cand_x = np.where(spec_masked > 0.35 * max_val)
    rads = np.hypot(cand_x - cx, cand_y - cy)
    min_r = float(np.min(rads))
    near_fund = np.where(rads <= min_r * 1.18)[0]
    best_idx = near_fund[int(np.argmax(spec_masked[cand_y[near_fund], cand_x[near_fund]]))]
    py, px = int(cand_y[best_idx]), int(cand_x[best_idx])

    log_s = np.log(spec + 1e-12)
    px_sub = _subpixel_peak_1d(log_s[py, :], px)
    py_sub = _subpixel_peak_1d(log_s[:, px], py)
    f_fund = math.hypot(px_sub - cx, py_sub - cy)
    pitch_px = float(side / max(f_fund, 1e-6))
    pitch_m = pitch_px * pixel_m

    vis = _make_rgb(img_u16)
    cv2.putText(
        vis,
        f"Spiral pitch: {pitch_m * 1e6:.3f} um ({pitch_px:.2f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=pitch_m,
        unit="m",
        confidence=0.92,
        annotated_rgb=vis,
        diagnostics={"pitch_px": pitch_px, "f_fund": f_fund},
    )


def measure_cladding_ratio(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure ratio (oxide wall height / SiN waveguide block height) in photonic cladding window."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    wall_heights: list[tuple[int, float]] = []
    for x in range(max(4, w // 12), min(w - 4, 11 * w // 12), 4):
        col = cv2.GaussianBlur(norm[:, x - 2 : x + 3].mean(axis=1).reshape(-1, 1), (1, 3), 0.7).ravel()
        if float(np.max(col) - np.min(col)) < 0.25:
            continue
        rising, falling = _find_subpixel_edges(col, min_prominence_frac=0.14, min_distance=3)
        events = sorted([(y, "R") for y in rising] + [(y, "F") for y in falling], key=lambda e: e[0])
        for i in range(len(events) - 1):
            y0, t0 = events[i]
            y1, t1 = events[i + 1]
            span = y1 - y0
            if 3.0 <= span <= 0.55 * h and t0 == t1:
                wall_heights.append((x, span))

    if not wall_heights:
        ratio = 1.0
    else:
        spans = np.array([s for _, s in wall_heights], dtype=np.float64)
        c1 = float(np.percentile(spans, 10.0))
        c2 = float(np.percentile(spans, 90.0))
        lo = spans
        hi = spans
        for _ in range(10):
            mid = 0.5 * (c1 + c2)
            lo = spans[spans <= mid]
            hi = spans[spans > mid]
            if len(lo) == 0 or len(hi) == 0:
                break
            c1 = float(np.median(lo))
            c2 = float(np.median(hi))
        if len(lo) >= 3 and len(hi) >= 3 and c2 > c1 * 1.05:
            ratio = float(c2 / max(c1, 1e-6))
        else:
            med = float(np.median(spans))
            hi_s = spans[spans >= med]
            lo_s = spans[spans < med]
            ratio = float(np.median(hi_s) / max(np.median(lo_s), 1e-6)) if len(lo_s) else 1.0

    vis = _make_rgb(img_u16)
    cv2.putText(
        vis,
        f"Cladding ratio: {ratio:.4f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=float(ratio),
        unit="ratio",
        confidence=0.90 if wall_heights else 0.35,
        annotated_rgb=vis,
        diagnostics={"n_wall_samples": len(wall_heights), "ratio": ratio},
    )


def measure_bond_pad(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure full outer side length of square Al bond pad (including metal under passivation)."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    # Under high-HV BSE, outer Al pad is brighter than surrounding oxide/silicon substrate.
    # Project central strip along X and Y and take OUTERMOST strong rising/falling edges.
    prof_x = norm[h // 3 : 2 * h // 3, :].mean(axis=0)
    prof_y = norm[:, w // 3 : 2 * w // 3].mean(axis=1)

    rx, fx = _find_subpixel_edges(prof_x, min_prominence_frac=0.18, min_distance=10)
    ry, fy = _find_subpixel_edges(prof_y, min_prominence_frac=0.18, min_distance=10)

    side_x = (max(fx) - min(rx)) if (rx and fx and max(fx) > min(rx)) else 0.0
    side_y = (max(fy) - min(ry)) if (ry and fy and max(fy) > min(ry)) else 0.0

    candidates = [s for s in (side_x, side_y) if s > 20.0]
    side_px = float(np.mean(candidates)) if candidates else 0.0
    side_m = side_px * pixel_m

    vis = _make_rgb(img_u16)
    if rx and fx and ry and fy:
        cv2.rectangle(
            vis,
            (int(round(min(rx))), int(round(min(ry)))),
            (int(round(max(fx))), int(round(max(fy)))),
            (0, 255, 0),
            2,
        )
    cv2.putText(
        vis,
        f"Bond pad: {side_m * 1e6:.2f} um ({side_px:.1f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=side_m,
        unit="m",
        confidence=0.95 if len(candidates) == 2 and abs(side_x - side_y) < 0.08 * side_px else 0.65,
        annotated_rgb=vis,
        diagnostics={"side_x_px": side_x, "side_y_px": side_y},
    )


def measure_asic_band_track(img_u16: np.ndarray, pixel_m: float, band_index: int) -> MetrologyResult:
    """Measure width of an M1..M4 track in the stepped passivation window (1=leftmost .. 4=rightmost)."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    prof_x = norm[h // 4 : 3 * h // 4, :].mean(axis=0)

    # Locate all bright track intervals across X
    rising, falling = _find_subpixel_edges(prof_x, min_prominence_frac=0.15, min_distance=4)
    bright, _ = _pair_alternating_edges(rising, falling)
    tracks = [b for b in bright if (b[1] - b[0]) >= 3.0]

    # Group tracks into 4 bands along X if multiple tracks per band, or direct 4 bands
    vis = _make_rgb(img_u16)
    chosen_widths: list[float] = []
    if len(tracks) >= 4:
        centers = np.array([0.5 * (b[0] + b[1]) for b in tracks])
        widths = np.array([b[1] - b[0] for b in tracks])
        if len(tracks) == 4:
            band_tracks = [[tracks[i]] for i in range(4)]
        else:
            # Split into 4 contiguous groups by largest 3 gaps between track centers
            diffs = np.diff(centers)
            split_idx = sorted(np.argsort(diffs)[-3:].tolist())
            groups = np.split(np.arange(len(tracks)), [i + 1 for i in split_idx])
            band_tracks = [[tracks[j] for j in g] for g in groups]

        idx = int(np.clip(band_index - 1, 0, len(band_tracks) - 1))
        sel = band_tracks[idx]
        chosen_widths = [b[1] - b[0] for b in sel]
        band_u_px = float(np.mean([0.5 * (b[0] + b[1]) for b in sel]))
        for b in sel:
            cv2.line(vis, (int(round(b[0])), h // 3), (int(round(b[0])), 2 * h // 3), (0, 255, 0), 2)
            cv2.line(vis, (int(round(b[1])), h // 3), (int(round(b[1])), 2 * h // 3), (0, 255, 0), 2)
        val_px = float(np.median(chosen_widths))
        conf = 0.94
    else:
        band_u_px = float(w / 2.0)
        val_px = float(np.median([b[1] - b[0] for b in tracks])) if tracks else 0.0
        conf = 0.35

    val_m = val_px * pixel_m
    cv2.putText(
        vis,
        f"ASIC M{band_index}: {val_m * 1e6:.3f} um ({val_px:.2f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=val_m,
        unit="m",
        confidence=conf,
        annotated_rgb=vis,
        diagnostics={
            "n_total_tracks": len(tracks),
            "chosen_widths_px": chosen_widths,
            "val_px": val_px,
            "band_u_px": band_u_px,
        },
    )


def _fit_circle_ls(pts: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle fit returning (cx, cy, r)."""
    x = pts[:, 0]
    y = pts[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    sol, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    cx = -0.5 * sol[0]
    cy = -0.5 * sol[1]
    r = math.sqrt(max(cx * cx + cy * cy - sol[2], 1.0))
    return float(cx), float(cy), float(r)


def measure_circle_diameter(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure outside diameter of circular pillar-patterned metalens."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    # Texture envelope of pillar array via local std/gradient smoothing
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    grad_env = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), sigmaX=7.0)
    u8_env = np.clip(grad_env / max(float(np.max(grad_env)), 1e-6) * 255.0, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(u8_env, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    vis = _make_rgb(img_u16)
    if not contours:
        return MetrologyResult(0.0, "m", 0.1, vis, {"error": "no_contour"})

    largest = max(contours, key=cv2.contourArea)
    pts = largest.reshape(-1, 2).astype(np.float64)
    # Exclude points touching image frame border
    interior = (pts[:, 0] > 4) & (pts[:, 0] < w - 5) & (pts[:, 1] > 4) & (pts[:, 1] < h - 5)
    if np.count_nonzero(interior) >= 20:
        pts = pts[interior]

    cx, cy, r = _fit_circle_ls(pts)
    # 1-step outlier trim + refit
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    inliers = np.abs(dists - r) < max(6.0, 0.08 * r)
    if np.count_nonzero(inliers) >= 16:
        cx, cy, r = _fit_circle_ls(pts[inliers])

    # Refine radius using radial envelope profile across 72 angles
    # Use light blur (sigma=2.0) for radial edge localization so blur halo never inflates R!
    grad_fine = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), sigmaX=2.0)
    radii: list[float] = []
    r_lo = max(10.0, r * 0.85)
    r_hi = r * 1.15
    rs = np.linspace(r_lo, r_hi, 80)
    for theta in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False):
        xs = cx + rs * math.cos(theta)
        ys = cy + rs * math.sin(theta)
        valid = (xs >= 1) & (xs < w - 2) & (ys >= 1) & (ys < h - 2)
        if np.count_nonzero(valid) < 20:
            continue
        xi = np.rint(xs[valid]).astype(int)
        yi = np.rint(ys[valid]).astype(int)
        prof = grad_fine[yi, xi]
        # Peak of outward negative radial gradient locates true physical disk boundary
        dr = -np.gradient(cv2.GaussianBlur(prof.reshape(-1, 1), (1, 5), 1.0).ravel())
        pk_i = int(np.argmax(dr))
        if 1 <= pk_i < len(dr) - 1:
            sub = _subpixel_peak_1d(dr, pk_i)
            r_step = float(rs[valid][1] - rs[valid][0])
            radii.append(float(rs[valid][0] + sub * r_step))

    if len(radii) >= 16:
        r = float(np.median(radii))

    diam_px = 2.0 * r
    diam_m = diam_px * pixel_m
    cv2.circle(vis, (int(round(cx)), int(round(cy))), int(round(r)), (0, 255, 0), 2)
    cv2.putText(
        vis,
        f"Metalens D: {diam_m * 1e6:.2f} um ({diam_px:.1f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=diam_m,
        unit="m",
        confidence=0.94 if r > 25.0 else 0.4,
        annotated_rgb=vis,
        diagnostics={"cx": cx, "cy": cy, "r_px": r, "n_radial": len(radii)},
    )


def measure_lattice_period(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure principal-axis lattice period of uniform square pillar test array via 2D FFT."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    # Use central square crop to keep isotropic frequency bin spacing
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    patch = norm[y0 : y0 + side, x0 : x0 + side]
    patch = patch - float(np.mean(patch))
    win2d = np.outer(np.hanning(side), np.hanning(side))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(patch * win2d)))

    cy, cx = side // 2, side // 2
    yy, xx = np.ogrid[:side, :side]
    rad = np.hypot(xx - cx, yy - cy)

    # Suppress DC; find closest strong fundamental peak (rejects sqrt(2) diagonal & harmonics!)
    spec_masked = spec.copy()
    spec_masked[rad < 4.0] = 0.0
    max_val = float(np.max(spec_masked))
    cand_y, cand_x = np.where(spec_masked > 0.35 * max_val)
    # Pick candidate closest to DC (smallest reciprocal vector = fundamental principal axis!)
    rads = np.hypot(cand_x - cx, cand_y - cy)
    # Among candidates within 1.18x of min_r, pick the brightest to get exact fundamental peak
    min_r = float(np.min(rads))
    near_fund = np.where(rads <= min_r * 1.18)[0]
    best_idx = near_fund[int(np.argmax(spec_masked[cand_y[near_fund], cand_x[near_fund]]))]
    py, px = int(cand_y[best_idx]), int(cand_x[best_idx])

    # Subpixel 2D quadratic refinement in log-magnitude
    log_s = np.log(spec + 1e-12)
    px_sub = _subpixel_peak_1d(log_s[py, :], px)
    py_sub = _subpixel_peak_1d(log_s[:, px], py)
    f_fund = math.hypot(px_sub - cx, py_sub - cy)
    period_px = float(side / max(f_fund, 1e-6))
    period_m = period_px * pixel_m

    vis = _make_rgb(img_u16)
    cv2.putText(
        vis,
        f"Lattice period: {period_m * 1e9:.1f} nm ({period_px:.2f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=period_m,
        unit="m",
        confidence=0.96,
        annotated_rgb=vis,
        diagnostics={"period_px": period_px, "f_fund": f_fund, "side": side},
    )


def measure_pillar_diameter(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure median top diameter of pillars in uniform test field beside metalens."""
    norm = _to_norm(img_u16)
    smooth = cv2.GaussianBlur(norm, (0, 0), 0.9)
    u8 = np.clip(smooth * 255.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h, w = bw.shape
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    diams_px: list[float] = []
    vis = _make_rgb(img_u16)

    for lbl in range(1, n_lbl):
        x, y, bw_x, bw_y, area = stats[lbl]
        if x <= 3 or y <= 3 or (x + bw_x) >= w - 4 or (y + bw_y) >= h - 4:
            continue
        if area < 25 or area > 0.15 * h * w:
            continue
        perim = 2.0 * (bw_x + bw_y)
        aspect = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
        if aspect < 0.65:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        # Refine diameter via 50% crossing along X and Y through centroid
        r_est = math.sqrt(area / math.pi)
        pad = int(max(6, round(r_est * 1.8)))
        x0, x1 = max(0, int(round(cx)) - pad), min(w, int(round(cx)) + pad + 1)
        y0, y1 = max(0, int(round(cy)) - pad), min(h, int(round(cy)) + pad + 1)
        patch = smooth[y0:y1, x0:x1]
        bg = float(np.percentile(patch, 15))
        fg = float(np.percentile(patch, 92))
        if fg - bg < 0.2:
            continue
        half = 0.5 * (bg + fg)
        # Subpixel FWHM in X and Y slices around centroid
        cy_loc = int(round(cy)) - y0
        cx_loc = int(round(cx)) - x0
        px_slice = patch[cy_loc, :]
        py_slice = patch[:, cx_loc]

        def _fwhm(sl: np.ndarray) -> float | None:
            above = np.where(sl >= half)[0]
            if len(above) < 2 or above[0] == 0 or above[-1] == len(sl) - 1:
                return None
            i0 = int(above[0])
            i1 = int(above[-1])
            left = i0 - 1 + (half - sl[i0 - 1]) / max(sl[i0] - sl[i0 - 1], 1e-9)
            right = i1 + (half - sl[i1]) / min(sl[i1 + 1] - sl[i1], -1e-9)
            return float(right - left)

        dx = _fwhm(px_slice)
        dy = _fwhm(py_slice)
        if dx and dy and 3.0 < dx < 2.0 * pad and 3.0 < dy < 2.0 * pad:
            d_mean = 0.5 * (dx + dy)
            diams_px.append(d_mean)
            cv2.circle(vis, (int(round(cx)), int(round(cy))), int(round(d_mean / 2.0)), (0, 255, 0), 1)

    diam_px = float(np.median(diams_px)) if diams_px else 0.0
    diam_m = diam_px * pixel_m
    cv2.putText(
        vis,
        f"Pillar D: {diam_m * 1e9:.1f} nm ({diam_px:.2f} px, n={len(diams_px)})",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=diam_m,
        unit="m",
        confidence=min(0.97, 0.45 + 0.05 * len(diams_px)) if diams_px else 0.15,
        annotated_rgb=vis,
        diagnostics={"n_pillars": len(diams_px), "diam_px": diam_px},
    )


def run_metrology(
    task_kind: TaskKind,
    img_u16: np.ndarray,
    pixel_m: float,
    tilt_rad: float = 0.0,
) -> MetrologyResult:
    """Dispatch to the task-specific metrology routine."""
    if task_kind == TaskKind.MEMS_ELECTRODE_WIDTH:
        return measure_mems_comb(img_u16, pixel_m, mode="width")
    if task_kind == TaskKind.MEMS_ELECTRODE_GAP:
        return measure_mems_comb(img_u16, pixel_m, mode="gap_narrow")
    if task_kind == TaskKind.MEMS_ELECTRODE_PITCH:
        return measure_mems_comb(img_u16, pixel_m, mode="moving_pitch")
    if task_kind == TaskKind.MEMS_ELECTRODE_HEIGHT:
        return measure_tilt_height(img_u16, pixel_m, tilt_rad=tilt_rad)
    if task_kind == TaskKind.PIC_GRATING_PITCH:
        return measure_grating(img_u16, pixel_m, mode="pitch")
    if task_kind == TaskKind.PIC_GRATING_DUTY:
        return measure_grating(img_u16, pixel_m, mode="duty")
    if task_kind == TaskKind.PIC_SPIRAL_PITCH:
        return measure_periodic_pitch(img_u16, pixel_m)
    if task_kind == TaskKind.PIC_CLADDING_RATIO:
        return measure_cladding_ratio(img_u16, pixel_m)
    if task_kind == TaskKind.ASIC_BOND_PAD:
        return measure_bond_pad(img_u16, pixel_m)
    if task_kind == TaskKind.ASIC_M1_WIDTH:
        return measure_asic_band_track(img_u16, pixel_m, band_index=1)
    if task_kind == TaskKind.ASIC_M2_WIDTH:
        return measure_asic_band_track(img_u16, pixel_m, band_index=2)
    if task_kind == TaskKind.ASIC_M3_WIDTH:
        return measure_asic_band_track(img_u16, pixel_m, band_index=3)
    if task_kind == TaskKind.ASIC_M4_WIDTH:
        return measure_asic_band_track(img_u16, pixel_m, band_index=4)
    if task_kind == TaskKind.LENS_DIAMETER:
        return measure_circle_diameter(img_u16, pixel_m)
    if task_kind == TaskKind.LENS_LATTICE_PERIOD:
        return measure_lattice_period(img_u16, pixel_m)
    if task_kind == TaskKind.LENS_PILLAR_DIAMETER:
        return measure_pillar_diameter(img_u16, pixel_m)
    # Fallback generic width measurement
    return measure_grating(img_u16, pixel_m, mode="pitch")
