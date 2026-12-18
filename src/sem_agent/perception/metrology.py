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


def _extract_comb_profile(img_u16: np.ndarray, n_strips: int = 25) -> tuple[np.ndarray, float, int, bool]:
    """Orient MEMS comb fingers vertically and take median across 25 parallel orthogonal strips."""
    norm = _to_norm(img_u16)
    gx_abs = np.abs(cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3))
    gy_abs = np.abs(cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3))
    row_prof_std = float(np.std(np.mean(norm, axis=1)))
    col_prof_std = float(np.std(np.mean(norm, axis=0)))
    transposed = bool(
        (float(np.mean(gy_abs)) > 1.2 * float(np.mean(gx_abs)))
        or (row_prof_std > 2.0 * max(col_prof_std, 1e-6))
    )
    if transposed:
        norm = norm.T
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
    return profile, ang, y_mid, transposed


def _filter_noise_intervals(intervals: list[tuple[float, float]], min_px: float = 4.0) -> list[tuple[float, float]]:
    base = [iv for iv in intervals if (iv[1] - iv[0]) >= min_px]
    if not base:
        base = [iv for iv in intervals if (iv[1] - iv[0]) > 2.0]
    if len(base) > 2:
        med = float(np.median([iv[1] - iv[0] for iv in base]))
        filt = [iv for iv in base if (iv[1] - iv[0]) >= 0.35 * med]
        if filt:
            return filt
    return base


def measure_mems_comb(img_u16: np.ndarray, pixel_m: float, mode: str = "width") -> MetrologyResult:
    """Measure MEMS comb finger width, narrow gap, or moving-to-moving pitch."""
    profile, ang, y_mid, transposed = _extract_comb_profile(img_u16)
    p = profile.astype(np.float64)
    n_p = len(p)

    # Segment contiguous Si finger bodies above the trench-to-plateau midpoint so sharp
    # ETD/BSE edge-brightening rims (~5 px) never split a wide finger into two thin peaks.
    i_dark = float(np.percentile(p, 10.0))
    p90 = float(np.percentile(p, 90.0))
    above_seed = p[p > 0.5 * (i_dark + p90)]
    i_plat = min(p90, float(np.median(above_seed))) if above_seed.size >= 8 else p90
    thr = i_dark + 0.45 * max(i_plat - i_dark, 1e-6)
    fg = cv2.morphologyEx(
        (p > thr).astype(np.uint8).reshape(1, -1),
        cv2.MORPH_CLOSE,
        np.ones((1, 3), np.uint8),
    ).ravel() > 0

    raw_runs: list[tuple[float, float]] = []
    idx_fg = np.where(fg)[0]
    if idx_fg.size >= 4:
        for seg in np.split(idx_fg, np.where(np.diff(idx_fg) > 1)[0] + 1):
            if len(seg) >= 4:
                raw_runs.append((float(seg[0]), float(seg[-1] + 1)))
    runs_filt = _filter_noise_intervals(raw_runs, min_px=4.0) if raw_runs else []

    g_prof = np.gradient(
        cv2.GaussianBlur(p.reshape(1, -1).astype(np.float32), (3, 1), 0.7).ravel().astype(np.float64)
    )
    all_bright: list[tuple[float, float]] = []
    interior_bright: list[tuple[float, float]] = []
    for r0, r1 in runs_filt:
        i0 = int(round(r0))
        i1 = int(round(r1)) - 1
        l0, l1 = max(1, i0 - 5), min(n_p - 1, max(i0 - 4, i0 + 5))
        r0_w, r1_w = max(1, i1 - 5), min(n_p - 1, max(i1 - 4, i1 + 5))
        x_l = _subpixel_peak_1d(g_prof, l0 + int(np.argmax(g_prof[l0:l1])))
        x_r = _subpixel_peak_1d(-g_prof, r0_w + int(np.argmin(g_prof[r0_w:r1_w])))
        if x_r > x_l + 2.0:
            iv = (x_l, x_r)
            all_bright.append(iv)
            if i0 > 2 and i1 < n_p - 3:
                interior_bright.append(iv)

    if len(all_bright) >= 1:
        bright = _filter_noise_intervals(interior_bright if interior_bright else all_bright)
        raw_gaps = [(all_bright[i][1], all_bright[i + 1][0]) for i in range(len(all_bright) - 1)]
        dark = _filter_noise_intervals(raw_gaps)
    else:
        rising, falling = _find_subpixel_edges(profile, min_prominence_frac=0.18, min_distance=4)
        bright_raw, dark_raw = _pair_alternating_edges(rising, falling)
        bright = _filter_noise_intervals(bright_raw)
        dark = _filter_noise_intervals(dark_raw)

    widths_px = [b[1] - b[0] for b in bright]
    gaps_px = [d[1] - d[0] for d in dark]
    centers_px = [0.5 * (b[0] + b[1]) for b in bright]

    vis = _make_rgb(img_u16)
    h, w = vis.shape[:2]
    for b in bright:
        if transposed:
            cv2.line(vis, (w // 3, int(round(b[0]))), (2 * w // 3, int(round(b[0]))), (0, 255, 0), 1)
            cv2.line(vis, (w // 3, int(round(b[1]))), (2 * w // 3, int(round(b[1]))), (255, 160, 0), 1)
        else:
            cv2.line(vis, (int(round(b[0])), h // 3), (int(round(b[0])), 2 * h // 3), (0, 255, 0), 1)
            cv2.line(vis, (int(round(b[1])), h // 3), (int(round(b[1])), 2 * h // 3), (255, 160, 0), 1)

    caliper: tuple[float, float] | None = None
    if mode == "width":
        val_px = float(np.median(widths_px)) if widths_px else 0.0
        if bright:
            caliper = min(bright, key=lambda b: abs((b[1] - b[0]) - val_px))
        conf = min(0.98, 0.5 + 0.08 * len(widths_px))
    elif mode == "gap_narrow":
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
        if dark:
            caliper = min(dark, key=lambda d: abs((d[1] - d[0]) - val_px))
        conf = min(0.96, 0.45 + 0.08 * len(gaps_px))
    elif mode == "moving_pitch":
        if len(centers_px) >= 3:
            p2 = [centers_px[i + 2] - centers_px[i] for i in range(len(centers_px) - 2)]
            val_px = float(np.median(p2))
            caliper = (centers_px[0], centers_px[2])
            conf = min(0.98, 0.55 + 0.07 * len(p2))
        elif len(centers_px) == 2 and len(gaps_px) >= 2 and widths_px:
            val_px = 2.0 * float(np.median(widths_px)) + float(min(gaps_px)) + float(max(gaps_px))
            caliper = (centers_px[0], centers_px[1])
            conf = 0.78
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
        if transposed:
            cv2.line(vis, (y_mid, c0), (y_mid, c1), (255, 0, 0), 3)
        else:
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
            "transposed": transposed,
            "n_fingers": len(widths_px),
            "n_gaps": len(gaps_px),
            "widths_px": [round(float(v), 3) for v in widths_px],
            "gaps_px": [round(float(v), 3) for v in gaps_px],
            "val_px": val_px,
        },
    )


def measure_tilt_height(img_u16: np.ndarray, pixel_m: float, tilt_rad: float) -> MetrologyResult:
    """Measure true vertical height of SOI MEMS structure from tilted sidewall projection."""
    arr = np.asarray(img_u16, dtype=np.float64)
    norm = _to_norm(img_u16)
    h, w = norm.shape
    sin_t = max(abs(math.sin(tilt_rad)), 0.1)
    vis = _make_rgb(img_u16)

    # Primary path: rot=0 horizontal comb-finger sidewall facing the detector across wide gap.
    # Unoccluded by adjacent proof-mass rims or narrow-gap shadows across 2-15 um heights.
    prof_comb = np.median(arr[:, max(16, w // 4) : min(w - 16, 3 * w // 4)], axis=1)
    col_med_c = np.median(arr[max(16, h // 4) : min(h - 16, 3 * h // 4), :], axis=0)
    row_std_c = float(np.std(prof_comb))
    col_std_c = float(np.std(col_med_c))
    if row_std_c > 2.2 * max(col_std_c, 1.0):
        p20_c, p85_c = np.percentile(prof_comb, (20.0, 85.0))
        thr_top = float(p20_c) + 0.58 * max(float(p85_c - p20_c), 1.0)
        prof_sm = cv2.GaussianBlur(prof_comb.reshape(-1, 1).astype(np.float32), (1, 3), 0.8).ravel().astype(np.float64)
        idx_c = np.where(prof_sm > thr_top)[0]
        raw_runs = [
            (int(r[0]), int(r[-1]))
            for r in (np.split(idx_c, np.where(np.diff(idx_c) > 2)[0] + 1) if idx_c.size else [])
            if len(r) >= 12 and r[0] > 12 and r[-1] < h - 13
        ]
        if len(raw_runs) >= 3:
            med_len = float(np.median([r[1] - r[0] for r in raw_runs]))
            runs = [r for r in raw_runs if 0.55 * med_len <= (r[1] - r[0]) <= 1.45 * med_len]
            if len(runs) >= 3:
                gaps = [(runs[i][1], runs[i + 1][0], runs[i + 1][0] - runs[i][1]) for i in range(len(runs) - 1)]
                max_g = max(g[2] for g in gaps)
                min_g = min(g[2] for g in gaps)
                if max_g > 1.8 * max(min_g, 1) and max_g >= 24:
                    g_prof_sm = np.gradient(prof_sm)
                    strip_c = arr[:, max(16, w // 4) : min(w - 16, 3 * w // 4)]
                    strip_sm = cv2.GaussianBlur(strip_c.astype(np.float32), (5, 1), 1.2).astype(np.float64)
                    x_std_sm = (
                        cv2.GaussianBlur(
                            np.std(strip_sm, axis=1).reshape(-1, 1).astype(np.float32),
                            (1, 3),
                            0.8,
                        )
                        .ravel()
                        .astype(np.float64)
                    )
                    g_xstd = np.gradient(x_std_sm)
                    comb_spans: list[float] = []
                    for i_r in range(len(runs)):
                        r_top_s, r_top_e = runs[i_r]
                        if i_r < len(runs) - 1:
                            nb_s = runs[i_r + 1][0]
                            if (nb_s - r_top_e) <= 0.70 * max_g or (nb_s - r_top_e) < 20:
                                continue
                        else:
                            nb_s = h - 4
                            if (nb_s - r_top_e) < max(0.85 * max_g, 20):
                                continue
                        p_top = float(np.median(prof_comb[r_top_s : r_top_e + 1]))
                        f0, f1 = max(2, r_top_e - 6), min(h - 3, r_top_e + 4)
                        y_front_i = f0 + int(np.argmax(prof_comb[f0:f1]))
                        if float(prof_comb[y_front_i]) > p_top * 1.05:
                            y_front = _subpixel_peak_1d(prof_comb, y_front_i)
                        else:
                            d0, d1 = max(2, r_top_e - 4), min(h - 3, r_top_e + 5)
                            y_front = _subpixel_peak_1d(-g_prof_sm, d0 + int(np.argmin(g_prof_sm[d0:d1])))

                        seg_lo = int(round(y_front)) + 5
                        seg_hi = nb_s - 8
                        if seg_hi - seg_lo < 12:
                            continue
                        seg = prof_comb[seg_lo:seg_hi]
                        tail = seg[int(0.65 * len(seg)) :]
                        floor_lvl = float(np.percentile(tail, 35.0)) if tail.size >= 4 else float(np.percentile(seg, 25.0))
                        dyn = max(p_top - floor_lvl, 1.0)

                        # Tier 2 first: Horizontal Bosch-striation std drop (50%-crossing) on striated walls.
                        y_base_t2: float | None = None
                        seg_lo_xs = int(round(y_front)) + 4
                        seg_hi_xs = nb_s - 10
                        if seg_hi_xs - seg_lo_xs >= 16:
                            xs = x_std_sm[seg_lo_xs:seg_hi_xs]
                            tail_x = xs[int(0.65 * len(xs)) :]
                            if tail_x.size >= 5:
                                fl_med = float(np.median(tail_x))
                                wl_p80 = float(np.percentile(xs[: max(10, int(0.45 * len(xs)))], 80.0))
                                if wl_p80 > max(1.45 * fl_med, fl_med + 250.0):
                                    thr_x = fl_med + 0.35 * (wl_p80 - fl_med)
                                    quiet_start: int | None = None
                                    run_len = 0
                                    for j_x, v_x in enumerate(xs):
                                        if float(v_x) <= thr_x:
                                            run_len += 1
                                            if run_len >= 8:
                                                quiet_start = seg_lo_xs + j_x - 7
                                                break
                                        else:
                                            run_len = 0
                                    if quiet_start is not None:
                                        wl_med = float(np.median(xs[: max(8, int(0.45 * len(xs)))]))
                                        mid_x = fl_med + 0.25 * max(wl_med - fl_med, 1.0)
                                        y_cross: float | None = None
                                        for yi in range(min(seg_hi_xs - 1, quiet_start), seg_lo_xs, -1):
                                            if float(x_std_sm[yi - 1]) >= mid_x >= float(x_std_sm[yi]):
                                                denom_c = max(float(x_std_sm[yi - 1] - x_std_sm[yi]), 1e-9)
                                                y_cross = float(yi - 1) + float(x_std_sm[yi - 1] - mid_x) / denom_c
                                                break
                                        if y_cross is not None:
                                            y_base_t2 = y_cross
                                        else:
                                            w0 = max(seg_lo_xs, quiet_start - 5)
                                            w1 = max(w0 + 1, min(seg_hi_xs - 1, quiet_start + 3))
                                            i_dnx = w0 + int(np.argmin(g_xstd[w0:w1]))
                                            y_base_t2 = _subpixel_peak_1d(-g_xstd, i_dnx)

                        y_base: float | None = None
                        s0_tr = int(round(y_front)) + 10
                        s1_tr = nb_s - 16
                        if s1_tr - s0_tr >= 12:
                            seg_tr = prof_sm[s0_tr:s1_tr]
                            i_tr = s0_tr + int(np.argmin(seg_tr))
                            if float(prof_sm[i_tr]) <= floor_lvl + 0.15 * dyn:
                                b0 = max(int(round(y_front)) + 6, i_tr - 16)
                                b1 = max(b0 + 2, i_tr)
                                if b1 <= h - 3:
                                    i_pk = b0 + int(np.argmax(prof_comb[b0:b1]))
                                    # Tier 1: Prominent bright footing peak above deepest shadow trench; on striated walls,
                                    # only override Tier 2 when i_pk sits at the striated base (>= y_base_t2 - 4) and > +0.65*dyn.
                                    pre_min = float(np.min(prof_comb[seg_lo:i_pk])) if i_pk > seg_lo else float(prof_comb[i_pk])
                                    if (
                                        i_pk > b0
                                        and float(prof_comb[i_pk]) > pre_min + 0.20 * dyn
                                        and float(prof_comb[i_pk]) > float(prof_sm[i_tr]) + 0.15 * dyn
                                        and float(prof_comb[i_pk]) > floor_lvl + 0.30 * dyn
                                        and (
                                            y_base_t2 is None
                                            or (i_pk >= y_base_t2 - 4.0 and float(prof_comb[i_pk]) > floor_lvl + 0.65 * dyn)
                                        )
                                    ):
                                        y_base = _subpixel_peak_1d(prof_comb, i_pk)

                        if y_base is None and y_base_t2 is not None:
                            y_base = y_base_t2

                        if y_base is None:
                            # Tier 3: Smooth scalloped sidewall transitioning to flat floor without bright footing peak.
                            floor_hi = float(np.percentile(tail, 95.0)) if tail.size >= 4 else float(np.percentile(seg, 65.0))
                            wall_hi = float(np.percentile(seg[: max(8, len(seg) // 2)], 95.0))
                            if wall_hi > floor_hi + 0.08 * dyn:
                                wall_thr = floor_hi + 0.35 * (wall_hi - floor_hi)
                            else:
                                wall_thr = floor_lvl + 0.38 * dyn
                            j_drop_w: int | None = None
                            for j in range(0, max(0, len(seg) - 2)):
                                if seg[j] <= wall_thr and seg[j + 1] <= wall_thr and seg[j + 2] <= wall_thr:
                                    j_drop_w = j
                                    break
                            if j_drop_w is not None and j_drop_w >= 2:
                                last_w = seg_lo + j_drop_w - 1
                            else:
                                above_w = np.where(seg > wall_thr)[0]
                                last_w = (seg_lo + int(above_w[-1])) if len(above_w) > 0 else -1
                            if last_w >= seg_lo:
                                d_win_lo = max(seg_lo, last_w - 2)
                                d_win_hi = min(h - 3, last_w + 5)
                                i_dn = d_win_lo + int(np.argmin(g_prof_sm[d_win_lo:d_win_hi]))
                                y_base = _subpixel_peak_1d(-g_prof_sm, i_dn)

                        if y_base is not None and y_base > y_front + 4.0:
                            comb_spans.append(float(y_base - y_front))
                            cv2.line(vis, (w // 4, int(round(y_front))), (3 * w // 4, int(round(y_front))), (0, 255, 0), 2)
                            cv2.line(vis, (w // 4, int(round(y_base))), (3 * w // 4, int(round(y_base))), (255, 160, 0), 2)

                    if len(comb_spans) >= 2:
                        med_c = float(np.median(comb_spans))
                        inliers_c = [s for s in comb_spans if abs(s - med_c) <= 0.15 * max(med_c, 1.0)]
                        if not inliers_c:
                            inliers_c = comb_spans
                        h_proj_px = float(np.median(inliers_c))
                        height_m = (h_proj_px * pixel_m) / sin_t
                        cv2.putText(
                            vis,
                            f"Tilt H (comb): {height_m * 1e6:.3f} um (proj={h_proj_px:.2f} px)",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2,
                        )
                        return MetrologyResult(
                            value=height_m,
                            unit="m",
                            confidence=0.96,
                            annotated_rgb=vis,
                            diagnostics={
                                "method": "comb_sidewall",
                                "h_proj_px": h_proj_px,
                                "tilt_rad": tilt_rad,
                                "n_fingers": len(inliers_c),
                                "spans_px": [round(s, 3) for s in inliers_c],
                            },
                        )

    # Secondary path (etched frame holes) + LocalSEMSession fallback
    dark_thr = float(np.percentile(arr, 14.0))
    dark_mask = (arr < dark_thr).astype(np.uint8)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(dark_mask)
    hole_spans: list[float] = []
    for lbl in range(1, n_lbl):
        hx, hy, hw, hh, _ = [int(v) for v in stats[lbl]]
        if not (50 <= hw <= 240 and 28 <= hh <= 180 and hy > 45 and hx > 8 and hx + hw < w - 8):
            continue
        x0, x1 = hx + max(8, hw // 7), hx + hw - max(8, hw // 7)
        if x1 <= x0 + 10:
            continue
        y0 = max(0, hy - 55)
        y1 = min(h, hy + 28)
        prof = arr[y0:y1, x0:x1].mean(axis=1)
        if len(prof) < 28:
            continue
        win_lo = max(0, len(prof) - 34)
        win_hi = max(win_lo + 4, len(prof) - 4)
        i2 = win_lo + int(np.argmax(prof[win_lo:win_hi]))
        if i2 < 14:
            continue
        i1 = int(np.argmax(prof[: i2 - 10]))
        med_p = float(np.median(prof))
        if float(prof[i1]) <= med_p * 1.04 or float(prof[i2]) <= med_p * 0.90:
            continue
        p1 = _subpixel_peak_1d(prof, i1)
        p2 = _subpixel_peak_1d(prof, i2)
        span = p2 - p1
        if 10.0 <= span <= 65.0:
            hole_spans.append(span)
            cv2.rectangle(vis, (x0, int(round(y0 + p1))), (x1, int(round(y0 + p2))), (0, 255, 0), 1)

    if len(hole_spans) >= 2:
        med_h = float(np.median(hole_spans))
        inliers = [s for s in hole_spans if abs(s - med_h) <= 0.15 * med_h]
        if len(inliers) >= 2:
            h_proj_px = float(np.median(inliers))
            height_m = (h_proj_px * pixel_m) / sin_t
            cv2.putText(
                vis,
                f"Tilt H (holes): {height_m * 1e6:.3f} um (proj={h_proj_px:.2f} px)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            return MetrologyResult(
                value=height_m,
                unit="m",
                confidence=0.95,
                annotated_rgb=vis,
                diagnostics={"h_proj_px": h_proj_px, "tilt_rad": tilt_rad, "n_holes": len(inliers), "hole_spans_px": [round(s, 3) for s in inliers]},
            )

    # LocalSEMSession / finger-column fallback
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
    height_m = (h_proj_px * pixel_m) / sin_t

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
    h, w = norm.shape
    x_off, y_off = 0, 0
    work_g = norm
    if h >= 192 and w >= 384:
        ty_g, tx_g = 96, 192
        sy_g, sx_g = 32, 48
        hi_lag = min(85, tx_g // 2 - 2)
        if hi_lag > 12:
            good_tiles: list[tuple[float, int, int, int, int]] = []
            for r0 in range(0, h - ty_g + 1, sy_g):
                for c0 in range(0, w - tx_g + 1, sx_g):
                    prof_t = norm[r0 : r0 + ty_g, c0 : c0 + tx_g].mean(axis=0).astype(np.float64)
                    p0_t = prof_t - float(np.mean(prof_t))
                    den_t = float(np.dot(p0_t, p0_t))
                    if den_t <= 1e-6:
                        continue
                    ac_t = np.correlate(p0_t, p0_t, mode="full")[tx_g - 1 :] / den_t
                    pk_l = 10 + int(np.argmax(ac_t[10:hi_lag]))
                    ac1 = float(ac_t[pk_l])
                    ac2 = float(ac_t[2 * pk_l]) if 2 * pk_l < len(ac_t) else 0.0
                    if ac1 > 0.35 and ac2 > 0.25:
                        good_tiles.append((ac1 + ac2, r0, r0 + ty_g, c0, c0 + tx_g))
            if len(good_tiles) >= 2:
                max_tile_sc = max(t[0] for t in good_tiles)
                kept_t = [t for t in good_tiles if t[0] >= 0.70 * max_tile_sc]
                gy0 = min(t[1] for t in kept_t)
                gy1 = max(t[2] for t in kept_t)
                gx0 = min(t[3] for t in kept_t)
                gx1 = max(t[4] for t in kept_t)
                in_y0 = gy0 + 16 if gy0 > 0 else gy0
                in_y1 = gy1 - 16 if gy1 < h else gy1
                in_x0 = gx0 + 16 if gx0 > 0 else gx0
                in_x1 = gx1 - 16 if gx1 < w else gx1
                if (in_y1 - in_y0) >= 96 and (in_x1 - in_x0) >= 192:
                    gy0, gy1, gx0, gx1 = in_y0, in_y1, in_x0, in_x1
                y_off, x_off = gy0, gx0
                work_g = norm[gy0:gy1, gx0:gx1]

    ang = _dominant_line_angle_deg(work_g)
    if abs(ang) >= 2.0:
        cand_rot = _rotate_image(work_g, ang)
        if float(np.std(cand_rot.mean(axis=0))) > 1.05 * float(np.std(work_g.mean(axis=0))):
            work_g = cand_rot
        else:
            ang = 0.0

    hg, wg = work_g.shape
    gx = np.abs(cv2.Sobel(work_g, cv2.CV_32F, 1, 0, ksize=3))
    row_gx = gx.mean(axis=1)
    active_rows = np.where(row_gx > 0.55 * float(np.max(row_gx)))[0]
    if len(active_rows) >= 20:
        y0, y1 = int(active_rows[0]), int(active_rows[-1]) + 1
    else:
        y0, y1 = hg // 4, 3 * hg // 4
    profile = work_g[y0:y1, :].mean(axis=0)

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

    denom_ac = float(np.dot(p0, p0))
    if denom_ac > 1e-12:
        ac = np.correlate(p0, p0, mode="full")[len(p0) - 1 :] / denom_ac

        def _ac_near(lag_f: float) -> float:
            li = int(round(lag_f))
            if li < 3 or li >= len(ac) - 3:
                return -1.0
            return float(np.max(ac[max(2, li - 3) : min(len(ac), li + 4)]))

        best_k, best_ac = 1, _ac_near(pitch_px)
        for k in (2, 3, 4):
            cand_bin = int(round(pk_sub / k))
            cand_lag = k * pitch_px
            if cand_bin < min_bin or cand_lag > 0.45 * len(p0):
                continue
            ac_k = _ac_near(cand_lag)
            lo_b = max(min_bin, cand_bin - 6)
            hi_b = min(len(mag) - 1, cand_bin + 7)
            mag_k = float(np.max(mag[lo_b:hi_b])) if hi_b > lo_b else 0.0
            if ac_k > max(best_ac + 0.12, 0.45) and mag_k > 0.10 * float(mag[pk_bin]):
                best_k, best_ac = k, ac_k
        if best_k > 1:
            cand_bin = int(round(pk_sub / best_k))
            lo_b = max(min_bin, cand_bin - 6)
            hi_b = min(len(mag) - 1, cand_bin + 7)
            pk_bin = lo_b + int(np.argmax(mag[lo_b:hi_b]))
            pk_sub = _subpixel_peak_1d(np.log(mag + 1e-12), pk_bin)
            pitch_px = float(n_fft / max(pk_sub, 1.0))

    # Measure raised-tooth width: forward difference gradient peaks locate true outer step transitions
    # on both ETD (with edge-brightening rim) and BSE (no halo).
    rising, falling = _find_subpixel_edges(profile, min_prominence_frac=0.20, min_distance=4)
    bright, _ = _pair_alternating_edges(rising, falling)

    g_p = np.diff(profile.astype(np.float64))
    g_sc = max(float(np.max(np.abs(g_p))), 1e-9)
    min_d = max(4, int(0.55 * pitch_px))
    rp, _ = find_peaks(g_p, height=0.22 * g_sc, prominence=0.22 * g_sc, distance=min_d)
    fp, _ = find_peaks(-g_p, height=0.22 * g_sc, prominence=0.22 * g_sc, distance=min_d)
    r_pk = [_subpixel_peak_1d(g_p, int(i)) + 0.5 for i in rp]
    f_pk = [_subpixel_peak_1d(-g_p, int(i)) + 0.5 for i in fp]
    b_pk, d_pk = _pair_alternating_edges(r_pk, f_pk)

    rf_ws = [b[1] - b[0] for b in b_pk if 1.5 < (b[1] - b[0]) < pitch_px * 0.95]
    p_lo, p_hi = np.percentile(profile, (15.0, 82.0))
    has_edge_halo = float(np.percentile(profile, 98.0)) > float(p_hi) + 0.12 * max(float(p_hi - p_lo), 1e-6)
    if rf_ws and len(rf_ws) >= 3:
        widths_px = rf_ws
    elif not has_edge_halo:
        widths_px = [b[1] - b[0] for b in bright if 2.0 < (b[1] - b[0]) < pitch_px * 0.95]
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
    vy0 = max(0, min(h - 1, y_off + y0 + (y1 - y0) // 4))
    vy1 = max(vy0 + 1, min(h, y_off + y0 + (3 * (y1 - y0)) // 4))
    for b in (b_pk if len(b_pk) >= 3 else bright)[:12]:
        cv2.line(vis, (int(round(x_off + b[0])), vy0), (int(round(x_off + b[0])), vy1), (0, 255, 0), 1)
        cv2.line(vis, (int(round(x_off + b[1])), vy0), (int(round(x_off + b[1])), vy1), (255, 160, 0), 1)

    if mode == "pitch":
        val, unit = pitch_m, "m"
        label = f"Grating pitch: {val * 1e9:.1f} nm ({pitch_px:.2f} px)"
    else:
        val, unit = duty, "ratio"
        label = f"Grating duty: {val:.4f} (tooth={tooth_px:.2f}, pitch={pitch_px:.2f})"
    cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    ac_at_pitch = 0.0
    if denom_ac > 1e-12:
        lag_g = int(round(pitch_px))
        if 3 <= lag_g < len(ac) - 2:
            ac_at_pitch = float(np.max(ac[max(2, lag_g - 2) : min(len(ac), lag_g + 3)]))
    if pitch_px > 180.0 or ac_at_pitch < 0.22:
        conf_g = 0.20
    else:
        conf_g = 0.95 if len(widths_px) >= 3 else 0.65
    return MetrologyResult(
        value=val,
        unit=unit,
        confidence=conf_g,
        annotated_rgb=vis,
        diagnostics={
            "pitch_px": pitch_px,
            "tooth_px": tooth_px,
            "duty": duty,
            "angle_deg": ang,
            "ac_at_pitch": round(ac_at_pitch, 3),
        },
    )


def measure_periodic_pitch(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure turn-to-turn spacing of buried photonic spiral waveguide under metal heater."""
    arr = np.asarray(img_u16, dtype=np.float64)
    h, w = arr.shape
    vis = _make_rgb(img_u16)

    # Check for bright vertical metal heater bars overlaying buried spiral arcs (real SEM BSE 25 kV)
    col_med = np.median(arr, axis=0)
    col_p70 = float(np.percentile(col_med, 70.0))
    col_max = float(np.max(col_med))
    bar_cols = col_med > (col_p70 + 0.25 * max(col_max - col_p70, 1.0))
    bar_frac = float(np.mean(bar_cols))
    if 0.02 <= bar_frac <= 0.45 and (col_max - col_p70) > 0.12 * max(col_max, 1.0):
        # Mask heater columns (+10 px margin) and measure clean arc turns across narrow sub-strips
        # so curved concentric spiral turns yield accurate orthogonal turn-to-turn spacing.
        bad = cv2.dilate(bar_cols.astype(np.uint8).reshape(1, -1), np.ones((1, 21), np.uint8)).ravel() > 0
        heater_lvl = float(np.median(col_med[bar_cols]))
        bg_lvl = float(np.median(col_med[~bad])) if np.any(~bad) else col_p70
        metal_row_thr = bg_lvl + 0.72 * max(heater_lvl - bg_lvl, 1.0)
        min_sep = max(6, int(1.2e-6 / max(pixel_m, 1e-12)))
        strip_sigs: list[tuple[float, np.ndarray]] = []

        def _extract_arc_peaks(cols_idx: np.ndarray) -> list[float]:
            vp = arr[:, cols_idx].mean(axis=1)
            # Suppress rows containing bright surface horizontal heater bars (>72% of vertical heater bar brightness)
            vp_clean = np.where(vp > metal_row_thr, bg_lvl, vp)
            sig = (
                cv2.GaussianBlur(vp_clean.reshape(-1, 1), (1, 5), 1.6).ravel()
                - cv2.GaussianBlur(vp_clean.reshape(-1, 1), (1, 61), 18.0).ravel()
            )
            dyn = max(float(np.percentile(sig, 96.0) - np.percentile(sig, 4.0)), 1e-4)
            hi_ref = max(float(np.percentile(sig, 98.0)), 1e-4)
            pks, _ = find_peaks(sig, height=0.25 * hi_ref, prominence=max(0.30 * dyn, 1e-4), distance=min_sep)
            strip_sigs.append((float(np.mean(cols_idx)), sig))
            return [_subpixel_peak_1d(sig, int(i)) for i in pks if 20 <= i <= h - 21 and vp[int(i)] <= metal_row_thr]

        strip_peaks: list[tuple[float, list[float]]] = []
        x_lo, x_hi = max(16, w // 4), min(w - 16, 3 * w // 4)
        for c0 in range(x_lo, max(x_lo + 1, x_hi - 35), 18):
            cols = np.arange(c0, min(x_hi, c0 + 36))
            cols = cols[~bad[cols]]
            if len(cols) < 16:
                continue
            spks = _extract_arc_peaks(cols)
            if len(spks) >= 2:
                strip_peaks.append((float(np.mean(cols)), spks))

        # Fallback to largest clean central strip if [w//4 : 3*w//4] was heavily heater-covered
        if not strip_peaks:
            all_clean = np.where(~bad)[0]
            if len(all_clean) >= 20:
                runs = [r for r in np.split(all_clean, np.where(np.diff(all_clean) > 2)[0] + 1) if len(r) >= 20]
                for cols in sorted(runs, key=len, reverse=True)[:3]:
                    cols_sub = cols[: min(36, len(cols))]
                    spks = _extract_arc_peaks(cols_sub)
                    if len(spks) >= 2:
                        strip_peaks.append((float(np.mean(cols_sub)), spks))

        d_perp_samples: list[float] = []
        raw_diffs_all: list[float] = []
        for i, (xc, p1) in enumerate(strip_peaks):
            diffs1 = [p1[k + 1] - p1[k] for k in range(len(p1) - 1)]
            if not diffs1:
                continue
            med_d = float(np.median(diffs1))
            # Filter anomalous half/double jumps within this strip
            good_d = [d for d in diffs1 if 0.65 * med_d <= d <= 1.35 * med_d]
            if not good_d:
                good_d = diffs1
            cos_th = 1.0
            # Match against neighboring strip within 36 px to estimate local arc tangent slope dy/dx
            for nb_i in (i - 1, i + 1):
                if 0 <= nb_i < len(strip_peaks):
                    xn, p2 = strip_peaks[nb_i]
                    dx = xn - xc
                    if 6.0 <= abs(dx) <= 36.0:
                        slopes = []
                        for y1 in p1:
                            y2 = min(p2, key=lambda v: abs(v - y1))
                            if abs(y2 - y1) < 0.35 * med_d:
                                slopes.append((y2 - y1) / dx)
                        if slopes:
                            slope = float(np.median(slopes))
                            cos_th = 1.0 / math.sqrt(1.0 + slope * slope)
                            break
            raw_diffs_all.extend(good_d)
            d_perp_samples.extend([d * cos_th for d in good_d])
            if i == len(strip_peaks) // 2:
                x0_l, x1_l = max(0, int(round(xc - 18))), min(w - 1, int(round(xc + 18)))
                for y_pk in p1[:8]:
                    cv2.line(vis, (x0_l, int(round(y_pk))), (x1_l, int(round(y_pk))), (0, 255, 0), 2)

        if d_perp_samples:
            arr_d = np.array(d_perp_samples, dtype=np.float64)
            med_dp = float(np.median(arr_d))
            trimmed = arr_d[np.abs(arr_d - med_dp) <= 0.15 * med_dp]
            pitch_px = float(np.median(trimmed)) if trimmed.size >= 2 else med_dp
            # Autocorrelation 2x-harmonic guard on the central clean strip
            if strip_sigs:
                _, cen_sig = min(strip_sigs, key=lambda t: abs(t[0] - 0.5 * w))
                s0 = cen_sig - float(np.mean(cen_sig))
                denom_ac = float(np.dot(s0, s0))
                if denom_ac > 1e-12:
                    ac = np.correlate(s0, s0, mode="full")[len(s0) - 1 :] / denom_ac
                    lag_hi = min(len(s0) // 2, max(min_sep + 4, int(10.0e-6 / max(pixel_m, 1e-12))))
                    if lag_hi > min_sep + 4:
                        ac_pks, _ = find_peaks(ac[min_sep:lag_hi], height=0.30, prominence=0.08, distance=min_sep)
                        if len(ac_pks) > 0:
                            i_ac = min_sep + int(ac_pks[0])
                            ac_lag = _subpixel_peak_1d(ac, i_ac)
                            cos_est = float(med_dp / max(float(np.median(raw_diffs_all)), 1e-6)) if raw_diffs_all else 1.0
                            ac_perp = ac_lag * float(np.clip(cos_est, 0.5, 1.0))
                            if 1.75 * ac_perp <= pitch_px <= 2.25 * ac_perp:
                                pitch_px = 0.5 * pitch_px
            pitch_m = pitch_px * pixel_m
            cv2.putText(
                vis,
                f"Spiral pitch (arc): {pitch_m * 1e6:.3f} um ({pitch_px:.2f} px)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            return MetrologyResult(
                value=pitch_m,
                unit="m",
                confidence=0.95 if len(d_perp_samples) >= 4 else 0.82,
                annotated_rgb=vis,
                diagnostics={
                    "pitch_px": pitch_px,
                    "n_strips": len(strip_peaks),
                    "n_samples": len(d_perp_samples),
                    "method": "heater_masked_arc",
                },
            )

    norm = _to_norm(img_u16)
    low = cv2.GaussianBlur(norm, (0, 0), 15.0)
    hi = cv2.GaussianBlur(norm, (0, 0), 1.2)
    bp = (hi - low).astype(np.float32)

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
    if cand_y.size == 0 or max_val <= 1e-12:
        return MetrologyResult(
            value=0.0,
            unit="m",
            confidence=0.1,
            annotated_rgb=vis,
            diagnostics={"error": "empty_spectrum"},
        )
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


def measure_cladding_step_wall(
    img_u16: np.ndarray,
    pixel_m: float,
    tilt_rad: float,
    wall_kind: str = "auto",
) -> MetrologyResult:
    """Measure projected & tilt-corrected vertical step height of one cladding window wall or SiN block edge."""
    arr = np.asarray(img_u16, dtype=np.float64)
    h, w = arr.shape
    x0, x1 = max(20, w // 5), min(w - 20, 4 * w // 5)
    prof = arr[:, x0:x1].mean(axis=1)
    # 5-px Gaussian smoothing suppresses 10-px scan-hum ripples while preserving crisp step edges
    prof_s = cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 5), 1.0).ravel().astype(np.float64)
    g = np.gradient(prof_s)
    margin = min(60, h // 10)
    g_core = g[margin : h - margin]
    sin_t = max(abs(math.sin(tilt_rad)), 0.1)
    vis = _make_rgb(img_u16)

    if len(g_core) < 40:
        return MetrologyResult(0.0, "m", 0.1, vis, {"error": "frame_too_small"})

    i_neg = margin + int(np.argmin(g_core))
    i_pos = margin + int(np.argmax(g_core))

    if wall_kind == "oxide":
        i_drop = i_neg
        hi_m = min(h - 12, i_drop + 95)
        if hi_m > i_drop + 4:
            i_min = i_drop + 3 + int(np.argmin(prof_s[i_drop + 3 : hi_m]))
            hi_r = min(h - 6, i_min + 24)
            i_rise = (i_min + int(np.argmax(g[i_min:hi_r]))) if hi_r > i_min + 1 else min(h - 2, i_min + 1)
        else:
            i_rise = min(h - 2, i_drop + 6)
        y_top = _subpixel_peak_1d(-g, i_drop)
        y_bot = _subpixel_peak_1d(g, i_rise)
        span_px = max(0.0, y_bot - y_top)
        mode = "oxide_trough"
    elif wall_kind == "sin":
        i_rise = i_pos
        y_top = _subpixel_peak_1d(g, i_rise)
        t0 = min(h - 15, i_rise + 55)
        t1 = min(h - 8, i_rise + 165)
        if t1 - t0 < 20:
            t0 = min(h - 15, i_rise + 35)
            t1 = h - 8
        tail = prof_s[t0:t1]
        if len(tail) == 0:
            tail = prof_s[min(h - 2, i_rise + 20) :]
        floor_hi = float(np.percentile(tail, 90.0)) if len(tail) > 0 else float(prof_s[min(h - 1, i_rise + 20)])
        pk_val = float(np.max(prof_s[i_rise : min(h - 8, i_rise + 14)]))
        hi_s = min(h - 10, i_rise + 70)
        if pk_val > floor_hi + 50.0:
            wall_thr = floor_hi + 0.22 * (pk_val - floor_hi)
            j_drop: int | None = None
            j_lim = min(h - 10, i_rise + 80)
            for j in range(i_rise + 2, j_lim):
                if prof_s[j] <= wall_thr and prof_s[j + 1] <= wall_thr and prof_s[j + 2] <= wall_thr:
                    j_drop = j
                    break
            if j_drop is not None:
                lo_d = max(i_rise + 4, j_drop - 5)
                hi_d = min(h - 4, j_drop + 6)
                i_drop = lo_d + int(np.argmax(-g[lo_d:hi_d]))
            else:
                g_dn = -g[i_rise + 4 : hi_s]
                i_drop = (i_rise + 4 + int(np.argmax(g_dn))) if len(g_dn) >= 3 else min(h - 2, i_rise + 4)
        else:
            g_dn = -g[i_rise + 4 : hi_s]
            i_drop = (i_rise + 4 + int(np.argmax(g_dn))) if len(g_dn) >= 3 else min(h - 2, i_rise + 4)
        y_bot = _subpixel_peak_1d(-g, i_drop)
        span_px = max(0.0, y_bot - y_top)
        mode = "sin_bright_face"
    elif float(g[i_neg]) < -0.5 * float(g[i_pos]) or i_neg < i_pos:
        i_drop = i_neg
        hi_s = min(h - 6, i_drop + 140)
        i_rise = i_drop + 3 + int(np.argmax(g[i_drop + 3 : hi_s]))
        y_top = _subpixel_peak_1d(-g, i_drop)
        y_bot = _subpixel_peak_1d(g, i_rise)
        span_px = max(0.0, y_bot - y_top)
        mode = "dark_wall_trough"
    else:
        y_top = _subpixel_peak_1d(g, i_pos)
        hi_s = min(h - 6, i_pos + 140)
        pre_lo = max(4, i_pos - 25)
        pre_neg = pre_lo + int(np.argmin(g[pre_lo:i_pos]))
        post_neg = i_pos + 3 + int(np.argmin(g[i_pos + 3 : hi_s]))
        span_bright = float(post_neg - i_pos)
        if span_bright >= 4.0 and abs(float(g[post_neg])) >= 0.25 * abs(float(g[i_pos])):
            y_bot = _subpixel_peak_1d(-g, post_neg)
            span_px = max(0.0, y_bot - y_top)
            mode = "bright_wall_face"
        else:
            y_top = _subpixel_peak_1d(-g, pre_neg)
            y_bot = _subpixel_peak_1d(g, i_pos)
            span_px = max(0.0, y_bot - y_top)
            mode = "pre_dark_trough"

    h_m = (span_px * pixel_m) / sin_t
    cv2.line(vis, (x0, int(round(y_top))), (x1, int(round(y_top))), (0, 255, 0), 2)
    cv2.line(vis, (x0, int(round(y_bot))), (x1, int(round(y_bot))), (255, 160, 0), 2)
    cv2.putText(
        vis,
        f"Wall {mode}: {h_m * 1e6:.3f} um ({span_px:.2f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=h_m,
        unit="m",
        confidence=0.92 if 4.0 <= span_px <= 160.0 else 0.40,
        annotated_rgb=vis,
        diagnostics={"span_px": span_px, "y_top": y_top, "y_bot": y_bot, "tilt_rad": tilt_rad, "mode": mode},
    )


def measure_cladding_stereo_gap(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure projected bottom-floor spacing B = y(OX_BOT) - y(SIN_BOT) [m] for cladding stereo parallax."""
    arr = np.asarray(img_u16, dtype=np.float64)
    h, w = arr.shape
    x0, x1 = max(20, int(0.28 * w)), min(w - 20, int(0.72 * w))
    prof = arr[:, x0:x1].mean(axis=1)
    prof_s = cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 7), 1.6).ravel().astype(np.float64)
    g = np.gradient(prof_s)
    vis = _make_rgb(img_u16)
    if h < 120:
        return MetrologyResult(0.0, "m", 0.1, vis, {"error": "frame_too_small"})

    i_sb = 40 + int(np.argmin(g[40 : h // 2]))
    i_ob = h // 2 + int(np.argmax(g[h // 2 : h - 40]))
    y_sb = _subpixel_peak_1d(-g, i_sb)
    y_ob = _subpixel_peak_1d(g, i_ob)
    gap_px = max(0.0, y_ob - y_sb)
    gap_m = gap_px * pixel_m
    cv2.line(vis, (x0, int(round(y_sb))), (x1, int(round(y_sb))), (0, 255, 0), 2)
    cv2.line(vis, (x0, int(round(y_ob))), (x1, int(round(y_ob))), (255, 160, 0), 2)
    cv2.putText(
        vis,
        f"Stereo B: {gap_m * 1e6:.3f} um ({gap_px:.2f} px)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=gap_m,
        unit="m",
        confidence=0.95 if gap_px >= 20.0 else 0.35,
        annotated_rgb=vis,
        diagnostics={"y_sb": y_sb, "y_ob": y_ob, "gap_px": gap_px},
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
    # Under high-HV BSE, buried Al under passivation forms a medium-bright plateau (25-45% above oxide floor)
    # around the bright central passivation opening! Use both low-threshold connected mask (dark floor + 25% of peak)
    # AND smoothed gradient peaks so the OUTERMOST true Al step is always selected over inner passivation walls.
    prof_x = norm[h // 3 : 2 * h // 3, :].mean(axis=0)
    gx_sm = np.gradient(cv2.GaussianBlur(prof_x.reshape(1, -1), (9, 1), 1.5).ravel())
    p_lo_x = float(np.percentile(prof_x, 10.0))
    p_hi_x = float(np.percentile(prof_x, 90.0))
    thr_outer_x = p_lo_x + 0.16 * max(p_hi_x - p_lo_x, 1e-6)
    above_x = prof_x > thr_outer_x
    runs_x = [
        r for r in np.split(np.where(above_x)[0], np.where(np.diff(np.where(above_x)[0]) > 3)[0] + 1)
        if len(r) >= 40
    ] if np.any(above_x) else []

    def _refine_outer_step(g_arr: np.ndarray, coarse_idx: int, sign: int) -> float:
        lo_i = max(4, coarse_idx - 16)
        hi_i = min(len(g_arr) - 5, coarse_idx + 17)
        seg = (g_arr[lo_i:hi_i] if sign > 0 else -g_arr[lo_i:hi_i])
        # Find local peaks at least 40% of local max; take the outermost one (min index for left, max for right)
        pks, _ = find_peaks(seg, height=0.40 * max(float(np.max(seg)), 1e-9), distance=5)
        if len(pks) > 0:
            pk = lo_i + int(pks[0] if sign > 0 else pks[-1])
            return _subpixel_peak_1d(g_arr if sign > 0 else -g_arr, pk)
        pk = lo_i + int(np.argmax(seg))
        return _subpixel_peak_1d(g_arr if sign > 0 else -g_arr, pk)

    if runs_x:
        main_rx = max(runs_x, key=len)
        x_l = _refine_outer_step(gx_sm, int(main_rx[0]), +1)
        x_r = _refine_outer_step(gx_sm, int(main_rx[-1]), -1)
    else:
        rx, fx = _find_subpixel_edges(prof_x, min_prominence_frac=0.18, min_distance=10)
        x_l = min(rx) if rx else 0.0
        x_r = max(fx) if fx else 0.0
    side_x = (x_r - x_l) if x_r > x_l + 20.0 else 0.0

    if side_x > 40.0:
        c_l0 = max(0, int(round(x_l + 0.14 * side_x)))
        c_l1 = max(c_l0 + 4, int(round(x_l + 0.35 * side_x)))
        c_r0 = max(c_l1 + 4, int(round(x_r - 0.35 * side_x)))
        c_r1 = min(w, int(round(x_r - 0.14 * side_x)))
        prof_y = 0.5 * (norm[:, c_l0:c_l1].mean(axis=1) + norm[:, c_r0:c_r1].mean(axis=1))
    else:
        prof_y = norm[:, w // 3 : 2 * w // 3].mean(axis=1)

    gy_sm = np.gradient(cv2.GaussianBlur(prof_y.reshape(1, -1), (9, 1), 1.5).ravel())
    p_lo_y = float(np.percentile(prof_y, 10.0))
    p_hi_y = float(np.percentile(prof_y, 90.0))
    above_y = prof_y > (p_lo_y + 0.16 * max(p_hi_y - p_lo_y, 1e-6))
    runs_y = [
        r for r in np.split(np.where(above_y)[0], np.where(np.diff(np.where(above_y)[0]) > 3)[0] + 1)
        if len(r) >= 40
    ] if np.any(above_y) else []
    if runs_y:
        main_ry = max(runs_y, key=len)
        y_t = _refine_outer_step(gy_sm, int(main_ry[0]), +1)
        y_b = _refine_outer_step(gy_sm, int(main_ry[-1]), -1)
    else:
        ry, fy = _find_subpixel_edges(prof_y, min_prominence_frac=0.18, min_distance=10)
        y_t = min(ry) if ry else 0.0
        y_b = max(fy) if fy else 0.0
    side_y = (y_b - y_t) if y_b > y_t + 20.0 else 0.0

    if side_x > 20.0 and side_y > 20.0:
        # If feed trace biases side_y >3% away from clean horizontal span, prefer side_x
        if abs(side_x - side_y) <= 0.03 * side_x:
            side_px = 0.5 * (side_x + side_y)
        else:
            side_px = side_x
        candidates = [side_x, side_y]
    else:
        candidates = [s for s in (side_x, side_y) if s > 20.0]
        side_px = float(np.mean(candidates)) if candidates else 0.0
    side_m = side_px * pixel_m

    vis = _make_rgb(img_u16)
    if side_x > 20.0 and side_y > 20.0:
        cv2.rectangle(
            vis,
            (int(round(x_l)), int(round(y_t))),
            (int(round(x_r)), int(round(y_b))),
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
        confidence=0.95 if len(candidates) == 2 and abs(side_x - side_y) < 0.08 * side_px else 0.72,
        annotated_rgb=vis,
        diagnostics={"side_x_px": side_x, "side_y_px": side_y, "val_px": side_px},
    )


def measure_asic_single_layer_track(img_u16: np.ndarray, pixel_m: float, layer_name: str = "M") -> MetrologyResult:
    """Measure isolated single-layer M1..M4 track width [m] in a high-mag BSE or ETD frame."""
    norm = _to_norm(img_u16)
    row_prof_std = float(np.std(np.mean(norm, axis=1)))
    col_prof_std = float(np.std(np.mean(norm, axis=0)))
    transposed = bool(
        (row_prof_std > 1.3 * max(col_prof_std, 1e-6))
        or (layer_name in ("M1", "M3") and row_prof_std > 0.85 * max(col_prof_std, 1e-6))
    )
    work = norm.T if transposed else norm
    h, w = work.shape

    band = work[int(0.15 * h) : max(int(0.15 * h) + 25, int(0.85 * h)), :]
    prof = np.median(band, axis=0)
    p = prof.astype(np.float64)

    p0 = p - float(np.mean(p))
    spec_t = np.abs(np.fft.rfft(p0 * np.hanning(len(p0))))
    spec_t[:4] = 0.0
    pk_t = int(np.argmax(spec_t))
    snr_t = float(spec_t[pk_t]) / max(float(np.median(spec_t[4:])), 1e-9)
    pitch_px = (len(p0) / float(pk_t)) if (pk_t >= 4 and snr_t > 3.0) else 0.0

    p_lo, p_hi = float(np.percentile(p, 15.0)), float(np.percentile(p, 88.0))
    thr = 0.5 * (p_lo + p_hi)
    fg = cv2.morphologyEx(
        (p > thr).astype(np.uint8).reshape(1, -1),
        cv2.MORPH_CLOSE,
        np.ones((1, 3), np.uint8),
    ).ravel() > 0

    g = np.gradient(
        cv2.GaussianBlur(p.reshape(1, -1).astype(np.float32), (3, 1), 0.7).ravel().astype(np.float64)
    )
    idx_fg = np.where(fg)[0]
    interior: list[tuple[float, float]] = []
    if idx_fg.size >= 4:
        for seg in np.split(idx_fg, np.where(np.diff(idx_fg) > 1)[0] + 1):
            if len(seg) < 4 or seg[0] <= 4 or seg[-1] >= w - 5:
                continue
            i0, i1 = int(seg[0]), int(seg[-1])
            seg_len = i1 - i0 + 1
            hw_out = max(2, min(4, seg_len // 3))
            hw_in = max(1, min(3, seg_len // 4))
            l0, l1 = max(1, i0 - hw_out), min(w - 1, max(i0 - hw_out + 1, i0 + hw_in + 1))
            r0_w, r1_w = max(1, i1 - hw_in), min(w - 1, max(i1 - hw_in + 1, i1 + hw_out + 1))
            xl = _subpixel_peak_1d(g, l0 + int(np.argmax(g[l0:l1])))
            xr = _subpixel_peak_1d(-g, r0_w + int(np.argmin(g[r0_w:r1_w])))
            if xr >= xl + 3.5:
                interior.append((xl, xr))

    if not interior:
        rising, falling = _find_subpixel_edges(prof, min_prominence_frac=0.16, min_distance=4)
        bright, _ = _pair_alternating_edges(rising, falling)
        interior = [b for b in bright if b[0] >= 8.0 and b[1] <= w - 8.0 and (b[1] - b[0]) >= 4.0]

    if pitch_px > 8.0 and len(interior) >= 3:
        single = [b for b in interior if (b[1] - b[0]) <= 0.85 * pitch_px]
        if len(single) >= 2:
            interior = single

    widths_px = [b[1] - b[0] for b in interior]
    if len(widths_px) >= 4:
        w_ref = float(np.median(widths_px))
        inliers = [b for b in interior if 0.60 * w_ref <= (b[1] - b[0]) <= 1.40 * w_ref]
        if len(inliers) >= 2:
            interior = inliers
            widths_px = [b[1] - b[0] for b in interior]
    elif len(widths_px) == 3:
        med = float(np.median(widths_px))
        inliers = [b for b in interior if 0.65 * med <= (b[1] - b[0]) <= 1.35 * med]
        if inliers:
            interior = inliers
            widths_px = [b[1] - b[0] for b in interior]

    val_px = float(np.median(widths_px)) if widths_px else 0.0
    val_m = val_px * pixel_m
    vis = _make_rgb(img_u16)
    vh, vw = vis.shape[:2]
    for b in interior[:10]:
        if transposed:
            cv2.line(vis, (vw // 3, int(round(b[0]))), (2 * vw // 3, int(round(b[0]))), (0, 255, 0), 2)
            cv2.line(vis, (vw // 3, int(round(b[1]))), (2 * vw // 3, int(round(b[1]))), (255, 160, 0), 2)
        else:
            cv2.line(vis, (int(round(b[0])), vh // 3), (int(round(b[0])), 2 * vh // 3), (0, 255, 0), 2)
            cv2.line(vis, (int(round(b[1])), vh // 3), (int(round(b[1])), 2 * vh // 3), (255, 160, 0), 2)
    cv2.putText(
        vis,
        f"ASIC {layer_name}: {val_m * 1e9:.1f} nm ({val_px:.2f} px, n={len(widths_px)})",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    return MetrologyResult(
        value=val_m,
        unit="m",
        confidence=min(0.97, 0.55 + 0.08 * len(widths_px)) if widths_px else 0.25,
        annotated_rgb=vis,
        diagnostics={
            "layer": layer_name,
            "transposed": transposed,
            "n_tracks": len(widths_px),
            "widths_px": [round(float(v), 3) for v in widths_px],
            "val_px": val_px,
        },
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

    # Refine radius using radial envelope profile across 144 angles
    # Use light blur (sigma=0.8) for radial edge localization so blur halo never inflates R!
    grad_fine = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), sigmaX=0.8)
    radii: list[float] = []
    r_lo = max(10.0, r * 0.85)
    r_hi = r * 1.15
    rs = np.linspace(r_lo, r_hi, 80)
    for theta in np.linspace(0.0, 2.0 * math.pi, 144, endpoint=False):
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
        r_med = float(np.median(radii))
        mad = float(np.median(np.abs(np.array(radii) - r_med))) * 1.4826
        if mad > 0.25:
            trimmed = [rv for rv in radii if abs(rv - r_med) <= 2.5 * mad]
            r = float(np.median(trimmed)) if len(trimmed) >= 12 else r_med
        else:
            r = r_med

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


def measure_metalens_rim_edge(img_u16: np.ndarray, pixel_m: float, side: str = "left") -> MetrologyResult:
    """Measure X pixel coordinate of the left or right vertical arc tangent of metalens disk."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    vis = _make_rgb(img_u16)
    gx = np.abs(cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3))
    env = cv2.GaussianBlur(gx, (9, 9), 2.5)
    # Collapse middle rows where disk boundary is nearly vertical
    mid_prof = norm[h // 3 : 2 * h // 3, :].mean(axis=0)
    # Texture std across Y per column distinguishes pillar-patterned interior from smooth exterior substrate
    col_tex = np.std(norm[h // 4 : 3 * h // 4, :], axis=0)
    tex_s = cv2.GaussianBlur(col_tex.reshape(1, -1), (9, 1), 1.5).ravel()
    lo_t, hi_t = float(np.percentile(tex_s, 15.0)), float(np.percentile(tex_s, 90.0))
    if hi_t - lo_t < 1e-4:
        return MetrologyResult(0.0, "m", 0.1, vis, {"error": "flat_texture"})
    # Fit extreme X contour along Y using row-by-row texture step
    # Binary mask from envelope of gradient activity
    u8_e = np.clip(env / max(float(np.max(env)), 1e-6) * 255.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(u8_e, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    xs_edge: list[float] = []
    # Smooth raw col energy at small sigma=0.8 so edge inflection is unblurred
    raw_grad_x = cv2.GaussianBlur(np.hypot(gx, np.abs(cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3))), (3, 3), 0.8)
    for y in range(h // 4, 3 * h // 4, 4):
        on = np.where(bw[y, :] > 0)[0]
        if len(on) < 20:
            continue
        x_coarse = int(on[0]) if side == "left" else int(on[-1])
        if x_coarse < 12 or x_coarse > w - 13:
            continue
        seg = raw_grad_x[y - 2 : y + 3, x_coarse - 10 : x_coarse + 11].mean(axis=0)
        dseg = np.gradient(seg) if side == "left" else -np.gradient(seg)
        pk = 3 + int(np.argmax(dseg[3:-3]))
        x_sub = (x_coarse - 10) + _subpixel_peak_1d(dseg, pk)
        xs_edge.append(x_sub)

    if len(xs_edge) < 12:
        x_ext = float(w / 2.0)
        conf = 0.25
    else:
        # Left arc bulge has minimum X; right arc bulge has maximum X -> fit parabola vs y or take extreme 15%
        x_arr = np.array(xs_edge, dtype=np.float64)
        x_ext = float(np.percentile(x_arr, 8.0)) if side == "left" else float(np.percentile(x_arr, 92.0))
        conf = 0.93
        cv2.line(vis, (int(round(x_ext)), h // 6), (int(round(x_ext)), 5 * h // 6), (0, 255, 0), 2)

    return MetrologyResult(
        value=x_ext * pixel_m,
        unit="m",
        confidence=conf,
        annotated_rgb=vis,
        diagnostics={"x_px": x_ext, "side": side, "n_rows": len(xs_edge)},
    )


def measure_lattice_period(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure principal-axis lattice period of uniform square pillar test array via zero-padded 2D FFT."""
    norm = _to_norm(img_u16)
    h, w = norm.shape
    # Use central square crop with >=2x zero-padding for high-precision bin interpolation
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    patch = norm[y0 : y0 + side, x0 : x0 + side]
    patch = patch - float(np.mean(patch))
    win2d = np.outer(np.hanning(side), np.hanning(side))
    n_pad = max(side * 2, 1024)
    padded = np.zeros((n_pad, n_pad), dtype=np.float32)
    padded[:side, :side] = (patch * win2d).astype(np.float32)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(padded)))

    cy, cx = n_pad // 2, n_pad // 2
    yy, xx = np.ogrid[:n_pad, :n_pad]
    dx = (xx - cx).astype(np.float64)
    dy = (yy - cy).astype(np.float64)
    rad = np.hypot(dx, dy)

    # Suppress DC; find 2D local maxima closest to DC (rejects sinc shoulders, sqrt(2) diagonals & harmonics!)
    from scipy.ndimage import maximum_filter

    spec_masked = spec.copy()
    spec_masked[rad < 3.5 * (n_pad / max(side, 1))] = 0.0
    max_val = float(np.max(spec_masked))
    local_max = (spec_masked == maximum_filter(spec_masked, size=5)) & (spec_masked > 0.35 * max_val)
    cand_y, cand_x = np.where(local_max)
    if cand_y.size == 0:
        cand_y, cand_x = np.where(spec_masked > 0.35 * max_val)
    vis = _make_rgb(img_u16)
    if cand_y.size == 0 or max_val <= 1e-12:
        return MetrologyResult(0.0, "m", 0.1, vis, {"error": "empty_spectrum"})
    # Pick candidate closest to DC (smallest reciprocal vector = fundamental principal axis!)
    rads = np.hypot(cand_x - cx, cand_y - cy)
    min_r = float(np.min(rads))
    near_fund = np.where(rads <= min_r * 1.18)[0]
    best_idx = near_fund[int(np.argmax(spec_masked[cand_y[near_fund], cand_x[near_fund]]))]
    py, px = int(cand_y[best_idx]), int(cand_x[best_idx])

    # Subpixel 2D quadratic refinement in log-magnitude
    log_s = np.log(spec + 1e-12)
    px_sub = _subpixel_peak_1d(log_s[py, :], px)
    py_sub = _subpixel_peak_1d(log_s[:, px], py)
    vx1, vy1 = px_sub - cx, py_sub - cy
    f_fund = math.hypot(vx1, vy1)

    # Also check orthogonal principal-axis peak (~90 deg from first peak, same radius annulus) and average
    cos_ang = np.abs(dx * vx1 + dy * vy1) / np.maximum(rad * f_fund, 1e-9)
    ortho_mask = (rad >= 0.85 * f_fund) & (rad <= 1.15 * f_fund) & (cos_ang < 0.25)
    if np.any(ortho_mask):
        ortho_max = float(np.max(spec_masked[ortho_mask]))
        if ortho_max > 0.35 * max_val:
            oy, ox = np.unravel_index(int(np.argmax(np.where(ortho_mask, spec_masked, 0.0))), spec_masked.shape)
            ox_sub = _subpixel_peak_1d(log_s[int(oy), :], int(ox))
            oy_sub = _subpixel_peak_1d(log_s[:, int(ox)], int(oy))
            f_ortho = math.hypot(ox_sub - cx, oy_sub - cy)
            if 0.85 * f_fund <= f_ortho <= 1.15 * f_fund:
                f_fund = 0.5 * (f_fund + f_ortho)

    period_px = float(n_pad / max(f_fund, 1e-6))
    period_m = period_px * pixel_m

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
        diagnostics={"period_px": period_px, "f_fund": f_fund, "side": side, "n_pad": n_pad},
    )


def measure_pillar_diameter(img_u16: np.ndarray, pixel_m: float) -> MetrologyResult:
    """Measure median top diameter of pillars in uniform test field beside metalens."""
    vis = _make_rgb(img_u16)
    arr = np.asarray(img_u16, dtype=np.float32)

    # First check for periodic conical/stepped pillar array via unit-cell folding (real Virtual SEM).
    lat_res = measure_lattice_period(img_u16, pixel_m)
    p_px_est = float(lat_res.diagnostics.get("period_px", 0.0)) if lat_res.confidence > 0.5 else 0.0
    if 22.0 <= p_px_est <= 260.0:
        from sem_agent.perception.defect_detectors import _lattice_period_and_fold

        out_sz = max(64, min(180, int(round(1.25 * p_px_est))))
        if out_sz % 2 == 1:
            out_sz += 1
        fold, px_f, py_f, n_folds = _lattice_period_and_fold(arr, out_size=out_sz)
        if n_folds >= 6 and px_f > 18.0:
            fh, fw = fold.shape
            cy_f, cx_f = 0.5 * fh, 0.5 * fw
            yy, xx = np.indices((fh, fw))
            rr = np.hypot(xx - cx_f, yy - cy_f)
            max_r = min(int(fh // 2 - 2), int(round(0.48 * min(px_f, py_f))))
            if max_r >= 8:
                prof = np.array(
                    [float(np.median(fold[(rr >= r - 0.5) & (rr < r + 0.5)])) for r in range(max_r + 1)],
                    dtype=np.float64,
                )
                prof_s = cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (0, 0), 0.7).ravel().astype(np.float64)
                r_pk = int(np.argmax(prof_s))
                i_core = float(np.median(prof_s[: max(2, r_pk // 2)])) if r_pk >= 2 else float(prof_s[0])
                i_out = float(np.percentile(prof_s[min(len(prof_s) - 1, r_pk + 2) :], 20.0))
                # Conical pillar top plateau + bright sidewall ring peak at r_pk >= 4
                if r_pk >= 4 and float(prof_s[r_pk]) > i_core + 0.12 * max(float(prof_s[r_pk]) - i_out, 1.0):
                    dr = np.gradient(prof_s[: min(len(prof_s), r_pk + 2)])
                    r_lo = max(2, int(round(0.35 * r_pk)))
                    if len(dr) > r_lo + 1 and r_pk >= r_lo:
                        r_in_i = r_lo + int(np.argmax(dr[r_lo : r_pk + 1]))
                        r_in_sub = _subpixel_peak_1d(dr, r_in_i)
                        diam_px = 2.0 * r_in_sub
                        diam_m = diam_px * pixel_m
                        cv2.circle(vis, (vis.shape[1] // 2, vis.shape[0] // 2), int(round(r_in_sub)), (0, 255, 0), 2)
                        cv2.putText(
                            vis,
                            f"Pillar D_top (fold): {diam_m * 1e9:.1f} nm ({diam_px:.2f} px, n={n_folds})",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.72,
                            (0, 255, 255),
                            2,
                        )
                        return MetrologyResult(
                            value=diam_m,
                            unit="m",
                            confidence=0.96,
                            annotated_rgb=vis,
                            diagnostics={
                                "method": "folded_conical_top",
                                "n_folds": n_folds,
                                "r_pk": r_pk,
                                "r_in_px": r_in_sub,
                                "diam_px": diam_px,
                                "period_px": 0.5 * (px_f + py_f),
                            },
                        )

    norm = _to_norm(img_u16)
    smooth = cv2.GaussianBlur(norm, (0, 0), 0.9)
    u8 = np.clip(smooth * 255.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h, w = bw.shape
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    diams_px: list[float] = []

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
