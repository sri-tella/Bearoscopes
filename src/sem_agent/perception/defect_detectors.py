"""Routed defect detectors with classical fallbacks for Challenge 3.2 (SEM Defect Hunt)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import networkx as nx
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.feature import peak_local_max
from skimage.filters import frangi
from skimage.measure import regionprops
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

from sem_agent.perception.anomaly_dino import AnomalyDINO, periodic_self_subtraction
from sem_agent.task_spec import TaskKind


@dataclass
class DefectDetection:
    """Detected defect localization and quantitative metrology."""

    found: bool
    u_px: float
    v_px: float
    bbox: tuple[int, int, int, int]
    confidence: float
    equiv_diameter_m: float = 0.0
    area_m2: float = 0.0
    length_m: float = 0.0
    gap_m: float = 0.0
    annotated_rgb: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _to_u8(img_u16: np.ndarray) -> np.ndarray:
    arr = img_u16.astype(np.float32)
    lo, hi = np.percentile(arr, (1.0, 99.0))
    return np.clip((arr - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)


_SAM2_CACHE: dict[str, Any] = {}


def refine_mask_sam2(
    img_u8: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray | None:
    """Optional SegSEM-gated box-prompted SAM2 mask refinement (sam2 or HuggingFace transformers)."""
    rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB) if img_u8.ndim == 2 else img_u8
    bw: np.ndarray | None = None

    try:
        from sam2.build_sam import build_sam2  # type: ignore[import-not-found]
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-not-found]

        if "sam2_pred" not in _SAM2_CACHE:
            _SAM2_CACHE["sam2_pred"] = SAM2ImagePredictor(build_sam2("sam2_hiera_t.yaml", "sam2_hiera_tiny.pt"))
        predictor = _SAM2_CACHE["sam2_pred"]
        predictor.set_image(rgb)
        masks, _, _ = predictor.predict(box=np.array(bbox, dtype=np.float32), multimask_output=False)
        bw = (masks[0] > 0.5).astype(np.uint8)
    except Exception:
        try:
            import torch
            from PIL import Image
            from transformers import Sam2Model, Sam2Processor  # type: ignore[attr-defined]

            if "hf_sam2" not in _SAM2_CACHE:
                dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
                try:
                    proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small", local_files_only=True)
                    mod = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small", local_files_only=True).to(dev).eval()
                except Exception:
                    proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
                    mod = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to(dev).eval()
                _SAM2_CACHE["hf_sam2"] = (proc, mod, dev)
            proc, mod, dev = _SAM2_CACHE["hf_sam2"]
            pil = Image.fromarray(rgb)
            x0, y0, x1, y1 = [float(v) for v in bbox]
            inputs = proc(images=pil, input_boxes=[[[x0, y0, x1, y1]]], return_tensors="pt").to(dev)
            with torch.no_grad():
                outputs = mod(**inputs, multimask_output=False)
            post = proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])
            m = post[0][0, 0].numpy() > 0.0
            bw = m.astype(np.uint8)
        except Exception:
            return None

    if bw is None:
        return None
    h, w = bw.shape
    area = int(np.count_nonzero(bw))
    n_cc, _ = cv2.connectedComponents(bw)
    if area < 20 or area > int(0.35 * h * w) or (n_cc - 1) > 3:
        return None
    return bw


def _suppress_periodic_background_with_shift(img_u16: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Suppress repeating structures via periodic self-subtraction and report the applied shift."""
    res, shift = periodic_self_subtraction(img_u16)
    if shift == (0, 0):
        return img_u16.astype(np.float32), (0, 0)
    raw = img_u16.astype(np.float32)
    # Check if periodic shift cancels most of image variance -> periodic sample
    var_raw = float(np.var(raw))
    var_res = float(np.var(res))
    if var_raw > 1.0 and var_res < 0.45 * var_raw:
        return res, shift
    return raw, (0, 0)


def _suppress_periodic_background(img_u16: np.ndarray) -> np.ndarray:
    """Suppress repeating structures via periodic self-subtraction when strong lattice/comb exists."""
    res, _ = _suppress_periodic_background_with_shift(img_u16)
    return res


def _contour_solidity_circularity(comp_u8: np.ndarray, area: float) -> tuple[float, float]:
    """Return contour (solidity, circularity) for compact particle filtering."""
    cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0, 0.0
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_area = max(float(cv2.contourArea(hull)), 1.0)
    perim = max(float(cv2.arcLength(cnt, True)), 1.0)
    sol = float(area) / hull_area
    circ = 4.0 * math.pi * float(area) / (perim * perim)
    return sol, circ


def _interp_crossing_1d(rs_arr: np.ndarray, prof: np.ndarray, target: float, i0: int, i1: int) -> float:
    """Linear sub-index crossing finder on a 1D radial profile between indices [i0, i1]."""
    i0_c = max(0, min(len(rs_arr) - 1, i0))
    i1_c = max(i0_c, min(len(rs_arr) - 1, i1))
    seg = prof[i0_c : i1_c + 1]
    rseg = rs_arr[i0_c : i1_c + 1]
    for k in range(len(seg) - 1):
        va, vb = float(seg[k]), float(seg[k + 1])
        if (va <= target <= vb) or (vb <= target <= va):
            if abs(vb - va) < 1e-9:
                return float(rseg[k])
            return float(rseg[k] + (target - va) / (vb - va) * (rseg[k + 1] - rseg[k]))
    return float(rseg[int(np.argmin(np.abs(seg - target)))])


def _detect_large_sphere_otsu(
    img_u16: np.ndarray,
    raw_u8: np.ndarray,
    sm_raw: np.ndarray,
    diff_pos: np.ndarray,
    diff_abs: np.ndarray,
    pixel_m: float,
    min_diam_m: float = 0.0,
) -> dict[str, Any] | None:
    """Detect high-mag isolated large sphere via smoothed Otsu + linear-16bit 48-angle upper-limb gradient."""
    h, w = raw_u8.shape
    mid_mag = pixel_m > 1.2e-7
    target_diff = diff_pos if float(np.max(diff_pos)) >= 25.0 else diff_abs
    max_d = float(np.max(target_diff))
    if mid_mag and max_d < 35.0:
        return None
    diff_u8 = np.clip(target_diff * 255.0 / max(max_d, 1.0), 0, 255).astype(np.uint8)
    t_otsu, bw_lg = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mid_mag:
        t_raw = max(float(t_otsu) * max_d / 255.0, 0.35 * max_d, 30.0)
        bw_lg = (target_diff >= t_raw).astype(np.uint8) * 255
        min_area, min_contrast, min_circ = 150, 35.0, 0.60
    else:
        min_area, min_contrast, min_circ = 400, 22.0, 0.25
    bw_lg = cv2.morphologyEx(bw_lg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    close_k = np.ones((11, 11), np.uint8) if mid_mag else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bw_lg = cv2.morphologyEx(bw_lg, cv2.MORPH_CLOSE, close_k)
    if not mid_mag:
        cnts_f, _ = cv2.findContours(bw_lg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bw_filled = np.zeros_like(bw_lg)
        cv2.drawContours(bw_filled, cnts_f, -1, 255, cv2.FILLED)
        bw_lg = bw_filled
    n_lg, lbl_lg, st_lg, ct_lg = cv2.connectedComponentsWithStats(bw_lg)

    best: dict[str, Any] | None = None
    best_mask: np.ndarray | None = None
    best_score = -1.0
    img_med_u16 = float(np.median(img_u16))
    for lbl in range(1, n_lg):
        x, y, bw_x, bw_y, area = st_lg[lbl]
        if area < min_area or area > 0.40 * h * w:
            continue
        if x <= 4 or y <= 4 or x + bw_x >= w - 4 or y + bw_y >= h - 4:
            continue
        cx_l, cy_l = float(ct_lg[lbl][0]), float(ct_lg[lbl][1])
        if cx_l < 32.0 or cx_l > w - 32.0 or cy_l < 32.0 or cy_l > h - 32.0:
            continue
        aspect = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
        fill = area / max(float(bw_x * bw_y), 1.0)
        if aspect < 0.55 or fill < 0.50:
            continue
        comp_mask = lbl_lg == lbl
        sol, circ = _contour_solidity_circularity(comp_mask.astype(np.uint8), float(area))
        if sol < 0.75 or circ < min_circ:
            continue
        eq_d_cand = 2.0 * math.sqrt(float(area) / math.pi) * pixel_m
        if min_diam_m > 0.0 and eq_d_cand < min_diam_m:
            continue
        if not mid_mag and target_diff is diff_pos:
            core_r = max(4, int(round(0.22 * min(bw_x, bw_y))))
            cx_i, cy_i = int(round(cx_l)), int(round(cy_l))
            core_patch = img_u16[
                max(0, cy_i - core_r) : min(h, cy_i + core_r),
                max(0, cx_i - core_r) : min(w, cx_i + core_r),
            ]
            if core_patch.size > 0 and float(np.median(core_patch)) < img_med_u16:
                continue
        contrast = float(np.mean(diff_abs[comp_mask]))
        if contrast < min_contrast:
            continue
        sc = contrast * math.sqrt(area) * aspect * fill
        if sc > best_score:
            best_score = sc
            best_mask = comp_mask
            best = {
                "cx": cx_l,
                "cy": cy_l,
                "bbox": (int(x), int(y), int(x + bw_x), int(y + bw_y)),
                "area": float(area),
                "peak": min(95.0, contrast * 1.2),
                "aspect": aspect,
                "mode": "otsu_large_sphere",
            }

    if best is not None and best_mask is not None and not mid_mag:
        x0_b, y0_b, x1_b, y1_b = best["bbox"]
        r_est = max(0.5 * float(x1_b - x0_b), math.sqrt(best["area"] / math.pi))
        cx_c = 0.5 * float(x0_b + x1_b)
        cy_c = float(y0_b) + r_est
        f_im = img_u16.astype(np.float32)
        thetas = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
        cos_t = np.cos(thetas).astype(np.float32)
        sin_t = np.sin(thetas).astype(np.float32)
        r_cur = r_est
        n_inliers = 0
        unclipped_rays = 0
        px_a = np.empty(0, dtype=np.float64)
        py_a = np.empty(0, dtype=np.float64)
        for _ in range(2):
            max_r_in_bounds = int(min(cx_c, w - 1 - cx_c, cy_c, h - 1 - cy_c))
            r_lo = max(6.0, 0.72 * r_cur)
            r_hi = min(float(max_r_in_bounds), 1.32 * r_cur)
            if r_hi < max(r_lo + 8.0, 1.15 * r_cur):
                n_inliers = 0
                break
            rs = np.arange(r_lo, r_hi, 0.25)
            lo_i = max(1, int((0.78 * r_cur - r_lo) / 0.25))
            hi_i = min(len(rs) - 6, int((1.12 * r_cur - r_lo) / 0.25))
            if hi_i <= lo_i + 2:
                n_inliers = 0
                break
            rr_mat = rs[None, :].astype(np.float32)
            map_x = (cx_c + cos_t[:, None] * rr_mat).astype(np.float32)
            map_y = (cy_c + sin_t[:, None] * rr_mat).astype(np.float32)
            profs = cv2.remap(f_im, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pts_x: list[float] = []
            pts_y: list[float] = []
            unclipped_rays = 0
            for k_t in range(len(thetas)):
                prof = profs[k_t]
                rim_i = lo_i + int(np.argmax(prof[lo_i:hi_i]))
                i_pk = float(prof[rim_i])
                s_end = min(len(prof) - 1, rim_i + max(12, int(0.18 * r_cur / 0.25)))
                if s_end <= rim_i:
                    continue
                min_i = rim_i + int(np.argmin(prof[rim_i:s_end]))
                i_min = float(prof[min_i])
                if (i_pk - i_min) <= 400.0 or min_i <= rim_i:
                    continue
                is_unclipped = i_pk < 64500.0
                frac = 0.05 if is_unclipped else 0.08
                r_o = _interp_crossing_1d(rs, prof, i_min + frac * (i_pk - i_min), rim_i, min_i)
                if 0.75 * r_cur <= r_o <= 1.25 * r_cur:
                    pts_x.append(cx_c + r_o * float(cos_t[k_t]))
                    pts_y.append(cy_c + r_o * float(sin_t[k_t]))
                    if is_unclipped:
                        unclipped_rays += 1
            if len(pts_x) < 36:
                n_inliers = 0
                break
            px_a = np.asarray(pts_x, dtype=np.float64)
            py_a = np.asarray(pts_y, dtype=np.float64)
            for _ in range(2):
                A = np.column_stack([2.0 * px_a, 2.0 * py_a, np.ones_like(px_a)])
                b = px_a * px_a + py_a * py_a
                sol, *_ = np.linalg.lstsq(A, b, rcond=None)
                cx_n, cy_n = float(sol[0]), float(sol[1])
                r_n = math.sqrt(max(float(sol[2]) + cx_n * cx_n + cy_n * cy_n, 1.0))
                res = np.abs(np.hypot(px_a - cx_n, py_a - cy_n) - r_n)
                keep = res <= max(1.5, float(np.median(res)) * 2.5)
                if int(np.sum(keep)) >= 24:
                    px_a, py_a = px_a[keep], py_a[keep]
            cx_c, cy_c, r_cur = cx_n, cy_n, r_n
            n_inliers = int(len(px_a))
        if n_inliers >= 36 and 0.75 * r_est <= r_cur <= 1.35 * r_est and len(px_a) >= 36:
            rr_c = np.hypot(px_a - cx_c, py_a - cy_c)
            # 18-gon polygonal sphere mesh chord-to-circumscribed vertex correction
            r_med18 = float(np.median(rr_c)) / 0.98984
            r_p90 = float(np.percentile(rr_c, 90.0))
            if r_p90 / max(r_med18, 1.0) > 1.08:
                return None
            if unclipped_rays >= 0.7 * len(rr_c) and abs(r_p90 - r_med18) / max(r_med18, 1.0) <= 0.015:
                r_final = 0.5 * (r_med18 + r_p90)
            else:
                r_final = r_med18
            diam_px = 2.0 * r_final
            best["cx"] = cx_c
            best["cy"] = cy_c
            best["bbox"] = (
                max(0, int(round(cx_c - r_final))),
                max(0, int(round(cy_c - r_final))),
                min(w - 1, int(round(cx_c + r_final))),
                min(h - 1, int(round(cy_c + r_final))),
            )
            best["grad_outer_diam_px"] = diam_px
            best["equiv_diam_px"] = diam_px
            best["rim_inliers"] = n_inliers
            best["unclipped_rays"] = unclipped_rays
            best["r_med18_px"] = r_med18
            best["r_p90_px"] = r_p90
            best["r_final_px"] = r_final
            best["sat_hi_frac"] = float(np.mean(img_u16 >= 65500))
    return best


def detect_particles(img_u16: np.ndarray, pixel_m: float, min_diam_m: float = 0.0) -> DefectDetection:
    """Detect bright/dark particle contamination via periodic suppression + multi-scale morphology."""
    raw_u8 = _to_u8(img_u16)
    h, w = raw_u8.shape
    sm_raw = cv2.GaussianBlur(raw_u8, (15, 15), 4.0)
    bg_med = float(np.median(sm_raw))
    diff_pos = np.clip(sm_raw.astype(np.float32) - bg_med, 0.0, 255.0)
    diff_abs = np.abs(sm_raw.astype(np.float32) - bg_med)

    if min_diam_m >= 1.5e-6 and pixel_m <= 2.0e-7:
        best_lg = _detect_large_sphere_otsu(img_u16, raw_u8, sm_raw, diff_pos, diff_abs, pixel_m, min_diam_m=min_diam_m)
        if best_lg is not None:
            vis_lg = cv2.cvtColor(raw_u8, cv2.COLOR_GRAY2RGB)
            diam_px = float(best_lg.get("equiv_diam_px", 2.0 * math.sqrt(best_lg["area"] / math.pi)))
            eq_d = diam_px * pixel_m
            area_m2 = best_lg["area"] * pixel_m * pixel_m
            x0, y0, x1, y1 = best_lg["bbox"]
            cv2.rectangle(vis_lg, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.drawMarker(vis_lg, (int(round(best_lg["cx"])), int(round(best_lg["cy"]))), (255, 0, 0), cv2.MARKER_CROSS, 16, 2)
            return DefectDetection(
                found=True,
                u_px=best_lg["cx"],
                v_px=best_lg["cy"],
                bbox=best_lg["bbox"],
                confidence=min(0.96, best_lg["peak"] / 80.0),
                equiv_diameter_m=eq_d,
                area_m2=area_m2,
                annotated_rgb=vis_lg,
                diagnostics=best_lg,
            )

    if min_diam_m >= 2.0e-6 and pixel_m >= 4.0e-7:
        f_raw = raw_u8.astype(np.float32)
        sm3 = cv2.GaussianBlur(f_raw, (5, 5), 1.0)
        bg_wide = cv2.GaussianBlur(f_raw, (61, 61), 15.0)
        diff_lm = np.clip(sm3 - bg_wide, 0.0, 255.0)
        med_d = float(np.median(diff_lm))
        mad_d = max(float(np.median(np.abs(diff_lm - med_d))) * 1.4826, 2.0)
        thr_lm = max(med_d + 6.0 * mad_d, 40.0)
        bw_lm = cv2.morphologyEx((diff_lm >= thr_lm).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n_lm, lbl_lm, st_lm, ct_lm = cv2.connectedComponentsWithStats(bw_lm)
        best_lm: dict[str, Any] | None = None
        best_lm_sc = -1.0
        for lbl_k in range(1, n_lm):
            xk, yk, bxk, byk, areak = [int(v) for v in st_lm[lbl_k]]
            if areak < 6 or areak > 900:
                continue
            if xk <= 8 or yk <= 8 or xk + bxk >= w - 8 or yk + byk >= h - 8:
                continue
            asp_k = min(bxk, byk) / max(bxk, byk, 1)
            fill_k = float(areak) / max(float(bxk * byk), 1.0)
            if asp_k < 0.50 or fill_k < 0.45:
                continue
            comp_k = lbl_lm == lbl_k
            pk_k = float(np.max(diff_lm[comp_k]))
            mn_k = float(np.mean(diff_lm[comp_k]))
            if pk_k < 60.0 or mn_k < 35.0:
                continue
            sc_k = (pk_k ** 1.5) * mn_k * min(math.sqrt(float(areak)), 6.0) * asp_k * fill_k / 1e4
            if sc_k > best_lm_sc:
                best_lm_sc = sc_k
                best_lm = {
                    "cx": float(ct_lm[lbl_k][0]),
                    "cy": float(ct_lm[lbl_k][1]),
                    "bbox": (xk, yk, xk + bxk, yk + byk),
                    "area": float(areak),
                    "score": float(sc_k),
                    "pk": pk_k,
                    "mn": mn_k,
                    "aspect": asp_k,
                }
        if best_lm is not None:
            vis_lm = cv2.cvtColor(raw_u8, cv2.COLOR_GRAY2RGB)
            bx0, by0, bx1, by1 = best_lm["bbox"]
            cv2.rectangle(vis_lm, (bx0, by0), (bx1, by1), (0, 255, 0), 2)
            cv2.drawMarker(vis_lm, (int(round(best_lm["cx"])), int(round(best_lm["cy"]))), (255, 0, 0), cv2.MARKER_CROSS, 16, 2)
            return DefectDetection(
                found=True,
                u_px=best_lm["cx"],
                v_px=best_lm["cy"],
                bbox=best_lm["bbox"],
                confidence=min(0.95, max(0.55, best_lm["pk"] / 200.0)),
                equiv_diameter_m=2.0 * math.sqrt(best_lm["area"] / math.pi) * pixel_m,
                area_m2=best_lm["area"] * pixel_m * pixel_m,
                annotated_rgb=vis_lm,
                diagnostics={
                    "mode": "low_mag_compact_sphere",
                    "score": best_lm["score"],
                    "pk": best_lm["pk"],
                    "mn": best_lm["mn"],
                    "aspect": best_lm["aspect"],
                },
            )

    bg_suppressed, used_shift = _suppress_periodic_background_with_shift(img_u16)
    lo, hi = np.percentile(bg_suppressed, (0.5, 99.5))
    u8 = np.clip((bg_suppressed - float(lo)) * 255.0 / max(float(hi - lo), 1.0), 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(u8, (5, 5), 1.0)
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121))
    wth = np.maximum(cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, k_small), cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, k_large))
    bth = np.maximum(cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, k_small), cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, k_large))
    # Also include absolute deviation from frame median for centered large particles at high mag
    med = float(np.median(blur))
    dev = np.abs(blur.astype(np.float32) - med)
    resp = np.maximum(np.maximum(wth, bth).astype(np.float32), 0.85 * dev)

    diff_abs_u8 = np.clip(diff_abs * 255.0 / max(float(np.max(diff_abs)), 1.0), 0, 255).astype(np.uint8)
    _, bw_raw_host = cv2.threshold(diff_abs_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw_raw_host = cv2.morphologyEx(bw_raw_host, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    bw_raw_host = cv2.morphologyEx(bw_raw_host, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    _, lbl_raw, st_raw, _ = cv2.connectedComponentsWithStats(bw_raw_host)

    low_mag_large = min_diam_m >= 2.0e-6 and pixel_m >= 4.0e-7
    thr = max(float(np.mean(resp) + 3.5 * np.std(resp)), 24.0)
    bw = (resp >= thr).astype(np.uint8) * 255
    if low_mag_large:
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    else:
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    best: dict[str, Any] | None = None
    best_score = -1.0
    ring_kernel = np.ones((19, 19), np.uint8)
    mx = max(4, abs(used_shift[0]) + 8) if used_shift != (0, 0) else 4
    my = max(4, abs(used_shift[1]) + 8) if used_shift != (0, 0) else 4
    min_area_px = 10 if low_mag_large else 30

    for lbl in range(1, n_lbl):
        x, y, bw_x, bw_y, area = stats[lbl]
        if area < min_area_px or area > 0.20 * h * w:
            continue
        if x <= mx or y <= my or x + bw_x >= w - mx or y + bw_y >= h - my:
            continue
        cx_l, cy_l = float(centroids[lbl][0]), float(centroids[lbl][1])
        if cx_l < 16.0 or cx_l > w - 16.0 or cy_l < 16.0 or cy_l > h - 16.0:
            continue
        aspect = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
        if aspect < 0.45:
            continue
        # Circularity & solidity checks reject comb-tip rims and edge slivers
        fill = area / max(float(bw_x * bw_y), 1.0)
        if fill < 0.40:
            continue
        comp_mask = labels == lbl
        comp_u8 = comp_mask.astype(np.uint8)
        sol, circ = _contour_solidity_circularity(comp_u8, float(area))
        if sol < (0.55 if low_mag_large else 0.65) or circ < (0.30 if low_mag_large else 0.35):
            continue
        eq_d_cand = 2.0 * math.sqrt(float(area) / math.pi) * pixel_m
        if min_diam_m > 0.0 and eq_d_cand < min_diam_m:
            continue
        # Verify positive contrast in the raw frame so dark groove shadows & periodic ghosts are rejected
        ring = (cv2.dilate(comp_u8, ring_kernel) > 0) & (~comp_mask)
        in_raw = float(np.mean(raw_u8[comp_mask]))
        ring_raw = float(np.mean(raw_u8[ring])) if np.any(ring) else in_raw
        if np.any(ring) and (in_raw - ring_raw) < 18.0:
            continue
        # Reject bright speckles within 4 px of a border-touching host (comb/pad walls) unless large or extreme contrast
        host_patch = lbl_raw[max(0, y - 4) : min(h, y + bw_y + 4), max(0, x - 4) : min(w, x + bw_x + 4)]
        host_ids = [int(hid) for hid in np.unique(host_patch) if hid > 0]
        on_border_host = any(
            (st_raw[hid][0] <= 2 or st_raw[hid][1] <= 2 or st_raw[hid][0] + st_raw[hid][2] >= w - 2 or st_raw[hid][1] + st_raw[hid][3] >= h - 2)
            and st_raw[hid][4] > 5 * area
            for hid in host_ids
        )
        if on_border_host and eq_d_cand < max(min_diam_m, 1.0e-6) and (in_raw - ring_raw) < 55.0:
            continue
        if on_border_host and np.any(ring):
            in_mean = float(np.mean(sm_raw[comp_mask]))
            ring_mean = float(np.mean(sm_raw[ring]))
            if in_mean - ring_mean < 28.0:
                continue
        peak_resp = float(np.max(resp[comp_mask]))
        score = peak_resp * math.sqrt(area) * aspect * fill
        if score > best_score:
            best_score = score
            best = {
                "cx": float(centroids[lbl][0]),
                "cy": float(centroids[lbl][1]),
                "bbox": (int(x), int(y), int(x + bw_x), int(y + bw_y)),
                "area": float(area),
                "peak": peak_resp,
                "aspect": aspect,
            }

    if best is None and pixel_m <= 2.0e-7:
        best = _detect_large_sphere_otsu(img_u16, raw_u8, sm_raw, diff_pos, diff_abs, pixel_m, min_diam_m=min_diam_m)

    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if best is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    diam_px = float(best.get("equiv_diam_px", 2.0 * math.sqrt(best["area"] / math.pi)))
    eq_d = diam_px * pixel_m
    area_m2 = best["area"] * pixel_m * pixel_m
    x0, y0, x1, y1 = best["bbox"]
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.drawMarker(vis, (int(round(best["cx"])), int(round(best["cy"]))), (255, 0, 0), cv2.MARKER_CROSS, 16, 2)
    return DefectDetection(
        found=True,
        u_px=best["cx"],
        v_px=best["cy"],
        bbox=best["bbox"],
        confidence=min(0.96, best["peak"] / 80.0),
        equiv_diameter_m=eq_d,
        area_m2=area_m2,
        annotated_rgb=vis,
        diagnostics=best,
    )


def segment_particles_watershed(
    gray_u8: np.ndarray,
    *,
    min_area: float = 20.0,
    max_area_frac: float = 0.25,
    min_peak_dist: int = 11,
) -> list[dict[str, float]]:
    """Segment potentially touching SEM nanoparticles via multi-scale top-hat + EDT watershed."""
    h, w = gray_u8.shape
    blur = cv2.GaussianBlur(gray_u8, (5, 5), 1.0)
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))
    wth = np.maximum(cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, k1), cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, k2))
    bth = np.maximum(cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, k1), cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, k2))
    resp = np.maximum(wth, bth)
    thr = max(float(np.mean(resp) + 1.4 * np.std(resp)), 14.0)
    fg = (resp >= thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fg_bool = fg > 0
    if not np.any(fg_bool):
        return []

    dist = distance_transform_edt(fg_bool)
    coords = peak_local_max(dist, min_distance=min_peak_dist, threshold_abs=3.0, labels=fg.astype(np.int32))
    if len(coords) == 0:
        _, lbl_map = cv2.connectedComponents(fg)
    else:
        markers = np.zeros_like(fg, dtype=np.int32)
        for idx, (r, c) in enumerate(coords, start=1):
            markers[r, c] = idx
        lbl_map = watershed(-dist, markers, mask=fg_bool)

    max_area = max_area_frac * h * w
    out: list[dict[str, float]] = []
    for prop in regionprops(lbl_map):
        area = float(prop.area)
        if area < min_area or area > max_area:
            continue
        cy, cx = prop.centroid
        out.append({
            "cx": float(cx),
            "cy": float(cy),
            "area": area,
            "eq_d": 2.0 * math.sqrt(area / math.pi),
        })
    return out


def _is_truly_periodic(img_u16: np.ndarray, shift: tuple[int, int]) -> bool:
    """True iff shifting by (dx, dy) cancels image variance (using single shift, not min)."""
    if shift == (0, 0):
        return False
    arr = img_u16.astype(np.float32)
    dx, dy = shift
    shifted = np.roll(np.roll(arr, shift=dy, axis=0), shift=dx, axis=1)
    ay, ax = abs(dy), abs(dx)
    sl_y = slice(ay, arr.shape[0] - ay if ay > 0 else None)
    sl_x = slice(ax, arr.shape[1] - ax if ax > 0 else None)
    diff = arr[sl_y, sl_x] - shifted[sl_y, sl_x]
    v_raw = float(np.var(arr[sl_y, sl_x]))
    return v_raw > 1.0 and float(np.var(diff)) < 0.35 * v_raw


def _segment_gold_pad_interior(f: np.ndarray) -> np.ndarray:
    """Segment the flat bright interior of gold bond pads while filling interior cracks."""
    h, w = f.shape
    f_sm = cv2.GaussianBlur(f, (15, 15), 3.0)
    p05, p50, p90 = np.percentile(f_sm, (5.0, 50.0, 90.0))
    if float(p90 - p05) < 0.25:
        pad_int = np.zeros((h, w), dtype=bool)
        if float(p50) >= 0.30 and h > 48 and w > 48:
            pad_int[24 : h - 24, 24 : w - 24] = True
        return pad_int
    u8_sm = np.clip(f_sm * 255.0, 0, 255).astype(np.uint8)
    _, otsu = cv2.threshold(u8_sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
    filled = binary_fill_holes(closed > 0).astype(np.uint8) * 255
    eroded = cv2.erode(filled, np.ones((41, 41), np.uint8)) > 0
    if h > 48 and w > 48:
        eroded[:24, :] = False
        eroded[-24:, :] = False
        eroded[:, :24] = False
        eroded[:, -24:] = False
    return eroded


def _detect_pad_crack(img_u16: np.ndarray, pixel_m: float) -> DefectDetection:
    """Detect dark cracks strictly inside gold bond pad interiors using MAD-gated dark_blur."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    f = u8.astype(np.float32) / 255.0
    pad_int = _segment_gold_pad_interior(f)
    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if int(np.count_nonzero(pad_int)) < 800:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    f_blur = cv2.GaussianBlur(f, (5, 5), 1.5)
    vals_b = f_blur[pad_int]
    pad_med_b = float(np.median(vals_b))
    mad_b = float(np.median(np.abs(vals_b - pad_med_b))) * 1.4826
    dark_blur = np.clip(pad_med_b - f_blur, 0.0, 1.0)
    dark_blur[~pad_int] = 0.0

    thr_db = max(0.18, 5.5 * mad_b)
    bw = (dark_blur >= thr_db).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)

    best: dict[str, Any] | None = None
    best_mask: np.ndarray | None = None
    best_score = -1.0
    for lbl in range(1, n_lbl):
        x, y, bx, by, area = stats[lbl]
        if area < 30:
            continue
        diag = math.hypot(bx, by)
        if diag < 25.0:
            continue
        comp_mask = labels == lbl
        mdb = float(np.mean(dark_blur[comp_mask]))
        mxdb = float(np.max(dark_blur[comp_mask]))
        elong = diag / max(math.sqrt(area), 1.0)
        if mdb < 0.20 or mxdb < 0.32 or elong < 1.6:
            continue
        score = diag * elong * mdb
        if score > best_score:
            best_score = score
            best_mask = comp_mask
            best = {
                "cx": float(centroids[lbl][0]),
                "cy": float(centroids[lbl][1]),
                "bbox": (int(x), int(y), int(x + bx), int(y + by)),
                "diag": diag,
                "area": float(area),
            }

    if best is None or best_mask is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    skel = skeletonize(best_mask)
    length_px = max(float(np.count_nonzero(skel)), best["diag"])
    x0, y0, x1, y1 = best["bbox"]
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    return DefectDetection(
        found=True,
        u_px=best["cx"],
        v_px=best["cy"],
        bbox=best["bbox"],
        confidence=0.88,
        length_m=length_px * pixel_m,
        area_m2=best["area"] * pixel_m * pixel_m,
        annotated_rgb=vis,
    )


def rank_pads_by_template_residual(
    pad_frames: list[tuple[np.ndarray, dict[str, Any]]],
) -> list[tuple[int, float, tuple[float, float], DefectDetection]]:
    """Rank 1500x gold bond-pad frames using leave-one-out canonical healthy-pad subtraction + crack detector."""
    if not pad_frames:
        return []

    norm_size = 192
    crops: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None] = []
    dets: list[DefectDetection] = []
    for im_p, ro_p in pad_frames:
        px_m = float(ro_p.get("pixel", 1e-7))
        dets.append(_detect_pad_crack(im_p, px_m))
        u8 = _to_u8(im_p)
        h, w = u8.shape
        f = u8.astype(np.float32) / 255.0
        f_sm = cv2.GaussianBlur(f, (15, 15), 3.0)
        p05, p90 = np.percentile(f_sm, (5.0, 90.0))
        if float(p90 - p05) < 0.18:
            crops.append(None)
            continue
        u8_sm = np.clip(f_sm * 255.0, 0, 255).astype(np.uint8)
        _, otsu = cv2.threshold(u8_sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
        filled = (binary_fill_holes(closed > 0).astype(np.uint8)) * 255
        n_lbl, lbls, st, _ = cv2.connectedComponentsWithStats(filled)
        best_lbl = -1
        best_area = 0
        for lbl in range(1, n_lbl):
            ar = int(st[lbl, cv2.CC_STAT_AREA])
            if ar > best_area:
                best_area = ar
                best_lbl = lbl
        if best_lbl < 0 or best_area < 12000:
            crops.append(None)
            continue
        x0 = int(st[best_lbl, cv2.CC_STAT_LEFT])
        y0 = int(st[best_lbl, cv2.CC_STAT_TOP])
        bw = int(st[best_lbl, cv2.CC_STAT_WIDTH])
        bh = int(st[best_lbl, cv2.CC_STAT_HEIGHT])
        if bw < 80 or bh < 80 or not (0.65 <= float(bw) / max(float(bh), 1.0) <= 1.55):
            crops.append(None)
            continue
        comp_u8 = ((lbls == best_lbl).astype(np.uint8)) * 255
        eroded = cv2.erode(comp_u8, np.ones((29, 29), np.uint8)) > 0
        if int(np.count_nonzero(eroded)) < 4000:
            crops.append(None)
            continue
        med_pad = max(float(np.median(f[eroded])), 0.25)
        f_crop = cv2.resize(f[y0 : y0 + bh, x0 : x0 + bw] / med_pad, (norm_size, norm_size), interpolation=cv2.INTER_AREA)
        m_crop = cv2.resize(eroded[y0 : y0 + bh, x0 : x0 + bw].astype(np.uint8), (norm_size, norm_size), interpolation=cv2.INTER_NEAREST) > 0
        crops.append((f_crop.astype(np.float32), m_crop, (x0, y0, bw, bh)))

    valid_idxs = [i for i, c in enumerate(crops) if c is not None]
    results: list[tuple[int, float, tuple[float, float], DefectDetection]] = []
    for idx_i, (im_p, _) in enumerate(pad_frames):
        det_i = dets[idx_i]
        t_score = 0.0
        pick_uv = (det_i.u_px, det_i.v_px)
        if crops[idx_i] is not None and len(valid_idxs) >= 3:
            f_i, m_i, (x0, y0, bw, bh) = crops[idx_i]  # type: ignore[misc]
            peers = np.stack([crops[j][0] for j in valid_idxs if j != idx_i], axis=0)  # type: ignore[index]
            t_med = np.median(peers, axis=0)
            mad_peers = np.median(np.abs(peers - t_med), axis=0) * 1.4826
            valid_int = m_i & (mad_peers <= 0.075)
            valid_int[:8, :] = False
            valid_int[-8:, :] = False
            valid_int[:, :8] = False
            valid_int[:, -8:] = False
            if int(np.count_nonzero(valid_int)) >= 400:
                res = cv2.GaussianBlur(np.clip(t_med - f_i, 0.0, 1.0), (5, 5), 1.2)
                res[~valid_int] = 0.0
                vals_v = res[valid_int]
                med_r = float(np.median(vals_v))
                mad_r = max(float(np.median(np.abs(vals_v - med_r))) * 1.4826, 0.015)
                py_r, px_r = np.unravel_index(int(np.argmax(res)), res.shape)
                pk_r = float(res[py_r, px_r])
                z_r = (pk_r - med_r) / mad_r
                t_score = max(0.0, z_r - 3.5) * pk_r
                if not det_i.found:
                    pick_uv = (
                        float(x0) + (float(px_r) + 0.5) * float(bw) / float(norm_size),
                        float(y0) + (float(py_r) + 0.5) * float(bh) / float(norm_size),
                    )
        total_score = t_score + (4.0 if det_i.found else 0.0)
        results.append((idx_i, float(total_score), pick_uv, det_i))

    results.sort(key=lambda item: item[1], reverse=True)
    return results


def detect_cracks(img_u16: np.ndarray, pixel_m: float, pad_only: bool = False) -> DefectDetection:
    """Detect dark microcracks via periodic/substrate suppression + Frangi ridge filter."""
    if pad_only:
        return _detect_pad_crack(img_u16, pixel_m)
    res, shift = periodic_self_subtraction(img_u16)
    is_per = _is_truly_periodic(img_u16, shift)
    dark_blur: np.ndarray | None = None
    if is_per:
        lo, hi = np.percentile(res, (0.5, 99.5))
        f = np.clip((res - float(lo)) / max(float(hi - lo), 1.0), 0.0, 1.0).astype(np.float32)
        dark_below_sub = f
        ridge = frangi(f, sigmas=range(1, 4), black_ridges=False).astype(np.float32)
    else:
        u8 = _to_u8(img_u16)
        h_u8, w_u8 = u8.shape
        f = u8.astype(np.float32) / 255.0
        sub_med = float(np.median(f))
        f_smooth = cv2.GaussianBlur(f, (9, 9), 2.0)
        bright_mask = (f_smooth > min(0.92, sub_med + 0.22)).astype(np.uint8)
        pad_int = cv2.erode(bright_mask, np.ones((21, 21), np.uint8)) > 0
        bright_edge = (cv2.dilate(bright_mask, np.ones((17, 17), np.uint8)) > 0) & (~pad_int)

        f_blur = cv2.GaussianBlur(f, (5, 5), 1.5)
        raw_f = img_u16.astype(np.float32)
        ea = float(np.var(cv2.GaussianBlur(raw_f, (7, 7), 2.0))) / max(float(np.var(raw_f)), 1e-8)
        mask_out = bright_edge
        if ea < 0.08:
            rb = frangi(f_blur, sigmas=range(1, 4), black_ridges=True).astype(np.float32)
            rb[mask_out] = 0.0
            rb_rat = float(np.max(rb)) / max(float(np.percentile(rb, 99.0)), 1e-8)
            if rb_rat < 3.8:
                vis_blank = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
                return DefectDetection(False, w_u8 / 2.0, h_u8 / 2.0, (0, 0, w_u8, h_u8), 0.1, annotated_rgb=vis_blank)

        ridge = frangi(f, sigmas=range(1, 4), black_ridges=True).astype(np.float32)
        dark_below_sub = np.clip(sub_med - f, 0.0, 1.0)
        dark_blur = np.clip(float(np.median(f_blur)) - f_blur, 0.0, 1.0)
        if int(np.count_nonzero(pad_int)) >= 1500:
            pad_med = float(np.median(f[pad_int]))
            dark_below_sub[pad_int] = np.clip(pad_med - f[pad_int], 0.0, 1.0)
            pad_med_b = float(np.median(f_blur[pad_int]))
            dark_blur[pad_int] = np.clip(pad_med_b - f_blur[pad_int], 0.0, 1.0)
        dark_below_sub[bright_edge] = 0.0
        dark_blur[bright_edge] = 0.0
        ridge[bright_edge] = 0.0

    u8 = _to_u8(img_u16)
    ridge_norm = ridge / max(float(np.max(ridge)), 1e-8)
    comb = ridge_norm * (0.1 + dark_below_sub)

    thr = max(float(np.mean(comb) + 3.0 * np.std(comb)), 0.04)
    bw = (comb >= thr).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    h, w = u8.shape
    best: dict[str, Any] | None = None
    best_score = -1.0

    for lbl in range(1, n_lbl):
        x, y, bw_x, bw_y, area = stats[lbl]
        if area < 20:
            continue
        diag = math.hypot(bw_x, bw_y)
        if diag < 14.0:
            continue
        comp_mask = labels == lbl
        darkness = float(np.mean(dark_below_sub[comp_mask]))
        if darkness < 0.03:
            continue
        if dark_blur is not None:
            mean_db = float(np.mean(dark_blur[comp_mask]))
            if mean_db < 0.045:
                continue
        elongation = diag / max(math.sqrt(area), 1.0)
        score = diag * elongation * darkness
        if score > best_score:
            best_score = score
            skel = skeletonize(comp_mask)
            length_px = float(np.count_nonzero(skel))
            best = {
                "cx": float(centroids[lbl][0]),
                "cy": float(centroids[lbl][1]),
                "bbox": (int(x), int(y), int(x + bw_x), int(y + bw_y)),
                "length_px": max(length_px, diag),
                "area": float(area),
            }

    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if best is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    x0, y0, x1, y1 = best["bbox"]
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    return DefectDetection(
        found=True,
        u_px=best["cx"],
        v_px=best["cy"],
        bbox=best["bbox"],
        confidence=0.88,
        length_m=best["length_px"] * pixel_m,
        area_m2=best["area"] * pixel_m * pixel_m,
        annotated_rgb=vis,
        diagnostics=best,
    )


def _tip_outward_tangent(G: nx.Graph, tip: tuple[int, int], steps: int = 6) -> tuple[float, float]:
    """Estimate unit tangent pointing outward from tip toward any opposing severed trace."""
    cur = tip
    prev = None
    for _ in range(steps):
        nbs = [nb for nb in G.neighbors(cur) if nb != prev]
        if not nbs:
            break
        prev, cur = cur, nbs[0]
    vx = float(tip[0] - cur[0])
    vy = float(tip[1] - cur[1])
    norm = math.hypot(vx, vy)
    return (vx / norm, vy / norm) if norm > 1e-6 else (0.0, 0.0)


def detect_broken_connection(img_u16: np.ndarray, pixel_m: float) -> DefectDetection:
    """Detect severed conductive trace via Otsu + morph-close + collinear skeleton tips."""
    u8 = _to_u8(img_u16)
    arr_f = cv2.GaussianBlur(img_u16.astype(np.float32), (5, 5), 1.0)
    arr_min = float(np.min(arr_f))
    arr_span = max(float(np.max(arr_f)) - arr_min, 1.0)
    otsu_u8 = np.clip(np.rint((arr_f - arr_min) / arr_span * 255.0), 0, 255).astype(np.uint8)
    otsu_thr_u8, _ = cv2.threshold(otsu_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_f = arr_min + (float(otsu_thr_u8) / 255.0) * arr_span
    bw_otsu = arr_f >= otsu_f
    if float(np.mean(bw_otsu)) > 0.45:
        med = float(np.median(arr_f))
        mad = float(np.median(np.abs(arr_f - med))) * 1.4826
        rob_f = min(med + 3.5 * max(mad, 1.0), arr_min + 0.85 * arr_span)
        bw = (arr_f >= max(otsu_f, rob_f)).astype(np.uint8) * 255
    else:
        bw = bw_otsu.astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    skel = skeletonize(bw > 0)
    ys, xs = np.where(skel)
    h, w = u8.shape
    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)

    if len(xs) < 20:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    G = nx.Graph()
    pts = set(zip(xs.tolist(), ys.tolist()))
    for x, y in pts:
        G.add_node((x, y))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (x + dx, y + dy)
                if nb in pts:
                    G.add_edge((x, y), nb)

    margin = 15
    interior_tips = [
        n
        for n, deg in G.degree()
        if deg == 1 and margin <= n[0] < w - margin and margin <= n[1] < h - margin
    ]

    if len(interior_tips) < 2:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.15, annotated_rgb=vis)

    # Precompute connected-component IDs once in O(V+E) instead of per-pair BFS
    comp_id: dict[tuple[int, int], int] = {}
    for cid, comp in enumerate(nx.connected_components(G)):
        if len(comp) < 12:
            continue
        for node in comp:
            comp_id[node] = cid
    interior_tips = [n for n in interior_tips if n in comp_id][:150]
    tangents = {n: _tip_outward_tangent(G, n) for n in interior_tips}

    # Find nearest collinear opposing pair of interior degree-1 endpoints
    best_pair = None
    best_dist = 0.0
    best_score = float("inf")
    for i in range(len(interior_tips)):
        p1 = interior_tips[i]
        c1 = comp_id[p1]
        t1 = tangents[p1]
        for j in range(i + 1, len(interior_tips)):
            p2 = interior_tips[j]
            dx = float(p2[0] - p1[0])
            dy = float(p2[1] - p1[1])
            d = math.hypot(dx, dy)
            if d < 4.0 or d > 0.35 * max(w, h):
                continue
            if comp_id[p2] == c1 and nx.shortest_path_length(G, p1, p2) < 3.0 * d:
                continue
            t2 = tangents[p2]
            ux, uy = dx / d, dy / d
            align = 0.5 * (max(0.0, t1[0] * ux + t1[1] * uy) + max(0.0, -t2[0] * ux - t2[1] * uy))
            score = d * (1.4 - 0.4 * align)
            if score < best_score:
                best_score = score
                best_dist = d
                best_pair = (p1, p2)

    if best_pair is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.2, annotated_rgb=vis)

    p1, p2 = best_pair
    mx = 0.5 * (p1[0] + p2[0])
    my = 0.5 * (p1[1] + p2[1])
    pad = max(12, int(round(best_dist * 0.6)))
    bbox = (max(0, int(mx) - pad), max(0, int(my) - pad), min(w, int(mx) + pad), min(h, int(my) + pad))
    cv2.circle(vis, p1, 6, (255, 0, 0), 2)
    cv2.circle(vis, p2, 6, (255, 0, 0), 2)
    cv2.line(vis, p1, p2, (0, 255, 0), 2)

    return DefectDetection(
        found=True,
        u_px=mx,
        v_px=my,
        bbox=bbox,
        confidence=0.92,
        gap_m=best_dist * pixel_m,
        annotated_rgb=vis,
        diagnostics={"p1": p1, "p2": p2, "gap_px": best_dist, "n_tips": len(interior_tips)},
    )


def detect_fabrication_defect(
    img_u16: np.ndarray,
    pixel_m: float,
    anomaly_dino: AnomalyDINO | None = None,
) -> DefectDetection:
    """Detect fabrication/unetched/bridging defect via periodic self-subtraction + AnomalyDINO."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    res, shift = periodic_self_subtraction(img_u16)
    res_blur = cv2.GaussianBlur(res, (5, 5), 1.2)
    if float(np.max(res_blur)) > 1e-6:
        res_norm = res_blur / float(np.max(res_blur))
    else:
        res_norm = np.zeros((h, w), dtype=np.float32)

    if anomaly_dino is not None:
        dino_res = anomaly_dino.score(img_u16)
        dino_norm = dino_res.heatmap / max(float(np.max(dino_res.heatmap)), 1e-6)
        fused = 0.70 * res_norm + 0.30 * dino_norm if shift != (0, 0) else dino_norm
    else:
        fused = res_norm

    # Note: periodic_self_subtraction produces two shifted copies of an isolated defect
    # separated by (dx, dy)! Group/erode or correlate with local anomaly energy to pick true center.
    thr = max(float(np.mean(fused) + 3.2 * np.std(fused)), 0.34)
    bw = (fused >= thr).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(bw)
    best: dict[str, Any] | None = None
    best_score = -1.0
    for lbl in range(1, n_lbl):
        x, y, bw_x, bw_y, area = stats[lbl]
        if area < 64 or area > 0.30 * h * w:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        # Verify against raw intensity / local smoothness so we pick the real patch over its ghost copy
        patch_std = float(np.std(u8[y : y + bw_y, x : x + bw_x]))
        patch_mean = float(np.mean(u8[y : y + bw_y, x : x + bw_x]))
        peak = float(np.max(fused[y : y + bw_y, x : x + bw_x]))
        # An unetched/bridging patch has uniform extreme intensity (low internal std relative to contrast)
        score = peak * math.sqrt(area) * (1.0 + patch_mean / 255.0) / (1.0 + 0.02 * patch_std)
        if score > best_score:
            best_score = score
            best = {
                "cx": cx,
                "cy": cy,
                "bbox": (int(x), int(y), int(x + bw_x), int(y + bw_y)),
                "area": float(area),
                "peak": peak,
            }

    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if best is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.15, annotated_rgb=vis)

    x0, y0, x1, y1 = best["bbox"]
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    eq_d = 2.0 * math.sqrt(best["area"] / math.pi) * pixel_m
    return DefectDetection(
        found=True,
        u_px=best["cx"],
        v_px=best["cy"],
        bbox=best["bbox"],
        confidence=min(0.93, best["peak"]),
        equiv_diameter_m=eq_d,
        area_m2=best["area"] * pixel_m * pixel_m,
        annotated_rgb=vis,
        diagnostics={**best, "periodic_shift": shift},
    )


def segment_metalens_disk(img_u16: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Segment the circular metalens disk -> (mask_bool, cx_px, cy_px, radius_px)."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    sm = cv2.GaussianBlur(u8.astype(np.float32), (25, 25), 6.0)
    _, bw = cv2.threshold(np.clip(sm, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    bw = binary_fill_holes(bw > 0).astype(np.uint8) * 255
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    if n_lbl <= 1:
        return np.ones((h, w), dtype=bool), w / 2.0, h / 2.0, 0.5 * min(h, w)
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[best_lbl, cv2.CC_STAT_AREA])
    if area < 0.05 * h * w:
        return np.ones((h, w), dtype=bool), w / 2.0, h / 2.0, 0.5 * min(h, w)
    return (
        labels == best_lbl,
        float(centroids[best_lbl][0]),
        float(centroids[best_lbl][1]),
        math.sqrt(area / math.pi),
    )


def _subpixel_edge_pos_with_grad(
    profile: np.ndarray,
    approx: float,
    search_pad: int,
    expected_sign: float = 0.0,
) -> tuple[float | None, float]:
    """Find 1D edge position and peak gradient magnitude near `approx` with quadratic refinement."""
    n = len(profile)
    lo = max(1, int(round(approx)) - search_pad)
    hi = min(n - 2, int(round(approx)) + search_pad)
    if hi <= lo:
        return None, 0.0
    grad_1d = np.gradient(profile.astype(np.float64))
    if expected_sign != 0.0:
        g = np.maximum(0.0, float(expected_sign) * grad_1d)
        if float(np.max(g[lo : hi + 1])) <= 1e-9:
            g = np.abs(grad_1d)
    else:
        g = np.abs(grad_1d)
    idx = lo + int(np.argmax(g[lo : hi + 1]))
    pos = float(idx)
    if 0 < idx < n - 1:
        denom = float(g[idx - 1] - 2.0 * g[idx] + g[idx + 1])
        if abs(denom) > 1e-9:
            delta = 0.5 * float(g[idx - 1] - g[idx + 1]) / denom
            if abs(delta) <= 0.6:
                pos += delta
    return pos, float(g[idx])


def _subpixel_edge_pos(
    profile: np.ndarray,
    approx: float,
    search_pad: int,
    expected_sign: float = 0.0,
) -> float | None:
    """Find 1D edge position near `approx` via directional (or abs) gradient peak with quadratic refinement."""
    pos, _ = _subpixel_edge_pos_with_grad(profile, approx, search_pad, expected_sign=expected_sign)
    return pos


def detect_metalens_patch(
    img_u16: np.ndarray,
    pixel_m: float,
    mode: str = "unetched",
    disk_mask: np.ndarray | None = None,
) -> DefectDetection:
    """Detect etched (film+pillars missing) or unetched (flat bright film) square patch inside metalens."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    f = u8.astype(np.float32) / 255.0
    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)

    valid = disk_mask.copy() if disk_mask is not None else np.ones((h, w), dtype=bool)
    if h > 24 and w > 24:
        valid[:12, :] = False
        valid[-12:, :] = False
        valid[:, :12] = False
        valid[:, -12:] = False
    if int(np.count_nonzero(valid)) < 1000:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    k = 15 if w >= 800 else 7
    m_loc = cv2.blur(f, (k, k))
    s_loc = np.sqrt(np.maximum(cv2.blur(f * f, (k, k)) - m_loc * m_loc, 0.0))

    med_f = float(np.median(m_loc[valid]))
    mad_f = float(np.median(np.abs(m_loc[valid] - med_f))) * 1.4826
    med_s = float(np.median(s_loc[valid]))
    mad_s = float(np.median(np.abs(s_loc[valid] - med_s))) * 1.4826

    mad_cap = min(mad_f, 0.08)
    if mode == "unetched":
        thr_b = med_f + max(0.14, 2.4 * mad_cap)
        norm_s = s_loc / np.sqrt(np.maximum(m_loc, 0.05))
        med_ns = float(np.median(norm_s[valid]))
        cond = valid & (m_loc > thr_b) & (norm_s < 1.05 * med_ns)
        resp = np.where(cond, np.clip((m_loc - med_f) / max(mad_cap, 0.03), 0.0, 10.0), 0.0).astype(np.float32)
    else:
        bg_f = float(np.percentile(m_loc[valid], 70.0))
        thr_d = bg_f - min(0.095, max(0.065, 1.8 * mad_cap))
        cond = valid & (m_loc < thr_d) & (s_loc < 1.15 * med_s)
        resp = np.where(cond, np.clip((bg_f - m_loc) / max(mad_cap, 0.03), 0.0, 10.0), 0.0).astype(np.float32)

    bw = (resp > 0).astype(np.uint8) * 255
    open_k = 9 if (mode == "etched" and w >= 800) else 5
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    min_side_px = max(6.0, (8.0e-6 if mode == "etched" else 2.5e-6) / max(pixel_m, 1e-12))
    max_side_px = min(0.80 * min(h, w), 70e-6 / max(pixel_m, 1e-12))

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    best: dict[str, Any] | None = None
    best_score = -1.0
    for lbl in range(1, n_lbl):
        x, y, bx, by, area = stats[lbl]
        if not (min_side_px <= bx <= max_side_px and min_side_px <= by <= max_side_px):
            continue
        aspect = float(bx) / max(float(by), 1.0)
        if not (0.65 <= aspect <= 1.55):
            continue
        rect = float(area) / max(float(bx * by), 1.0)
        if rect < 0.72:
            continue
        comp = labels == lbl
        if mode == "unetched":
            # Reject circular dust balls with dark below-particle shadow crescent
            sh_y0, sh_y1 = y + by, min(h, y + by + max(4, int(0.2 * by)))
            if sh_y1 > sh_y0 and float(np.percentile(m_loc[sh_y0:sh_y1, x : x + bx], 15.0)) < med_f - 0.12 and rect < 0.85:
                continue
        score = float(np.mean(resp[comp])) * (rect ** 2) * math.sqrt(float(area))
        if score > best_score:
            best_score = score
            best = {
                "lbl": int(lbl),
                "x0": int(x),
                "y0": int(y),
                "bx": int(bx),
                "by": int(by),
                "cx": float(centroids[lbl][0]),
                "cy": float(centroids[lbl][1]),
                "area": float(area),
                "rect": rect,
            }

    if best is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    best_mask = labels == int(best["lbl"])
    row_occ = best_mask.sum(axis=1)
    col_occ = best_mask.sum(axis=0)
    core_rows = np.where(row_occ >= 0.50 * max(1, int(row_occ.max())))[0]
    core_cols = np.where(col_occ >= 0.50 * max(1, int(col_occ.max())))[0]
    if len(core_rows) >= 2 and len(core_cols) >= 2:
        x_left = float(core_cols[0])
        x_right = float(core_cols[-1] + 1)
        y_top = float(core_rows[0])
        y_bot = float(core_rows[-1] + 1)
    else:
        x_left = float(best["x0"])
        x_right = float(best["x0"] + best["bx"])
        y_top = float(best["y0"])
        y_bot = float(best["y0"] + best["by"])
    core_w = max(1.0, x_right - x_left)
    core_h = max(1.0, y_bot - y_top)
    cx = 0.5 * (x_left + x_right)
    cy = 0.5 * (y_top + y_bot)
    side_px = math.sqrt(best["area"])
    patch_diag: dict[str, Any] = {"mode": mode, "side_px": side_px, "rect": best["rect"]}

    if core_w >= 60.0 and core_h >= 60.0:
        f16 = img_u16.astype(np.float32)
        yc0 = int(round(y_top + 0.2 * core_h))
        yc1 = max(yc0 + 1, int(round(y_top + 0.8 * core_h)))
        xc0 = int(round(x_left + 0.2 * core_w))
        xc1 = max(xc0 + 1, int(round(x_left + 0.8 * core_w)))
        gk = (9, 1)
        gsig = 2.2
        prof_h = cv2.GaussianBlur(np.median(f16[yc0:yc1, :], axis=0).reshape(1, -1), gk, gsig).ravel()
        prof_v = cv2.GaussianBlur(np.median(f16[:, xc0:xc1], axis=1).reshape(1, -1), gk, gsig).ravel()
        pad_x = max(20, min(40, int(0.08 * core_w)))
        pad_y = max(20, min(40, int(0.08 * core_h)))
        sgn = 1.0 if mode == "unetched" else -1.0
        xl, g_xl = _subpixel_edge_pos_with_grad(prof_h, x_left, pad_x, expected_sign=sgn)
        xr, g_xr = _subpixel_edge_pos_with_grad(prof_h, x_right, pad_x, expected_sign=-sgn)
        yt, g_yt = _subpixel_edge_pos_with_grad(prof_v, y_top, pad_y, expected_sign=sgn)
        yb, g_yb = _subpixel_edge_pos_with_grad(prof_v, y_bot, pad_y, expected_sign=-sgn)
        if xl is not None and xr is not None and yt is not None and yb is not None:
            rw = xr - xl
            rh = yb - yt
            # Enforce square consistency: re-fit or reconstruct single outlier edge deviating from square
            sq_tol = max(8.0, 0.03 * max(rw, rh))
            if abs(rw - rh) > sq_tol and min(rw, rh) > 20.0:
                errs = [
                    (abs(xl - x_left), "xl"),
                    (abs(xr - x_right), "xr"),
                    (abs(yt - y_top), "yt"),
                    (abs(yb - y_bot), "yb"),
                ]
                _, outlier = max(errs, key=lambda item: item[0])
                if outlier == "xl":
                    cand, g_new = _subpixel_edge_pos_with_grad(prof_h, xr - rh, 10, expected_sign=sgn)
                    xl = cand if (cand is not None and abs((xr - cand) - rh) <= sq_tol and g_new > 0.3 * max(g_xr, 1.0)) else (xr - rh)
                elif outlier == "xr":
                    cand, g_new = _subpixel_edge_pos_with_grad(prof_h, xl + rh, 10, expected_sign=-sgn)
                    xr = cand if (cand is not None and abs((cand - xl) - rh) <= sq_tol and g_new > 0.3 * max(g_xl, 1.0)) else (xl + rh)
                elif outlier == "yt":
                    cand, g_new = _subpixel_edge_pos_with_grad(prof_v, yb - rw, 10, expected_sign=sgn)
                    yt = cand if (cand is not None and abs((yb - cand) - rw) <= sq_tol and g_new > 0.3 * max(g_yb, 1.0)) else (yb - rw)
                else:
                    cand, g_new = _subpixel_edge_pos_with_grad(prof_v, yt + rw, 10, expected_sign=-sgn)
                    yb = cand if (cand is not None and abs((cand - yt) - rw) <= sq_tol and g_new > 0.3 * max(g_yt, 1.0)) else (yt + rw)
                rw = xr - xl
                rh = yb - yt
            if (0.65 * core_w <= rw <= 1.35 * core_w) and (0.65 * core_h <= rh <= 1.35 * core_h):
                x_left, x_right, y_top, y_bot = xl, xr, yt, yb
                cx = 0.5 * (xl + xr)
                cy = 0.5 * (yt + yb)
                gx = 0.5 * (g_xl + g_xr)
                gy = 0.5 * (g_yt + g_yb)
                if mode == "unetched" and max(gx, gy) > 1.35 * max(min(gx, gy), 1e-6):
                    wx, wy = gx ** 3, gy ** 3
                    side_px = (wx * rw + wy * rh) / max(wx + wy, 1e-12)
                else:
                    side_px = 0.5 * (rw + rh)
                patch_diag.update({"rw": rw, "rh": rh, "gx": gx, "gy": gy, "side_px": side_px})

    bbox_i = (int(round(x_left)), int(round(y_top)), int(round(x_right)), int(round(y_bot)))
    cv2.rectangle(vis, (bbox_i[0], bbox_i[1]), (bbox_i[2], bbox_i[3]), (0, 255, 0), 2)
    return DefectDetection(
        found=True,
        u_px=cx,
        v_px=cy,
        bbox=bbox_i,
        confidence=0.92,
        equiv_diameter_m=side_px * pixel_m,
        area_m2=(side_px * pixel_m) ** 2,
        annotated_rgb=vis,
        diagnostics=patch_diag,
    )


def find_metalens_test_area(img_u16: np.ndarray) -> tuple[float, float, tuple[int, int, int, int]]:
    """Locate the square unpatterned/test pillar array block outside the main metalens disk."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    disk_mask, dcx, dcy, dr_px = segment_metalens_disk(img_u16)
    disk_dil = cv2.dilate(disk_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    f = u8.astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(f, (9, 9), 2.0)
    bg_vals = blur[~disk_dil]
    med = float(np.median(bg_vals)) if bg_vals.size else float(np.median(blur))
    mad = float(np.median(np.abs(bg_vals - med))) * 1.4826 if bg_vals.size else 0.04
    fx = min(float(w - 40), float(dcx) + 1.25 * max(float(dr_px), 100.0))
    fy = float(dcy)
    best_res: tuple[float, float, tuple[int, int, int, int]] = (
        fx,
        fy,
        (max(0, int(fx - 45)), max(0, int(fy - 45)), min(w, int(fx + 45)), min(h, int(fy + 45))),
    )
    for thr_off, min_aspect, min_fill, min_area, min_side in (
        (max(0.05, 3.0 * mad), 0.55, 0.70, 900, 25),
        (max(0.03, 2.0 * mad), 0.50, 0.58, 700, 22),
    ):
        bw = ((~disk_dil) & (blur > med + thr_off)).astype(np.uint8) * 255
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        n_l, _, st_l, ct_l = cv2.connectedComponentsWithStats(bw)
        best_sc = -1.0
        for lbl in range(1, n_l):
            x, y, bx, by, area = [int(v) for v in st_l[lbl]]
            if area < min_area or min(bx, by) < min_side:
                continue
            aspect = min(bx, by) / max(bx, by, 1)
            fill = float(area) / max(bx * by, 1)
            if aspect >= min_aspect and fill >= min_fill:
                sc = float(area) * aspect * fill
                if sc > best_sc:
                    best_sc = sc
                    best_res = (float(ct_l[lbl][0]), float(ct_l[lbl][1]), (x, y, x + bx, y + by))
        if best_sc > 0.0:
            break
    return best_res


def _lattice_period_and_fold(img_f: np.ndarray, out_size: int = 140) -> tuple[np.ndarray, float, float, int]:
    """Estimate subpixel 2D pillar lattice periods via FFT and coherent-average unit cells."""
    h, w = img_f.shape
    f0 = img_f - float(np.mean(img_f))
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    spec = np.abs(np.fft.fft2(f0 * win)) ** 2
    px_prof = spec[0:5, :].sum(axis=0) + spec[-4:, :].sum(axis=0)
    py_prof = spec[:, 0:5].sum(axis=1) + spec[:, -4:].sum(axis=1)

    def _peak_period(prof: np.ndarray, size: int) -> float:
        kmin = max(2, int(math.floor(size / 260.0)))
        kmax = min(size // 2 - 1, int(math.ceil(size / 30.0)))
        k = kmin + int(np.argmax(prof[kmin:kmax]))
        dk = 0.0
        if kmin < k < kmax - 1:
            y1, y2, y3 = float(prof[k - 1]), float(prof[k]), float(prof[k + 1])
            den = y1 - 2.0 * y2 + y3
            if abs(den) > 1e-9:
                dk = max(-0.5, min(0.5, 0.5 * (y1 - y3) / den))
        return float(size) / max(float(k) + dk, 1.0)

    px = _peak_period(px_prof, w)
    py = _peak_period(py_prof, h)

    p_sq = max(px, py)
    if min(px, py) < 0.65 * p_sq:
        px, py = p_sq, p_sq

    blur = cv2.GaussianBlur(img_f, (5, 5), 1.0)
    med = float(np.percentile(blur, 25.0))
    hi = float(np.percentile(blur, 95.0))
    bw = (blur > med + 0.38 * max(hi - med, 1e-6)).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    nl, _, st, ct = cv2.connectedComponentsWithStats(bw)
    half = 0.5 * out_size
    cands = [
        (float(ct[lbl][0]), float(ct[lbl][1]))
        for lbl in range(1, nl)
        if 0.06 * px * py < st[lbl][4] < 0.85 * px * py
        and st[lbl][0] > 8
        and st[lbl][1] > 8
        and st[lbl][0] + st[lbl][2] < w - 8
        and st[lbl][1] + st[lbl][3] < h - 8
    ]
    interior = [
        (cx, cy)
        for cx, cy in cands
        if half <= cx <= w - 1.0 - half and half <= cy <= h - 1.0 - half
    ]
    if len(interior) >= 6:
        pts = np.array(interior, dtype=np.float64)
        ph_x = np.array([c[0] % px for c in interior])
        ph_y = np.array([c[1] % py for c in interior])
        ox0 = float((np.angle(np.mean(np.exp(1j * 2 * math.pi * ph_x / px))) % (2 * math.pi)) * px / (2 * math.pi))
        oy0 = float((np.angle(np.mean(np.exp(1j * 2 * math.pi * ph_y / py))) % (2 * math.pi)) * py / (2 * math.pi))
        ms = np.round((pts[:, 0] - ox0) / px)
        ns = np.round((pts[:, 1] - oy0) / py)
        A = np.column_stack([np.ones(len(pts)), ms, ns])
        coef_x, *_ = np.linalg.lstsq(A, pts[:, 0], rcond=None)
        coef_y, *_ = np.linalg.lstsq(A, pts[:, 1], rcond=None)
        pred = np.column_stack([A @ coef_x, A @ coef_y])
        keep = np.hypot(pts[:, 0] - pred[:, 0], pts[:, 1] - pred[:, 1]) <= 2.5
        if int(np.sum(keep)) >= 6:
            A2 = A[keep]
            coef_x, *_ = np.linalg.lstsq(A2, pts[keep, 0], rcond=None)
            coef_y, *_ = np.linalg.lstsq(A2, pts[keep, 1], rcond=None)
            r0 = np.array([coef_x[0], coef_y[0]])
            a1 = np.array([coef_x[1], coef_y[1]])
            a2 = np.array([coef_x[2], coef_y[2]])
            patches = []
            for m in range(-12, 13):
                for n in range(-10, 11):
                    xy = r0 + m * a1 + n * a2
                    if half <= xy[0] <= w - 1.0 - half and half <= xy[1] <= h - 1.0 - half:
                        patches.append(cv2.getRectSubPix(img_f.astype(np.float32), (out_size, out_size), (float(xy[0]), float(xy[1]))))
            if len(patches) >= 6:
                return (
                    np.median(np.stack(patches, axis=0), axis=0),
                    float(math.hypot(a1[0], a1[1])),
                    float(math.hypot(a2[0], a2[1])),
                    len(patches),
                )
    if len(interior) >= 4:
        patches_fb = [
            cv2.getRectSubPix(img_f.astype(np.float32), (out_size, out_size), (cx, cy))
            for cx, cy in interior
        ]
        return np.median(np.stack(patches_fb, axis=0), axis=0), px, py, len(interior)

    if cands:
        ph_x = np.array([c[0] % px for c in cands])
        ph_y = np.array([c[1] % py for c in cands])
        ox = float((np.angle(np.mean(np.exp(1j * 2 * math.pi * ph_x / px))) % (2 * math.pi)) * px / (2 * math.pi))
        oy = float((np.angle(np.mean(np.exp(1j * 2 * math.pi * ph_y / py))) % (2 * math.pi)) * py / (2 * math.pi))
    else:
        ox, oy = 0.5 * px, 0.5 * py

    acc = np.zeros((out_size, out_size), dtype=np.float64)
    cnt = 0
    for iy in range(int(math.ceil((half - oy) / py)), int(math.floor((h - 1 - half - oy) / py)) + 1):
        for ix in range(int(math.ceil((half - ox) / px)), int(math.floor((w - 1 - half - ox) / px)) + 1):
            patch = cv2.getRectSubPix(img_f.astype(np.float32), (out_size, out_size), (ox + ix * px, oy + iy * py))
            acc += patch
            cnt += 1
    return acc / max(cnt, 1), px, py, cnt


def _subpixel_peak_1d(arr: np.ndarray, idx: int) -> float:
    """Quadratic sub-index refinement around discrete extremum index."""
    if 0 < idx < len(arr) - 1:
        y1, y2, y3 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
        den = y1 - 2.0 * y2 + y3
        if abs(den) > 1e-12:
            return float(idx) + max(-0.5, min(0.5, 0.5 * (y1 - y3) / den))
    return float(idx)


def measure_pillar_cone_angle_rad(
    img_u16: np.ndarray,
    pixel_size_m: float,
    pillar_height_m: float = 0.6e-6,
) -> DefectDetection:
    """Measure frustum pillar sidewall cone angle (rad from vertical) via unit-cell folding."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    out_size = 140
    c0_center = 0.5 * float(out_size - 1)
    c0, px, py, cnt = _lattice_period_and_fold(img_u16.astype(np.float32), out_size=out_size)
    r_max = max(16, min(68, int(0.49 * min(px, py))))
    rs = np.arange(0.0, float(r_max), 0.5)
    th = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False, dtype=np.float32)[:, None]
    rr_grid = rs[None, :].astype(np.float32)
    map_x = (c0_center + rr_grid * np.cos(th)).astype(np.float32)
    map_y = (c0_center + rr_grid * np.sin(th)).astype(np.float32)
    rad_map = cv2.remap(c0.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR).astype(np.float64)
    rad_prof = rad_map.mean(axis=0)
    rps = cv2.GaussianBlur(rad_prof.reshape(1, -1).astype(np.float32), (0, 0), 0.8).ravel().astype(np.float64)
    lo_in = max(2, int(0.15 * len(rs)))
    pk_start = max(lo_in + 1, int(0.20 * len(rs)))
    pk_end = max(pk_start + 1, min(len(rs) - 2, int(0.88 * len(rs))))
    pk_idx = pk_start + int(np.argmax(rps[pk_start:pk_end]))

    dr = np.gradient(rps, 0.5)
    out_end = max(pk_idx + 1, len(rs) - 1)
    out_idx = pk_idx + int(np.argmin(dr[pk_idx:out_end]))
    in_idx = lo_in + int(np.argmax(dr[lo_in : pk_idx + 1]))
    rt_grad = float(rs[0]) + 0.5 * _subpixel_peak_1d(dr, in_idx)
    r_base_px = float(rs[0]) + 0.5 * _subpixel_peak_1d(-dr, out_idx)
    core = float(np.mean(rps[: max(4, int(0.12 * len(rs)))]))
    pk = float(rps[pk_idx])
    min_out = float(np.min(rps[pk_idx:]))
    r_pk_px = float(rs[0]) + 0.5 * _subpixel_peak_1d(rps, pk_idx)
    core_frac = float((core - min_out) / max(pk - min_out, 1e-6))
    sat_hi_frac = float(np.mean(img_u16 >= 65500))
    rb_pk_px: float | None = None
    if (pk - min_out) > 100.0 and (pk - core) > 50.0:
        r_base_px = _interp_crossing_1d(rs, rps, min_out + 0.50 * (pk - min_out), pk_idx, len(rs) - 1)
        rb_pk_global = max(0.0, float(r_base_px - r_pk_px))
        sec_rbs: list[float] = []
        for s_idx in range(8):
            ang_s = s_idx * 45
            ang_e = (s_idx + 1) * 45
            sec_prof = rad_map[ang_s:ang_e].mean(axis=0)
            sec_rps = cv2.GaussianBlur(sec_prof.reshape(1, -1).astype(np.float32), (0, 0), 0.8).ravel().astype(np.float64)
            s_pk_i = pk_start + int(np.argmax(sec_rps[pk_start:pk_end]))
            s_pk = float(sec_rps[s_pk_i])
            s_min = float(np.min(sec_rps[s_pk_i:]))
            if (s_pk - s_min) > 100.0:
                s_rb = _interp_crossing_1d(rs, sec_rps, s_min + 0.50 * (s_pk - s_min), s_pk_i, len(rs) - 1)
                s_rpk = float(rs[0]) + 0.5 * _subpixel_peak_1d(sec_rps, s_pk_i)
                sec_rbs.append(max(0.0, float(s_rb - s_rpk)))
        rb_pk_px = float(np.median(sec_rbs)) if len(sec_rbs) >= 5 else rb_pk_global
        c0_px = 14.40e-9 / max(pixel_size_m, 1e-12)
        dr_px = 2.50 * math.sqrt(max(rb_pk_px * rb_pk_px - c0_px * c0_px, 0.04))
        r_top_px = max(1.0, r_base_px - dr_px)
    else:
        r_top_px = rt_grad
        dr_px = max(0.0, r_base_px - r_top_px)
    dr_m = max(0.0, dr_px * pixel_size_m)
    alpha_rad = math.atan(dr_m / max(pillar_height_m, 1e-9))

    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    c_u8 = np.clip((c0 - c0.min()) / max(c0.max() - c0.min(), 1e-6) * 255.0, 0, 255).astype(np.uint8)
    inset = cv2.cvtColor(cv2.resize(c_u8, (210, 210), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
    sc = 210.0 / 140.0
    cv2.circle(inset, (105, 105), max(1, int(round(r_top_px * sc))), (0, 255, 255), 1)
    cv2.circle(inset, (105, 105), max(1, int(round(r_base_px * sc))), (0, 255, 0), 1)
    vis[10:220, 10:220] = inset
    cv2.rectangle(vis, (10, 10), (220, 220), (255, 255, 0), 1)
    cv2.putText(
        vis,
        f"alpha={alpha_rad:.4f} rad ({math.degrees(alpha_rad):.2f} deg) | N={cnt}",
        (14, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    diag: dict[str, Any] = {
        "cone_angle_rad": alpha_rad,
        "r_top_px": r_top_px,
        "r_base_px": r_base_px,
        "r_pk_px": r_pk_px,
        "core_frac": core_frac,
        "sat_hi_frac": sat_hi_frac,
        "pitch_px": (px, py),
        "folds": cnt,
        "pillar_height_m": pillar_height_m,
    }
    if rb_pk_px is not None:
        diag["rb_pk_px"] = rb_pk_px
    return DefectDetection(
        found=cnt >= 4 and r_base_px > r_top_px,
        u_px=w / 2.0,
        v_px=h / 2.0,
        bbox=(10, 10, 220, 220),
        confidence=0.93 if cnt >= 9 else 0.78,
        annotated_rgb=vis,
        diagnostics=diag,
    )


def _true_runs_1d(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive-exclusive (start, end) index pairs for contiguous True runs."""
    n = len(mask)
    if n == 0:
        return []
    m = mask.astype(np.uint8)
    padded = np.concatenate([[0], m, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def find_asic_stepped_window(img_u16: np.ndarray) -> tuple[int, int, int, int]:
    """Locate the ASIC stepped window bbox (x, y, bw, bh) at overview mag using Sobel texture energy."""
    u8 = _to_u8(img_u16).astype(np.float32)
    h, w = u8.shape
    sm = cv2.GaussianBlur(u8, (5, 5), 1.0)
    gx = np.abs(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
    grad_e = cv2.blur(gx + gy, (35, 35))
    if h > 128 and w > 128:
        grad_e[:64, :] = 0.0
        grad_e[-64:, :] = 0.0
        grad_e[:, :64] = 0.0
        grad_e[:, -64:] = 0.0
        vals = grad_e[64 : h - 64, 64 : w - 64]
    else:
        vals = grad_e
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    thr = med + 1.8 * mad
    bw = (grad_e >= thr).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((35, 35), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    if n_lbl <= 1:
        return (0, 0, w, h)
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bx, by, _ = [int(v) for v in stats[best_lbl]]
    return (x, y, bx, by)


def locate_asic_layer_band_with_margin(
    img_u16: np.ndarray,
    target_layer: str = "M4",
) -> tuple[tuple[int, int, int, int], float, float]:
    """Locate M3/M4 wire band bbox plus matched-filter score and distinct-candidate margin."""
    a = _to_u8(img_u16).astype(np.float32)
    h, w = a.shape
    a_v = cv2.GaussianBlur(a, (3, 11), 0)
    a_h = cv2.GaussianBlur(a, (11, 3), 0)
    gx = np.abs(cv2.Sobel(a_v, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(a_h, cv2.CV_32F, 0, 1, ksize=3))
    layer_norm = target_layer.upper()
    layer_idx = {"M1": 0, "M2": 1, "M3": 2, "M4": 3}.get(layer_norm, 3)
    is_horiz_layer = layer_norm in ("M1", "M3")
    is_m3 = layer_norm == "M3"

    # 5-column stepped-window matched filter (step walls + active wire texture + alternating H/V orientation)
    y_mf_a, y_mf_b = int(0.18 * h), int(0.82 * h)
    col_m = np.mean(a[y_mf_a:y_mf_b, :], axis=0)
    col_m_s = cv2.GaussianBlur(col_m.reshape(1, -1), (5, 1), 1.0).ravel()
    wall_s = cv2.GaussianBlur(np.abs(np.gradient(col_m_s)).reshape(1, -1), (9, 1), 2.0).ravel()
    wn = np.clip(wall_s / max(float(np.percentile(wall_s, 95.0)), 1.0), 0.0, 2.5)
    gx_1d = np.mean(gx[y_mf_a:y_mf_b, :], axis=0)
    gy_1d = np.mean(gy[y_mf_a:y_mf_b, :], axis=0)
    tot_1d = gx_1d + gy_1d
    bg_tot = float(np.percentile(tot_1d, 25.0))
    mad_tot = max(float(np.percentile(tot_1d, 90.0)) - bg_tot, 1.0)
    tex = np.clip((tot_1d - bg_tot) / mad_tot, -0.5, 2.0)
    diff = gy_1d - gx_1d
    csum_tex = np.concatenate([[0.0], np.cumsum(tex)])
    csum_diff = np.concatenate([[0.0], np.cumsum(diff)])

    def _mean_rng(cs: np.ndarray, a0: int, a1: int) -> float:
        a0c = max(0, int(a0))
        a1c = min(w, int(a1))
        return float(cs[a1c] - cs[a0c]) / float(max(a1c - a0c, 1))

    s_min = max(20, int(round(88.0 * w / 1024.0)))
    s_max = max(s_min + 4, int(round(104.0 * w / 1024.0)))
    s_step = max(1, int(round(2.0 * w / 1024.0)))
    x0_start = max(8, int(0.05 * w))
    x0_pad = max(8, int(0.02 * w))
    best_mf_score = -1e9
    best_mf: tuple[int, int] | None = None
    all_cands: list[tuple[float, int, int]] = []
    for s_val in range(s_min, s_max + 1, s_step):
        x0_end = max(x0_start + 1, w - 5 * s_val - x0_pad)
        for cand_x0 in range(x0_start, x0_end, s_step):
            w_pts = float(
                wn[cand_x0]
                + wn[cand_x0 + s_val]
                + wn[cand_x0 + 2 * s_val]
                + wn[cand_x0 + 3 * s_val]
                + wn[cand_x0 + 4 * s_val]
                + wn[cand_x0 + 5 * s_val]
            )
            t_in = _mean_rng(csum_tex, cand_x0 + 6, cand_x0 + 4 * s_val - 6)
            t_left = _mean_rng(csum_tex, cand_x0 - s_val, cand_x0 - 6)
            t_step5 = _mean_rng(csum_tex, cand_x0 + 4 * s_val + 8, cand_x0 + 5 * s_val - 8)
            t_right = _mean_rng(csum_tex, cand_x0 + 5 * s_val + 8, cand_x0 + 6 * s_val)
            d_m1 = _mean_rng(csum_diff, cand_x0 + 8, cand_x0 + s_val - 8)
            d_m2 = _mean_rng(csum_diff, cand_x0 + s_val + 8, cand_x0 + 2 * s_val - 8)
            d_m3 = _mean_rng(csum_diff, cand_x0 + 2 * s_val + 8, cand_x0 + 3 * s_val - 8)
            d_m4 = _mean_rng(csum_diff, cand_x0 + 3 * s_val + 8, cand_x0 + 4 * s_val - 8)
            alt = (d_m1 + d_m3 - d_m2 - d_m4) / mad_tot
            sc = 2.0 * (t_in - 0.5 * (t_left + t_step5)) + 0.6 * (t_in - t_right) + 0.5 * w_pts + 1.2 * alt
            all_cands.append((sc, cand_x0, s_val))
            if sc > best_mf_score:
                best_mf_score = sc
                best_mf = (cand_x0, s_val)

    mf_margin = 0.0
    if best_mf is not None:
        bx0_tmp, bs_tmp = best_mf
        alt_scores = [sc for sc, cx, _ in all_cands if abs(cx - bx0_tmp) >= int(0.45 * bs_tmp)]
        second_sc = max(alt_scores) if alt_scores else 0.0
        mf_margin = float(best_mf_score - second_sc)

    if best_mf is not None and best_mf_score >= 3.5:
        bx0, b_s = best_mf
        x0, x1 = bx0 + layer_idx * b_s, bx0 + (layer_idx + 1) * b_s
        x0 = max(0, min(w - 20, x0))
        x1 = max(x0 + 10, min(w, x1))
    else:
        y_a, y_b = int(0.2 * h), int(0.8 * h)
        prof_gx = cv2.GaussianBlur(np.mean(gx[y_a:y_b, :], axis=0).reshape(1, -1), (15, 1), 3.0).ravel()
        prof_gy = cv2.GaussianBlur(np.mean(gy[y_a:y_b, :], axis=0).reshape(1, -1), (15, 1), 3.0).ravel()

        pgx_s = cv2.GaussianBlur(prof_gx.reshape(1, -1), (31, 1), 6.0).ravel()
        pgy_s = cv2.GaussianBlur(prof_gy.reshape(1, -1), (31, 1), 6.0).ravel()
        base_x = float(np.percentile(pgx_s, 30.0))
        mx_x = float(np.max(pgx_s))
        m4_cands = [
            r
            for r in _true_runs_1d(pgx_s > (base_x + 0.45 * max(mx_x - base_x, 1e-6)))
            if 40 <= (r[1] - r[0]) <= 150 and float(np.mean(prof_gx[r[0] : r[1]])) > 1.05 * float(np.mean(prof_gy[r[0] : r[1]]))
        ]
        base_y = float(np.percentile(pgy_s, 50.0))
        mx_y = float(np.max(pgy_s))
        gy_dom = (pgy_s > 1.20 * pgx_s) & (pgy_s > (base_y + 0.25 * max(mx_y - base_y, 1e-6)))
        gy_runs = [r for r in _true_runs_1d(gy_dom) if 45 <= (r[1] - r[0]) <= 150]
        m3_cands = [r for r in gy_runs if 0.44 * w <= 0.5 * (r[0] + r[1]) <= 0.63 * w]
        if m3_cands:
            m3_ref_x0, _ = m3_cands[-1]
            m4_cands = [r for r in m4_cands if r[0] >= m3_ref_x0 + 20]

        if m4_cands:
            m4_right = [r for r in m4_cands if 0.5 * (r[0] + r[1]) >= 0.48 * w]
            m4_pool = m4_right if m4_right else m4_cands
            m4_x0, m4_x1 = max(m4_pool, key=lambda r: float(np.max(pgx_s[r[0] : r[1]])))
            if m3_cands and (m4_x0 - m3_cands[-1][1]) > 20:
                m4_x0 = max(m3_cands[-1][1] + 4, m4_x1 - 105)
            m4_w = max(60, m4_x1 - m4_x0)
            if layer_idx == 3:
                x0, x1 = m4_x0, m4_x1
            elif layer_idx in (0, 1):
                step_back = 3 - layer_idx
                x0 = max(0, m4_x0 - step_back * m4_w)
                x1 = max(x0 + 20, m4_x0 - (step_back - 1) * m4_w)
            else:
                q0, q1 = max(0, m4_x0 - int(1.35 * m4_w)), max(10, m4_x0 - 4)
                sub_mask = np.zeros(w, dtype=bool)
                sub_mask[q0:q1] = prof_gy[q0:q1] > np.maximum(0.45 * float(np.max(prof_gy[q0:q1])), 1.15 * prof_gx[q0:q1])
                m3_runs = [r for r in _true_runs_1d(sub_mask) if (r[1] - r[0]) >= 25]
                x0, x1 = max(m3_runs, key=lambda r: r[1] - r[0]) if m3_runs else (max(0, m4_x0 - m4_w), m4_x0 - 4)
        elif gy_runs:
            if m3_cands:
                r0, r1 = m3_cands[-1]
                core_mask = np.zeros(w, dtype=bool)
                core_mask[r0:r1] = prof_gy[r0:r1] > 0.55 * float(np.max(prof_gy[r0:r1]))
                core_runs = [r for r in _true_runs_1d(core_mask) if (r[1] - r[0]) >= 40]
                m3_x0, m3_x1 = max(core_runs, key=lambda r: r[1] - r[0]) if core_runs else (r0, r1)
                col_w = max(80, min(105, m3_x1 - m3_x0))
                if layer_idx == 2:
                    x0, x1 = m3_x0, m3_x1
                elif layer_idx in (0, 1):
                    step_back = 2 - layer_idx
                    x0 = max(0, m3_x0 - step_back * col_w)
                    x1 = max(x0 + 20, m3_x0 - (step_back - 1) * col_w)
                else:
                    x0 = min(w - 20, m3_x1 + 4)
                    x1 = min(w - 1, x0 + col_w)
            else:
                m1_x0, m1_x1 = gy_runs[0]
                col_w = max(88, min(100, int(round(1.12 * (m1_x1 - m1_x0)))))
                x0 = min(w - 20, m1_x0 + layer_idx * col_w)
                x1 = min(w - 1, x0 + col_w)
        else:
            tot = prof_gx + prof_gy
            base = float(np.percentile(tot, 25.0))
            mx = float(np.max(tot))
            pat = tot > (base + 0.25 * max(mx - base, 1e-6))
            pat_runs = [r for r in _true_runs_1d(pat) if (r[1] - r[0]) >= 60]
            mx0, mx1 = max(pat_runs, key=lambda r: r[1] - r[0]) if pat_runs else (int(0.20 * w), int(0.65 * w))
            thr_y = max(0.35 * float(np.max(prof_gy[mx0:mx1])), 1e-6)
            thr_x = max(0.35 * float(np.max(prof_gx[mx0:mx1])), 1e-6)
            mask = np.zeros(w, dtype=bool)
            if is_horiz_layer:
                mask[mx0:mx1] = prof_gy[mx0:mx1] > np.maximum(thr_y, 1.5 * prof_gx[mx0:mx1])
                sig_p = prof_gy
            else:
                mask[mx0:mx1] = prof_gx[mx0:mx1] > np.maximum(thr_x, 1.3 * prof_gy[mx0:mx1])
                sig_p = prof_gx
            runs = [r for r in _true_runs_1d(mask) if (r[1] - r[0]) >= 35]
            if runs and layer_idx in (2, 3):
                x0, x1 = max(runs, key=lambda r: float(np.max(sig_p[r[0] : r[1]])))
            else:
                band_w = max(1, (mx1 - mx0) // 4)
                x0 = int(mx0 + layer_idx * band_w)
                x1 = int(min(mx1, x0 + band_w))

    g_slice = gy[:, x0:x1] if is_horiz_layer else gx[:, x0:x1]
    ry = np.median(g_slice, axis=1)
    r_thr = 0.45 * float(np.percentile(ry, 95.0))
    rows = np.where(ry > r_thr)[0]
    if len(rows) > 0:
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
    else:
        y0, y1 = 0, h
    return (int(x0), int(y0), int(x1), int(y1)), float(best_mf_score), float(mf_margin)


def locate_asic_layer_band(img_u16: np.ndarray, target_layer: str = "M4") -> tuple[int, int, int, int]:
    """Locate the M3 (HORIZ) or M4 (VERT) wire band bbox (x0, y0, x1, y1) in a mag~250 stepped-window frame."""
    bbox, _, _ = locate_asic_layer_band_with_margin(img_u16, target_layer=target_layer)
    return bbox


def detect_asic_track_defect(
    img_u16: np.ndarray,
    pixel_m: float,
    mode: str = "m4_crack",
) -> DefectDetection:
    """Detect M4 vertical-wire break ('m4_crack') or M3 inter-wire bridge ('m3_short') via 1D template residuals."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    f = u8.astype(np.float32) / 255.0
    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    f_blur = cv2.GaussianBlur(f, (5, 5), 1.2)
    if h < 60 or w < 60:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    best: dict[str, Any] | None = None
    best_score = -1.0
    fb_b = cv2.GaussianBlur(f, (7, 7), 1.6)

    if mode == "m4_crack":
        gx_b = np.abs(cv2.Sobel(fb_b, cv2.CV_32F, 1, 0, ksize=3))
        gy_b = np.abs(cv2.Sobel(fb_b, cv2.CV_32F, 0, 1, ksize=3))
        c_gx = cv2.GaussianBlur(np.mean(gx_b[40 : h - 40, :], axis=0).reshape(1, -1), (101, 1), 25.0).ravel()
        c_gy = cv2.GaussianBlur(np.mean(gy_b[40 : h - 40, :], axis=0).reshape(1, -1), (101, 1), 25.0).ravel()
        runs = _true_runs_1d((c_gx > max(0.04, 0.45 * float(np.percentile(c_gx, 95)))) & (c_gx > 0.85 * c_gy))
        if not runs:
            runs = _true_runs_1d(c_gx > max(0.04, 0.45 * float(np.percentile(c_gx, 95))))
        if not runs:
            return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)
        ax0, ax1 = max(runs, key=lambda r: r[1] - r[0])
        ix0 = max(16, ax0 + (20 if ax0 > 12 else 0))
        ix1 = min(w - 16, ax1 - (20 if ax1 < w - 12 else 0))
        if ix1 - ix0 < 40:
            return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

        r_std = cv2.GaussianBlur(np.std(fb_b[:, ix0:ix1], axis=1).reshape(1, -1), (31, 1), 6.0).ravel()
        r_runs = _true_runs_1d(r_std > max(0.04, 0.50 * float(np.percentile(r_std, 90))))
        if not r_runs:
            return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)
        ry0, ry1 = max(r_runs, key=lambda r: r[1] - r[0])
        # Keep tight 12px margin on open tile edges (no blind seam), 40px guard on real substrate step edges
        iy0 = max(12, ry0 + (40 if ry0 > 8 else 12))
        iy1 = min(h - 12, ry1 - (40 if ry1 < h - 8 else 12))
        if iy1 - iy0 < 60:
            return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

        col_med = np.median(f[iy0:iy1, :], axis=0).astype(np.float32)
        cm_u8 = np.clip(col_med[ix0:ix1] * 255.0, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(cm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        raw_wire = col_med[ix0:ix1] > (float(otsu_t) / 255.0)
        all_w = [(ix0 + r0, ix0 + r1) for r0, r1 in _true_runs_1d(raw_wire) if (r1 - r0) >= 4]
        if not all_w:
            return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)
        wire_w_px = float(np.median([r1 - r0 for r0, r1 in all_w]))
        wires = [(r0, r1) for r0, r1 in all_w if 0.55 * wire_w_px <= (r1 - r0) <= max(50.0, 1.8 * wire_w_px)]
        if len(wires) >= 6:
            if ax0 > 12 or wires[0][0] <= 32:
                wires = wires[1:]
            if ax1 < w - 12 or (wires and wires[-1][1] >= w - 32):
                wires = wires[:-1]
        if not wires:
            return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

        # Per-wire 1D core-averaged vertical drop profile (~7x BSE shot-noise suppression)
        ky = max(9, min(21, int(round(0.45e-6 / max(pixel_m, 1e-9))) | 1))
        wire_drops: list[np.ndarray] = []
        for r0, r1 in wires:
            trim = max(1, int(round(0.15 * (r1 - r0))))
            c0, c1 = r0 + trim, max(r0 + trim + 1, r1 - trim)
            prof = np.mean(f[iy0:iy1, c0:c1], axis=1)
            wire_med = float(np.median(prof))
            sm = cv2.blur((wire_med - prof).reshape(-1, 1), (1, ky)).ravel()
            wire_drops.append(sm)

        d_mat = np.stack(wire_drops, axis=0)
        med_d = float(np.median(d_mat))
        mad_d = float(np.median(np.abs(d_mat - med_d))) * 1.4826
        sig = max(mad_d, 0.012)
        thr_abs = max(0.13, med_d + 4.2 * sig)

        for wi, (r0, r1) in enumerate(wires):
            sm = d_mat[wi]
            for y0_r, y1_r in _true_runs_1d(sm >= thr_abs):
                by = y1_r - y0_r
                if by < 2 or by > 160:
                    continue
                pk_rel = y0_r + int(np.argmax(sm[y0_r:y1_r]))
                pk = float(sm[pk_rel])
                z = (pk - med_d) / sig
                if z < 4.4 or pk < 0.14:
                    continue
                # Reject multi-wire surface scratches via neighboring wire drops in same row band
                nb_w0, nb_w1 = max(0, y0_r - 8), min(d_mat.shape[1], y1_r + 8)
                nb_hits = 0
                for dwi in (-2, -1, 1, 2):
                    nj = wi + dwi
                    if 0 <= nj < len(wires):
                        if float(np.max(d_mat[nj, nb_w0:nb_w1])) > max(0.12, 0.55 * pk):
                            nb_hits += 1
                if nb_hits >= 1:
                    continue
                score = pk * z * min(float(by), 40.0)
                if score > best_score:
                    best_score = score
                    best = {
                        "cx": 0.5 * (r0 + r1),
                        "cy": float(iy0) + _subpixel_peak_1d(sm, pk_rel),
                        "bbox": (int(r0), int(iy0 + y0_r), int(r1), int(iy0 + y1_r)),
                        "area": float((r1 - r0) * max(by, ky)),
                    }
    else:
        gy_b = np.abs(cv2.Sobel(fb_b, cv2.CV_32F, 0, 1, ksize=3))
        gx_b = np.abs(cv2.Sobel(fb_b, cv2.CV_32F, 1, 0, ksize=3))
        k_env = max(31, min(151, int(round(3.0e-6 / max(pixel_m, 1e-12))) | 1))
        sig_env = 0.25 * float(k_env)
        r_gy = cv2.GaussianBlur(np.mean(gy_b[:, int(0.20 * w) : int(0.80 * w)], axis=1).reshape(1, -1), (k_env, 1), sig_env).ravel()
        r_gx = cv2.GaussianBlur(np.mean(gx_b[:, int(0.20 * w) : int(0.80 * w)], axis=1).reshape(1, -1), (k_env, 1), sig_env).ravel()
        r_runs = _true_runs_1d((r_gy > max(0.03, 0.45 * float(np.percentile(r_gy, 95)))) & (r_gy > 0.85 * r_gx))
        if not r_runs:
            r_runs = _true_runs_1d(r_gy > max(0.03, 0.45 * float(np.percentile(r_gy, 95))))
        if not r_runs:
            if pixel_m <= 3.5e-8 and float(np.mean(gy_b)) > 1.05 * float(np.mean(gx_b)):
                iy0, iy1 = min(20, h // 4), max(h - 20, (3 * h) // 4)
            else:
                return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)
        else:
            ry0, ry1 = max(r_runs, key=lambda r: r[1] - r[0])
            iy0, iy1 = max(20, ry0 + 24), min(h - 20, ry1 - 24)
            if iy1 - iy0 < 60:
                if pixel_m <= 3.5e-8 and float(np.mean(gy_b)) > 1.05 * float(np.mean(gx_b)):
                    iy0, iy1 = min(20, h // 4), max(h - 20, (3 * h) // 4)
                else:
                    return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

        kc_env = max(15, min(61, int(round(1.5e-6 / max(pixel_m, 1e-12))) | 1))
        c_gy = cv2.GaussianBlur(np.mean(gy_b[iy0:iy1, :], axis=0).reshape(1, -1), (kc_env, 1), 0.2 * float(kc_env)).ravel()
        c_gx = cv2.GaussianBlur(np.mean(gx_b[iy0:iy1, :], axis=0).reshape(1, -1), (kc_env, 1), 0.2 * float(kc_env)).ravel()
        # Restrict strictly to horizontal-wire M3 columns (gy > gx); rejects M4 vertical wires & borders
        m3_cols = c_gy > 1.05 * c_gx
        if np.count_nonzero(m3_cols) < 60:
            if pixel_m <= 3.5e-8 and float(np.mean(gy_b[iy0:iy1, :])) > 1.05 * float(np.mean(gx_b[iy0:iy1, :])):
                ix0, ix1 = min(40, w // 4), max(w - 40, (3 * w) // 4)
            else:
                return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)
        else:
            med_cgy = float(np.median(c_gy[m3_cols]))
            ok_cols = m3_cols & (c_gy > 0.65 * med_cgy)
            c_runs = _true_runs_1d(ok_cols)
            if not c_runs:
                return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)
            ax0, ax1 = max(c_runs, key=lambda r: r[1] - r[0])
            margin_x = 40 if (ax1 - ax0) > 200 else 24
            ix0, ix1 = max(20, ax0 + margin_x), min(w - 20, ax1 - margin_x)
            if ix1 - ix0 < 40:
                if pixel_m <= 3.5e-8 and float(np.mean(gy_b[iy0:iy1, :])) > 1.05 * float(np.mean(gx_b[iy0:iy1, :])):
                    ix0, ix1 = min(40, w // 4), max(w - 40, (3 * w) // 4)
                else:
                    return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

        row_med = np.median(f_blur[:, ix0:ix1], axis=1).astype(np.float32)
        # Local multi-pitch baseline prevents dark border trenches at top/bottom from biasing Otsu gaps
        k_pitch = max(31, min(121, int(round(0.09 * h)) | 1))
        local_mid = cv2.GaussianBlur(row_med.reshape(1, -1), (k_pitch, 1), k_pitch * 0.25).ravel()
        gap_rows = np.zeros(h, dtype=bool)
        gap_rows[iy0:iy1] = row_med[iy0:iy1] < (local_mid[iy0:iy1] - 0.01)
        g_runs = [r[1] - r[0] for r in _true_runs_1d(gap_rows[iy0:iy1]) if (r[1] - r[0]) >= 2]
        gap_h_px = float(np.median(g_runs)) if g_runs else 8.0

        raw_res = f_blur - row_med[:, None]
        valid_m = np.zeros((h, w), dtype=bool)
        valid_m[iy0:iy1, ix0:ix1] = True
        if int(np.count_nonzero(valid_m)) < 50:
            return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

        v_vals = raw_res[valid_m]
        v_med = float(np.median(v_vals))
        mad = float(np.median(np.abs(v_vals - v_med))) * 1.4826
        excess = np.clip(raw_res, 0.0, 1.0)
        excess[~valid_m] = 0.0
        thr = max(0.22, min(0.32, 4.5 * mad))
        bw = (excess >= thr).astype(np.uint8) * 255
        close_h = max(7, min(25, int(round(2.4 * gap_h_px))))
        if close_h % 2 == 0:
            close_h += 1
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((close_h, 7), np.uint8))

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
        gap_runs_y = _true_runs_1d(gap_rows)
        min_a = 16 if (pixel_m > 4e-8) else 36
        min_side = 4 if (pixel_m > 4e-8) else 6
        for lbl in range(1, n_lbl):
            x, y, bx, by, area = stats[lbl]
            if area < min_a or bx < min_side or by < min_side or max(bx, by) > 180:
                continue
            if by > 2.2 * bx and by > 40:
                continue
            if not np.any(gap_rows[y : y + by]):
                continue
            comp = labels == lbl
            w_sub = excess[y : y + by, x : x + bx] * comp[y : y + by, x : x + bx].astype(np.float32)
            max_ex = float(np.max(w_sub))
            mean_ex = float(np.mean(excess[comp]))
            if max_ex < 0.28 or mean_ex < 0.14:
                continue
            best_gy: tuple[int, int] | None = None
            best_ov = 0
            for gy0, gy1 in gap_runs_y:
                ov = min(gy1, y + by) - max(gy0, y)
                if ov > best_ov:
                    best_ov = ov
                    best_gy = (gy0, gy1)
            spans_gap = best_gy is not None and best_ov >= 0.60 * max(1, best_gy[1] - best_gy[0]) and max_ex >= 0.38
            # Reject 3D surface dust during coarse strip scans; exempt zoomed/confirmed gap-bridging shorts
            if pixel_m >= 4.0e-8 and not spans_gap:
                sh_y0, sh_y1 = min(h - 1, y + by), min(h, y + by + max(6, int(0.35 * by)))
                cx0, cx1 = x + max(0, bx // 5), x + max(1, (4 * bx) // 5)
                if sh_y1 > sh_y0 and cx1 > cx0:
                    below_res = f_blur[sh_y0:sh_y1, cx0:cx1] - row_med[sh_y0:sh_y1, None]
                    if float(np.percentile(below_res, 25)) < -0.22 and float(np.mean(below_res)) < -0.14:
                        continue
            score = float(np.sum(w_sub))
            if score > best_score:
                yy_l, xx_l = np.mgrid[y : y + by, x : x + bx]
                w_sum = max(score, 1e-6)
                cx_sym = float(np.sum(xx_l * w_sub) / w_sum)
                cy_sym = float(np.sum(yy_l * w_sub) / w_sum)
                wy0 = max(iy0, int(y) - 6)
                wy1 = min(iy1, int(y + by) + 12)
                wx0 = max(ix0, int(x) - 4)
                wx1 = min(ix1, int(x + bx) + 4)
                if wy1 > wy0 and wx1 > wx0:
                    abs_sub = np.abs(f_blur[wy0:wy1, wx0:wx1] - row_med[wy0:wy1, None])
                    am_sub = abs_sub >= 0.28 * max(float(np.max(abs_sub)), 1e-6)
                    if np.any(am_sub):
                        w_abs = abs_sub * am_sub.astype(np.float32)
                        s_abs = max(float(np.sum(w_abs)), 1e-6)
                        ya_l, xa_l = np.mgrid[wy0:wy1, wx0:wx1]
                        cx_sym = float(np.sum(xa_l * w_abs) / s_abs)
                        cy_sym = float(np.sum(ya_l * w_abs) / s_abs)
                cy_final = 0.5 * cy_sym + 0.5 * (0.5 * (best_gy[0] + best_gy[1])) if best_gy is not None else cy_sym
                best_score = score
                best = {
                    "cx": cx_sym,
                    "cy": cy_final,
                    "bbox": (int(x), int(y), int(x + bx), int(y + by)),
                    "area": float(area),
                }

    if best is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    x0, y0, x1, y1 = best["bbox"]
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
    return DefectDetection(
        found=True,
        u_px=best["cx"],
        v_px=best["cy"],
        bbox=best["bbox"],
        confidence=0.92,
        equiv_diameter_m=math.sqrt(best["area"]) * pixel_m,
        area_m2=best["area"] * pixel_m * pixel_m,
        annotated_rgb=vis,
        diagnostics={"mode": mode, "score": best_score},
    )


def find_mems_comb_banks_checked(img_u16: np.ndarray) -> tuple[list[tuple[int, int, int, int]], bool]:
    """Locate left and right comb-finger bank bboxes and report whether comb structure was detected."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    f_u8 = u8.astype(np.float32)
    f_h = cv2.GaussianBlur(f_u8, (11, 1), sigmaX=3.0)
    gx = np.abs(cv2.Sobel(f_u8, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(f_h, cv2.CV_32F, 0, 1, ksize=3))
    raw_h = np.maximum(0.0, gy - 0.6 * gx)
    comb_sm = cv2.GaussianBlur(raw_h, (15, 55), sigmaX=4.0, sigmaY=16.0)
    if h > 32 and w > 32:
        bg = float(np.percentile(comb_sm[16 : h - 16, 16 : w - 16], 40.0))
        comb_sm = np.maximum(0.0, comb_sm - bg)
        comb_sm[:16, :] = 0.0
        comb_sm[h - 16 :, :] = 0.0
        comb_sm[:, :16] = 0.0
        comb_sm[:, w - 16 :] = 0.0
    mx = float(np.max(comb_sm))

    def _enforce_y_sym(pair: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        b0, b1 = sorted(pair, key=lambda b: b[0])
        h0, h1 = b0[3] - b0[1], b1[3] - b1[1]
        if h0 > 1.25 * max(h1, 1):
            b0 = (b0[0], b1[1], b0[2], b1[3])
        elif h1 > 1.25 * max(h0, 1):
            b1 = (b1[0], b0[1], b1[2], b0[3])
        return [b0, b1]

    if mx > 1e-6:
        for frac in (0.42, 0.35, 0.28):
            bw = (comb_sm > frac * mx).astype(np.uint8) * 255
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
            n_lbl, _, st_b, _ = cv2.connectedComponentsWithStats(bw)
            cands: list[tuple[float, int, int, int, int]] = []
            for lbl in range(1, n_lbl):
                x, y, bx, by, area = [int(v) for v in st_b[lbl]]
                if x > 10 and x + bx < w - 10 and 65 <= bx <= 280 and by >= 140 and area >= 10000:
                    sub = comb_sm[y : y + by, x : x + bx]
                    rp = np.mean(sub, axis=1)
                    cp = np.mean(sub, axis=0)
                    ry = np.where(rp >= 0.35 * max(float(np.max(rp)), 1e-6))[0]
                    cx = np.where(cp >= 0.35 * max(float(np.max(cp)), 1e-6))[0]
                    y0, y1 = (y + int(ry[0]), y + int(ry[-1]) + 1) if ry.size >= 20 else (y, y + by)
                    x0, x1 = (x + int(cx[0]), x + int(cx[-1]) + 1) if cx.size >= 20 else (x, x + bx)
                    if (y1 - y0) >= 140 and 65 <= (x1 - x0) <= 260:
                        cands.append((float(np.sum(comb_sm[y0:y1, x0:x1])), x0, y0, x1, y1))
            best_pair: list[tuple[int, int, int, int]] | None = None
            best_sc = -1.0
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    s0, ax0, ay0, ax1, ay1 = cands[i]
                    s1, bx0, by0, bx1, by1 = cands[j]
                    dx = abs(0.5 * (ax0 + ax1) - 0.5 * (bx0 + bx1))
                    dy = abs(0.5 * (ay0 + ay1) - 0.5 * (by0 + by1))
                    if 280.0 <= dx <= 720.0 and dy <= 100.0:
                        sc = (s0 + s1) * (1.0 - 0.002 * dy)
                        if sc > best_sc:
                            best_sc = sc
                            best_pair = [(ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1)]
            if best_pair is not None:
                return _enforce_y_sym(best_pair), True

        for frac in (0.35, 0.25):
            bw = (comb_sm > frac * mx).astype(np.uint8) * 255
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
            n_lbl, _, st_b, _ = cv2.connectedComponentsWithStats(bw)
            rcands: list[tuple[float, int, int, int, int]] = []
            for lbl in range(1, n_lbl):
                x, y, bx, by, area = [int(v) for v in st_b[lbl]]
                if x > 10 and x + bx < w - 10 and bx >= 35 and by >= 60 and area >= 2500:
                    sub = comb_sm[y : y + by, x : x + bx]
                    rp = np.mean(sub, axis=1)
                    cp = np.mean(sub, axis=0)
                    ry = np.where(rp >= 0.35 * max(float(np.max(rp)), 1e-6))[0]
                    cx = np.where(cp >= 0.35 * max(float(np.max(cp)), 1e-6))[0]
                    y0, y1 = (y + int(ry[0]), y + int(ry[-1]) + 1) if ry.size >= 20 else (y, y + by)
                    x0, x1 = (x + int(cx[0]), x + int(cx[-1]) + 1) if cx.size >= 15 else (x, x + bx)
                    if (y1 - y0) >= 60 and (x1 - x0) >= 35:
                        gy_m = float(np.mean(gy[y0:y1, x0:x1]))
                        gx_m = float(np.mean(gx[y0:y1, x0:x1]))
                        if gy_m > 1.15 * gx_m:
                            rcands.append((float(np.sum(comb_sm[y0:y1, x0:x1])), x0, y0, x1, y1))
            if rcands:
                best_rpair: list[tuple[int, int, int, int]] | None = None
                best_rsc = -1.0
                for i in range(len(rcands)):
                    for j in range(i + 1, len(rcands)):
                        s0, ax0, ay0, ax1, ay1 = rcands[i]
                        s1, bx0, by0, bx1, by1 = rcands[j]
                        dx = abs(0.5 * (ax0 + ax1) - 0.5 * (bx0 + bx1))
                        dy = abs(0.5 * (ay0 + ay1) - 0.5 * (by0 + by1))
                        if 140.0 <= dx <= 760.0 and dy <= 140.0:
                            sc = (s0 + s1) * (1.0 - 0.002 * dy)
                            if sc > best_rsc:
                                best_rsc = sc
                                best_rpair = [(ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1)]
                if best_rpair is not None:
                    return _enforce_y_sym(best_rpair), True
                rcands.sort(key=lambda t: t[0], reverse=True)
                return [(c[1], c[2], c[3], c[4]) for c in rcands[:2]], True

    return [
        (int(0.14 * w), int(0.15 * h), int(0.32 * w), int(0.68 * h)),
        (int(0.60 * w), int(0.15 * h), int(0.78 * w), int(0.68 * h)),
    ], False


def find_mems_comb_banks(img_u16: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Locate left and right comb-finger bank bboxes (x0, y0, x1, y1) around the central MEMS proof mass."""
    banks, _ = find_mems_comb_banks_checked(img_u16)
    return banks


def _detect_mems_gap_particle_horiz(
    u8: np.ndarray,
    pixel_m: float,
    max_diam_m: float,
    relaxed: bool = False,
) -> DefectDetection | None:
    """Internal helper assuming comb fingers run horizontally."""
    h, w = u8.shape
    u8_med = cv2.medianBlur(u8, 3)
    f = cv2.GaussianBlur(u8_med.astype(np.float32) / 255.0, (3, 3), 0.7)
    otsu_t, _ = cv2.threshold(u8_med, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_f = float(otsu_t) / 255.0
    p20_g = float(np.percentile(f, 20.0))
    px_m = max(float(pixel_m), 1e-12)

    if px_m >= 4.5e-8:
        # Scan mag (e.g. 1300x-1500x): isolate the interdigitated comb-overlap band [ix0, ix1]
        # using horizontal bright finger walls (vertical tophat + horizontal open) gated by air-gap presence.
        vert_bg = cv2.GaussianBlur(f, (1, 15), 4.0)
        wall_bw = ((f - vert_bg > 0.08) & (f > max(otsu_f - 0.05, p20_g + 0.16))).astype(np.uint8) * 255
        k_len = max(25, min(w // 4, int(round(3.5e-6 / px_m))))
        hedges = cv2.morphologyEx(wall_bw, cv2.MORPH_OPEN, np.ones((1, k_len), np.uint8)) > 0
        col_cnt = hedges.sum(axis=0).astype(np.float32)
        col_dark = (f < min(otsu_f - 0.03, p20_g + 0.15)).mean(axis=0)
        col_cnt[col_dark < 0.12] = 0.0
        nz = col_cnt[col_cnt > 0]
        if nz.size == 0:
            return None
        ref_c = float(np.percentile(nz, 90.0))
        valid_cols = (
            cv2.morphologyEx(
                (col_cnt >= 0.65 * ref_c).astype(np.uint8)[None, :],
                cv2.MORPH_CLOSE,
                np.ones((1, 15), np.uint8),
            ).ravel()
            > 0
        )
        d = np.diff(np.concatenate(([False], valid_cols, [False])).astype(int))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(starts) == 0:
            return None
        bi = int(np.argmax(ends - starts))
        margin_x = max(4, min(16, int(round(0.45e-6 / px_m))))
        ix0 = max(16, int(starts[bi]) + margin_x)
        ix1 = min(w - 16, int(ends[bi]) - margin_x)
        if ix1 - ix0 < 40:
            ix0 = max(16, int(starts[bi]) + 4)
            ix1 = min(w - 16, int(ends[bi]) - 4)
        if ix1 <= ix0:
            return None
        valid_col_mask = np.zeros(w, dtype=bool)
        valid_col_mask[ix0:ix1] = True
        row_has_edge = hedges[:, ix0:ix1].mean(axis=1) > 0.30
        ey = np.where(row_has_edge)[0]
        iy0 = max(16, int(ey[0]) - 2) if ey.size else 16
        iy1 = min(h - 16, int(ey[-1]) + 3) if ey.size else h - 16
        row_med = np.median(f[:, ix0:ix1], axis=1)
        p20_r = float(np.percentile(row_med[iy0:iy1], 20.0)) if iy1 > iy0 + 10 else p20_g
        dark_base = row_med < min(otsu_f - 0.05, p20_r + 0.12)
        dark_base[:iy0] = False
        dark_base[iy1:] = False
        dr_eroded = dark_base.copy()
        dr_eroded[1:-1] = dark_base[:-2] & dark_base[1:-1] & dark_base[2:]
        dr_eroded[0] = False
        dr_eroded[-1] = False
        row_masks = [dr_eroded, dark_base]
        min_side = 2
        min_d_px = max(2.2, 0.14e-6 / px_m)
    else:
        # High-mag centered zoom (3500x-8000x): mask out any vertical anchor rails / solid columns
        # on dark-gap rows before row-median subtraction, then test eroded then raw dark rows.
        row_med0 = np.median(f[:, 18:-18], axis=1)
        dark_init = row_med0 < min(otsu_f - 0.03, p20_g + 0.16)
        dark_init[:18] = False
        dark_init[-18:] = False
        valid_col_mask = np.zeros(w, dtype=bool)
        if int(np.count_nonzero(dark_init)) >= 4:
            col_med_d = np.median(f[dark_init, :], axis=0)
            vc = col_med_d <= min(otsu_f - 0.04, p20_g + 0.16)
            margin_c = max(12, min(40, int(round(0.6e-6 / px_m))))
            vc_e = cv2.erode(vc.astype(np.uint8)[None, :], np.ones((1, 2 * margin_c + 1), np.uint8)).ravel() > 0
            vc_e[:18] = False
            vc_e[-18:] = False
            if int(np.count_nonzero(vc_e)) >= 64:
                valid_col_mask = vc_e
        if int(np.count_nonzero(valid_col_mask)) < 64:
            valid_col_mask[18 : w - 18] = True
        nz_c = np.where(valid_col_mask)[0]
        ix0, ix1 = int(nz_c[0]), int(nz_c[-1]) + 1
        row_med = np.median(f[:, valid_col_mask], axis=1)
        dark_base = row_med < min(otsu_f - 0.03, p20_g + 0.16)
        dark_base[:18] = False
        dark_base[-18:] = False
        dr_eroded = dark_base.copy()
        dr_eroded[1:-1] = dark_base[:-2] & dark_base[1:-1] & dark_base[2:]
        dr_eroded[0] = False
        dr_eroded[-1] = False
        dark_wide = row_med < min(otsu_f - 0.05, p20_g + 0.24)
        dark_wide[:18] = False
        dark_wide[-18:] = False
        row_masks = [dr_eroded, dark_base, dark_wide]
        min_side = 5 if px_m < 3.0e-8 else 4
        min_d_px = max(float(min_side), 0.14e-6 / px_m)

    if ix1 - ix0 < 32:
        return None
    max_d_px = max_diam_m / px_m
    res = f - row_med[:, None]

    # Connected bright finger walls (> Otsu) to reject finger turnaround tips/corners at high mag
    bw_wall = (f > max(otsu_f - 0.04, p20_g + 0.25)).astype(np.uint8) * 255
    nw_l, w_lbls, w_st, _ = cv2.connectedComponentsWithStats(bw_wall)
    min_wall_span = max(24.0, 2.2 * max_d_px)
    large_wall = np.zeros((h, w), dtype=bool)
    for wl in range(1, nw_l):
        wx, wy, wbx, wby, _wa = [int(v) for v in w_st[wl]]
        if wx <= 2 or wy <= 2 or (wx + wbx) >= (w - 2) or (wy + wby) >= (h - 2) or max(wbx, wby) >= min_wall_span:
            large_wall |= w_lbls == wl

    best: dict[str, Any] | None = None
    best_score = -1.0
    used_otsu = float(otsu_t)

    for dark_rows in row_masks:
        if int(np.count_nonzero(dark_rows)) < 4:
            continue
        roi = dark_rows[:, None] & valid_col_mask[None, :]
        vals = res[roi]
        g_rmad = max(float(np.median(np.abs(vals))) * 1.4826, 0.02)
        p95_a = float(np.percentile(np.abs(vals), 95.0))
        trim_vals = vals[np.abs(vals) <= p95_a]
        g_rms = max(float(np.sqrt(np.mean(trim_vals * trim_vals))) if trim_vals.size else g_rmad, g_rmad)
        g_noise = max(g_rmad, 0.80 * g_rms)
        thr = max(0.11, min(0.35, 4.2 * g_noise)) if relaxed else max(0.16, min(0.45, 5.5 * g_noise))
        cand_bw = ((res >= thr) & roi).astype(np.uint8) * 255
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand_bw)

        for lbl in range(1, n_lbl):
            x, y, bx, by, area = [int(v) for v in stats[lbl]]
            if bx < min_side or by < min_side:
                continue
            if px_m >= 4.5e-8 and area < (4 if relaxed else 5):
                continue
            eq_d_px = 2.0 * math.sqrt(float(area) / math.pi)
            if not (min_d_px <= eq_d_px <= max_d_px):
                continue
            aspect = min(bx, by) / max(bx, by, 1)
            if aspect < 0.40:
                continue

            comp = labels == lbl
            if float(np.mean(large_wall[comp])) > 0.25:
                continue
            min_f = max(0.24, min(0.30, otsu_f - 0.16)) if relaxed else max(0.30, min(0.36, otsu_f - 0.12))
            if float(np.max(f[comp])) < min_f:
                continue
            sub_exc = np.clip(res[y : y + by, x : x + bx], 0.0, 1.0) * comp[y : y + by, x : x + bx].astype(np.float32)
            peak_exc = float(np.max(sub_exc))
            mean_exc = float(np.mean(res[comp]))
            if peak_exc < (0.12 if relaxed else 0.18):
                continue

            # Reject localized noisy-trench spikes (or 0-clipped shot noise) via local background RMS+MAD SNR
            y_band_0, y_band_1 = max(0, y - 2), min(h, y + by + 2)
            x_loc_0, x_loc_1 = max(ix0, x - 90), min(ix1, x + bx + 90)
            loc_strip = res[y_band_0:y_band_1, x_loc_0:x_loc_1]
            loc_mask = roi[y_band_0:y_band_1, x_loc_0:x_loc_1] & (~comp[y_band_0:y_band_1, x_loc_0:x_loc_1])
            if int(np.count_nonzero(loc_mask)) >= 32:
                loc_vals = loc_strip[loc_mask]
                loc_rmad = max(float(np.median(np.abs(loc_vals))) * 1.4826, 0.015)
                loc_rms = float(np.sqrt(np.mean(loc_vals * loc_vals)))
                loc_noise = max(g_noise, loc_rmad, 0.80 * loc_rms)
                if (peak_exc / max(loc_noise, 0.015)) < (4.2 if relaxed else 5.5):
                    continue

            # Flanking horizontal air-gap check: an isolated particle has dark trench on left/right
            pad_in = max(2, bx // 2)
            pad_out = max(10, 2 * bx)
            flank_l = res[y : y + by, max(ix0, x - pad_out) : max(ix0, x - pad_in)]
            flank_r = res[y : y + by, min(ix1, x + bx + pad_in) : min(ix1, x + bx + pad_out)]
            flanks = [arr for arr in (flank_l, flank_r) if arr.size >= 4]
            if flanks and max(float(np.median(arr)) for arr in flanks) > 0.08:
                continue

            yy_l, xx_l = np.mgrid[y : y + by, x : x + bx]
            w_sum = max(float(np.sum(sub_exc)), 1e-6)
            cx = float(np.sum(xx_l * sub_exc) / w_sum)
            cy = float(np.sum(yy_l * sub_exc) / w_sum)
            circularity = min(1.0, float(area) / max(math.pi * (0.5 * max(bx, by)) ** 2, 1.0))
            score = peak_exc * mean_exc * min(float(area), max_d_px * max_d_px) * (0.5 + 0.5 * circularity)
            if score > best_score:
                best_score = score
                best = {
                    "cx": cx,
                    "cy": cy,
                    "bbox": (x, y, x + bx, y + by),
                    "area": float(area),
                    "eq_d_px": eq_d_px,
                    "g_rmad": g_rmad,
                }
        if best is not None:
            break

    if best is None and px_m < 4.5e-8:
        dw_d = row_med < min(otsu_f - 0.05, p20_g + 0.25)
        dw_d = cv2.morphologyEx(dw_d.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)).ravel() > 0
        dw_d[:18] = False
        dw_d[-18:] = False
        if int(np.count_nonzero(dw_d)) >= 4:
            roi_d = dw_d[:, None] & valid_col_mask[None, :]
            sm_f = cv2.GaussianBlur(f, (7, 7), 1.8)
            rm_sm = np.median(sm_f[:, valid_col_mask], axis=1)
            sm_neg = rm_sm[:, None] - sm_f
            vals_d = sm_neg[roi_d]
            if vals_d.size >= 64:
                g_rmad_d = max(float(np.median(np.abs(vals_d))) * 1.4826, 0.01)
                p95_d = float(np.percentile(np.abs(vals_d), 95.0))
                trim_d = vals_d[np.abs(vals_d) <= p95_d]
                g_rms_d = max(float(np.sqrt(np.mean(trim_d * trim_d))) if trim_d.size else g_rmad_d, g_rmad_d)
                g_noise_d = max(g_rmad_d, 0.80 * g_rms_d)
                thr_neg = max(0.06, min(0.22, 4.5 * g_noise_d))
                cand_dark = ((sm_neg >= thr_neg) & roi_d).astype(np.uint8) * 255
                cand_dark = cv2.morphologyEx(cand_dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                nl_d, lbls_d, st_d, _ = cv2.connectedComponentsWithStats(cand_dark)
                min_side_d = max(10, min_side)
                min_d_px_d = max(12.0, 0.22e-6 / px_m)
                for lbl in range(1, nl_d):
                    x, y, bx, by, area = [int(v) for v in st_d[lbl]]
                    if bx < min_side_d or by < min_side_d:
                        continue
                    eq_d_px = 2.0 * math.sqrt(float(area) / math.pi)
                    if not (min_d_px_d <= eq_d_px <= max_d_px):
                        continue
                    aspect = min(bx, by) / max(bx, by, 1)
                    if aspect < 0.50:
                        continue
                    circularity = min(1.0, float(area) / max(math.pi * (0.5 * max(bx, by)) ** 2, 1.0))
                    if circularity < 0.28:
                        continue
                    comp = lbls_d == lbl
                    if float(np.mean(large_wall[comp])) > 0.15:
                        continue
                    sub_exc = np.clip(sm_neg[y : y + by, x : x + bx], 0.0, 1.0) * comp[y : y + by, x : x + bx].astype(np.float32)
                    peak_neg = float(np.max(sub_exc))
                    mean_neg = float(np.mean(sm_neg[comp]))
                    if peak_neg < 0.12:
                        continue
                    y_band_0, y_band_1 = max(0, y - 2), min(h, y + by + 2)
                    x_loc_0, x_loc_1 = max(ix0, x - 90), min(ix1, x + bx + 90)
                    loc_strip = sm_neg[y_band_0:y_band_1, x_loc_0:x_loc_1]
                    loc_mask = roi_d[y_band_0:y_band_1, x_loc_0:x_loc_1] & (~comp[y_band_0:y_band_1, x_loc_0:x_loc_1])
                    if int(np.count_nonzero(loc_mask)) >= 32:
                        loc_vals = loc_strip[loc_mask]
                        loc_rmad = max(float(np.median(np.abs(loc_vals))) * 1.4826, 0.01)
                        loc_rms = float(np.sqrt(np.mean(loc_vals * loc_vals)))
                        loc_noise = max(g_noise_d, loc_rmad, 0.80 * loc_rms)
                        if (peak_neg / max(loc_noise, 0.01)) < 3.8:
                            continue
                    pad_in = max(2, bx // 2)
                    pad_out = max(10, 2 * bx)
                    flank_l = sm_neg[y : y + by, max(ix0, x - pad_out) : max(ix0, x - pad_in)]
                    flank_r = sm_neg[y : y + by, min(ix1, x + bx + pad_in) : min(ix1, x + bx + pad_out)]
                    flanks = [arr for arr in (flank_l, flank_r) if arr.size >= 4]
                    if flanks and max(float(np.median(arr)) for arr in flanks) > 0.05:
                        continue
                    yy_l, xx_l = np.mgrid[y : y + by, x : x + bx]
                    w_sum = max(float(np.sum(sub_exc)), 1e-6)
                    cx = float(np.sum(xx_l * sub_exc) / w_sum)
                    cy = float(np.sum(yy_l * sub_exc) / w_sum)
                    if math.hypot(cx - 0.5 * w, cy - 0.5 * h) > 280.0:
                        continue
                    score = peak_neg * mean_neg * min(float(area), max_d_px * max_d_px) * circularity
                    if score > best_score:
                        best_score = score
                        best = {
                            "cx": cx,
                            "cy": cy,
                            "bbox": (x, y, x + bx, y + by),
                            "area": float(area),
                            "eq_d_px": eq_d_px,
                            "g_rmad": g_rmad_d,
                        }

    if best is None:
        return None
    eq_d_m = best["eq_d_px"] * pixel_m
    return DefectDetection(
        found=True,
        u_px=best["cx"],
        v_px=best["cy"],
        bbox=best["bbox"],
        confidence=0.92,
        equiv_diameter_m=eq_d_m,
        area_m2=best["area"] * pixel_m * pixel_m,
        diagnostics={"score": best_score, "eq_d_um": eq_d_m * 1e6, "otsu_t": used_otsu, "g_rmad": best["g_rmad"]},
    )


def detect_mems_gap_particle(
    img_u16: np.ndarray,
    pixel_m: float,
    max_diam_m: float = 1.35e-6,
    relaxed: bool = False,
) -> DefectDetection:
    """Detect a bright sub-micron particle inside any narrow or wide air gap between MEMS comb fingers."""
    u8 = _to_u8(img_u16)
    h, w = u8.shape
    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if h < 48 or w < 48:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    f = u8.astype(np.float32) / 255.0
    gx_tot = float(np.mean(np.abs(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3))))
    gy_tot = float(np.mean(np.abs(cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3))))
    horiz = gy_tot >= 0.85 * gx_tot

    det = _detect_mems_gap_particle_horiz(u8 if horiz else u8.T, pixel_m, max_diam_m, relaxed=relaxed)
    if det is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    if not horiz:
        x0, y0, x1, y1 = det.bbox
        det.u_px, det.v_px = det.v_px, det.u_px
        det.bbox = (y0, x0, y1, x1)

    cx_i, cy_i = int(round(det.u_px)), int(round(det.v_px))
    eq_d_px = det.equiv_diameter_m / max(float(pixel_m), 1e-12)
    rad_i = max(8, int(round(0.75 * eq_d_px)))
    cv2.circle(vis, (cx_i, cy_i), rad_i, (0, 255, 0), 2)
    cv2.drawMarker(vis, (cx_i, cy_i), (255, 64, 0), cv2.MARKER_CROSS, 18, 2)
    det.annotated_rgb = vis
    return det


def run_defect_detector(
    task_kind: TaskKind,
    img_u16: np.ndarray,
    pixel_m: float,
    anomaly_dino: AnomalyDINO | None = None,
    pad_only: bool = False,
    min_diam_m: float = 0.0,
) -> DefectDetection:
    """Route to the defect-specific detector."""
    if task_kind == TaskKind.DEFECT_PARTICLE:
        return detect_particles(img_u16, pixel_m, min_diam_m=min_diam_m)
    if task_kind == TaskKind.DEFECT_CRACK:
        return detect_cracks(img_u16, pixel_m, pad_only=pad_only)
    if task_kind == TaskKind.DEFECT_BROKEN_CONNECTION:
        return detect_broken_connection(img_u16, pixel_m)
    return detect_fabrication_defect(img_u16, pixel_m, anomaly_dino=anomaly_dino)
