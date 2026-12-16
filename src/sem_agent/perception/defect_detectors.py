"""Routed defect detectors with classical fallbacks for Challenge 3.2 (SEM Defect Hunt)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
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


def _suppress_periodic_background(img_u16: np.ndarray) -> np.ndarray:
    """Suppress repeating structures via periodic self-subtraction when strong lattice/comb exists."""
    res, shift = periodic_self_subtraction(img_u16)
    if shift == (0, 0):
        return img_u16.astype(np.float32)
    raw = img_u16.astype(np.float32)
    # Check if periodic shift cancels most of image variance -> periodic sample
    var_raw = float(np.var(raw))
    var_res = float(np.var(res))
    if var_raw > 1.0 and var_res < 0.45 * var_raw:
        return res
    return raw


def detect_particles(img_u16: np.ndarray, pixel_m: float) -> DefectDetection:
    """Detect bright/dark particle contamination via periodic suppression + multi-scale morphology."""
    bg_suppressed = _suppress_periodic_background(img_u16)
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

    thr = max(float(np.mean(resp) + 3.5 * np.std(resp)), 24.0)
    bw = (resp >= thr).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    h, w = u8.shape
    best: dict[str, Any] | None = None
    best_score = -1.0

    for lbl in range(1, n_lbl):
        x, y, bw_x, bw_y, area = stats[lbl]
        if area < 30 or area > 0.20 * h * w:
            continue
        cx_l, cy_l = float(centroids[lbl][0]), float(centroids[lbl][1])
        if cx_l < 16.0 or cx_l > w - 16.0 or cy_l < 16.0 or cy_l > h - 16.0:
            continue
        aspect = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
        if aspect < 0.45:
            continue
        # Circularity check favors compact particles over leftover straight edge slivers
        fill = area / max(float(bw_x * bw_y), 1.0)
        if fill < 0.40:
            continue
        peak_resp = float(np.max(resp[labels == lbl]))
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

    if best is None and pixel_m <= 1.2e-7:
        raw_u8 = _to_u8(img_u16)
        sm = cv2.GaussianBlur(raw_u8, (15, 15), 4.0)
        bg_med = float(np.median(sm))
        diff = np.abs(sm.astype(np.float32) - bg_med)
        diff_u8 = np.clip(diff * 255.0 / max(float(np.max(diff)), 1.0), 0, 255).astype(np.uint8)
        _, bw_lg = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw_lg = cv2.morphologyEx(bw_lg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        bw_lg = cv2.morphologyEx(bw_lg, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        n_lg, lbl_lg, st_lg, ct_lg = cv2.connectedComponentsWithStats(bw_lg)
        for lbl in range(1, n_lg):
            x, y, bw_x, bw_y, area = st_lg[lbl]
            if area < 400 or area > 0.40 * h * w:
                continue
            cx_l, cy_l = float(ct_lg[lbl][0]), float(ct_lg[lbl][1])
            if cx_l < 32.0 or cx_l > w - 32.0 or cy_l < 32.0 or cy_l > h - 32.0:
                continue
            aspect = min(bw_x, bw_y) / max(bw_x, bw_y, 1)
            fill = area / max(float(bw_x * bw_y), 1.0)
            if aspect < 0.45 or fill < 0.45:
                continue
            contrast = float(np.mean(diff[lbl_lg == lbl]))
            if contrast < 22.0:
                continue
            sc = contrast * math.sqrt(area) * aspect * fill
            if sc > best_score:
                best_score = sc
                best = {
                    "cx": cx_l,
                    "cy": cy_l,
                    "bbox": (int(x), int(y), int(x + bw_x), int(y + bw_y)),
                    "area": float(area),
                    "peak": min(95.0, contrast * 1.2),
                    "aspect": aspect,
                    "mode": "otsu_large_sphere",
                }

    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if best is None:
        return DefectDetection(False, w / 2.0, h / 2.0, (0, 0, w, h), 0.1, annotated_rgb=vis)

    eq_d = 2.0 * math.sqrt(best["area"] / math.pi) * pixel_m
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


def detect_cracks(img_u16: np.ndarray, pixel_m: float) -> DefectDetection:
    """Detect dark microcracks via periodic/substrate suppression + Frangi ridge filter."""
    res, shift = periodic_self_subtraction(img_u16)
    is_per = _is_truly_periodic(img_u16, shift)
    if is_per:
        lo, hi = np.percentile(res, (0.5, 99.5))
        f = np.clip((res - float(lo)) / max(float(hi - lo), 1.0), 0.0, 1.0).astype(np.float32)
        dark_below_sub = f
        ridge = frangi(f, sigmas=range(1, 4), black_ridges=False).astype(np.float32)
    else:
        u8 = _to_u8(img_u16)
        f = u8.astype(np.float32) / 255.0
        sub_med = float(np.median(f))
        f_smooth = cv2.GaussianBlur(f, (9, 9), 2.0)
        bright_mask = (f_smooth > min(0.92, sub_med + 0.22)).astype(np.uint8)
        near_bright = cv2.dilate(bright_mask, np.ones((17, 17), np.uint8)) > 0
        raw_f = img_u16.astype(np.float32)
        ea = float(np.var(cv2.GaussianBlur(raw_f, (7, 7), 2.0))) / max(float(np.var(raw_f)), 1e-8)
        if ea < 0.08:
            f_blur = cv2.GaussianBlur(f, (5, 5), 1.5)
            rb = frangi(f_blur, sigmas=range(1, 4), black_ridges=True).astype(np.float32)
            rb[near_bright] = 0.0
            rb_rat = float(np.max(rb)) / max(float(np.percentile(rb, 99.0)), 1e-8)
            if rb_rat < 3.8:
                h_u8, w_u8 = u8.shape
                vis_blank = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
                return DefectDetection(False, w_u8 / 2.0, h_u8 / 2.0, (0, 0, w_u8, h_u8), 0.1, annotated_rgb=vis_blank)
        dark_below_sub = np.clip(sub_med - f, 0.0, 1.0)
        dark_below_sub[near_bright] = 0.0
        ridge = frangi(f, sigmas=range(1, 4), black_ridges=True).astype(np.float32)
        ridge[near_bright] = 0.0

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


def run_defect_detector(
    task_kind: TaskKind,
    img_u16: np.ndarray,
    pixel_m: float,
    anomaly_dino: AnomalyDINO | None = None,
) -> DefectDetection:
    """Route to the defect-specific detector."""
    if task_kind == TaskKind.DEFECT_PARTICLE:
        return detect_particles(img_u16, pixel_m)
    if task_kind == TaskKind.DEFECT_CRACK:
        return detect_cracks(img_u16, pixel_m)
    if task_kind == TaskKind.DEFECT_BROKEN_CONNECTION:
        return detect_broken_connection(img_u16, pixel_m)
    return detect_fabrication_defect(img_u16, pixel_m, anomaly_dino=anomaly_dino)
