"""Benchmark bigger open-source models on Kodiak against 7B/vits14/watershed baselines."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.measure import regionprops
from scipy.ndimage import distance_transform_edt
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from sem_agent.benchmarks.real_sem_eval import (
    BenchTracker,
    _extract_gt_instances,
    _match_instances,
    _pair_images_and_masks,
    eval_bam_nano,
    eval_carinthia_s,
    eval_long_tailed_wafer,
)
from sem_agent.perception.anomaly_dino import AnomalyDINO
from sem_agent.perception.defect_detectors import refine_mask_sam2


def _segment_watershed_with_boxes(gray_u8: np.ndarray) -> list[dict[str, float]]:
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
    coords = peak_local_max(dist, min_distance=11, threshold_abs=3.0, labels=fg.astype(np.int32))
    if len(coords) == 0:
        _, lbl_map = cv2.connectedComponents(fg)
    else:
        markers = np.zeros_like(fg, dtype=np.int32)
        for idx, (r, c) in enumerate(coords, start=1):
            markers[r, c] = idx
        lbl_map = watershed(-dist, markers, mask=fg_bool)

    max_area = 0.25 * h * w
    out: list[dict[str, float]] = []
    for prop in regionprops(lbl_map):
        area = float(prop.area)
        if area < 20.0 or area > max_area:
            continue
        r0, c0, r1, c1 = prop.bbox
        cy, cx = prop.centroid
        out.append({
            "cx": float(cx),
            "cy": float(cy),
            "area": area,
            "eq_d": 2.0 * math.sqrt(area / math.pi),
            "x0": float(max(0, c0 - 4)),
            "y0": float(max(0, r0 - 4)),
            "x1": float(min(w - 1, c1 + 4)),
            "y1": float(min(h - 1, r1 + 4)),
        })
    return out


def eval_bam_sam2(bam_root: Path, limit: int = 0) -> dict[str, Any]:
    """Refine watershed particle boxes with HF Sam2Model (`facebook/sam2.1-hiera-small`)."""
    t0 = time.monotonic()
    pairs = _pair_images_and_masks(bam_root, limit=limit)
    tp = fp = fn = 0
    refined_count = 0
    total_preds = 0
    c_errs: list[float] = []
    d_errs: list[float] = []

    for idx, (ip, mp) in enumerate(pairs, start=1):
        gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if gray is None or mask is None:
            continue
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape != gray.shape:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        gts = _extract_gt_instances(mask)
        cands = _segment_watershed_with_boxes(gray)
        preds: list[dict[str, float]] = []
        for cand in cands:
            total_preds += 1
            bbox = (int(cand["x0"]), int(cand["y0"]), int(cand["x1"]), int(cand["y1"]))
            bw = refine_mask_sam2(gray, bbox)
            if bw is not None and int(np.count_nonzero(bw)) >= 16:
                refined_count += 1
                ys, xs = np.where(bw > 0)
                area = float(len(xs))
                preds.append({
                    "cx": float(np.mean(xs)),
                    "cy": float(np.mean(ys)),
                    "area": area,
                    "eq_d": 2.0 * math.sqrt(area / math.pi),
                })
            else:
                preds.append(cand)
        t_tp, t_fp, t_fn, ce, de = _match_instances(preds, gts)
        tp += t_tp
        fp += t_fp
        fn += t_fn
        c_errs.extend(ce)
        d_errs.extend(de)
        if idx % 10 == 0 or idx == len(pairs):
            print(f"bam_sam2 [{idx}/{len(pairs)}] tp={tp} fp={fp} fn={fn} refined={refined_count}/{total_preds}", flush=True)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "dataset": "BAM Nanoparticle SEM (SAM2-refined)",
        "evaluated": len(pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "median_centroid_err_px": round(float(np.median(c_errs)), 2) if c_errs else None,
        "median_diam_rel_err_pct": round(float(np.median(d_errs)) * 100.0, 2) if d_errs else None,
        "sam2_refined_frac": round(refined_count / max(total_preds, 1), 4),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-72B-Instruct-AWQ")
    ap.add_argument("--out", type=Path, default=Path("runs/bigger_models_bench.json"))
    ap.add_argument("--carinthia-limit", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    tracker = BenchTracker(
        out_path=args.out,
        status_path=Path("runs/bigger_models_status.json"),
        log_path=Path("runs/bigger_models_bench.log"),
        ckpt_dir=Path("runs/ckpt_bigger"),
        resume=False,
        stages=["long_tailed_wafer", "carinthia_s_500", "bam_watershed", "bam_sam2"],
    )
    dino = AnomalyDINO(use_dinov2=True, model_name="large")
    tracker.log(f"Loaded DINO backend={dino.backend_name} device={dino.device}")

    wafer = eval_long_tailed_wafer(
        args.data_root / "long_tailed_wafer",
        dino,
        vlm_urls=[args.vlm_url],
        vlm_model=args.vlm_model,
        limit=0,
        concurrency=args.concurrency,
        workers=12,
        tracker=tracker,
    )
    carinthia = eval_carinthia_s(
        args.data_root / "carinthia_s",
        dino,
        limit=args.carinthia_limit,
        workers=12,
        tracker=tracker,
    )
    bam_ws = eval_bam_nano(args.data_root / "bam_nano", limit=0, workers=12, tracker=tracker)
    bam_sam2 = eval_bam_sam2(args.data_root / "bam_nano", limit=0)

    out_obj = {
        "dino_backend": dino.backend_name,
        "vlm_model": args.vlm_model,
        "long_tailed_wafer": wafer,
        "carinthia_s_500": carinthia,
        "bam_watershed": bam_ws,
        "bam_sam2": bam_sam2,
    }
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(json.dumps(out_obj, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
