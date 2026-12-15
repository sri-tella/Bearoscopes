"""Resumable, parallelized evaluation suite across all 8 public SEM datasets."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import cv2
import httpx
import numpy as np

from sem_agent.alignment import smoothed_tenengrad
from sem_agent.llm.base import encode_png_b64, extract_json_block
from sem_agent.perception.anomaly_dino import AnomalyDINO
from sem_agent.perception.defect_detectors import detect_cracks, segment_particles_watershed


def _fmt_duration(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _as_url_list(vlm_urls: list[str] | str) -> list[str]:
    if isinstance(vlm_urls, str):
        return [u.strip().rstrip("/") for u in vlm_urls.split(",") if u.strip()]
    return [u.strip().rstrip("/") for u in vlm_urls if u.strip()]


@dataclass
class BenchTracker:
    """Thread/async-safe checkpointed logger, ASCII progress bar, and status/report writer."""

    out_path: Path
    status_path: Path
    log_path: Path
    ckpt_dir: Path
    resume: bool = True
    stages: list[str] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    status: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if self.resume and self.out_path.exists():
            try:
                self.report = json.loads(self.out_path.read_text())
            except Exception:
                self.report = {}
        self.status = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stages": {s: {"state": "pending"} for s in self.stages},
        }
        self._flush_status()

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with self.log_path.open("a") as f:
            f.write(line + "\n")

    def ckpt_path(self, stage: str) -> Path:
        return self.ckpt_dir / f"{stage}.jsonl"

    def load_ckpt(self, stage: str) -> dict[str, dict[str, Any]]:
        done: dict[str, dict[str, Any]] = {}
        p = self.ckpt_path(stage)
        if not (self.resume and p.exists()):
            return done
        with p.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[str(rec["id"])] = rec
                except Exception:
                    continue
        return done

    def append_ckpt(self, stage: str, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with self.ckpt_path(stage).open("a") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    def update_stage(
        self,
        stage: str,
        *,
        done: int,
        total: int,
        t_start: float,
        state: str = "running",
        extra: dict[str, Any] | None = None,
        partial_report: dict[str, Any] | None = None,
    ) -> None:
        elapsed = max(time.monotonic() - t_start, 1e-6)
        rate = done / elapsed if done > 0 else 0.0
        eta = (total - done) / rate if rate > 1e-6 and total >= done else 0.0
        pct = 100.0 * done / max(total, 1)
        bar_w = 24
        filled = int(round(bar_w * min(done, max(total, 1)) / max(total, 1)))
        bar = "#" * filled + "-" * (bar_w - filled)
        self.log(
            f"{stage:18s} [{bar}] {pct:5.1f}% | {done}/{total} | "
            f"{rate:5.2f} img/s | elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta)}"
        )
        self.status.setdefault("stages", {})[stage] = {
            "state": state,
            "done": done,
            "total": total,
            "pct": round(pct, 2),
            "img_per_s": round(rate, 2),
            "elapsed_s": round(elapsed, 1),
            "eta_s": round(eta, 1),
            **(extra or {}),
        }
        self._flush_status()
        if partial_report is not None:
            self.report[stage] = partial_report
            self._flush_report()

    def finish_stage(self, stage: str, summary: dict[str, Any], t_start: float, done: int, total: int) -> dict[str, Any]:
        elapsed = round(time.monotonic() - t_start, 2)
        summary["elapsed_s"] = elapsed
        self.report[stage] = summary
        self.status.setdefault("stages", {})[stage] = {
            "state": "done",
            "done": done,
            "total": total,
            "pct": 100.0,
            "elapsed_s": elapsed,
            "eta_s": 0.0,
        }
        self._flush_status()
        self._flush_report()
        self.log(f"{stage} COMPLETE in {_fmt_duration(elapsed)} -> {json.dumps(summary)}")
        return summary

    def _flush_status(self) -> None:
        self.status["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=2))
        tmp.replace(self.status_path)

    def _flush_report(self) -> None:
        tmp = self.out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.report, indent=2))
        tmp.replace(self.out_path)


def _pair_images_and_masks(root: Path, limit: int = 0) -> list[tuple[Path, Path]]:
    """Find (image_path, mask_path) pairs across EMPS / Carinthia-S / generic layouts."""
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    all_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    img_files = [
        p
        for p in all_files
        if not any(tok in str(p).lower() for tok in ("mask", "segmap", "label", "gt"))
    ]
    mask_files = [p for p in all_files if p not in img_files]

    mask_by_stem: dict[str, Path] = {}
    for mp in mask_files:
        stem = mp.stem.lower()
        for suf in ("_mask", "-mask", "_gt", "_cm", "_m"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        mask_by_stem[stem] = mp

    pairs: list[tuple[Path, Path]] = []
    for ip in sorted(img_files):
        cand = mask_by_stem.get(ip.stem.lower())
        if cand is not None:
            pairs.append((ip, cand))
        if limit > 0 and len(pairs) >= limit:
            break
    return pairs


def _extract_gt_instances(mask_img: np.ndarray) -> list[dict[str, float]]:
    if mask_img.ndim == 3:
        mask_img = mask_img[..., 0]
    uniq = np.unique(mask_img)
    out: list[dict[str, float]] = []
    if mask_img.dtype == np.uint16 or len(uniq) > 2:
        for val in uniq:
            if val == 0:
                continue
            ys, xs = np.where(mask_img == val)
            area = float(len(xs))
            if area < 16.0:
                continue
            out.append({
                "cx": float(np.mean(xs)),
                "cy": float(np.mean(ys)),
                "area": area,
                "eq_d": 2.0 * math.sqrt(area / math.pi),
            })
        return out

    bw = (mask_img > 0).astype(np.uint8)
    n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(bw)
    for lbl in range(1, n_lbl):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < 16.0:
            continue
        out.append({
            "cx": float(centroids[lbl][0]),
            "cy": float(centroids[lbl][1]),
            "area": area,
            "eq_d": 2.0 * math.sqrt(area / math.pi),
        })
    return out


def _match_instances(
    preds: list[dict[str, float]],
    gts: list[dict[str, float]],
) -> tuple[int, int, int, list[float], list[float]]:
    matched_gt: set[int] = set()
    tp = fp = 0
    c_errs: list[float] = []
    d_errs: list[float] = []
    for pr in preds:
        best_i = -1
        best_d = float("inf")
        for gi, gt in enumerate(gts):
            if gi in matched_gt:
                continue
            d = math.hypot(pr["cx"] - gt["cx"], pr["cy"] - gt["cy"])
            if d <= max(0.75 * gt["eq_d"], 18.0) and d < best_d:
                best_d = d
                best_i = gi
        if best_i >= 0:
            matched_gt.add(best_i)
            tp += 1
            c_errs.append(best_d)
            gt_d = gts[best_i]["eq_d"]
            d_errs.append(abs(pr["eq_d"] - gt_d) / max(gt_d, 1e-6))
        else:
            fp += 1
    fn = len(gts) - len(matched_gt)
    return tp, fp, fn, c_errs, d_errs


def _eval_particle_pairs(
    stage: str,
    dataset_name: str,
    pairs: list[tuple[Path, Path]],
    workers: int = 12,
    tracker: BenchTracker | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    done_map = tracker.load_ckpt(stage) if tracker else {}
    total = len(pairs)
    todo = [(ip, mp) for ip, mp in pairs if ip.name not in done_map]

    def _one(pair: tuple[Path, Path]) -> dict[str, Any] | None:
        ip, mp = pair
        gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if gray is None or mask is None:
            return None
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape != gray.shape:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        gts = _extract_gt_instances(mask)
        preds = segment_particles_watershed(gray)
        tp, fp, fn, c_errs, d_errs = _match_instances(preds, gts)
        return {
            "id": ip.name,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "c_errs": [round(x, 3) for x in c_errs],
            "d_errs": [round(x, 4) for x in d_errs],
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for off in range(0, len(todo), 64):
            chunk = todo[off : off + 64]
            recs = [r for r in pool.map(_one, chunk) if r is not None]
            for r in recs:
                done_map[r["id"]] = r
            if tracker:
                tracker.append_ckpt(stage, recs)
                tracker.update_stage(stage, done=len(done_map), total=total, t_start=t0)

    tp = sum(int(r["tp"]) for r in done_map.values())
    fp = sum(int(r["fp"]) for r in done_map.values())
    fn = sum(int(r["fn"]) for r in done_map.values())
    all_c = [float(x) for r in done_map.values() for x in r["c_errs"]]
    all_d = [float(x) for r in done_map.values() for x in r["d_errs"]]
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    summary = {
        "dataset": dataset_name,
        "detector": "watershed",
        "images_evaluated": len(done_map),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "median_centroid_err_px": round(float(np.median(all_c)) if all_c else 0.0, 2),
        "median_diam_rel_err_pct": round(float(np.median(all_d) * 100.0) if all_d else 0.0, 2),
    }
    return tracker.finish_stage(stage, summary, t0, len(done_map), total) if tracker else summary


def eval_emps(data_dir: Path, limit: int = 0, workers: int = 12, tracker: BenchTracker | None = None) -> dict[str, Any]:
    pairs = _pair_images_and_masks(data_dir, limit=limit)
    if not pairs:
        return {"dataset": "EMPS", "status": "no_pairs_found"}
    return _eval_particle_pairs("emps", "EMPS", pairs, workers=workers, tracker=tracker)


def eval_bam_nano(data_dir: Path, limit: int = 0, workers: int = 12, tracker: BenchTracker | None = None) -> dict[str, Any]:
    sem_dir = data_dir / "Datasets" / "Electron Microscopy Images" / "SEM"
    mask_dir = data_dir / "Datasets" / "Electron Microscopy Image Masks" / "TiO2_Masks_Manual_4connected"
    imgs = sorted(sem_dir.glob("*.tif")) if sem_dir.exists() else []
    pairs: list[tuple[Path, Path]] = []
    for ip in imgs:
        mp = mask_dir / f"{ip.stem}_m.tif"
        if mp.exists():
            pairs.append((ip, mp))
        if limit > 0 and len(pairs) >= limit:
            break
    if not pairs:
        return {"dataset": "BAM-Nano", "status": "no_pairs_found"}
    return _eval_particle_pairs("bam_nano", "BAM-Nanoparticle-SEM", pairs, workers=workers, tracker=tracker)


def _loc_metrics_from_hmap(hmap: np.ndarray, gt_bw: np.ndarray) -> tuple[float, float]:
    py, px = np.unravel_index(int(np.argmax(hmap)), hmap.shape)
    ys, xs = np.where(gt_bw)
    d_min = float(np.min(np.hypot(xs - px, ys - py)))
    thr = float(np.mean(hmap) + 2.0 * np.std(hmap))
    pred_bw = hmap >= thr
    inter = float(np.count_nonzero(pred_bw & gt_bw))
    union = float(np.count_nonzero(pred_bw | gt_bw))
    return d_min, inter / max(union, 1.0)


def eval_carinthia_s(
    data_dir: Path,
    anomaly_dino: AnomalyDINO,
    limit: int = 0,
    workers: int = 12,
    tracker: BenchTracker | None = None,
) -> dict[str, Any]:
    pairs = _pair_images_and_masks(data_dir, limit=limit)
    if not pairs:
        return {"dataset": "Carinthia-S", "status": "no_pairs_found"}

    label_by_stem: dict[str, str] = {}
    csv_files = list(data_dir.rglob("carinthia-s.csv"))
    if csv_files:
        with csv_files[0].open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f, delimiter=";"):
                fn = (row.get("filename") or "").strip()
                lbl = (row.get("label") or "").strip()
                if fn and lbl:
                    label_by_stem[fn.lower()] = lbl

    stage = "carinthia_s"
    t0 = time.monotonic()
    done_map = tracker.load_ckpt(stage) if tracker else {}
    total = len(pairs)
    todo = [(ip, mp) for ip, mp in pairs if ip.stem.lower() not in done_map]

    def _load(pair: tuple[Path, Path]) -> tuple[str, np.ndarray, np.ndarray] | None:
        ip, mp = pair
        gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if gray is None or mask is None:
            return None
        if mask.shape != gray.shape:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        return ip.stem.lower(), gray, mask > 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for off in range(0, len(todo), 128):
            loaded = [x for x in pool.map(_load, todo[off : off + 128]) if x is not None]
            batch_recs: list[dict[str, Any]] = []
            valid_items = []
            for rid, gray, gt_bw in loaded:
                if np.count_nonzero(gt_bw) < 10:
                    batch_recs.append({"id": rid, "skip": True})
                else:
                    valid_items.append((rid, gray, gt_bw))

            if valid_items:
                scored = anomaly_dino.score_batch([x[1] for x in valid_items], batch_size=32, workers=workers)

                def _eval_one(item: tuple[tuple[str, np.ndarray, np.ndarray], tuple[np.ndarray, float]]) -> dict[str, Any]:
                    (rid, _, gt_bw), (hmap, img_sc) = item
                    d_min, iou = _loc_metrics_from_hmap(hmap, gt_bw)
                    return {
                        "id": rid,
                        "label": label_by_stem.get(rid, "unknown"),
                        "d_min": round(d_min, 2),
                        "iou": round(iou, 4),
                        "hit": d_min <= 24.0,
                        "score": round(img_sc, 4),
                    }

                batch_recs.extend(pool.map(_eval_one, zip(valid_items, scored)))

            for r in batch_recs:
                done_map[r["id"]] = r
            if tracker:
                tracker.append_ckpt(stage, batch_recs)
                valid = [r for r in done_map.values() if not r.get("skip")]
                hits = sum(1 for r in valid if r.get("hit"))
                tracker.update_stage(
                    stage,
                    done=len(done_map),
                    total=total,
                    t_start=t0,
                    extra={"hit_rate_so_far": round(hits / max(len(valid), 1), 4)},
                )

    valid = [r for r in done_map.values() if not r.get("skip")]
    hits = sum(1 for r in valid if r.get("hit"))
    per_cls: dict[str, dict[str, Any]] = {}
    by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        by_cls[str(r.get("label", "unknown"))].append(r)
    for k, rows in sorted(by_cls.items()):
        c_hits = sum(1 for r in rows if r.get("hit"))
        per_cls[k] = {
            "count": len(rows),
            "hit_rate": round(c_hits / len(rows), 4),
            "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 4),
        }

    summary = {
        "dataset": "Carinthia-S",
        "backend": anomaly_dino.backend_name,
        "images_evaluated": len(valid),
        "localization_hit_rate": round(hits / max(len(valid), 1), 4),
        "median_peak_dist_px": round(float(np.median([r["d_min"] for r in valid])) if valid else 0.0, 2),
        "mean_iou": round(float(np.mean([r["iou"] for r in valid])) if valid else 0.0, 4),
        "per_class": per_cls,
    }
    return tracker.finish_stage(stage, summary, t0, len(done_map), total) if tracker else summary


def eval_semicon_sr_mems(
    data_dir: Path,
    anomaly_dino: AnomalyDINO,
    limit: int = 0,
    workers: int = 12,
    tracker: BenchTracker | None = None,
) -> dict[str, Any]:
    """Validate smoothed_tenengrad autofocus monotonicity (HR > LR) + clean MEMS AnomalyDINO baseline."""
    pairs: list[tuple[str, Path, Path]] = []
    for sp in ("train/single", "train/combined", "val", "test"):
        hr_dir = data_dir / sp / "HR"
        lr_dir = data_dir / sp / "LR"
        if not (hr_dir.exists() and lr_dir.exists()):
            continue
        for hr_p in sorted(hr_dir.glob("*.png")):
            lr_p = lr_dir / hr_p.name
            if lr_p.exists():
                pairs.append((sp, hr_p, lr_p))
            if limit > 0 and len(pairs) >= limit:
                break
        if limit > 0 and len(pairs) >= limit:
            break

    if not pairs:
        return {"dataset": "SEMICON-SR-2X-MEMS-v1", "status": "no_pairs_found"}

    stage = "semicon_sr_mems"
    t0 = time.monotonic()
    done_map = tracker.load_ckpt(stage) if tracker else {}
    total = len(pairs)
    todo = [(sp, hr_p, lr_p) for sp, hr_p, lr_p in pairs if f"{sp}:{hr_p.stem}" not in done_map]

    def _sharp_one(item: tuple[str, Path, Path]) -> tuple[dict[str, Any], np.ndarray | None] | None:
        sp, hr_p, lr_p = item
        hr = cv2.imread(str(hr_p), cv2.IMREAD_GRAYSCALE)
        lr = cv2.imread(str(lr_p), cv2.IMREAD_GRAYSCALE)
        if hr is None or lr is None:
            return None
        lr_up = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
        s_hr = smoothed_tenengrad(hr.astype(np.uint16) * 257)
        s_lr = smoothed_tenengrad(lr_up.astype(np.uint16) * 257)
        rec = {
            "id": f"{sp}:{hr_p.stem}",
            "split": sp,
            "s_hr": round(s_hr, 2),
            "s_lr": round(s_lr, 2),
            "mono": s_hr > s_lr,
            "ratio": round(s_hr / max(s_lr, 1e-6), 4),
            "test_dino": -1.0,
        }
        return rec, (hr if sp == "test" else None)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for off in range(0, len(todo), 256):
            res_list = [x for x in pool.map(_sharp_one, todo[off : off + 256]) if x is not None]
            recs = [x[0] for x in res_list]
            test_idx = [i for i, x in enumerate(res_list) if x[1] is not None]
            if test_idx:
                scored = anomaly_dino.score_batch([res_list[i][1] for i in test_idx], batch_size=32, workers=workers)  # type: ignore[misc]
                for i, (_, sc) in zip(test_idx, scored):
                    recs[i]["test_dino"] = round(sc, 4)
            for r in recs:
                done_map[r["id"]] = r
            if tracker:
                tracker.append_ckpt(stage, recs)
                mono_ok = sum(1 for r in done_map.values() if r.get("mono"))
                tracker.update_stage(
                    stage,
                    done=len(done_map),
                    total=total,
                    t_start=t0,
                    extra={"monotonicity_so_far": round(mono_ok / max(len(done_map), 1), 4)},
                )

    rows = list(done_map.values())
    mono_ok = sum(1 for r in rows if r.get("mono"))
    ratios = [float(r["ratio"]) for r in rows]
    test_dinos = [float(r["test_dino"]) for r in rows if float(r.get("test_dino", -1.0)) >= 0.0]
    summary = {
        "dataset": "SEMICON-SR-2X-MEMS-v1",
        "pairs_evaluated": len(rows),
        "tenengrad_hr_gt_lr_rate": round(mono_ok / max(len(rows), 1), 4),
        "median_hr_lr_sharpness_ratio": round(float(np.median(ratios)) if ratios else 0.0, 3),
        "test_hr_dino_count": len(test_dinos),
        "test_hr_dino_mean": round(float(np.mean(test_dinos)) if test_dinos else 0.0, 4),
        "test_hr_dino_p95": round(float(np.percentile(test_dinos, 95.0)) if test_dinos else 0.0, 4),
    }
    return tracker.finish_stage(stage, summary, t0, len(rows), total) if tracker else summary


def eval_microscopy_bundle(
    data_dir: Path,
    anomaly_dino: AnomalyDINO,
    limit: int = 0,
    workers: int = 12,
    tracker: BenchTracker | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 extracted non-EMPS sub-datasets via minority-label localization + crack check."""
    subs = ["MetalDAM", "EBC", "Super", "UHCS", "Grain", "Aachen-Heerlen"]
    items: list[tuple[str, Path, Path]] = []
    for sub in subs:
        sub_dir = data_dir / sub
        if not sub_dir.exists():
            continue
        for ip, mp in _pair_images_and_masks(sub_dir, limit=limit):
            items.append((sub, ip, mp))

    if not items:
        return {"dataset": "Microscopy-Segmentation-Bundle", "status": "no_pairs_found"}

    stage = "microscopy_bundle"
    t0 = time.monotonic()
    done_map = tracker.load_ckpt(stage) if tracker else {}
    total = len(items)
    todo = [
        it for it in items if f"{it[0]}:{it[1].parent.parent.name}:{it[1].stem}" not in done_map
    ]

    def _load(it: tuple[str, Path, Path]) -> tuple[str, str, np.ndarray, np.ndarray] | None:
        sub, ip, mp = it
        rid = f"{sub}:{ip.parent.parent.name}:{ip.stem}"
        gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if gray is None or mask is None:
            return None
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape != gray.shape:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        return rid, sub, gray, mask

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for off in range(0, len(todo), 128):
            loaded = [x for x in pool.map(_load, todo[off : off + 128]) if x is not None]
            batch_recs: list[dict[str, Any]] = []
            valid_items = []
            for rid, sub, gray, mask in loaded:
                uniq, counts = np.unique(mask, return_counts=True)
                cands = [(int(u), int(c)) for u, c in zip(uniq, counts) if 10 <= int(c) < 0.35 * mask.size]
                if len(uniq) < 2 or not cands:
                    batch_recs.append({"id": rid, "sub": sub, "skip": True})
                else:
                    min_lbl = min(cands, key=lambda x: x[1])[0]
                    valid_items.append((rid, sub, min_lbl, gray, mask == min_lbl))

            if valid_items:
                scored = anomaly_dino.score_batch([x[3] for x in valid_items], batch_size=32, workers=workers)

                def _eval_one(pair: tuple[tuple[str, str, int, np.ndarray, np.ndarray], tuple[np.ndarray, float]]) -> dict[str, Any]:
                    (rid, sub, min_lbl, gray, gt_bw), (hmap, _) = pair
                    d_min, iou = _loc_metrics_from_hmap(hmap, gt_bw)
                    crack_hit = None
                    if sub in ("MetalDAM", "EBC"):
                        det = detect_cracks(gray.astype(np.uint16) * 257, 1e-7)
                        if det.found:
                            ys, xs = np.where(gt_bw)
                            crack_hit = float(np.min(np.hypot(xs - det.u_px, ys - det.v_px))) <= 24.0
                        else:
                            crack_hit = False
                    return {
                        "id": rid,
                        "sub": sub,
                        "min_lbl": min_lbl,
                        "d_min": round(d_min, 2),
                        "iou": round(iou, 4),
                        "hit": d_min <= 24.0,
                        "crack_hit": crack_hit,
                    }

                batch_recs.extend(pool.map(_eval_one, zip(valid_items, scored)))

            for r in batch_recs:
                done_map[r["id"]] = r
            if tracker:
                tracker.append_ckpt(stage, batch_recs)
                valid = [r for r in done_map.values() if not r.get("skip")]
                hits = sum(1 for r in valid if r.get("hit"))
                tracker.update_stage(
                    stage,
                    done=len(done_map),
                    total=total,
                    t_start=t0,
                    extra={"hit_rate_so_far": round(hits / max(len(valid), 1), 4)},
                )

    valid = [r for r in done_map.values() if not r.get("skip")]
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        by_sub[str(r["sub"])].append(r)
    sub_stats: dict[str, Any] = {}
    for sub, rows in by_sub.items():
        hits = sum(1 for r in rows if r.get("hit"))
        c_rows = [r for r in rows if r.get("crack_hit") is not None]
        entry: dict[str, Any] = {
            "images": len(rows),
            "dino_hit_rate": round(hits / len(rows), 4),
            "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 4),
        }
        if c_rows:
            entry["crack_detector_hit_rate"] = round(sum(1 for r in c_rows if r["crack_hit"]) / len(c_rows), 4)
        sub_stats[sub] = entry

    tot_hits = sum(1 for r in valid if r.get("hit"))
    summary = {
        "dataset": "Microscopy-Segmentation-Bundle",
        "backend": anomaly_dino.backend_name,
        "images_evaluated": len(valid),
        "overall_hit_rate": round(tot_hits / max(len(valid), 1), 4),
        "overall_mean_iou": round(float(np.mean([r["iou"] for r in valid])) if valid else 0.0, 4),
        "subdatasets": sub_stats,
    }
    return tracker.finish_stage(stage, summary, t0, len(done_map), total) if tracker else summary


def _roc_auc(y_true: list[int], y_score: list[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum = 0.0
    for rank, (_, y) in enumerate(pairs, start=1):
        if y == 1:
            rank_sum += rank
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


async def _run_vlm_concurrent(
    items: list[dict[str, Any]],
    prompt_builder: Callable[[dict[str, Any]], tuple[np.ndarray, str]],
    vlm_urls: list[str] | str,
    vlm_model: str,
    concurrency: int,
    on_batch: Callable[[list[dict[str, Any]]], None] | None = None,
    batch_size: int = 128,
    max_tokens: int = 80,
    workers: int = 12,
) -> list[dict[str, Any]]:
    urls = _as_url_list(vlm_urls)
    endpoints = [f"{u}/chat/completions" for u in urls]
    sem = asyncio.Semaphore(max(1, concurrency))
    results: list[dict[str, Any]] = []

    def _encode_one(idx_item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any], str, str]:
        idx, item = idx_item
        gray, prompt_text = prompt_builder(item)
        b64, _ = encode_png_b64(gray, max_size=512)
        return idx, item, b64, prompt_text

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        encoded = list(pool.map(_encode_one, enumerate(items)))

    limits = httpx.Limits(max_connections=max(64, concurrency * 2), max_keepalive_connections=max(32, concurrency))
    async with httpx.AsyncClient(timeout=90.0, limits=limits) as client:

        async def _one(rec_in: tuple[int, dict[str, Any], str, str]) -> dict[str, Any]:
            idx, item, b64, prompt_text = rec_in
            endpoint = endpoints[idx % len(endpoints)]
            payload = {
                "model": vlm_model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
            }
            async with sem:
                t0 = time.monotonic()
                last_err = ""
                for attempt in range(3):
                    try:
                        r = await client.post(endpoint, json=payload)
                        r.raise_for_status()
                        txt = r.json()["choices"][0]["message"]["content"]
                        return {**item, "raw": txt, "lat": round(time.monotonic() - t0, 3), "err": None}
                    except Exception as exc:
                        last_err = str(exc)
                        endpoint = endpoints[(idx + attempt + 1) % len(endpoints)]
                        await asyncio.sleep(0.4 * (attempt + 1))
                return {**item, "raw": "", "lat": round(time.monotonic() - t0, 3), "err": last_err}

        for off in range(0, len(encoded), batch_size):
            chunk = encoded[off : off + batch_size]
            out_chunk = await asyncio.gather(*(_one(x) for x in chunk))
            results.extend(out_chunk)
            if on_batch:
                on_batch(out_chunk)
    return results


def eval_long_tailed_wafer(
    data_dir: Path,
    anomaly_dino: AnomalyDINO,
    vlm_urls: list[str] | str,
    vlm_model: str,
    limit: int = 0,
    concurrency: int = 24,
    workers: int = 12,
    tracker: BenchTracker | None = None,
) -> dict[str, Any]:
    sem_root = data_dir / "archive" / "SEMdata"
    if not sem_root.exists():
        return {"dataset": "Long-Tailed-Wafer-SEM", "status": "not_found"}

    files: list[tuple[str, Path]] = []
    classes = sorted([d.name for d in sem_root.iterdir() if d.is_dir()])
    for cls in classes:
        for p in sorted((sem_root / cls).glob("*")):
            if p.is_file():
                files.append((cls, p))
    if limit > 0:
        files = files[:limit]

    stage = "long_tailed_wafer"
    t0 = time.monotonic()
    done_map = tracker.load_ckpt(stage) if tracker else {}
    total = len(files)
    todo = [(cls, p) for cls, p in files if f"{cls}/{p.name}" not in done_map]

    def _load(cp: tuple[str, Path]) -> tuple[str, str, np.ndarray] | None:
        cls, p = cp
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return (f"{cls}/{p.name}", cls, gray) if gray is not None else None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        loaded = [x for x in pool.map(_load, todo) if x is not None]

    todo_items: list[dict[str, Any]] = []
    if loaded:
        scored = anomaly_dino.score_batch([x[2] for x in loaded], batch_size=32, workers=workers)
        for (rid, cls, gray), (_, dino_sc) in zip(loaded, scored):
            todo_items.append({"id": rid, "gt": cls, "gray": gray, "dino_score": round(dino_sc, 4)})

    cls_list_str = ", ".join(classes)

    def _prompt(it: dict[str, Any]) -> tuple[np.ndarray, str]:
        return it["gray"], (
            f"Classify this semiconductor wafer SEM defect image into ONE exact label from: [{cls_list_str}]. "
            "Use 'normal' only if there is no defect. "
            'Respond ONLY with JSON: {"label": "<exact_label>"}.'
        )

    def _on_batch(outs: list[dict[str, Any]]) -> None:
        ckpt_recs: list[dict[str, Any]] = []
        for o in outs:
            raw = o["raw"]
            try:
                pred = str(extract_json_block(raw).get("label", "")).strip().lower()
            except Exception:
                pred = raw.strip().lower()
            if pred not in classes:
                pred = next((c for c in classes if c in pred), "unknown")
            rec = {
                "id": o["id"],
                "gt": o["gt"],
                "pred": pred,
                "dino_score": o["dino_score"],
                "lat": o["lat"],
            }
            done_map[rec["id"]] = rec
            ckpt_recs.append(rec)
        if tracker:
            tracker.append_ckpt(stage, ckpt_recs)
            tracker.update_stage(stage, done=len(done_map), total=total, t_start=t0)

    if todo_items:
        asyncio.run(
            _run_vlm_concurrent(
                todo_items,
                _prompt,
                vlm_urls=vlm_urls,
                vlm_model=vlm_model,
                concurrency=concurrency,
                on_batch=_on_batch,
                batch_size=128,
                workers=workers,
            )
        )

    rows = list(done_map.values())
    y_true_bin = [0 if r["gt"] == "normal" else 1 for r in rows]
    y_dino = [float(r["dino_score"]) for r in rows]
    auc = _roc_auc(y_true_bin, y_dino)
    vlm_bin_ok = sum(1 for r in rows if (r["gt"] != "normal") == (r["pred"] != "normal"))
    vlm_cls_ok = sum(1 for r in rows if r["gt"] == r["pred"])
    per_cls = {}
    for cls in classes:
        sub = [r for r in rows if r["gt"] == cls]
        if sub:
            per_cls[cls] = {
                "count": len(sub),
                "cls_acc": round(sum(1 for r in sub if r["pred"] == cls) / len(sub), 4),
            }
    summary = {
        "dataset": "Long-Tailed-Wafer-SEM",
        "model": vlm_model,
        "images_evaluated": len(rows),
        "dinov2_defect_vs_normal_auc": round(auc, 4),
        "vlm_defect_vs_normal_acc": round(vlm_bin_ok / max(len(rows), 1), 4),
        "vlm_12class_acc": round(vlm_cls_ok / max(len(rows), 1), 4),
        "per_class": per_cls,
    }
    return tracker.finish_stage(stage, summary, t0, len(rows), total) if tracker else summary


def eval_nffa_vlm(
    data_dir: Path,
    vlm_url: str,
    vlm_model: str,
    limit_per_class: int = 15,
) -> dict[str, Any]:
    """Quick 30-image NFFA-Europe MEMS vs Particles check."""
    mems_dir = data_dir / "MEMS_devices_and_electrodes"
    part_dir = data_dir / "Particles"
    samples: list[dict[str, Any]] = []
    for p in sorted(mems_dir.glob("*"))[:limit_per_class]:
        if p.is_file():
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                samples.append({"id": p.name, "gt": "MEMS", "gray": g})
    for p in sorted(part_dir.glob("*"))[:limit_per_class]:
        if p.is_file():
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                samples.append({"id": p.name, "gt": "PARTICLES", "gray": g})
    if not samples:
        return {"dataset": "NFFA-Europe", "status": "no_samples_found"}

    outs = asyncio.run(
        _run_vlm_concurrent(
            samples,
            lambda it: (
                it["gray"],
                "Classify this real SEM micrograph into MEMS (microfabricated electrodes/structures) "
                'or PARTICLES (loose powders/nanoparticles/spheres). Respond ONLY with JSON: {"label": "MEMS" or "PARTICLES"}.',
            ),
            vlm_urls=[vlm_url],
            vlm_model=vlm_model,
            concurrency=8,
            batch_size=30,
        )
    )
    tp = fp = fn = tn = 0
    for o in outs:
        try:
            pred = str(extract_json_block(o["raw"]).get("label", "")).upper()
        except Exception:
            pred = "PARTICLES" if "PARTICLE" in o["raw"].upper() else "MEMS"
        p_part = "PARTICLE" in pred
        g_part = o["gt"] == "PARTICLES"
        if p_part and g_part:
            tp += 1
        elif p_part and not g_part:
            fp += 1
        elif not p_part and g_part:
            fn += 1
        else:
            tn += 1
    tot = max(len(outs), 1)
    return {
        "dataset": "NFFA-Europe",
        "model": vlm_model,
        "images_evaluated": tot,
        "accuracy": round((tp + tn) / tot, 4),
        "particles_precision": round(tp / max(tp + fp, 1), 4),
        "particles_recall": round(tp / max(tp + fn, 1), 4),
    }


def _decode_img_bytes(raw: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)


def eval_uniem3m(
    data_dir: Path,
    vlm_urls: list[str] | str,
    vlm_model: str,
    limit: int = 0,
    concurrency: int = 32,
    workers: int = 12,
    tracker: BenchTracker | None = None,
) -> dict[str, Any]:
    """Full parallel stream over UniEM-3M parquet shards: CV stats + dual-GPU VLM attributes."""
    import pyarrow.parquet as pq

    shards = sorted((data_dir / "data").glob("*.parquet"))
    if not shards:
        return {"dataset": "UniEM-3M", "status": "no_shards_found"}

    total = sum(pq.ParquetFile(s).metadata.num_rows for s in shards)
    if limit > 0:
        total = min(total, limit)

    stage = "uniem3m"
    t0 = time.monotonic()
    done_map = tracker.load_ckpt(stage) if tracker else {}

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(rows), 1)
        mtype_ok = sum(1 for r in rows if r.get("pred_type") == r.get("gt_type"))
        dens_rows = [r for r in rows if r.get("gt_density") in ("high", "medium", "low")]
        dens_ok = sum(1 for r in dens_rows if r.get("pred_density") == r.get("gt_density"))
        return {
            "dataset": "UniEM-3M",
            "model": vlm_model,
            "images_evaluated": len(rows),
            "microscopy_type_acc": round(mtype_ok / n, 4),
            "particle_density_acc": round(dens_ok / max(len(dens_rows), 1), 4),
            "mean_watershed_count": round(float(np.mean([r["ws_count"] for r in rows])) if rows else 0.0, 2),
        }

    def _prep_raw(rec: tuple[str, bytes, dict[str, Any]]) -> dict[str, Any] | None:
        rid, raw_bytes, attr = rec
        gray = _decode_img_bytes(raw_bytes)
        if gray is None:
            return None
        gt_type = str(attr.get("microscopy_type", "")).upper()
        gt_type = "TEM" if ("TEM" in gt_type and "SEM" not in gt_type) else "SEM"
        raw_dens = str(attr.get("particle_density", "")).lower()
        gt_dens = "high" if "high" in raw_dens else ("low" if "low" in raw_dens else ("medium" if "med" in raw_dens else "other"))
        ws_cnt = len(segment_particles_watershed(gray))
        sharp = smoothed_tenengrad(gray.astype(np.uint16) * 257)
        return {
            "id": rid,
            "gray": gray,
            "gt_type": gt_type,
            "gt_density": gt_dens,
            "ws_count": ws_cnt,
            "sharpness": round(sharp, 1),
        }

    def _flush_chunk(raw_items: list[tuple[str, bytes, dict[str, Any]]]) -> None:
        if not raw_items:
            return
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            items_chunk = [x for x in pool.map(_prep_raw, raw_items) if x is not None]
        if not items_chunk:
            return

        def _prompt(it: dict[str, Any]) -> tuple[np.ndarray, str]:
            return it["gray"], (
                "Inspect this electron micrograph. Return microscopy_type ('SEM' or 'TEM') and particle_density "
                "('high', 'medium', or 'low'). Respond ONLY with JSON: "
                '{"microscopy_type": "SEM"|"TEM", "particle_density": "high"|"medium"|"low"}.'
            )

        outs = asyncio.run(
            _run_vlm_concurrent(
                items_chunk,
                _prompt,
                vlm_urls=vlm_urls,
                vlm_model=vlm_model,
                concurrency=concurrency,
                batch_size=len(items_chunk),
                workers=workers,
            )
        )
        ckpt_recs: list[dict[str, Any]] = []
        for o in outs:
            try:
                j = extract_json_block(o["raw"])
                p_type = str(j.get("microscopy_type", "")).upper()
                p_dens = str(j.get("particle_density", "")).lower().replace(" density", "").strip()
            except Exception:
                up = o["raw"].upper()
                p_type = "TEM" if "TEM" in up and "SEM" not in up else "SEM"
                p_dens = "high" if "HIGH" in up else ("low" if "LOW" in up else "medium")
            if p_type not in ("SEM", "TEM"):
                p_type = "SEM"
            if p_dens not in ("high", "medium", "low"):
                p_dens = "medium"
            rec = {
                "id": o["id"],
                "gt_type": o["gt_type"],
                "gt_density": o["gt_density"],
                "pred_type": p_type,
                "pred_density": p_dens,
                "ws_count": o["ws_count"],
                "sharpness": o["sharpness"],
            }
            done_map[rec["id"]] = rec
            ckpt_recs.append(rec)
        if tracker:
            tracker.append_ckpt(stage, ckpt_recs)
            rows = list(done_map.values())
            tracker.update_stage(
                stage,
                done=len(rows),
                total=total,
                t_start=t0,
                partial_report=_summarize(rows),
            )

    global_idx = 0
    buf: list[tuple[str, bytes, dict[str, Any]]] = []
    for shard in shards:
        if limit > 0 and global_idx >= total:
            break
        pf = pq.ParquetFile(shard)
        for rg in range(pf.num_row_groups):
            if limit > 0 and global_idx >= total:
                break
            tbl = pf.read_row_group(rg, columns=["image", "attribute_description"])
            imgs_col = tbl["image"].to_pylist()
            attrs_col = tbl["attribute_description"].to_pylist()
            for row_i, (img_dict, attr) in enumerate(zip(imgs_col, attrs_col)):
                if limit > 0 and global_idx >= total:
                    break
                rid = f"{shard.stem}:{rg}:{row_i}"
                global_idx += 1
                if rid in done_map or not img_dict or not img_dict.get("bytes"):
                    continue
                buf.append((rid, img_dict["bytes"], attr or {}))
                if len(buf) >= 256:
                    _flush_chunk(buf)
                    buf = []
    _flush_chunk(buf)

    rows = list(done_map.values())
    summary = _summarize(rows)
    return tracker.finish_stage(stage, summary, t0, len(rows), total) if tracker else summary


def eval_nffa_full(
    data_dir: Path,
    vlm_urls: list[str] | str,
    vlm_model: str,
    limit: int = 0,
    concurrency: int = 32,
    workers: int = 12,
    tracker: BenchTracker | None = None,
) -> dict[str, Any]:
    """Full 25,537-image 10-class NFFA-Europe parquet evaluation via dual-GPU concurrent VLM."""
    import pyarrow.parquet as pq

    shards = sorted((data_dir / "data").glob("*.parquet"))
    if not shards:
        return {"dataset": "NFFA-Europe-Full", "status": "no_shards_found"}

    label_set: set[str] = set()
    total = 0
    for s in shards:
        pf = pq.ParquetFile(s)
        total += pf.metadata.num_rows
        tbl_lbl = pf.read(columns=["label"])
        label_set.update(str(x) for x in tbl_lbl["label"].to_pylist() if x)
    labels = sorted(label_set)
    if limit > 0:
        total = min(total, limit)

    stage = "nffa_full"
    t0 = time.monotonic()
    done_map = tracker.load_ckpt(stage) if tracker else {}
    lbl_list_str = ", ".join(labels)

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(rows), 1)
        acc10 = sum(1 for r in rows if r["gt"] == r["pred"]) / n
        tp = sum(1 for r in rows if r["gt"] == "Particles" and r["pred"] == "Particles")
        fp = sum(1 for r in rows if r["gt"] != "Particles" and r["pred"] == "Particles")
        fn = sum(1 for r in rows if r["gt"] == "Particles" and r["pred"] != "Particles")
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        return {
            "dataset": "NFFA-Europe-Full",
            "model": vlm_model,
            "images_evaluated": len(rows),
            "accuracy_10class": round(acc10, 4),
            "particles_precision": round(prec, 4),
            "particles_recall": round(rec, 4),
            "particles_f1": round(f1, 4),
            "class_counts": dict(Counter(r["gt"] for r in rows)),
        }

    def _decode_one(rec: tuple[str, str, bytes]) -> dict[str, Any] | None:
        rid, lbl, raw_b = rec
        gray = _decode_img_bytes(raw_b)
        return {"id": rid, "gt": lbl, "gray": gray} if gray is not None else None

    def _flush_chunk(raw_items: list[tuple[str, str, bytes]]) -> None:
        if not raw_items:
            return
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            items_chunk = [x for x in pool.map(_decode_one, raw_items) if x is not None]
        if not items_chunk:
            return

        def _prompt(it: dict[str, Any]) -> tuple[np.ndarray, str]:
            return it["gray"], (
                f"Classify this real SEM image into ONE exact NFFA category from: [{lbl_list_str}]. "
                'Respond ONLY with JSON: {"label": "<exact_category>"}.'
            )

        outs = asyncio.run(
            _run_vlm_concurrent(
                items_chunk,
                _prompt,
                vlm_urls=vlm_urls,
                vlm_model=vlm_model,
                concurrency=concurrency,
                batch_size=len(items_chunk),
                workers=workers,
            )
        )
        ckpt_recs: list[dict[str, Any]] = []
        for o in outs:
            try:
                pred = str(extract_json_block(o["raw"]).get("label", "")).strip()
            except Exception:
                pred = o["raw"].strip()
            if pred not in labels:
                low = pred.lower()
                pred = next((c for c in labels if c.lower() in low), "unknown")
            rec = {"id": o["id"], "gt": o["gt"], "pred": pred}
            done_map[rec["id"]] = rec
            ckpt_recs.append(rec)
        if tracker:
            tracker.append_ckpt(stage, ckpt_recs)
            rows = list(done_map.values())
            tracker.update_stage(
                stage,
                done=len(rows),
                total=total,
                t_start=t0,
                partial_report=_summarize(rows),
            )

    global_idx = 0
    buf: list[tuple[str, str, bytes]] = []
    for shard in shards:
        if limit > 0 and global_idx >= total:
            break
        pf = pq.ParquetFile(shard)
        for rg in range(pf.num_row_groups):
            if limit > 0 and global_idx >= total:
                break
            tbl = pf.read_row_group(rg, columns=["image_filename", "label", "image"])
            fns = tbl["image_filename"].to_pylist()
            lbls = tbl["label"].to_pylist()
            imgs = tbl["image"].to_pylist()
            for fn, lbl, img_dict in zip(fns, lbls, imgs):
                if limit > 0 and global_idx >= total:
                    break
                rid = str(fn or f"{shard.stem}:{global_idx}")
                global_idx += 1
                if rid in done_map or not img_dict or not img_dict.get("bytes"):
                    continue
                buf.append((rid, str(lbl), img_dict["bytes"]))
                if len(buf) >= 256:
                    _flush_chunk(buf)
                    buf = []
    _flush_chunk(buf)

    rows = list(done_map.values())
    summary = _summarize(rows)
    return tracker.finish_stage(stage, summary, t0, len(rows), total) if tracker else summary
