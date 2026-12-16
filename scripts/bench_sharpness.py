"""Benchmark SEM sharpness metrics on SEMICON-SR-2X-MEMS HR/LR + live sandbox focus sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from semtwin import Client, TwinError

from sem_agent.alignment import (
    masked_autocorr_sharpness,
    masked_autocov_lag1,
    masked_normalized_variance,
    smoothed_tenengrad,
)
from sem_agent.config import EnvSecrets
from sem_agent.env_wrapper import patient_call

METRICS: dict[str, Callable[[np.ndarray], float]] = {
    "smoothed_tenengrad": lambda im: smoothed_tenengrad(im, sigma=1.2),
    "masked_norm_var": masked_normalized_variance,
    "masked_autocov_lag1": masked_autocov_lag1,
    "masked_autocorr_diff": masked_autocorr_sharpness,
}


def bench_semicon_hr_lr(data_dir: Path, limit: int = 200) -> dict[str, Any]:
    hr_dir = data_dir / "test" / "HR"
    lr_dir = data_dir / "test" / "LR"
    pairs = []
    if hr_dir.exists() and lr_dir.exists():
        for hp in sorted(hr_dir.glob("*.png"))[:limit]:
            lp = lr_dir / hp.name
            if lp.exists():
                pairs.append((hp, lp))
    if not pairs:
        return {"status": "not_found"}

    wins = {k: 0 for k in METRICS}
    ratios: dict[str, list[float]] = {k: [] for k in METRICS}
    for hp, lp in pairs:
        hr = cv2.imread(str(hp), cv2.IMREAD_GRAYSCALE)
        lr = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
        if hr is None or lr is None:
            continue
        lr_up = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
        hr_u16 = hr.astype(np.uint16) * 257
        lr_u16 = lr_up.astype(np.uint16) * 257
        for k, fn in METRICS.items():
            s_hr = fn(hr_u16)
            s_lr = fn(lr_u16)
            if s_hr > s_lr:
                wins[k] += 1
            ratios[k].append(s_hr / max(s_lr, 1e-9))

    n = max(len(pairs), 1)
    return {
        "pairs": len(pairs),
        "hr_gt_lr_rate": {k: round(wins[k] / n, 4) for k in METRICS},
        "median_ratio": {k: round(float(np.median(ratios[k])), 4) for k in METRICS},
    }


def _is_unimodal(vals: list[float]) -> bool:
    if len(vals) < 3:
        return False
    p = int(np.argmax(vals))
    if p == 0 or p == len(vals) - 1:
        return False
    left_ok = all(vals[i] <= vals[i + 1] * 1.02 for i in range(p))
    right_ok = all(vals[i] * 1.02 >= vals[i + 1] for i in range(p, len(vals) - 1))
    return left_ok and right_ok


def bench_live_focus_sweep(specimens: list[str], seed: int = 11) -> dict[str, Any]:
    sec = EnvSecrets.from_env()
    c = Client(sec.semtwin_url, sec.semtwin_key, timeout=90.0)
    results: dict[str, Any] = {}
    try:
        for idx, sp in enumerate(specimens):
            sess = patient_call(lambda: c.session(specimen=sp, seed=seed + idx))
            try:
                ro0 = patient_call(sess.readouts)
                wd = float(ro0.get("stage", {}).get("wd", 0.01))
                patient_call(
                    lambda: sess.set(
                        mag=800.0,
                        dwell=6e-7,
                        res="512x384",
                        rot=0.0,
                        srot=0.0,
                        tilt=0.0,
                        stigX=0.0,
                        stigY=0.0,
                        bsX=0.0,
                        bsY=0.0,
                        focus=wd,
                    )
                )
                for act in ("autoCB", "autoStig"):
                    try:
                        patient_call(lambda a=act: sess.act(a))
                    except TwinError:
                        pass
                focus_vals = [wd + float(df) for df in np.linspace(-6e-4, 6e-4, 7)]
                curves: dict[str, list[float]] = {k: [] for k in METRICS}
                for fv in focus_vals:
                    patient_call(lambda f=fv: sess.set(focus=f))
                    img, _ = patient_call(sess.acquire)
                    for k, fn in METRICS.items():
                        curves[k].append(round(float(fn(img)), 4))

                summary_sp: dict[str, Any] = {"wd": wd, "focus_vals": [round(x, 6) for x in focus_vals], "curves": {}}
                for k, vals in curves.items():
                    pk = int(np.argmax(vals))
                    mn, mx = min(vals), max(vals)
                    contrast_ratio = round(mx / max(mn, 1e-9), 3)
                    summary_sp["curves"][k] = {
                        "vals": vals,
                        "peak_idx": pk,
                        "peak_focus": round(focus_vals[pk], 6),
                        "unimodal": _is_unimodal(vals),
                        "peak_min_ratio": contrast_ratio,
                    }
                results[sp] = summary_sp
                print(f"[{sp}] peak_idx={ {k: summary_sp['curves'][k]['peak_idx'] for k in METRICS} } "
                      f"unimodal={ {k: summary_sp['curves'][k]['unimodal'] for k in METRICS} }", flush=True)
            finally:
                try:
                    sess.close()
                except Exception:
                    pass
    finally:
        c.close()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark SEM sharpness metrics offline and live")
    ap.add_argument("--data-dir", type=Path, default=Path("data/SEMICON-SR-2X-MEMS-v1"))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/sharpness_bench.json"))
    args = ap.parse_args()

    out: dict[str, Any] = {"semicon_hr_lr": bench_semicon_hr_lr(args.data_dir, limit=200)}
    print("SEMICON HR>LR:", json.dumps(out["semicon_hr_lr"], indent=2))
    if args.live:
        out["live_focus_sweep"] = bench_live_focus_sweep(["mems", "pic", "cpu", "optics"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Saved sharpness benchmark to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
