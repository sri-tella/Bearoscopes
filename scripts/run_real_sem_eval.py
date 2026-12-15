"""Resumable CLI runner across all 8 real public SEM benchmarks with live ETA/logging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sem_agent.benchmarks.real_sem_eval import (
    BenchTracker,
    eval_bam_nano,
    eval_carinthia_s,
    eval_emps,
    eval_long_tailed_wafer,
    eval_microscopy_bundle,
    eval_nffa_full,
    eval_semicon_sr_mems,
    eval_uniem3m,
)
from sem_agent.perception.anomaly_dino import AnomalyDINO

DEFAULT_ORDER = [
    "bam_nano",
    "emps",
    "long_tailed_wafer",
    "semicon_sr_mems",
    "microscopy_bundle",
    "carinthia_s",
    "uniem3m",
    "nffa_full",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run resumable 8-dataset real-SEM validation benchmarks")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--vlm-url", default="http://gpu011:8000/v1")
    ap.add_argument("--vlm-urls", default=None, help="Comma-separated vLLM URLs for dual-GPU dispatch")
    ap.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", type=Path, default=Path("runs/full_8dataset_report.json"))
    ap.add_argument("--status-out", type=Path, default=Path("runs/bench_status.json"))
    ap.add_argument("--log-out", type=Path, default=Path("runs/bench_8datasets.log"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("runs/checkpoints"))
    ap.add_argument("--datasets", default="all", help="Comma-separated dataset keys or 'all'")
    ap.add_argument("--limit", type=int, default=0, help="0 = full dataset sweep")
    ap.add_argument("--workers", type=int, default=12, help="Parallel CPU workers for CV/decode")
    ap.add_argument("--concurrency", type=int, default=24, help="Concurrent async VLM requests")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    vlm_urls = args.vlm_urls if args.vlm_urls else [args.vlm_url]
    selected = (
        list(DEFAULT_ORDER)
        if args.datasets.strip().lower() == "all"
        else [s.strip() for s in args.datasets.split(",") if s.strip()]
    )

    tracker = BenchTracker(
        out_path=args.out,
        status_path=args.status_out,
        log_path=args.log_out,
        ckpt_dir=args.ckpt_dir,
        resume=args.resume,
        stages=selected,
    )
    tracker.log(
        f"Starting 8-dataset suite stages={selected} limit={args.limit} "
        f"resume={args.resume} workers={args.workers} conc={args.concurrency} vlm={vlm_urls}"
    )

    dino_needed = any(
        s in selected for s in ("long_tailed_wafer", "semicon_sr_mems", "microscopy_bundle", "carinthia_s")
    )
    dino = AnomalyDINO(use_dinov2=True) if dino_needed else None
    if dino is not None:
        tracker.log(f"Loaded AnomalyDINO backend={dino.backend_name} device={dino.device}")

    runners = {
        "bam_nano": lambda: eval_bam_nano(
            args.data_root / "bam_nano", limit=args.limit, workers=args.workers, tracker=tracker
        ),
        "emps": lambda: eval_emps(
            args.data_root / "emps", limit=args.limit, workers=args.workers, tracker=tracker
        ),
        "long_tailed_wafer": lambda: eval_long_tailed_wafer(
            args.data_root / "long_tailed_wafer",
            dino,  # type: ignore[arg-type]
            vlm_urls=vlm_urls,
            vlm_model=args.vlm_model,
            limit=args.limit,
            concurrency=args.concurrency,
            workers=args.workers,
            tracker=tracker,
        ),
        "semicon_sr_mems": lambda: eval_semicon_sr_mems(
            args.data_root / "semicon_sr_mems",
            dino,  # type: ignore[arg-type]
            limit=args.limit,
            workers=args.workers,
            tracker=tracker,
        ),
        "microscopy_bundle": lambda: eval_microscopy_bundle(
            args.data_root / "microscopy_bundle",
            dino,  # type: ignore[arg-type]
            limit=args.limit,
            workers=args.workers,
            tracker=tracker,
        ),
        "carinthia_s": lambda: eval_carinthia_s(
            args.data_root / "carinthia_s",
            dino,  # type: ignore[arg-type]
            limit=args.limit,
            workers=args.workers,
            tracker=tracker,
        ),
        "uniem3m": lambda: eval_uniem3m(
            args.data_root / "hf_em3m",
            vlm_urls=vlm_urls,
            vlm_model=args.vlm_model,
            limit=args.limit,
            concurrency=args.concurrency,
            workers=args.workers,
            tracker=tracker,
        ),
        "nffa_full": lambda: eval_nffa_full(
            args.data_root / "hf_nffa",
            vlm_urls=vlm_urls,
            vlm_model=args.vlm_model,
            limit=args.limit,
            concurrency=args.concurrency,
            workers=args.workers,
            tracker=tracker,
        ),
    }

    for key in selected:
        fn = runners.get(key)
        if fn is None:
            tracker.log(f"Unknown dataset stage '{key}', skipping")
            continue
        res = fn()
        print(f"=== {key} ===\n{json.dumps(res, indent=2)}", flush=True)

    tracker.log(f"Finished stages. Report saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
