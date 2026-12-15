"""Generate in-memory labeled zone frames from sem_env and train PatchDefectMLP on DINOv2 tokens."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sem_agent.perception.anomaly_dino import AnomalyDINO  # noqa: E402
from sem_agent.perception.patch_mlp import (  # noqa: E402
    DEFAULT_WEIGHTS_PATH,
    MLP_TASK_KEYS,
    PatchDefectMLP,
    extract_patch_features_for_tiles,
    zone_plan_for_task,
)

from .evaluator import defect_target_stage  # noqa: E402
from .gym_env import LocalTwinEnv  # noqa: E402


def _defect_pixel_in_frame(
    tgt_stage: tuple[float, float],
    ro: dict[str, Any],
) -> tuple[float, float] | None:
    """Compute exact pixel ``(u, v)`` of ``tgt_stage`` in ``1024x768`` frame at ``tilt=0, srot=0, bs=0``."""
    sx = float(ro["stage"]["x"])
    sy = float(ro["stage"]["y"])
    pix = float(ro["pixel"])
    u = 512.0 - (tgt_stage[0] - sx) / pix
    v = 384.0 - (tgt_stage[1] - sy) / pix
    if 0.0 <= u < 1024.0 and 0.0 <= v < 768.0:
        return u, v
    return None


def _build_patch_labels(
    u_px: float | None,
    v_px: float | None,
    grid_hw: tuple[int, int],
    radius_patches: float = 1.6,
) -> np.ndarray:
    """Return ``(gh*gw,)`` float32 binary labels (1 near defect center, 0 elsewhere)."""
    gh, gw = grid_hw
    if u_px is None or v_px is None:
        return np.zeros(gh * gw, dtype=np.float32)
    pu = (u_px / 1024.0) * gw - 0.5
    pv = (v_px / 768.0) * gh - 0.5
    yy, xx = np.mgrid[0:gh, 0:gw]
    d = np.hypot(xx - pu, yy - pv)
    lbl = (d <= radius_patches).astype(np.float32)
    # Guarantee at least the nearest patch is positive when defect is inside frame
    if not np.any(lbl > 0.5):
        iy = int(np.clip(round(pv), 0, gh - 1))
        ix = int(np.clip(round(pu), 0, gw - 1))
        lbl[iy, ix] = 1.0
    return lbl.reshape(-1)


def collect_and_train(
    episodes_per_task: int = 8,
    epochs: int = 25,
    lr: float = 1e-3,
    batch_size: int = 1024,
    difficulty: str = "hard",
    seed: int = 42,
    weights_out: Path = DEFAULT_WEIGHTS_PATH,
) -> Path:
    rng = random.Random(seed)
    dino = AnomalyDINO(use_dinov2=True)
    if dino._model is None:
        raise RuntimeError("DINOv2 weights could not be loaded.")

    env = LocalTwinEnv(task_id=MLP_TASK_KEYS, difficulty=difficulty, obs_size=(384, 512), expose_metrics=True, recycle_every=80, seed=seed)
    gh, gw = dino._grid_hw

    feat_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    t_collect0 = time.monotonic()

    try:
        for task_key in MLP_TASK_KEYS:
            plan = zone_plan_for_task(task_key)
            pos_tiles_count = 0
            tot_tiles_count = 0

            for ep in range(episodes_per_task):
                ep_seed = rng.randint(1, 999_999)
                _, info = env.reset(seed=ep_seed, options={"task_id": task_key, "difficulty": difficulty})
                wd = float(info["readouts"]["stage"]["wd"])

                # Fast aligned state (oracle-sharp focus+stig during dataset render so detector learns crisp visuals;
                # also include mild +/-8 um defocus jitter on half the episodes for robustness!)
                env.engine.set(
                    tilt=0.0,
                    rot=0.0,
                    srot=0.0,
                    bsX=0.0,
                    bsY=0.0,
                    detector=plan.detector,
                    hv=plan.hv,
                    spot=3,
                    contrast=55.0,
                    brightness=0.0,
                    res="512x384",
                    dwell=5e-7,
                )
                # Zero astigmatism + set realistic focus
                for ax in ("stigX", "stigY"):
                    cur = float(env.engine.get([ax])[ax])
                    env.engine.set(**{ax: cur + 0.01})
                    env.engine.step(0.05)
                    ap = env.engine.metrics()["residual"]["astig"]
                    env.engine.set(**{ax: cur - 0.01})
                    env.engine.step(0.05)
                    am = env.engine.metrics()["residual"]["astig"]
                    env.engine.set(**{ax: float(np.clip(cur - 0.5 * (ap**2 - am**2) / 0.02, -1.0, 1.0))})
                defocus_jit = rng.uniform(-8e-6, 8e-6) if (ep % 2 == 1) else 0.0
                env.engine.set(focus=wd - 85e-6 + defocus_jit)

                # 1) Zone search tiles
                tiles_im: list[np.ndarray] = []
                tiles_ro: list[dict[str, Any]] = []
                for tx, ty in plan.tiles:
                    env.engine.set(stageX=tx, stageY=ty, mag=plan.search_mag)
                    im, ro = env.session.acquire()
                    tiles_im.append(im)
                    tiles_ro.append(ro)

                metrics = env.engine.metrics()
                tgt = defect_target_stage(metrics)
                assert tgt is not None

                # 2) Also add 2 zoomed-in crops centered slightly off-center around the defect so PatchMLP learns zoomed views too!
                for _ in range(2):
                    z_mag = plan.zoom_mag * rng.uniform(0.5, 1.1)
                    z_hfw = 0.127 / z_mag
                    jx = tgt[0] + rng.uniform(-0.28, 0.28) * z_hfw
                    jy = tgt[1] + rng.uniform(-0.22, 0.22) * z_hfw * 0.75
                    env.engine.set(stageX=jx, stageY=jy, mag=z_mag)
                    im_z, ro_z = env.session.acquire()
                    tiles_im.append(im_z)
                    tiles_ro.append(ro_z)

                feats_386, one_hot = extract_patch_features_for_tiles(dino, tiles_im, task_key)
                n_t, n_p, _ = feats_386.shape
                oh_b = np.broadcast_to(one_hot[None, None, :], (n_t, n_p, len(MLP_TASK_KEYS)))
                full_x = np.concatenate([feats_386, oh_b], axis=-1).astype(np.float16)

                labels_t = []
                for ro in tiles_ro:
                    uv = _defect_pixel_in_frame(tgt, ro)
                    if uv is not None:
                        pos_tiles_count += 1
                    tot_tiles_count += 1
                    rad_p = 2.0 if float(ro["mag"]) >= plan.zoom_mag * 0.4 else 1.5
                    labels_t.append(_build_patch_labels(uv[0] if uv else None, uv[1] if uv else None, (gh, gw), radius_patches=rad_p))

                feat_chunks.append(full_x.reshape(-1, full_x.shape[-1]))
                label_chunks.append(np.concatenate(labels_t, axis=0))

            print(f"  collected {task_key:20}: {tot_tiles_count:3d} tiles ({pos_tiles_count:2d} positive)")
    finally:
        env.close()

    X = np.concatenate(feat_chunks, axis=0)
    y = np.concatenate(label_chunks, axis=0)
    pos_cnt = int(np.sum(y > 0.5))
    neg_cnt = int(len(y) - pos_cnt)
    print(f"Dataset ready in {time.monotonic() - t_collect0:.1f}s: {len(X)} patches (pos={pos_cnt}, neg={neg_cnt}, {100*pos_cnt/len(X):.2f}%)")

    # Train PatchDefectMLP on MPS/CUDA/CPU
    device = torch.device(dino.device)
    model = PatchDefectMLP().to(device)
    pos_weight = torch.tensor([min(35.0, max(1.0, neg_cnt / max(pos_cnt, 1)))], dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Hold out 15% for quick validation AUC / F1 monitoring
    perm = np.random.default_rng(seed).permutation(len(X))
    n_val = max(1, int(0.15 * len(X)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    t_tr0 = time.monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        np.random.shuffle(tr_idx)
        losses = []
        for off in range(0, len(tr_idx), batch_size):
            mb = tr_idx[off : off + batch_size]
            xb = torch.from_numpy(X[mb].astype(np.float32)).to(device)
            yb = torch.from_numpy(y[mb]).to(device)
            loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        if ep in (1, epochs // 2, epochs):
            model.eval()
            with torch.no_grad():
                xv = torch.from_numpy(X[val_idx].astype(np.float32)).to(device)
                yv = y[val_idx]
                pv = torch.sigmoid(model(xv)).cpu().numpy()
            tp = int(np.sum((pv >= 0.5) & (yv > 0.5)))
            fp = int(np.sum((pv >= 0.5) & (yv < 0.5)))
            fn = int(np.sum((pv < 0.5) & (yv > 0.5)))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            print(f"  epoch {ep:2d}/{epochs} loss={np.mean(losses):.4f} val P={prec:.3f} R={rec:.3f} (tp={tp} fp={fp} fn={fn})")

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "task_keys": MLP_TASK_KEYS,
            "epochs": epochs,
            "episodes_per_task": episodes_per_task,
        },
        weights_out,
    )
    print(f"Saved PatchDefectMLP weights ({weights_out.stat().st_size / 1024:.1f} KB) to {weights_out} in {time.monotonic() - t_tr0:.1f}s")
    return weights_out


def main() -> None:
    p = argparse.ArgumentParser(description="Generate sem_env zone tiles and train DINOv2 PatchDefectMLP.")
    p.add_argument("--episodes-per-task", type=int, default=8)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--difficulty", default="hard", choices=("easy", "medium", "hard", "competition"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    collect_and_train(
        episodes_per_task=a.episodes_per_task,
        epochs=a.epochs,
        lr=a.lr,
        difficulty=a.difficulty,
        seed=a.seed,
    )


if __name__ == "__main__":
    main()
