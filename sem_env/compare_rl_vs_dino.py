"""Lightweight training + side-by-side evaluation comparing RL (PPO) vs. zero-shot DINOv2 (AnomalyDINO)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sem_agent.alignment import MicroscopeAligner, smoothed_tenengrad  # noqa: E402
from sem_agent.env_wrapper import SEMEnvWrapper, pixel_to_stage_delta  # noqa: E402
from sem_agent.perception.anomaly_dino import AnomalyDINO  # noqa: E402
from sem_agent.task_spec import parse_task_deterministic  # noqa: E402

from .evaluator import defect_target_stage, evaluate_answer  # noqa: E402
from .gym_env import LocalTwinEnv  # noqa: E402
from .tasks import TASKS  # noqa: E402
from .train_rl import LOCATE_TASKS, TASK_IDS, encode_readouts  # noqa: E402


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _prepare_aligned_overview(
    env: LocalTwinEnv,
    aligner: MicroscopeAligner,
    task_id: str,
    seed: int,
    difficulty: str,
    overview_mag: float = 250.0,
) -> tuple[SEMEnvWrapper, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Reset ``env`` to ``(task_id, seed)`` and run deterministic Phase-0 + Auto-BC + coarse focus."""
    _, info = env.reset(seed=seed, options={"task_id": task_id, "difficulty": difficulty})
    chal = dict(info["challenge"])
    chal["specimen"] = env.current_specimen
    spec = parse_task_deterministic(chal)
    wrapper = SEMEnvWrapper(env.session, budget_actions=150, budget_time_s=600.0, timing="wall")
    aligner.align(wrapper, spec, preserve_stage=False, overview_mag=overview_mag)
    img, ro = wrapper.acquire_fast(res="512x384", dwell=5e-7)
    return wrapper, img, ro, chal


class RLSearchActorCritic(nn.Module):
    """Lightweight CNN + Readout PPO agent for closed-loop stage & magnification search."""

    def __init__(self, readout_dim: int = 14 + len(TASK_IDS), act_dim: int = 3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.ro_mlp = nn.Sequential(nn.Linear(readout_dim, 64), nn.Tanh())
        self.trunk = nn.Sequential(
            nn.Linear(64 * 4 * 4 + 64, 192),
            nn.Tanh(),
            nn.Linear(192, 128),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(128, act_dim)
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.4))
        self.critic = nn.Linear(128, 1)

    def _feat(self, img: torch.Tensor, ro: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([self.cnn(img), self.ro_mlp(ro)], dim=-1))

    def value(self, img: torch.Tensor, ro: torch.Tensor) -> torch.Tensor:
        return self.critic(self._feat(img, ro)).squeeze(-1)

    def act(
        self,
        img: torch.Tensor,
        ro: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._feat(img, ro)
        mean = torch.tanh(self.actor_mean(feat))
        std = torch.exp(self.actor_logstd.clamp(-2.5, 0.3)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(feat).squeeze(-1)
        return action, logp, ent, val


def _obs_tensors(img_u16: np.ndarray, ro: dict[str, Any], tid: str, obs_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    arr = img_u16.astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    u8 = np.clip((arr - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
    small = cv2.resize(u8, (obs_hw[1], obs_hw[0]), interpolation=cv2.INTER_AREA)

    st = ro["stage"]
    ro_vec = np.array(
        [
            float(ro.get("t", 0.0)),
            float(ro.get("mag", 250.0)),
            float(ro.get("hfw", 5e-4)),
            float(ro.get("pixel", 5e-7)),
            float(ro.get("focus", 0.01)),
            float(st.get("x", 0.0)),
            float(st.get("y", 0.0)),
            float(st.get("wd", 0.01)),
            0.0,
            0.0,
            float(ro.get("frameTime", 0.1)),
            1.0 if ro.get("touchAlarm") else 0.0,
            float(ro.get("gunTransmission", 1.0)),
            float(ro.get("probeCurrent", 1e-11)),
        ],
        dtype=np.float64,
    )
    return small, encode_readouts(ro_vec, tid)


def train_rl_search(
    tasks: tuple[str, ...],
    difficulty: str,
    total_steps: int,
    search_steps: int,
    seed: int,
    device: torch.device,
) -> tuple[RLSearchActorCritic, float]:
    """Train a lightweight PPO search/zoom policy on ``sem_env``."""
    t_start = time.monotonic()
    rng = random.Random(seed)
    obs_hw = (192, 256)
    model = RLSearchActorCritic().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=4e-4, eps=1e-5)

    env = LocalTwinEnv(task_id=tasks, difficulty=difficulty, obs_size=(384, 512), expose_metrics=True, recycle_every=120, seed=seed)
    aligner = MicroscopeAligner()

    rollout_len = min(64, total_steps)
    updates = max(1, (total_steps + rollout_len - 1) // rollout_len)
    print(f"\n[RL Training] device={device} tasks={len(tasks)} updates={updates} x {rollout_len} steps...")

    try:
        tid = rng.choice(tasks)
        wrapper, img, ro, _ = _prepare_aligned_overview(env, aligner, tid, rng.randint(1, 999999), difficulty)
        metrics = env.engine.metrics()
        tgt = defect_target_stage(metrics)
        prev_dist = float(np.hypot(ro["stage"]["x"] - tgt[0], ro["stage"]["y"] - tgt[1]))
        ep_step = 0
        ep_rets: list[float] = []
        cur_ret = 0.0

        for upd in range(1, updates + 1):
            b_img = np.zeros((rollout_len, obs_hw[0], obs_hw[1]), dtype=np.uint8)
            b_ro = np.zeros((rollout_len, 14 + len(TASK_IDS)), dtype=np.float32)
            b_act = np.zeros((rollout_len, 3), dtype=np.float32)
            b_logp = np.zeros(rollout_len, dtype=np.float32)
            b_rew = np.zeros(rollout_len, dtype=np.float32)
            b_done = np.zeros(rollout_len, dtype=np.float32)
            b_val = np.zeros(rollout_len, dtype=np.float32)

            model.eval()
            for s in range(rollout_len):
                im_s, ro_s = _obs_tensors(img, ro, tid, obs_hw)
                b_img[s] = im_s
                b_ro[s] = ro_s
                with torch.no_grad():
                    a_t, lp_t, _, v_t = model.act(
                        torch.from_numpy(im_s.astype(np.float32) / 255.0)[None, None, ...].to(device),
                        torch.from_numpy(ro_s)[None, ...].to(device),
                    )
                act_np = np.clip(a_t[0].cpu().numpy(), -1.0, 1.0)
                b_act[s] = act_np
                b_logp[s] = float(lp_t.item())
                b_val[s] = float(v_t.item())

                hfw = float(ro["hfw"])
                cur_x, cur_y = float(ro["stage"]["x"]), float(ro["stage"]["y"])
                cur_mag = float(ro["mag"])
                nx = float(np.clip(cur_x + act_np[0] * 0.45 * hfw, -600e-6, 600e-6))
                ny = float(np.clip(cur_y + act_np[1] * 0.45 * hfw, -600e-6, 600e-6))
                nmag = float(np.clip(cur_mag * (2.0 ** (0.65 * float(act_np[2]))), 150.0, 12000.0))
                wrapper.set(stageX=nx, stageY=ny, mag=nmag)
                img, ro = wrapper.acquire_fast(res="512x384", dwell=4e-7)
                metrics = env.engine.metrics()

                dist = float(np.hypot(ro["stage"]["x"] - tgt[0], ro["stage"]["y"] - tgt[1]))
                in_view = bool((metrics.get("defects") or [{}])[0].get("inView", False))
                rew = float(np.clip((prev_dist - dist) * 5e3, -1.0, 1.0)) + (0.05 if in_view else -0.02)
                prev_dist = dist

                ep_step += 1
                done = ep_step >= search_steps
                if done:
                    spec = TASKS[tid]
                    outcome = evaluate_answer(spec, {"x": ro["stage"]["x"], "y": ro["stage"]["y"]}, metrics, ro, 10.0)
                    # Reward accuracy smoothly even before focus/mag gate is perfected
                    tol_bonus = max(0.0, 1.0 - dist / (10.0 * spec.tolerance))
                    rew += (outcome.score / 1000.0) if outcome.correct else 0.5 * tol_bonus
                cur_ret += rew
                b_rew[s] = rew
                b_done[s] = 1.0 if done else 0.0

                if done:
                    ep_rets.append(cur_ret)
                    cur_ret = 0.0
                    ep_step = 0
                    tid = rng.choice(tasks)
                    wrapper, img, ro, _ = _prepare_aligned_overview(env, aligner, tid, rng.randint(1, 999999), difficulty)
                    metrics = env.engine.metrics()
                    tgt = defect_target_stage(metrics)
                    prev_dist = float(np.hypot(ro["stage"]["x"] - tgt[0], ro["stage"]["y"] - tgt[1]))

            # GAE
            im_s, ro_s = _obs_tensors(img, ro, tid, obs_hw)
            with torch.no_grad():
                next_v = float(
                    model.value(
                        torch.from_numpy(im_s.astype(np.float32) / 255.0)[None, None, ...].to(device),
                        torch.from_numpy(ro_s)[None, ...].to(device),
                    ).item()
                )
            adv = np.zeros(rollout_len, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(rollout_len)):
                nt = 1.0 - b_done[t]
                nv = next_v if t == rollout_len - 1 else b_val[t + 1]
                delta = b_rew[t] + 0.99 * nv * nt - b_val[t]
                gae = delta + 0.99 * 0.95 * nt * gae
                adv[t] = gae
            ret = adv + b_val

            model.train()
            inds = np.arange(rollout_len)
            mb_sz = min(32, rollout_len)
            for _ in range(4):
                np.random.shuffle(inds)
                for st in range(0, rollout_len, mb_sz):
                    mb = inds[st : st + mb_sz]
                    t_img = torch.from_numpy(b_img[mb].astype(np.float32) / 255.0).unsqueeze(1).to(device)
                    t_ro = torch.from_numpy(b_ro[mb]).to(device)
                    t_act = torch.from_numpy(b_act[mb]).to(device)
                    t_old_lp = torch.from_numpy(b_logp[mb]).to(device)
                    t_adv = torch.from_numpy(adv[mb]).to(device)
                    t_ret = torch.from_numpy(ret[mb]).to(device)
                    if t_adv.numel() > 1:
                        t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)

                    _, new_lp, ent, val = model.act(t_img, t_ro, action=t_act)
                    ratio = torch.exp(new_lp - t_old_lp)
                    pg = torch.max(-t_adv * ratio, -t_adv * torch.clamp(ratio, 0.8, 1.2)).mean()
                    vf = 0.5 * ((val - t_ret) ** 2).mean()
                    loss = pg + 0.5 * vf - 0.01 * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

            if upd % max(1, updates // 4) == 0 or upd == updates:
                avg_r = float(np.mean(ep_rets[-10:])) if ep_rets else float(np.mean(b_rew) * search_steps)
                print(f"  update {upd:3d}/{updates} ({upd * rollout_len} steps) mean_ep_ret={avg_r:+.3f}")
    finally:
        env.close()
    return model, time.monotonic() - t_start


def _eval_dino_episode(
    env: LocalTwinEnv,
    aligner: MicroscopeAligner,
    dino: AnomalyDINO,
    tid: str,
    ep_seed: int,
    difficulty: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    wrapper, img_ov, ro_ov, _ = _prepare_aligned_overview(env, aligner, tid, ep_seed, difficulty)
    res_ov = dino.score(img_ov)
    py, px = np.unravel_index(int(np.argmax(res_ov.heatmap)), res_ov.heatmap.shape)

    # Slew to overview DINOv2 peak, zoom to 2400x, re-center with high-mag DINOv2 peak + micro_autofocus
    dx, dy = pixel_to_stage_delta(float(px) - 512.0, float(py) - 384.0, float(ro_ov["pixel"]))
    wrapper.set(stageX=float(ro_ov["stage"]["x"]) + dx, stageY=float(ro_ov["stage"]["y"]) + dy, mag=2400.0)
    aligner.micro_autofocus(wrapper, refine_stig=False)
    img_hq, ro_hq = wrapper.acquire_hq(res="1024x768", dwell=1.0e-6)

    res_hq = dino.score(img_hq)
    hy, hx = np.unravel_index(int(np.argmax(res_hq.heatmap)), res_hq.heatmap.shape)
    dx2, dy2 = pixel_to_stage_delta(float(hx) - 512.0, float(hy) - 384.0, float(ro_hq["pixel"]))
    fx = float(ro_hq["stage"]["x"]) + dx2
    fy = float(ro_hq["stage"]["y"]) + dy2
    wrapper.set(stageX=fx, stageY=fy)
    wrapper.wait(0.05)

    metrics = env.engine.metrics()
    ro_fin = env.engine.readouts()
    wall_s = time.monotonic() - t0
    outcome = evaluate_answer(TASKS[tid], {"x": fx, "y": fy}, metrics, ro_fin, wall_s)
    return {
        "task_id": tid,
        "specimen": env.current_specimen,
        "correct": outcome.correct,
        "score": outcome.score,
        "error_um": round(outcome.error * 1e6, 2),
        "in_view": outcome.in_view,
        "big": outcome.big,
        "sharp": outcome.sharp,
        "actions": wrapper.telemetry.actions_used,
        "wall_s": round(wall_s, 2),
    }


def _eval_rl_episode(
    env: LocalTwinEnv,
    aligner: MicroscopeAligner,
    model: RLSearchActorCritic,
    device: torch.device,
    tid: str,
    ep_seed: int,
    difficulty: str,
    search_steps: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    obs_hw = (192, 256)
    wrapper, img, ro, _ = _prepare_aligned_overview(env, aligner, tid, ep_seed, difficulty)
    model.eval()
    for _ in range(search_steps):
        im_s, ro_s = _obs_tensors(img, ro, tid, obs_hw)
        with torch.no_grad():
            a_t, _, _, _ = model.act(
                torch.from_numpy(im_s.astype(np.float32) / 255.0)[None, None, ...].to(device),
                torch.from_numpy(ro_s)[None, ...].to(device),
                deterministic=True,
            )
        act_np = np.clip(a_t[0].cpu().numpy(), -1.0, 1.0)
        hfw = float(ro["hfw"])
        nx = float(np.clip(float(ro["stage"]["x"]) + act_np[0] * 0.45 * hfw, -600e-6, 600e-6))
        ny = float(np.clip(float(ro["stage"]["y"]) + act_np[1] * 0.45 * hfw, -600e-6, 600e-6))
        nmag = float(np.clip(float(ro["mag"]) * (2.0 ** (0.65 * float(act_np[2]))), 150.0, 12000.0))
        wrapper.set(stageX=nx, stageY=ny, mag=nmag)
        img, ro = wrapper.acquire_fast(res="512x384", dwell=4e-7)

    aligner.micro_autofocus(wrapper, refine_stig=False)
    wrapper.acquire_hq(res="1024x768", dwell=8e-7)
    ro_fin = env.engine.readouts()
    metrics = env.engine.metrics()
    wall_s = time.monotonic() - t0
    fx, fy = float(ro_fin["stage"]["x"]), float(ro_fin["stage"]["y"])
    outcome = evaluate_answer(TASKS[tid], {"x": fx, "y": fy}, metrics, ro_fin, wall_s)
    return {
        "task_id": tid,
        "specimen": env.current_specimen,
        "correct": outcome.correct,
        "score": outcome.score,
        "error_um": round(outcome.error * 1e6, 2),
        "in_view": outcome.in_view,
        "big": outcome.big,
        "sharp": outcome.sharp,
        "actions": wrapper.telemetry.actions_used,
        "wall_s": round(wall_s, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Compare trained RL-PPO search vs. zero-shot DINOv2 on sem_env.")
    p.add_argument("--tasks", nargs="+", default=list(LOCATE_TASKS))
    p.add_argument("--difficulty", default="medium", choices=("easy", "medium", "hard", "competition"))
    p.add_argument("--train-steps", type=int, default=512)
    p.add_argument("--search-steps", type=int, default=8)
    p.add_argument("--eval-episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-json", default="runs/rl_vs_dino_comparison.json")
    args = p.parse_args()

    tasks = tuple(args.tasks)
    device = _select_device()
    rl_model, train_s = train_rl_search(
        tasks=tasks,
        difficulty=args.difficulty,
        total_steps=args.train_steps,
        search_steps=args.search_steps,
        seed=args.seed,
        device=device,
    )

    dino = AnomalyDINO(use_dinov2=True)
    aligner = MicroscopeAligner()
    env = LocalTwinEnv(task_id=tasks, difficulty=args.difficulty, obs_size=(384, 512), expose_metrics=True, seed=args.seed)

    dino_rows: list[dict[str, Any]] = []
    rl_rows: list[dict[str, Any]] = []
    try:
        print(f"\n[Head-to-Head Evaluation] dino_backend={dino.backend_name} difficulty={args.difficulty} episodes={args.eval_episodes}")
        for ep in range(args.eval_episodes):
            for idx, tid in enumerate(tasks):
                ep_seed = args.seed + 5000 + ep * 100 + idx
                dr = _eval_dino_episode(env, aligner, dino, tid, ep_seed, args.difficulty)
                rr = _eval_rl_episode(env, aligner, rl_model, device, tid, ep_seed, args.difficulty, args.search_steps)
                dino_rows.append(dr)
                rl_rows.append(rr)
                print(
                    f"  {tid:20} | DINOv2: err={dr['error_um']:7.2f}um score={dr['score']:5.1f} inView={str(dr['in_view']):5} "
                    f"| RL-PPO: err={rr['error_um']:7.2f}um score={rr['score']:5.1f} inView={str(rr['in_view']):5}"
                )
    finally:
        env.close()

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pass_rate": round(float(np.mean([r["correct"] for r in rows])), 4),
            "mean_score": round(float(np.mean([r["score"] for r in rows])), 2),
            "median_error_um": round(float(np.median([r["error_um"] for r in rows])), 2),
            "in_view_rate": round(float(np.mean([r["in_view"] for r in rows])), 4),
            "mean_actions": round(float(np.mean([r["actions"] for r in rows])), 1),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 2),
        }

    summary = {
        "config": vars(args),
        "train_time_s": round(train_s, 2),
        "dino_backend": dino.backend_name,
        "dinov2_summary": summarize(dino_rows),
        "rl_summary": summarize(rl_rows),
        "dinov2_episodes": dino_rows,
        "rl_episodes": rl_rows,
    }
    print("\n=== Side-by-Side Summary ===")
    print("Zero-Shot DINOv2:", json.dumps(summary["dinov2_summary"]))
    print(f"RL-PPO ({args.train_steps} steps, {train_s:.1f}s):", json.dumps(summary["rl_summary"]))

    out = Path(args.save_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"Saved comparison to {out}")


if __name__ == "__main__":
    main()
