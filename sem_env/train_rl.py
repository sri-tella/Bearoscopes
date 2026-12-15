"""PPO reinforcement learning trainer & policy runner for SEM Defect Hunt (LocalTwinEnv / TwinEnv)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal

from .gym_env import LocalTwinEnv
from .tasks import TASKS

TASK_IDS: tuple[str, ...] = tuple(TASKS.keys())
LOCATE_TASKS: tuple[str, ...] = tuple(k for k, v in TASKS.items() if v.answer == "locate")
TASK_INDEX: dict[str, int] = {tid: i for i, tid in enumerate(TASK_IDS)}


@dataclass
class TrainConfig:
    task: str = "locate"  # "locate" | "all" | specific task id like "hunt-particle-find"
    difficulty: str = "medium"  # "easy" | "medium" | "hard" | "competition"
    curriculum: bool = True
    prealign: bool = True
    num_envs: int = 2
    obs_h: int = 192
    obs_w: int = 256
    max_steps: int = 64
    total_timesteps: int = 20_000
    rollout_steps: int = 64
    ppo_epochs: int = 4
    minibatch_size: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    seed: int = 42
    recycle_every: int = 150
    save_dir: str = "runs/rl_ppo"
    eval_episodes: int = 3
    checkpoint: str | None = None
    eval_only: bool = False


def resolve_task_pool(task_arg: str) -> tuple[str, ...]:
    if task_arg == "all":
        return TASK_IDS
    if task_arg == "locate":
        return LOCATE_TASKS
    if task_arg in TASKS:
        return (task_arg,)
    raise ValueError(f"Unknown --task {task_arg!r}. Use 'locate', 'all', or one of {TASK_IDS}")


def encode_readouts(ro_vec: np.ndarray, task_id: str) -> np.ndarray:
    """Scale-normalize the 14-D ``READOUTS`` vector + append a 9-D task one-hot."""
    # READOUTS order:
    # 0:t, 1:mag, 2:hfw, 3:pixel, 4:focus, 5:stageX, 6:stageY, 7:wd,
    # 8:stigX, 9:stigY, 10:frameTime, 11:touchAlarm, 12:gunTransmission, 13:probeCurrent
    mag = max(float(ro_vec[1]), 1.0)
    hfw_um = max(float(ro_vec[2]) * 1e6, 1e-3)
    pix_nm = max(float(ro_vec[3]) * 1e9, 1e-3)
    focus = float(ro_vec[4])
    stage_x_mm = float(ro_vec[5]) * 1e3
    stage_y_mm = float(ro_vec[6]) * 1e3
    wd = float(ro_vec[7])
    defocus_100um = (wd - focus) * 1e4
    wd_cm = wd * 100.0
    stig_x = float(ro_vec[8])
    stig_y = float(ro_vec[9])
    frame_t = float(ro_vec[10])
    touch = float(ro_vec[11])
    gun_t = float(ro_vec[12])
    probe_pa = max(float(ro_vec[13]) * 1e12, 1e-3)

    feats = np.array(
        [
            np.log10(mag) / 6.0,
            np.log10(hfw_um) / 4.0,
            np.log10(pix_nm) / 4.0,
            stage_x_mm,
            stage_y_mm,
            np.clip(defocus_100um, -10.0, 10.0) / 10.0,
            wd_cm,
            stig_x,
            stig_y,
            np.clip(frame_t, 0.0, 10.0) / 10.0,
            touch,
            gun_t,
            np.log10(probe_pa) / 4.0,
            float(ro_vec[0]) / 600.0,
        ],
        dtype=np.float32,
    )
    one_hot = np.zeros(len(TASK_IDS), dtype=np.float32)
    norm_id = task_id[4:] if task_id.startswith("try-hunt-") else task_id
    if norm_id in TASK_INDEX:
        one_hot[TASK_INDEX[norm_id]] = 1.0
    return np.concatenate([feats, one_hot], axis=0)


class SEMCNNActorCritic(nn.Module):
    """Dual-branch CNN (SEM frame) + MLP (normalized readouts & task) Actor-Critic."""

    def __init__(self, readout_dim: int = 14 + len(TASK_IDS), cont_dim: int = 6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.ro_mlp = nn.Sequential(
            nn.Linear(readout_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(128 * 4 * 4 + 64, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(256, cont_dim)
        self.actor_logstd = nn.Parameter(torch.full((1, cont_dim), -0.5))
        self.submit_logit = nn.Linear(256, 1)
        self.critic = nn.Linear(256, 1)

        # Orthogonal init for stable PPO starts
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.submit_logit.weight, gain=0.01)
        nn.init.constant_(self.submit_logit.bias, -2.5)  # start with low spontaneous submit rate
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward_features(self, img: torch.Tensor, ro: torch.Tensor) -> torch.Tensor:
        x_img = self.cnn(img)
        x_ro = self.ro_mlp(ro)
        return self.trunk(torch.cat([x_img, x_ro], dim=-1))

    def get_value(self, img: torch.Tensor, ro: torch.Tensor) -> torch.Tensor:
        return self.critic(self.forward_features(img, ro)).squeeze(-1)

    def get_action_and_value(
        self,
        img: torch.Tensor,
        ro: torch.Tensor,
        allow_submit: torch.Tensor,
        cont_action: torch.Tensor | None = None,
        submit_action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.forward_features(img, ro)
        mean = torch.tanh(self.actor_mean(feat))
        std = torch.exp(self.actor_logstd.clamp(-3.0, 0.5)).expand_as(mean)
        dist = Normal(mean, std)

        s_logits = self.submit_logit(feat).squeeze(-1)
        s_logits = torch.where(allow_submit, s_logits, torch.full_like(s_logits, -20.0))
        s_dist = Bernoulli(logits=s_logits)

        if cont_action is None:
            cont_action = mean if deterministic else dist.sample()
        if submit_action is None:
            if deterministic:
                submit_action = (torch.sigmoid(s_logits) > 0.5).float()
            else:
                submit_action = s_dist.sample()
        submit_action = torch.where(allow_submit, submit_action, torch.zeros_like(submit_action))

        logprob = dist.log_prob(cont_action).sum(dim=-1) + torch.where(
            allow_submit, s_dist.log_prob(submit_action), torch.zeros_like(s_logits)
        )
        entropy = dist.entropy().sum(dim=-1) + torch.where(
            allow_submit, s_dist.entropy(), torch.zeros_like(s_logits)
        )
        value = self.critic(feat).squeeze(-1)
        return cont_action, submit_action, logprob, entropy, value


def vec_to_gym_action(cont: np.ndarray, submit: int, can_submit: bool) -> dict[str, Any]:
    c = np.clip(cont, -1.0, 1.0).astype(np.float32)
    return {
        "stage": c[0:2],
        "focus": c[2:3],
        "stig": c[3:5],
        "mag": c[5:6],
        "act": 0,
        "submit": int(submit) if can_submit else 0,
    }


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _reset_with_prealign(
    env: LocalTwinEnv,
    prealign: bool,
    difficulty: str,
    seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    obs, info = env.reset(seed=seed, options={"difficulty": difficulty})
    if prealign:
        # Phase-0 reset (same as 01_Practice.ipynb Cell 15): zero tilt/rot/srot/beam-shift & set fast RL scan res
        env.engine.set(tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, res="256x192", dwell=0.5e-6)
        env.values = env.engine.get()
        img, ro = env.session.acquire()
        obs = env.observe(img, ro)
        info["readouts"] = ro
    return obs, info


def _curriculum_difficulty(progress: float, target: str, use_curriculum: bool) -> str:
    if not use_curriculum or target == "easy":
        return target
    order = ["easy", "medium", "hard", "competition"]
    idx_target = order.index(target)
    if progress < 0.25:
        return order[0]
    if progress < 0.60:
        return order[min(1, idx_target)]
    return target


class RLPolicy:
    """Drop-in policy wrapper for ``01_Practice.ipynb`` / ``02_Challenge.ipynb``: ``action = policy(obs, task)``."""

    def __init__(self, checkpoint_path: str | Path, deterministic: bool = True, device: str | None = None):
        self.device = torch.device(device) if device else _select_device()
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = SEMCNNActorCritic().to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.deterministic = deterministic

    @torch.no_grad()
    def __call__(self, obs: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
        task_id = str(task.get("id", ""))
        can_submit = task.get("answer") == "locate"
        img_t = torch.from_numpy(obs["image"].astype(np.float32) / 255.0)[None, None, ...].to(self.device)
        ro_t = torch.from_numpy(encode_readouts(obs["readouts"], task_id))[None, ...].to(self.device)
        allow_t = torch.tensor([can_submit], dtype=torch.bool, device=self.device)
        cont, sub, _, _, _ = self.model.get_action_and_value(
            img_t, ro_t, allow_t, deterministic=self.deterministic
        )
        return vec_to_gym_action(cont[0].cpu().numpy(), int(sub[0].item()), can_submit)


def evaluate_policy(
    model: SEMCNNActorCritic,
    task_pool: tuple[str, ...],
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    env = LocalTwinEnv(
        task_id=task_pool,
        difficulty=cfg.difficulty,
        obs_size=(cfg.obs_h, cfg.obs_w),
        max_steps=cfg.max_steps,
        reward_shaping=False,
        expose_metrics=True,
        recycle_every=cfg.recycle_every,
        seed=cfg.seed + 999,
    )
    model.eval()
    returns, successes, scores = [], [], []
    try:
        for ep in range(cfg.eval_episodes):
            obs, info = _reset_with_prealign(env, cfg.prealign, cfg.difficulty, seed=cfg.seed + 1000 + ep)
            ep_ret = 0.0
            solved = False
            score = 0.0
            for _ in range(cfg.max_steps):
                tid = env.spec.id
                can_submit = env.spec.answer == "locate"
                with torch.no_grad():
                    img_t = torch.from_numpy(obs["image"].astype(np.float32) / 255.0)[None, None, ...].to(device)
                    ro_t = torch.from_numpy(encode_readouts(obs["readouts"], tid))[None, ...].to(device)
                    allow_t = torch.tensor([can_submit], dtype=torch.bool, device=device)
                    cont, sub, _, _, _ = model.get_action_and_value(img_t, ro_t, allow_t, deterministic=True)
                act = vec_to_gym_action(cont[0].cpu().numpy(), int(sub[0].item()), can_submit)
                obs, rew, term, trunc, step_info = env.step(act)
                ep_ret += rew
                if "submit" in step_info:
                    solved = bool(step_info["submit"]["correct"])
                    score = float(step_info["submit"]["score"])
                if term or trunc:
                    break
            returns.append(ep_ret)
            successes.append(1.0 if solved else 0.0)
            scores.append(score)
    finally:
        env.close()
    return {
        "eval_return": float(np.mean(returns)),
        "eval_success": float(np.mean(successes)),
        "eval_score": float(np.mean(scores)),
    }


def train(cfg: TrainConfig) -> Path:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = _select_device()
    task_pool = resolve_task_pool(cfg.task)
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = SEMCNNActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    start_step = 0
    if cfg.checkpoint:
        ckpt = torch.load(cfg.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and not cfg.eval_only:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("global_step", 0))
        print(f"Loaded checkpoint {cfg.checkpoint} (global_step={start_step})")

    if cfg.eval_only:
        metrics = evaluate_policy(model, task_pool, cfg, device)
        print("EVAL:", json.dumps(metrics))
        return Path(cfg.checkpoint) if cfg.checkpoint else save_dir / "latest.pt"

    envs = [
        LocalTwinEnv(
            task_id=task_pool,
            difficulty=cfg.difficulty,
            obs_size=(cfg.obs_h, cfg.obs_w),
            max_steps=cfg.max_steps,
            step_cost=0.005,
            reward_shaping=True,
            recycle_every=cfg.recycle_every,
            seed=cfg.seed + i,
        )
        for i in range(cfg.num_envs)
    ]

    try:
        obs_list: list[dict[str, Any]] = []
        task_ids: list[str] = []
        can_submits: list[bool] = []
        for i, env in enumerate(envs):
            diff = _curriculum_difficulty(0.0, cfg.difficulty, cfg.curriculum)
            o, _ = _reset_with_prealign(env, cfg.prealign, diff)
            obs_list.append(o)
            task_ids.append(env.spec.id)
            can_submits.append(env.spec.answer == "locate")

        batch_steps = cfg.num_envs * cfg.rollout_steps
        num_updates = max(1, (cfg.total_timesteps + batch_steps - 1) // batch_steps)
        global_step = start_step
        ep_returns = [0.0] * cfg.num_envs
        completed_returns: list[float] = []
        best_eval_return = -float("inf")
        t0 = time.monotonic()

        print(
            f"Training PPO on device={device} num_envs={cfg.num_envs} tasks={len(task_pool)} "
            f"updates={num_updates} total_timesteps~={num_updates * batch_steps}"
        )

        for update in range(1, num_updates + 1):
            progress = update / max(num_updates, 1)
            cur_diff = _curriculum_difficulty(progress, cfg.difficulty, cfg.curriculum)

            # Storage on CPU/RAM using uint8 images to stay memory-lean
            b_imgs = np.zeros((cfg.rollout_steps, cfg.num_envs, cfg.obs_h, cfg.obs_w), dtype=np.uint8)
            b_ros = np.zeros((cfg.rollout_steps, cfg.num_envs, 14 + len(TASK_IDS)), dtype=np.float32)
            b_allow = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=bool)
            b_cont = np.zeros((cfg.rollout_steps, cfg.num_envs, 6), dtype=np.float32)
            b_sub = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            b_logp = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            b_rew = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            b_done = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
            b_val = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)

            model.eval()
            for step in range(cfg.rollout_steps):
                global_step += cfg.num_envs
                imgs_np = np.stack([o["image"] for o in obs_list], axis=0)
                ros_np = np.stack([encode_readouts(o["readouts"], tid) for o, tid in zip(obs_list, task_ids)], axis=0)
                allow_np = np.array(can_submits, dtype=bool)

                b_imgs[step] = imgs_np
                b_ros[step] = ros_np
                b_allow[step] = allow_np

                with torch.no_grad():
                    img_t = torch.from_numpy(imgs_np.astype(np.float32) / 255.0).unsqueeze(1).to(device)
                    ro_t = torch.from_numpy(ros_np).to(device)
                    allow_t = torch.from_numpy(allow_np).to(device)
                    cont_t, sub_t, logp_t, _, val_t = model.get_action_and_value(img_t, ro_t, allow_t)

                cont_np = cont_t.cpu().numpy()
                sub_np = sub_t.cpu().numpy()
                b_cont[step] = cont_np
                b_sub[step] = sub_np
                b_logp[step] = logp_t.cpu().numpy()
                b_val[step] = val_t.cpu().numpy()

                for i, env in enumerate(envs):
                    gym_act = vec_to_gym_action(cont_np[i], int(sub_np[i]), can_submits[i])
                    next_obs, rew, term, trunc, _ = env.step(gym_act)
                    done = term or trunc
                    b_rew[step, i] = float(rew)
                    b_done[step, i] = 1.0 if done else 0.0
                    ep_returns[i] += float(rew)

                    if done:
                        completed_returns.append(ep_returns[i])
                        ep_returns[i] = 0.0
                        next_obs, _ = _reset_with_prealign(env, cfg.prealign, cur_diff)
                        task_ids[i] = env.spec.id
                        can_submits[i] = env.spec.answer == "locate"
                    obs_list[i] = next_obs

            # Bootstrap value & compute GAE
            with torch.no_grad():
                imgs_np = np.stack([o["image"] for o in obs_list], axis=0)
                ros_np = np.stack([encode_readouts(o["readouts"], tid) for o, tid in zip(obs_list, task_ids)], axis=0)
                next_val = model.get_value(
                    torch.from_numpy(imgs_np.astype(np.float32) / 255.0).unsqueeze(1).to(device),
                    torch.from_numpy(ros_np).to(device),
                ).cpu().numpy()

            adv = np.zeros_like(b_rew)
            last_gae = np.zeros(cfg.num_envs, dtype=np.float32)
            for t in reversed(range(cfg.rollout_steps)):
                next_nonterminal = 1.0 - b_done[t]
                next_v = next_val if t == cfg.rollout_steps - 1 else b_val[t + 1]
                delta = b_rew[t] + cfg.gamma * next_v * next_nonterminal - b_val[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                adv[t] = last_gae
            ret = adv + b_val

            # Flatten rollout batch
            n_total = cfg.rollout_steps * cfg.num_envs
            f_imgs = b_imgs.reshape(n_total, cfg.obs_h, cfg.obs_w)
            f_ros = b_ros.reshape(n_total, -1)
            f_allow = b_allow.reshape(n_total)
            f_cont = b_cont.reshape(n_total, 6)
            f_sub = b_sub.reshape(n_total)
            f_logp = b_logp.reshape(n_total)
            f_adv = adv.reshape(n_total)
            f_ret = ret.reshape(n_total)
            f_val = b_val.reshape(n_total)

            model.train()
            pg_losses, vf_losses, ents = [], [], []
            inds = np.arange(n_total)
            for _ in range(cfg.ppo_epochs):
                np.random.shuffle(inds)
                for start in range(0, n_total, cfg.minibatch_size):
                    mb = inds[start : start + cfg.minibatch_size]
                    mb_img = torch.from_numpy(f_imgs[mb].astype(np.float32) / 255.0).unsqueeze(1).to(device)
                    mb_ro = torch.from_numpy(f_ros[mb]).to(device)
                    mb_allow = torch.from_numpy(f_allow[mb]).to(device)
                    mb_cont = torch.from_numpy(f_cont[mb]).to(device)
                    mb_sub = torch.from_numpy(f_sub[mb]).to(device)
                    mb_old_logp = torch.from_numpy(f_logp[mb]).to(device)
                    mb_adv = torch.from_numpy(f_adv[mb]).to(device)
                    mb_ret = torch.from_numpy(f_ret[mb]).to(device)
                    mb_old_val = torch.from_numpy(f_val[mb]).to(device)

                    if mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    _, _, new_logp, entropy, new_val = model.get_action_and_value(
                        mb_img, mb_ro, mb_allow, cont_action=mb_cont, submit_action=mb_sub
                    )
                    ratio = torch.exp(new_logp - mb_old_logp)
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - mb_ret) ** 2, (v_clipped - mb_ret) ** 2).mean()
                    ent_loss = entropy.mean()

                    loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(v_loss.item()))
                    ents.append(float(ent_loss.item()))

            mean_ret = float(np.mean(completed_returns[-20:])) if completed_returns else float(np.mean(b_rew) * cfg.max_steps)
            sps = global_step / max(time.monotonic() - t0, 1e-3)
            print(
                f"update={update:3d}/{num_updates} step={global_step:6d} diff={cur_diff:11s} "
                f"ep_ret={mean_ret:+.3f} pg={np.mean(pg_losses):.4f} vf={np.mean(vf_losses):.4f} "
                f"ent={np.mean(ents):.3f} sps={sps:.1f}"
            )

            latest_path = save_dir / "latest.pt"
            payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "config": asdict(cfg),
            }
            torch.save(payload, latest_path)
            if mean_ret > best_eval_return:
                best_eval_return = mean_ret
                torch.save(payload, save_dir / "best.pt")

        if cfg.eval_episodes > 0:
            eval_metrics = evaluate_policy(model, task_pool, cfg, device)
            print("FINAL EVAL:", json.dumps(eval_metrics))
        return save_dir / "latest.pt"
    finally:
        for env in envs:
            env.close()


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train a PPO reinforcement learning agent for SEM Defect Hunt.")
    p.add_argument("--task", default="locate", help="'locate', 'all', or specific task id (e.g. hunt-particle-find)")
    p.add_argument("--difficulty", default="medium", choices=("easy", "medium", "hard", "competition"))
    p.add_argument("--no-curriculum", action="store_true", help="Disable easy->medium->hard curriculum")
    p.add_argument("--no-prealign", action="store_true", help="Disable deterministic Phase-0 tilt/rot/bs reset")
    p.add_argument("--num-envs", type=int, default=2)
    p.add_argument("--obs-h", type=int, default=192)
    p.add_argument("--obs-w", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=64)
    p.add_argument("--total-timesteps", type=int, default=20_000)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--recycle-every", type=int, default=150)
    p.add_argument("--save-dir", default="runs/rl_ppo")
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args()
    return TrainConfig(
        task=a.task,
        difficulty=a.difficulty,
        curriculum=not a.no_curriculum,
        prealign=not a.no_prealign,
        num_envs=a.num_envs,
        obs_h=a.obs_h,
        obs_w=a.obs_w,
        max_steps=a.max_steps,
        total_timesteps=a.total_timesteps,
        rollout_steps=a.rollout_steps,
        ppo_epochs=a.ppo_epochs,
        minibatch_size=a.minibatch_size,
        lr=a.lr,
        seed=a.seed,
        recycle_every=a.recycle_every,
        save_dir=a.save_dir,
        eval_episodes=a.eval_episodes,
        checkpoint=a.checkpoint,
        eval_only=a.eval_only,
    )


if __name__ == "__main__":
    train(parse_args())
