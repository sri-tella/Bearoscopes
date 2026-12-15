"""In-process Gymnasium environment matching ``semtwin.gym.TwinEnv`` with optional RL reward shaping."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from semtwin import TwinError, view8
from semtwin.gym import READOUTS

from .engine import ChromeEngine
from .evaluator import defect_target_stage, evaluate_answer
from .tasks import TASKS, TaskSpec, sample_task_config


class _LocalSessionAdapter:
    """Mimics ``semtwin.Session`` for code written against ``env.session``."""

    def __init__(self, env: "LocalTwinEnv"):
        self._env = env

    @property
    def challenge(self) -> dict[str, Any] | None:
        return self._env.challenge_meta

    def schema(self) -> dict[str, Any]:
        return self._env.engine.schema()

    def get(self) -> dict[str, Any]:
        return self._env.engine.get()

    def set(self, **values: Any) -> dict[str, Any]:
        self._env.actions_used += 1
        res = self._env.engine.set(**values)
        if not res.get("ok"):
            raise TwinError(422, res, code="instrument_refused")
        return res

    def act(self, name: str) -> dict[str, Any]:
        self._env.actions_used += 1
        res = self._env.engine.act(name)
        if not res.get("ok"):
            raise TwinError(422, res.get("error", "refused"), code="unknown_action")
        return {"ok": True}

    def readouts(self) -> dict[str, Any]:
        return self._env.engine.readouts()

    def state(self) -> dict[str, Any]:
        return {
            "readouts": self._env.engine.readouts(),
            "controls": self._env.engine.get(),
            "run": {
                "time_used": round(time.monotonic() - self._env._ep_start_wall, 3),
                "wall_used": round(time.monotonic() - self._env._ep_start_wall, 3),
                "sim_used": round(self._env.sim_used, 3),
                "actions_used": self._env.actions_used,
                "attempts_used": self._env.attempts_used,
                "timing": "wall",
            },
        }

    def wait(self, seconds: float) -> dict[str, Any]:
        res, _ = self._env.engine.step(float(seconds))
        self._env.sim_used += float(seconds)
        return res

    def acquire(self, margin: float = 0.05) -> tuple[np.ndarray, dict[str, Any]]:
        ro = self.readouts()
        dt = min(float(ro["frameTime"]) + margin, 60.0)
        res = self.wait(dt)
        return self._env.engine.image(), res["readouts"]

    def image(self) -> np.ndarray:
        return self._env.engine.image()

    def submit(self, **answer: Any) -> dict[str, Any]:
        return self._env.submit(**answer)

    def give_up(self) -> dict[str, Any]:
        self._env.status = "abandoned"
        return {"correct": False, "reason": "given up", "score": 0.0, "attempts_left": 0, "status": "abandoned"}

    def close(self) -> None:
        return None


class LocalTwinEnv(gym.Env):
    """High-speed in-process RL environment following the ``semtwin.gym.TwinEnv`` contract.

    Args:
        task_id: One of the 9 task IDs (or ``"random"`` / list of IDs to sample every reset).
        difficulty: ``"easy"``, ``"medium"``, ``"hard"``, or ``"competition"``.
        obs_size: ``(H, W)`` dividing ``(768, 1024)`` by an integer (default ``(384, 512)``).
        bits: ``8`` or ``16``.
        reward_shaping: Add dense shaping rewards (centering, focus sharpness, magnification) for RL.
        expose_metrics: Include ground-truth ``metrics`` in ``info`` (useful for curriculum/critics; off by default).
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        task_id: str | list[str] | tuple[str, ...] = "random",
        difficulty: str = "hard",
        obs_size: tuple[int, int] = (384, 512),
        bits: int = 8,
        focus_step: float = 50e-6,
        stig_step: float = 0.05,
        stage_step: float = 0.25,
        max_steps: int = 149,
        step_cost: float = 0.0,
        reward_shaping: bool = False,
        expose_metrics: bool = False,
        render_mode: str | None = None,
        html_path: str | None = None,
        seed: int | None = None,
        recycle_every: int = 250,
    ):
        if bits not in (8, 16):
            raise ValueError("bits must be 8 or 16")
        k = 768 // obs_size[0]
        if obs_size[0] * k != 768 or obs_size[1] * k != 1024:
            raise ValueError("obs_size must be (768, 1024) divided by an integer")

        self.task_pool: tuple[str, ...] = (
            tuple(TASKS.keys())
            if task_id == "random"
            else (task_id,) if isinstance(task_id, str) else tuple(task_id)
        )
        self.difficulty = difficulty
        self.obs_size = tuple(obs_size)
        self.bits = bits
        self.bin = k
        self.focus_step = focus_step
        self.stig_step = stig_step
        self.stage_step = stage_step
        self.max_steps = max_steps
        self.step_cost = step_cost
        self.reward_shaping = reward_shaping
        self.expose_metrics = expose_metrics
        self.render_mode = render_mode

        self._py_rng = random.Random(seed)
        self.engine = ChromeEngine(html_path=html_path, recycle_every=recycle_every)
        self.session = _LocalSessionAdapter(self)

        # Configure once to populate schema actions
        self.spec: TaskSpec
        self.challenge_meta: dict[str, Any]
        self.spec, cfg = sample_task_config(self.task_pool[0], rng=self._py_rng, difficulty=self.difficulty)
        self.current_specimen: str = cfg["specimen"]
        self.engine.configure(cfg)
        self.actions = tuple(self.engine.schema()["actions"])

        box = lambda n: spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.action_space = spaces.Dict(
            {
                "focus": box(1),
                "stig": box(2),
                "stage": box(2),
                "mag": box(1),
                "act": spaces.Discrete(len(self.actions) + 1),
                "submit": spaces.Discrete(2),
            }
        )
        hi = 255 if bits == 8 else 65535
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(0, hi, self.obs_size, np.uint8 if bits == 8 else np.uint16),
                "readouts": spaces.Box(-np.inf, np.inf, (len(READOUTS),), np.float64),
            }
        )

        self.values: dict[str, Any] = {}
        self.last: np.ndarray | None = None
        self.n = 0
        self.actions_used = 0
        self.attempts_used = 0
        self.sim_used = 0.0
        self.status = "open"
        self._ep_start_wall = time.monotonic()
        self._prev_dist: float | None = None
        self._prev_focus_err: float | None = None

    def observe(self, img: np.ndarray, ro: dict[str, Any]) -> dict[str, Any]:
        if self.bits == 8:
            im = view8(img, "auto", None, max(self.obs_size))[0]
        else:
            k, (h, w) = self.bin, self.obs_size
            im = np.rint(img.reshape(h, k, w, k).mean(axis=(1, 3))).astype(np.uint16)
        st = ro["stage"]
        flat = {
            **ro,
            "stageX": st["x"],
            "stageY": st["y"],
            "wd": st["wd"],
            "stigX": self.values.get("stigX", 0.0),
            "stigY": self.values.get("stigY", 0.0),
        }
        vec = np.array([float(flat.get(name) or 0.0) for name in READOUTS], np.float64)
        self.last = img
        return {"image": im, "readouts": vec}

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._py_rng.seed(seed)
        opts = options or {}
        chosen_task = opts.get("task_id") or self._py_rng.choice(self.task_pool)
        difficulty = opts.get("difficulty", self.difficulty)
        self.spec, cfg = sample_task_config(
            chosen_task,
            rng=self._py_rng,
            difficulty=difficulty,
            seed32=opts.get("seed32"),
            specimen=opts.get("specimen"),
            dust=opts.get("dust"),
        )
        self.challenge_meta = self.spec.to_challenge_entry(status="open", session_id="local")
        self.current_specimen = cfg["specimen"]
        self.engine.configure(cfg)
        self.actions = tuple(self.engine.schema()["actions"])
        self.values = self.engine.get()

        self.n = 0
        self.actions_used = 0
        self.attempts_used = 0
        self.sim_used = 0.0
        self.status = "open"
        self._ep_start_wall = time.monotonic()

        img, ro = self.session.acquire()
        metrics = self.engine.metrics()
        self._prev_dist = self._stage_dist(metrics)
        self._prev_focus_err = self._focus_err(ro)

        info: dict[str, Any] = {
            "session": "local",
            "challenge": self.challenge_meta,
            "readouts": ro,
        }
        if self.expose_metrics:
            info["metrics"] = metrics
        return self.observe(img, ro), info

    def _stage_dist(self, metrics: dict[str, Any]) -> float | None:
        tgt = defect_target_stage(metrics)
        if tgt is None:
            return None
        return math.hypot(self.values["stageX"] - tgt[0], self.values["stageY"] - tgt[1])

    def _focus_err(self, ro: dict[str, Any]) -> float:
        return abs(float(ro["stage"]["wd"]) - float(ro["focus"]))

    def step(self, action: dict[str, Any]):
        reward = -self.step_cost
        terminated = False
        info: dict[str, Any] = {}

        ro_now = self.engine.readouts()
        hfw = float(ro_now["hfw"])
        v = self.values
        new = {
            "stageX": v["stageX"] + float(action["stage"][0]) * self.stage_step * hfw,
            "stageY": v["stageY"] + float(action["stage"][1]) * self.stage_step * hfw,
            "mag": v["mag"] * (2.0 ** float(action["mag"][0])),
        }
        if "focus" in v:
            new["focus"] = v["focus"] + float(action["focus"][0]) * self.focus_step
        if "stigX" in v:
            new["stigX"] = v["stigX"] + float(action["stig"][0]) * self.stig_step
            new["stigY"] = v["stigY"] + float(action["stig"][1]) * self.stig_step

        self.actions_used += 1
        info["set"] = self.engine.set(**new)
        if int(action["act"]) > 0:
            self.actions_used += 1
            info["act"] = self.engine.act(self.actions[int(action["act"]) - 1])

        self.values = self.engine.get()
        img, ro = self.session.acquire()
        metrics = self.engine.metrics()

        if self.reward_shaping:
            dist = self._stage_dist(metrics)
            if dist is not None and self._prev_dist is not None:
                reward += float(np.clip((self._prev_dist - dist) * 1e4, -0.5, 0.5)) * 0.05
            self._prev_dist = dist
            ferr = self._focus_err(ro)
            if self._prev_focus_err is not None:
                reward += float(np.clip((self._prev_focus_err - ferr) * 1e3, -0.5, 0.5)) * 0.02
            self._prev_focus_err = ferr
            if ro.get("touchAlarm"):
                reward -= 0.05

        if int(action["submit"]) == 1:
            kind = self.spec.answer
            if kind == "measure":
                raise TwinError(422, "measure answers need a value: use env.unwrapped.submit(value=...)")
            ans = {"x": self.values["stageX"], "y": self.values["stageY"]}
            r = info["submit"] = self.submit(**ans)
            reward += r["score"] / 1000.0 if r["correct"] else 0.0
            terminated = r["status"] != "open"

        self.n += 1
        info["readouts"] = ro
        if self.expose_metrics:
            info["metrics"] = metrics
        truncated = self.n >= self.max_steps
        return self.observe(img, ro), reward, terminated, truncated, info

    def submit(self, **answer: Any) -> dict[str, Any]:
        self.actions_used += 1
        self.attempts_used += 1
        self.engine.step(0.05)
        metrics = self.engine.metrics()
        ro = self.engine.readouts()
        time_used = time.monotonic() - self._ep_start_wall
        outcome = evaluate_answer(self.spec, answer, metrics, ro, time_used, attempt=self.attempts_used)
        attempts_left = max(0, self.spec.attempts - self.attempts_used)
        if outcome.correct:
            self.status = "solved"
        elif attempts_left <= 0:
            self.status = "failed"
        return {
            "correct": outcome.correct,
            "reason": outcome.reason,
            "score": outcome.score,
            "attempts_left": attempts_left,
            "status": self.status,
        }

    def render(self):
        if self.render_mode != "rgb_array" or self.last is None:
            return None
        return np.repeat(view8(self.last)[0][..., None], 3, axis=2)

    def close(self) -> None:
        self.engine.close()
