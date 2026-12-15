# `sem_env` — Local SEM Digital-Twin & RL Training Suite

On-the-fly, zero-bloat local simulator and RL training environment for all 9 **SEM Defect Hunt** tasks, backed by headless Google Chrome rendering `standalone_sem.html?engine` on GPU/WebGL.

## Features
- **All 9 competition tasks** (`hunt-particle-find`, `hunt-particle-size`, `hunt-pad-crack`, `hunt-track-crack`, `hunt-track-short`, `hunt-patch-etched`, `hunt-patch-unetched`, `hunt-gap-particle`, `hunt-cone-angle`).
- **Hard randomized starts (`randomizer.py`):** Matches and optionally stresses the live server's initial misalignments (off-center stage `350–425 µm`, tilt `22–38°`, stage/scan rotation, defocus, beam shift, stigmator offset, gun/column misalignment, dust `0–0.65`, and seeded chip/lens geometries).
- **Exact API protocol (`server.py`):** Local HTTP + WebSocket server implementing `/v1/...` so unmodified `semtwin.Client`, `semtwin.Session`, and `semtwin.gym.TwinEnv` code works identically against `http://127.0.0.1:8770`.
- **Fast in-process Gym environment (`gym_env.py`):** `LocalTwinEnv` matches `semtwin.gym.TwinEnv` (`observation_space`, `action_space`, `READOUTS`) with optional dense RL reward shaping and zero HTTP overhead.
- **No large files on disk:** Frames are rendered in memory on demand (16-bit scanlines).

## Quick Start

### 1. Train / Test directly in Python with `LocalTwinEnv` (Recommended for RL)
```python
from sem_env import LocalTwinEnv

env = LocalTwinEnv(
    task_id="random",       # samples across all 9 tasks each reset(), or pick one e.g. "hunt-track-crack"
    difficulty="hard",      # "easy" | "medium" | "hard" | "competition"
    obs_size=(384, 512),    # (768, 1024) divided by an integer
    reward_shaping=True,    # dense centering + focus + touch-alarm shaping for RL
)

obs, info = env.reset(seed=42)
for _ in range(10):
    action = env.action_space.sample()
    action["submit"] = 0
    action["act"] = 0
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

### 2. Run a local `/v1/...` server for unmodified `semtwin` clients
Start the server:
```bash
python -m sem_env.server --port 8770 --difficulty hard
```
Then connect with the official `semtwin` client or `TwinEnv`:
```python
from semtwin import Client
from semtwin.gym import TwinEnv

URL = "http://127.0.0.1:8770"
client = Client(URL, "local-dev-key")
print(client.challenges())

env = TwinEnv(URL, "local-dev-key", challenge="hunt-particle-find", obs_size=(384, 512), max_steps=149)
obs, info = env.reset()
```

### 3. Train a PPO reinforcement learning agent
Train a CNN + readout-fusion PPO agent across the locate tasks (or `--task all`) with curriculum difficulty and shared-Chrome vectorized envs:
```bash
python -m sem_env.train_rl --task locate --difficulty hard --num-envs 2 --total-timesteps 20000
```
Evaluate a saved checkpoint:
```bash
python -m sem_env.train_rl --eval-only --checkpoint runs/rl_ppo/best.pt --task locate --difficulty hard
```
Or plug the trained checkpoint directly into `01_Practice.ipynb` / `02_Challenge.ipynb`:
```python
from sem_env.train_rl import RLPolicy
policy = RLPolicy("runs/rl_ppo/best.pt")
```

### 4. Verify all 9 tasks and API protocol
```bash
python -m sem_env.verify_all
```
