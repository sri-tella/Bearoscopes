"""Benchmark Abani's UniversalSEMAgent across all 9 Defect Hunt tasks on the real WebGL engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure src/sem_agent is importable even without editable install
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sem_agent.agent import UniversalSEMAgent  # noqa: E402
from sem_agent.config import AgentConfig  # noqa: E402

from .evaluator import defect_target_stage, evaluate_answer  # noqa: E402
from .gym_env import LocalTwinEnv  # noqa: E402
from .tasks import TASKS  # noqa: E402


def run_benchmark(
    tasks: tuple[str, ...],
    difficulty: str = "hard",
    episodes: int = 1,
    llm_backend: str = "rule",
    use_dinov2: bool = False,
    seed: int = 42,
    save_json: str | None = "runs/sem_agent_webgl_bench.json",
) -> list[dict[str, Any]]:
    cfg = AgentConfig(
        llm_backend=llm_backend,  # type: ignore[arg-type]
        use_dinov2=use_dinov2,
        save_telemetry_dir=Path("runs"),
        random_seed=seed,
    )
    agent = UniversalSEMAgent(config=cfg)
    env = LocalTwinEnv(
        task_id=tasks,
        difficulty=difficulty,
        obs_size=(384, 512),
        expose_metrics=True,
        recycle_every=50,
        seed=seed,
    )

    results: list[dict[str, Any]] = []
    try:
        for ep in range(episodes):
            print(f"\n=== Episode {ep + 1}/{episodes} (difficulty={difficulty}, llm={llm_backend}, dino={use_dinov2}) ===")
            for idx, tid in enumerate(tasks):
                ep_seed = seed + ep * 100 + idx
                _, info = env.reset(seed=ep_seed, options={"task_id": tid})
                challenge_desc = dict(info["challenge"])
                challenge_desc["specimen"] = env.current_specimen if challenge_desc.get("specimen") == "varies" else challenge_desc.get("specimen")

                t0 = time.monotonic()
                err_msg = ""
                try:
                    res = agent.solve(env.session, challenge_desc, dry_run=False)
                    sub = res.submission_reply
                    answer = res.answer
                    actions_used = res.actions_used
                    frames = res.frames_acquired
                    alarms = res.touch_alarms
                except Exception as exc:
                    err_msg = repr(exc)
                    sub = {"correct": False, "score": 0.0, "reason": f"exception: {exc}"}
                    answer = {}
                    actions_used = env.actions_used
                    frames = 0
                    alarms = 0

                wall_s = time.monotonic() - t0
                metrics = env.engine.metrics()
                ro = env.engine.readouts()
                spec = TASKS[tid]
                outcome = evaluate_answer(spec, answer, metrics, ro, wall_s) if answer else None

                err_str = ""
                if outcome is not None:
                    if spec.answer == "locate":
                        err_str = f"{outcome.error * 1e6:.2f}um (inView={outcome.in_view} big={outcome.big} sharp={outcome.sharp})"
                    else:
                        err_str = f"{outcome.error * 100:.2f}% (gt={metrics['truth'].get(spec.truth_key, 0):.3e})"

                row = {
                    "episode": ep + 1,
                    "task_id": tid,
                    "specimen": env.current_specimen,
                    "correct": bool(sub.get("correct", False)),
                    "score": float(sub.get("score", 0.0)),
                    "reason": str(sub.get("reason", "")),
                    "actions_used": int(actions_used),
                    "frames": int(frames),
                    "wall_s": round(wall_s, 2),
                    "alarms": int(alarms),
                    "answer": answer,
                    "error_detail": err_str,
                    "exception": err_msg,
                }
                results.append(row)
                status = "PASS" if row["correct"] else "FAIL"
                print(
                    f"  [{status}] {tid:22} ({env.current_specimen:8}) "
                    f"score={row['score']:6.1f} act={row['actions_used']:3d} "
                    f"t={row['wall_s']:5.1f}s reason={row['reason']} | {err_str}"
                )
    finally:
        env.close()

    # Summary per task
    print("\n=== Summary ===")
    total_best = 0.0
    passed = 0
    for tid in tasks:
        t_rows = [r for r in results if r["task_id"] == tid]
        best = max(r["score"] for r in t_rows)
        win_rate = sum(1 for r in t_rows if r["correct"]) / max(len(t_rows), 1)
        total_best += best
        if win_rate > 0:
            passed += 1
        print(f"  {tid:22} pass_rate={win_rate*100:5.1f}%  best_score={best:6.1f}")
    print(f"Tasks solved (>=1 ep): {passed}/{len(tasks)} | Total score: {total_best:.1f} / {1000 * len(tasks)}")

    if save_json:
        out_path = Path(save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved detailed results to {out_path}")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark UniversalSEMAgent against local WebGL sem_env.")
    p.add_argument("--tasks", nargs="+", default=list(TASKS.keys()), help="Task IDs to evaluate")
    p.add_argument("--difficulty", default="hard", choices=("easy", "medium", "hard", "competition"))
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--llm", default="rule", choices=("rule", "mlx", "kodiak", "claude"))
    p.add_argument("--use-dino", action="store_true", help="Enable DINOv2 patch anomaly detector")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-json", default="runs/sem_agent_webgl_bench.json")
    a = p.parse_args()
    run_benchmark(
        tasks=tuple(a.tasks),
        difficulty=a.difficulty,
        episodes=a.episodes,
        llm_backend=a.llm,
        use_dinov2=a.use_dino,
        seed=a.seed,
        save_json=a.save_json,
    )


if __name__ == "__main__":
    main()
