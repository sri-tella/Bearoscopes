"""End-to-end tests for Challenge 3.2 Defect Hunt tasks (particle, crack, broken trace, fab)."""

import math
import pytest

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig
from sem_agent.sim.local_sem import LocalSEMSession, build_benchmark_suite

DEFECT_TASKS = [t for t in build_benchmark_suite(seed=101) if t.challenge["answer"] == "locate"]


@pytest.mark.parametrize("task", DEFECT_TASKS, ids=[t.challenge["id"] for t in DEFECT_TASKS])
def test_defect_hunt_task_e2e(task) -> None:
    sess = LocalSEMSession(
        specimen=task.specimen,
        seed=task.seed,
        challenge=task.challenge,
        truth=task.truth,
    )
    agent = UniversalSEMAgent(config=AgentConfig(llm_backend="rule", use_dinov2=False))
    res = agent.solve(sess, task.challenge, dry_run=False)
    dist = math.hypot(float(res.answer["x"]) - float(task.truth["x"]), float(res.answer["y"]) - float(task.truth["y"]))

    assert res.touch_alarms == 0
    assert res.actions_used <= 120
    assert res.submission_reply["correct"] is True, (
        f"{task.challenge['id']} failed: dist={dist:.2e} m, reason={res.submission_reply.get('reason')}"
    )
