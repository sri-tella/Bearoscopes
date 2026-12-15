"""End-to-end tests for all 16 Challenge 3.3 Universal SEM Metrology tasks."""

import pytest

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig
from sem_agent.sim.local_sem import LocalSEMSession, build_benchmark_suite

METROLOGY_TASKS = [t for t in build_benchmark_suite(seed=101) if t.challenge["answer"] == "measure"]


@pytest.mark.parametrize("task", METROLOGY_TASKS, ids=[t.challenge["id"] for t in METROLOGY_TASKS])
def test_metrology_task_e2e(task) -> None:
    sess = LocalSEMSession(
        specimen=task.specimen,
        seed=task.seed,
        challenge=task.challenge,
        truth=task.truth,
    )
    agent = UniversalSEMAgent(config=AgentConfig(llm_backend="rule", use_dinov2=False))
    res = agent.solve(sess, task.challenge, dry_run=False)
    true_val = float(task.truth["value"])
    pred_val = float(res.answer["value"])
    rel_err = abs(pred_val - true_val) / max(abs(true_val), 1e-18)
    tol = float(task.challenge["answer_format"]["tolerance"])

    assert res.touch_alarms == 0
    assert res.actions_used <= 120
    assert res.submission_reply["correct"] is True, (
        f"{task.challenge['id']} failed: pred={pred_val:.4e}, true={true_val:.4e}, "
        f"rel_err={rel_err:.4f} > tol={tol:.4f}, reason={res.submission_reply.get('reason')}"
    )
