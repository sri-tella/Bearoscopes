"""Local Apple Silicon open-source VLM (mlx-vlm) integration test."""

import numpy as np
import pytest

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig
from sem_agent.sim.local_sem import LocalSEMSession, build_benchmark_suite


def _mlx_gpu_available() -> bool:
    try:
        import mlx.core as mx
        _ = mx.zeros((1,))
        return mx.default_device().type == mx.DeviceType.gpu
    except Exception:
        return False


@pytest.mark.skipif(not _mlx_gpu_available(), reason="MLX Metal GPU unavailable in sandboxed session")
def test_mlx_vlm_e2e_single_task() -> None:
    tasks = [t for t in build_benchmark_suite(seed=101) if t.challenge["id"] == "um-mems-width"]
    t = tasks[0]
    sess = LocalSEMSession(specimen=t.specimen, seed=t.seed, challenge=t.challenge, truth=t.truth)
    agent = UniversalSEMAgent(config=AgentConfig(llm_backend="mlx", use_dinov2=False, always_verify_vlm=True))
    res = agent.solve(sess, t.challenge, dry_run=False)
    assert res.llm_calls >= 1
    assert res.submission_reply["correct"] is True
