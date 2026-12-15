"""Live remote unscored sandbox smoke test (gracefully skips on 503 busy)."""

import time
import pytest
from semtwin import Client, TwinError

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig, EnvSecrets


def test_remote_sandbox_dry_run() -> None:
    sec = EnvSecrets.from_env()
    if not sec.semtwin_url or not sec.semtwin_key:
        pytest.skip("SEMTWIN_URL / SEMTWIN_KEY not configured")
    try:
        Client.info(sec.semtwin_url)
    except Exception as exc:
        pytest.skip(f"Remote server unreachable in current network/sandbox: {exc}")

    c = Client(sec.semtwin_url, sec.semtwin_key)
    sess = None
    try:
        for _ in range(3):
            try:
                sess = c.session(specimen="mems", seed=7)
                break
            except TwinError as e:
                if e.status in (429, 503):
                    time.sleep(min(float(e.retry_after or 5.0), 10.0))
                else:
                    raise
        if sess is None:
            pytest.skip("Remote sandbox returned 503 busy after retries")

        dummy = {
            "id": "live-sandbox-mems",
            "brief": "Measure the width of one electrode finger on the MEMS comb.",
            "specimen": "soimems",
            "answer": "measure",
            "answer_format": {"type": "measure", "tolerance": 0.05, "tolerance_unit": "relative"},
            "budget": {"time": 300.0, "actions": 120, "attempts": 1},
            "timing": "wall",
        }
        agent = UniversalSEMAgent(config=AgentConfig(llm_backend="rule", use_dinov2=False), secrets=sec)
        res = agent.solve(sess, dummy, dry_run=True)
        assert res.touch_alarms == 0
        assert res.answer["value"] > 0.0
    finally:
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass
        c.close()
