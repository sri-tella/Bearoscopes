"""Offline unit tests for MCP server, Claude tool_use agent, VLM verification, and archive script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sem_agent.agent import UniversalSEMAgent
from sem_agent.config import AgentConfig
from sem_agent.llm.base import build_verify_prompt
from sem_agent.llm.claude_tool_agent import ClaudeToolSEMAgent
from sem_agent.mcp_server import handle_jsonrpc_request
from sem_agent.sim.local_sem import LocalSEMSession, build_benchmark_suite
from sem_agent.task_spec import TaskKind, TaskSpec


def test_build_verify_prompt_branches_on_measure_vs_locate() -> None:
    spec_m = TaskSpec(
        challenge_id="um-mems-width",
        track="metrology",
        answer_type="measure",
        specimen="soimems",
        task_kind=TaskKind.MEMS_ELECTRODE_WIDTH,
        target_hint="moving comb electrode finger width",
    )
    prompt_m = build_verify_prompt(spec_m, {"value": 3.4e-6})
    assert "metrology" in prompt_m.lower()
    assert "defect is actually visible" not in prompt_m.lower()

    spec_l = TaskSpec(
        challenge_id="hunt-broken-wire",
        track="defect_hunt",
        answer_type="locate",
        specimen="asic",
        task_kind=TaskKind.DEFECT_BROKEN_CONNECTION,
        target_hint="broken interconnect track",
    )
    prompt_l = build_verify_prompt(spec_l, {"x": 0.0, "y": 0.0})
    assert "actually visible" in prompt_l.lower()


def test_should_vlm_verify_respects_always_verify_flag() -> None:
    agent_default = UniversalSEMAgent(config=AgentConfig(llm_backend="minimax", always_verify_vlm=False))
    assert agent_default._should_vlm_verify(True, 0.99, n_cands=1) is False

    agent_always = UniversalSEMAgent(config=AgentConfig(llm_backend="minimax", always_verify_vlm=True))
    assert agent_always._should_vlm_verify(True, 0.99, n_cands=1) is True

    agent_rule = UniversalSEMAgent(config=AgentConfig(llm_backend="rule", always_verify_vlm=True))
    assert agent_rule._should_vlm_verify(True, 0.50, n_cands=1) is False


def test_mcp_server_protocol_and_tools() -> None:
    init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "bearoscopes-sem-agent"

    assert handle_jsonrpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"sem_list_tasks", "sem_compile_brief", "sem_run_offline_task", "sem_check_safety_bounds"} <= names

    tasks_resp = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "sem_list_tasks", "arguments": {"seed": 101}},
    })
    tasks_data = json.loads(tasks_resp["result"]["content"][0]["text"])
    assert tasks_data["count"] == 20

    safety_resp = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "sem_check_safety_bounds", "arguments": {"wd": 0.002, "wd_min": 0.004}},
    })
    safety_data = json.loads(safety_resp["result"]["content"][0]["text"])
    assert safety_data["safe"] is False
    assert safety_data["clamped"]["wd"] >= 0.0045

    run_resp = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {"name": "sem_run_offline_task", "arguments": {"challenge_id": "um-mems-width", "seed": 101}},
    })
    run_data = json.loads(run_resp["result"]["content"][0]["text"])
    assert run_data["correct"] is True
    assert run_data["touch_alarms"] == 0


def test_claude_tool_agent_mocked_closed_loop() -> None:
    task = build_benchmark_suite(seed=101)[0]  # um-mems-width
    sess = LocalSEMSession(specimen=task.specimen, seed=task.seed, challenge=task.challenge, truth=task.truth)

    class _FakeMessages:
        def __init__(self) -> None:
            self.step = 0

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.step += 1
            if self.step == 1:
                blocks = [SimpleNamespace(type="tool_use", id="t1", name="inspect_task_and_schema", input={})]
            elif self.step == 2:
                blocks = [SimpleNamespace(type="tool_use", id="t2", name="align_microscope", input={"overview_mag": 300})]
            elif self.step == 3:
                blocks = [SimpleNamespace(
                    type="tool_use",
                    id="t3",
                    name="acquire_micrograph",
                    input={"mag": 3200, "res": "1024x768", "refocus": True},
                )]
            elif self.step == 4:
                blocks = [SimpleNamespace(type="tool_use", id="t4", name="run_perception", input={"mode": "metrology"})]
            elif self.step == 5:
                # Extract measured value from last user tool_result message
                msgs = kwargs["messages"]  # type: ignore[index]
                last_content = msgs[-1]["content"]  # type: ignore[index]
                perc_json = json.loads(last_content[0]["content"][0]["text"])
                blocks = [SimpleNamespace(
                    type="tool_use",
                    id="t5",
                    name="submit_answer",
                    input={"value": perc_json["value"]},
                )]
            else:
                blocks = [SimpleNamespace(type="text", text="Verified and submitted.")]
            return SimpleNamespace(
                content=blocks,
                usage=SimpleNamespace(input_tokens=100, output_tokens=50),
            )

    fake_client = SimpleNamespace(messages=_FakeMessages())
    agent = ClaudeToolSEMAgent(config=AgentConfig(llm_backend="claude"), client=fake_client)
    res = agent.solve(sess, task.challenge, truth=task.truth)
    assert res.correct is True
    assert res.touch_alarms == 0
    assert res.tool_calls == 5


def test_evaluate_archives_empty_dir_exits_cleanly(tmp_path: Path, capsys: object) -> None:
    mod_path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate_archives.py"
    spec = importlib.util.spec_from_file_location("evaluate_archives", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(runs_dir=tmp_path)
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "No scored 16-bit archives found" in out
