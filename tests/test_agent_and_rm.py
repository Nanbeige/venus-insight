"""End-to-end tests for Multi-Turn Agent/Tool/Sandbox streams and independent RM Server Timeline tracking."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from venus_insight.ingest.client import InsightClient
from venus_insight.integrations import slime as slime_insight
from venus_insight.integrations import verl as verl_insight
from venus_insight.query.timeline import timeline_for
from venus_insight.schema.records import SampleTerminalRecord
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def test_agent_tool_sandbox_and_rm_end_to_end(tmp_path: Path):
    c = InsightClient(tmp_path / "agent-run", "agent-run", live_head_interval_s=0.0, background=False)
    t0 = time.time() - 5.0
    c.emit_sample_terminal(
        SampleTerminalRecord(
            record_id="ag-0",
            ts=t0 + 4.0,
            sample_id=0,
            group_id=0,
            trainer_step=0,
            prompt="Write a python script to sum 1..10",
            response="The sum is 55.",
            reward=1.0,
            response_tokens=24,
        )
    )
    with c.trace_tool_call("python_sandbox", step_kind="sandbox", sample_id=0, group_id=0, trainer_step=0, turn_index=0, arguments="{\"code\": \"print(sum(range(1,11)))\"}") as box:
        box["queue_ms"] = 14.5
        box["output"] = "55\n"
        box["step_reward"] = 0.5

    with pytest.raises(TimeoutError):
        with c.trace_tool_call("web_search", step_kind="tool", sample_id=0, group_id=0, trainer_step=0, turn_index=1, arguments="{\"q\": \"grpo\"}"):
            raise TimeoutError("sandbox timed out after 10s")

    with c.trace_reward_call(server_url="http://192.0.2.9:9000/score", sample_id=0, group_id=0) as rbox:
        rbox["detail"] = "score=1.0"

    c.close()

    reg = RunRegistry(runs_dir=tmp_path)
    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")

    # Rollouts list shows agent_step_count == 2
    ro = tc.get("/api/runs/agent-run/rollouts").json()
    assert ro["items"][0]["agent_step_count"] == 2

    # Rollout detail returns ordered multi-turn agent_steps
    det = tc.get("/api/runs/agent-run/rollouts/0").json()
    steps = det["agent_steps"]
    assert len(steps) == 2
    assert steps[0]["tool_name"] == "python_sandbox"
    assert steps[0]["status"] == "ok"
    assert steps[0]["queue_ms"] == 14.5
    assert steps[0]["step_reward"] == 0.5
    assert steps[1]["tool_name"] == "web_search"
    assert steps[1]["status"] == "timeout"

    # Dedicated agent-steps filter endpoint
    only_to = tc.get("/api/runs/agent-run/agent-steps?status=timeout").json()
    assert only_to["count"] == 1
    assert only_to["steps"][0]["tool_name"] == "web_search"

    # Fleet aggregates Tool & Sandbox Health
    fl = tc.get("/api/runs/agent-run/fleet").json()
    by_tool = {t["tool_name"]: t for t in fl["tools"]}
    assert by_tool["python_sandbox"]["calls"] == 1
    assert by_tool["python_sandbox"]["avg_queue_ms"] == 14.5
    assert by_tool["web_search"]["timeouts"] == 1
    assert by_tool["web_search"]["error_rate"] == 1.0

    # Timeline captures reward_start / reward_end on dedicated RM track
    tl = timeline_for(reg.resolve("agent-run"))
    req_tbl = tl.index.request_table()
    assert len(req_tbl["t0"]) == 1
    assert int(req_tbl["fam"][0]) == 1  # FAMILY_REWARD


def test_slime_and_verl_rm_and_tool_wrappers(tmp_path: Path):
    # Slime traced_rm + traced_tool_call
    s_args = SimpleNamespace(
        use_insight=True,
        insight_dir=str(tmp_path),
        insight_run_name="slime-rm-tool",
        insight_live_interval=0.0,
        insight_enable_samplers=False,
        rm_url="http://127.0.0.1:9100/rm",
    )
    slime_insight.init_insight(s_args, primary=True, background=False)
    sample = SimpleNamespace(index=3, group_index=1)
    async def fake_rm():
        return 0.9
    async def fake_tool():
        return "42"
    assert asyncio.run(slime_insight.traced_rm(s_args, sample, fake_rm)) == 0.9
    assert asyncio.run(slime_insight.traced_tool_call("calc", fake_tool, sample_id=3, turn_index=0, arguments="6*7")) == "42"
    slime_insight.finish_insight(s_args)

    reg = RunRegistry(runs_dir=tmp_path)
    s_handle = reg.resolve("slime-rm-tool")
    s_tbl = timeline_for(s_handle).index.request_table()
    assert len(s_tbl["t0"]) == 1 and int(s_tbl["fam"][0]) == 1

    # verl traced_tool_call + traced_reward_call
    v_cfg = SimpleNamespace(
        trainer=SimpleNamespace(project_name="p", experiment_name="verl-rm-tool", logger=["venus_insight"], nnodes=1, n_gpus_per_node=1, insight_dir=str(tmp_path)),
        actor_rollout_ref=SimpleNamespace(model=SimpleNamespace(path="Qwen"), rollout=SimpleNamespace(name="vllm", tensor_model_parallel_size=1, n_gpus_per_node=1, response_length=256)),
    )
    v_tracker = verl_insight.init_insight("p", "verl-rm-tool", config=v_cfg, live_head_interval_s=0.0, enable_samplers=False, background=False)
    agent_data = SimpleNamespace(assistant_turns=1, request_id="r1", extra_fields={"sample_index": 5}, tool_rewards=[])
    async def fake_vtool():
        return SimpleNamespace(text="ok"), 0.25, {}
    async def fake_vrm():
        return {"reward_score": 1.0}
    asyncio.run(verl_insight.traced_tool_call(v_cfg, "bash_sandbox", {"cmd": "ls"}, agent_data, fake_vtool))
    asyncio.run(verl_insight.traced_reward_call(v_cfg, "127.0.0.1:9200", None, fake_vrm))
    v_tracker.finish()

    v_handle = RunRegistry(runs_dir=tmp_path).resolve("verl-rm-tool")
    v_tbl = timeline_for(v_handle).index.request_table()
    assert len(v_tbl["t0"]) == 1 and int(v_tbl["fam"][0]) == 1
