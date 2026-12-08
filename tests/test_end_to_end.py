"""End-to-end tests: Parquet storage, live head, FastAPI endpoints, Timeline binary frames, Slime/vLLM/Venus."""

from __future__ import annotations

import struct
import time
from pathlib import Path

from fastapi.testclient import TestClient

from venus_insight.ingest.samplers.vllm import parse_vllm_prometheus
from venus_insight.integrations.slime import SlimeInsightAdapter
from venus_insight.integrations.vllm import VLLMInsightObserver
from venus_insight.schema.records import CustomFact
from venus_insight.schema.registry import MetricFamilySpec
from venus_insight.server.app import create_app
from venus_insight.server.ui_state import UIStateStore
from venus_insight.storage.catalog import RunRegistry


def _decode_frame(buf: bytes):
    import json

    n = struct.unpack_from("<I", buf, 0)[0]
    head = json.loads(buf[4 : 4 + n].decode("utf-8"))
    return head


def test_slime_adapter_and_full_api(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    run_path = runs_dir / "grpo-test"
    adapter = SlimeInsightAdapter(run_path, "grpo-test", enable_samplers=False, background=False)

    t0 = time.time() - 30.0
    adapter.log_topology(
        engines=[{"addr": "http://192.0.2.1:15000", "worker_type": "regular", "engine_rank": 0, "gpus": [["node0", 0]]}]
    )
    adapter.log_metrics({"rollout/raw_reward": 0.42, "rollout/response_len/mean": 180.0, "rollout/step": 0}, step_key="rollout/step")
    adapter.log_metrics({"train/ppo_kl": 0.012, "train/grad_norm": 1.15, "train/step": 0}, step_key="train/step")
    adapter.log_phase("actor_train", t0 + 5.0, t0 + 12.0, role="actor", rank=0, gpus=[0], step=0)
    adapter.log_trace("gen_start", ts=t0 + 1.0, sample_index=0, group_index=0, operation_id="op-0", server_url="http://192.0.2.1:15000", weight_version="v0")
    adapter.log_trace("gen_end", ts=t0 + 3.5, sample_index=0, group_index=0, operation_id="op-0", server_url="http://192.0.2.1:15000", weight_version="v0", ttft=0.2, prompt_tokens=64, completion_tokens=128)
    adapter.log_rollout_samples(
        [
            {"index": 0, "group_index": 0, "prompt": "2+2=?", "response": "4", "reward": 1.0, "status": "completed", "response_length": 128, "tokens": list(range(192))},
            {"index": 1, "group_index": 0, "prompt": "2+2=?", "response": "5", "reward": 0.0, "status": "truncated", "response_length": 512, "tokens": list(range(576))},
        ],
        rollout_id=0,
        trainer_step=0,
    )
    adapter.log_advantages(step=0, sample_ids=[0, 1], advantages=[[0.5, 0.4], [-0.5, -0.4]], dp_rank=0, cp_rank=0, cp_size=1)
    adapter.log_engine_event("engine_fault", resource_id="http://192.0.2.1:15000", gpus=[0], detail="simulated OOM")
    adapter.close()

    reg = RunRegistry(runs_dir=runs_dir)
    app = create_app(reg, ui_state=UIStateStore(tmp_path / "ui.sqlite3"), prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")

    assert tc.get("/api/health").json()["ok"] is True
    runs = tc.get("/api/runs").json()["runs"]
    assert len(runs) == 1 and runs[0]["run_id"] == "grpo-test"
    assert runs[0]["sample_count"] == 2

    # UI state patch persists
    r_patch = tc.patch("/api/runs/grpo-test/meta", json={"display_name": "GRPO Clean", "pinned": True, "color": "#0284c7", "notes": "verified"})
    assert r_patch.status_code == 200
    assert tc.get("/api/runs/grpo-test").json()["display_name"] == "GRPO Clean"

    # Metrics catalog & series & compare
    cat = tc.get("/api/runs/grpo-test/metrics/catalog").json()
    names = [m["name"] for m in cat["metrics"]]
    assert "rollout/raw_reward" in names and "train/ppo_kl" in names
    ser = tc.get("/api/runs/grpo-test/metrics/series?names=rollout/raw_reward,train/ppo_kl").json()
    assert ser["series"]["rollout/raw_reward"]["values"] == [0.42]
    cmp = tc.post("/api/metrics/compare", json={"run_ids": ["grpo-test"], "metrics": ["rollout/raw_reward"]}).json()
    assert cmp["runs"]["grpo-test"]["rollout/raw_reward"]["values"] == [0.42]

    # Rollouts, groups, and detail with aggregated advantages
    ro = tc.get("/api/runs/grpo-test/rollouts").json()
    assert ro["total"] == 2
    grps = tc.get("/api/runs/grpo-test/rollouts/groups").json()["groups"]
    assert len(grps) == 1 and grps[0]["zero_std"] is False
    det = tc.get("/api/runs/grpo-test/rollouts/0").json()
    assert det["advantage_summary"]["masked_count"] == 2
    assert len(det["siblings"]) == 2

    # Fleet & Timeline (clean /timeline/*, zero v2!)
    fleet = tc.get("/api/runs/grpo-test/fleet").json()
    assert len(fleet["engines"]) == 1 and len(fleet["events"]) == 1
    manifest = tc.get("/api/runs/grpo-test/timeline/manifest").json()
    assert len(manifest["lanes"]) >= 1
    assert len(manifest["steps"]) >= 1
    lanes_bin = tc.get("/api/runs/grpo-test/timeline/lanes?buckets=100")
    assert lanes_bin.status_code == 200
    head = _decode_frame(lanes_bin.content)
    assert "arrays" in head


def test_vllm_integration_and_prometheus_parser(tmp_path: Path):
    prom_text = """
# HELP vllm:num_requests_running Number of requests currently running on GPU.
vllm:num_requests_running{model_name="Qwen3-8B"} 14
vllm:num_requests_waiting{model_name="Qwen3-8B"} 3
vllm:gpu_cache_usage_perc{model_name="Qwen3-8B"} 0.68
vllm:prompt_tokens_total{model_name="Qwen3-8B"} 124800
vllm:generation_tokens_total{model_name="Qwen3-8B"} 48920
"""
    parsed = parse_vllm_prometheus(prom_text, "http://127.0.0.1:8000")
    assert len(parsed) == 5
    assert any(s.metric == "vllm:gpu_cache_usage_perc" and s.value == 0.68 for s in parsed)

    obs = VLLMInsightObserver(
        tmp_path / "vllm-run",
        "vllm-run",
        endpoints=["http://127.0.0.1:8000"],
        enable_system_samplers=False,
        background=False,
    )
    for s in parsed:
        obs.client.emit_engine_sample(s)
    with obs.trace_request(endpoint="http://127.0.0.1:8000", sample_id=0, group_id=0) as m:
        m.update({"ttft": 0.05, "prompt_tokens": 100, "completion_tokens": 40})
    obs.record_completion(sample_id=0, prompt="hi", response="hello", endpoint="http://127.0.0.1:8000", reward=1.0)
    obs.close()

    reg = RunRegistry(runs={"vllm-run": tmp_path / "vllm-run"})
    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")
    fleet = tc.get("/api/runs/vllm-run/fleet").json()
    assert fleet["engines"][0]["backend"] == "vllm"
    assert "vllm:gpu_cache_usage_perc" in fleet["engines"][0]["metrics"]


def test_custom_metric_family_and_fact_extension(tmp_path: Path):
    ext = SlimeInsightAdapter(tmp_path / "venus-opd", "venus-opd", enable_samplers=False, background=False)
    ext.client.register_metric_family(
        MetricFamilySpec(
            id="opd",
            label="On-Policy Distillation",
            patterns=(r"^opd/", r"^rollout/opd"),
            priority=10,
        )
    )
    ext.client.register_metric_family(
        MetricFamilySpec(
            id="tim",
            label="Off-Policy / TIM",
            patterns=(r"mismatch",),
            priority=12,
        )
    )
    ext.log_metrics({"rollout/opd_reverse_kl": 0.031, "rollout/mismatch_kl": 0.008}, step=1, step_key="rollout/step")
    ext.client.emit_custom_fact(
        CustomFact(
            record_id="opd_teacher:1:0",
            ts=time.time(),
            fact_type="opd_teacher",
            sample_id=0,
            trainer_step=1,
            producer_stage="venus_opd",
            payload={
                "reverse_kl_mean": 0.031,
                "teacher_log_probs": [-0.2, -0.3],
                "teacher_token_positions": [10, 11],
            },
        )
    )
    ext.close()

    reg = RunRegistry(runs={"venus-opd": tmp_path / "venus-opd"})
    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")
    cat = tc.get("/api/runs/venus-opd/metrics/catalog").json()
    fam_map = {m["name"]: m["family"] for m in cat["metrics"]}
    assert fam_map["rollout/opd_reverse_kl"] == "opd"
    assert fam_map["rollout/mismatch_kl"] == "tim"
    det = tc.get("/api/runs/venus-opd/rollouts/0").json()
    assert det["custom_facts"][0]["fact_type"] == "opd_teacher"
