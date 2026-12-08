"""End-to-end test of the standalone `venus_insight.integrations.verl` bridge."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

from venus_insight.integrations import verl as verl_insight
from venus_insight.query.fleet import query_fleet
from venus_insight.query.metrics import metric_catalog
from venus_insight.query.rollouts import query_rollout_groups, query_rollouts
from venus_insight.query.runs import summarize_run
from venus_insight.query.timeline import timeline_for
from venus_insight.storage.catalog import RunRegistry


class _FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"tok{i}" for i in ids)


def test_verl_integration_end_to_end(tmp_path: Path):
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            project_name="verl-proj",
            experiment_name="verl-grpo-demo",
            logger=["console", "venus_insight"],
            nnodes=1,
            n_gpus_per_node=4,
            insight_dir=str(tmp_path),
        ),
        actor_rollout_ref=SimpleNamespace(
            model=SimpleNamespace(path="Qwen/Qwen2.5-0.5B-Instruct"),
            rollout=SimpleNamespace(name="vllm", tensor_model_parallel_size=1, n_gpus_per_node=4, response_length=512),
        ),
    )

    tracker = verl_insight.init_insight(
        project_name="verl-proj",
        experiment_name="verl-grpo-demo",
        config=cfg,
        live_head_interval_s=0.0,
        enable_samplers=False,
        background=False,
    )

    # 1. Server topology (vLLM)
    mgr = SimpleNamespace(
        server_addresses=["127.0.0.1:8000", "127.0.0.1:8001"],
        rollout_config=cfg.actor_rollout_ref.rollout,
    )
    verl_insight.on_llm_server_manager_ready(cfg, mgr)

    # 2. Per-request traced_generate attribution
    async def fake_generate():
        return SimpleNamespace(token_ids=[10, 11, 12], stop_reason="completed", extra_fields={"ttft": 0.03})

    out = asyncio.run(verl_insight.traced_generate(cfg, "127.0.0.1:8000", "req-42", [1, 2, 3, 4], fake_generate))
    assert out.token_ids == [10, 11, 12]

    # 3. Phases (including update_weights -> weight_sync)
    t0 = time.time() - 2.0
    verl_insight.log_phase("gen", t0, t0 + 0.8, step=0)
    verl_insight.log_phase("update_actor", t0 + 0.8, t0 + 1.4, step=0)
    verl_insight.log_phase("update_weights", t0 + 1.4, t0 + 1.6, rank=0, step=0)

    # 4. Metrics (verl native prefixes)
    tracker.log(
        data={
            "critic/score/mean": 0.75,
            "actor/ppo_kl": 0.012,
            "response_length/mean": 128.0,
            "response_length/clip_ratio": 0.05,
            "timing_s/step": 4.2,
            "val-core/gsm8k/reward/mean@1": 0.68,
        },
        step=0,
    )

    # 5. Rollout batch (verl DataProto duck type with GRPO uid groups)
    batch = SimpleNamespace(
        batch={
            "prompts": [[1, 2], [1, 2], [3, 4], [3, 4]],
            "responses": [[10, 11], [12, 13], [14, 15], [16, 17]],
            "response_mask": [[1, 1], [1, 1], [1, 1], [1, 1]],
            "token_level_scores": [[0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
            "advantages": [[0.5, 0.5], [-0.5, -0.5], [0.2, 0.2], [0.2, 0.2]],
        },
        non_tensor_batch={"uid": ["g0", "g0", "g1", "g1"]},
    )
    verl_insight.log_batch(cfg, batch, step=0, tokenizer=_FakeTokenizer())
    tracker.finish()

    reg = RunRegistry(runs_dir=tmp_path)
    handle = reg.resolve("verl-grpo-demo")

    # Verify Runs KPIs
    summary = summarize_run(handle)
    assert summary["framework"] == "verl"
    assert summary["kpis"]["reward"] == 0.75
    assert summary["kpis"]["kl"] == 0.012

    # Verify Metric Families
    cat = metric_catalog(handle)
    fam_by_name = {m["name"]: m["family"] for m in cat["metrics"]}
    assert fam_by_name["critic/score/mean"] == "rollout"
    assert fam_by_name["actor/ppo_kl"] == "train"
    assert fam_by_name["val-core/gsm8k/reward/mean@1"] == "eval"
    assert fam_by_name["timing_s/step"] == "perf"

    # Verify Rollouts & GRPO Groups
    ro = query_rollouts(handle, limit=10)
    assert ro["total"] == 4
    grps = query_rollout_groups(handle, limit=10)
    assert len(grps["groups"]) == 2

    # Verify Timeline attribution & Fleet events
    tl = timeline_for(handle).manifest()
    assert tl["attribution"]["requests"] == 1
    assert tl["attribution"]["attributed"] == 1
    fl = query_fleet(handle)
    assert len(fl["engines"]) == 2
    assert fl["engines"][0]["backend"] == "vllm"
    ev_types = [e["event_type"] for e in fl["events"]]
    assert ev_types.count("engine_started") == 2
    assert "weight_sync" in ev_types
