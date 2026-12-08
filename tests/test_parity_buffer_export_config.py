"""End-to-end tests for:
1. Full training launch config & env capture (raw, unfiltered) + /api/runs/{id}/config
2. Log-Prob Parity + MoE R3 Routing Replay diagnostics + /api/runs/{id}/diagnostics
3. Data Buffer / Dynamic Sampling filter funnel & staleness + /api/runs/{id}/diagnostics
4. Slime `--save-debug-rollout-data` exporter (.pt & .json) via API, CLI, and Python API
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from venus_insight.exporters.slime_debug import (
    export_slime_debug_rollout_data,
)
from venus_insight.ingest.client import InsightClient
from venus_insight.ingest.launch_config import capture_launch_snapshot
from venus_insight.integrations._diagnostics import compute_parity_payload, summarize_routed_experts
from venus_insight.schema.records import BufferEventRecord, ParityFact, SampleTerminalRecord
from venus_insight.server.app import create_app
from venus_insight.server.cli import main as cli_main
from venus_insight.storage.catalog import RunRegistry


def test_launch_config_full_capture():
    args = argparse.Namespace(
        hf_checkpoint="/models/Qwen3-30B-A3B",
        lr=1e-6,
        use_rollout_routing_replay=True,
        reward_key="reward",
        eos_token_id=151645,
        wandb_api_key="super-secret-value",
        n_samples_per_prompt=8,
        output_dir=Path("/tmp/out"),
    )
    env = {
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
        "OPENAI_API_KEY": "sk-secret",
        "AWS_SECRET_ACCESS_KEY": "nope",
        "UNRELATED_FOO": "bar",
    }
    snap = capture_launch_snapshot(
        args,
        framework="slime",
        argv=["train.py", "--lr", "1e-6", "--use-rollout-routing-replay"],
        env=env,
    )
    assert snap["framework"] == "slime"
    assert snap["launch_args"]["lr"] == 1e-6
    assert snap["launch_args"]["use_rollout_routing_replay"] is True
    assert snap["launch_args"]["reward_key"] == "reward"
    assert snap["launch_args"]["eos_token_id"] == 151645
    assert snap["launch_args"]["wandb_api_key"] == "[REDACTED]"
    assert snap["launch_args"]["output_dir"] == "/tmp/out"
    assert snap["launch_env"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert snap["launch_env"]["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] == "1"
    assert snap["launch_env"]["UNRELATED_FOO"] == "bar"
    assert snap["launch_env"]["OPENAI_API_KEY"] == "[REDACTED]"
    assert snap["launch_env"]["AWS_SECRET_ACCESS_KEY"] == "[REDACTED]"
    assert "train.py --lr 1e-6" in snap["launch_command_str"]

    # Explicit opt-in preserves raw values verbatim
    raw_snap = capture_launch_snapshot(
        args,
        framework="slime",
        argv=["train.py", "--lr", "1e-6"],
        env={**env, "VENUS_INSIGHT_CAPTURE_RAW_ENV": "1"},
    )
    assert raw_snap["launch_args"]["wandb_api_key"] == "super-secret-value"
    assert raw_snap["launch_env"]["OPENAI_API_KEY"] == "sk-secret"
    assert raw_snap["launch_env"]["AWS_SECRET_ACCESS_KEY"] == "nope"


def test_parity_r3_buffer_config_and_slime_export_end_to_end(tmp_path: Path):
    run_dir = tmp_path / "miles-parity-run"
    launch_cfg = capture_launch_snapshot(
        {"model": "Qwen3-30B-A3B", "lr": 5e-7, "use_rollout_routing_replay": True, "tis_clip": 2.0},
        framework="slime",
        argv=["train.py", "--use-rollout-routing-replay", "--use-insight"],
        env={"CUDA_VISIBLE_DEVICES": "0,1,2,3"},
    )
    client = InsightClient(
        run_dir,
        "miles-parity-run",
        metadata={"framework": "slime", "model": "Qwen3-30B-A3B"},
        launch_config=launch_cfg,
        background=False,
    )

    # Emit terminal rollouts with tokens, loss_mask, rollout_log_probs
    for sid in range(4):
        client.emit_sample_terminal(
            SampleTerminalRecord(
                record_id=f"s-{sid}",
                ts=1000.0 + sid,
                trainer_step=3,
                rollout_id=3,
                sample_id=sid,
                group_id=sid // 2,
                outcome="kept",
                sample_status="truncated" if sid == 3 else "completed",
                prompt=f"Solve problem {sid}",
                response=f"Final answer {sid}",
                reward=1.0 if sid % 2 == 0 else 0.0,
                prompt_tokens=8,
                response_tokens=4,
                total_tokens=12,
                truncated=(sid == 3),
                weight_version="v2",
                rollout_log_probs=[-0.5, -0.4, -0.3, -0.2],
                extra={
                    "slime_sample": {
                        "tokens": [101, 102, 103, 104, 201, 202, 203, 204],
                        "loss_mask": [1, 1, 1, 1],
                        "weight_versions": ["v2"],
                        "non_generation_time": 0.12,
                    }
                },
            )
        )

    # Compute & emit ParityFact + MoE R3 summary
    r3 = summarize_routed_experts(
        [[[[0, 2], [1, 3]], [[0, 1], [2, 3]]]],
        num_experts=4,
        mode="R3",
    )
    assert r3["r3_enabled"] is True
    assert r3["r3_expert_layers"] == 2
    assert r3["r3_topk"] == 2
    assert r3["r3_expert_entropy"] is not None and r3["r3_expert_entropy"] > 0.9

    parity_dict = compute_parity_payload(
        step=3,
        rollout_id=3,
        rollout_log_probs=[[-0.5, -0.4, -0.3, -0.2], [-0.5, -0.4, -0.3, -0.2]],
        actor_log_probs=[[-0.51, -0.39, -0.31, -0.20], [-0.90, -0.40, -0.30, -0.20]],
        loss_masks=[[1, 1, 1, 1], [1, 1, 1, 1]],
        sample_ids=[0, 1],
        group_ids=[0, 0],
        r3_summary=r3,
        ts=1010.0,
    )
    assert parity_dict is not None
    client.emit_parity(ParityFact(**parity_dict))

    # Emit Data Buffer filter funnel event
    client.emit_buffer_event(
        BufferEventRecord(
            ts=1008.0,
            trainer_step=3,
            rollout_id=3,
            stage="dynamic_sampling",
            total_generated=10,
            kept=4,
            dropped=5,
            aborted=1,
            drop_reasons={"zero_std_reward": 3, "truncated": 2, "aborted": 1},
            buffer_size=24,
            staleness_mean=1.25,
            staleness_max=2,
            keep_rate=0.4,
        )
    )
    client.close()

    # Verify HTTP API endpoints
    reg = RunRegistry(runs={"miles-parity-run": run_dir})
    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")

    cfg = tc.get("/api/runs/miles-parity-run/config")
    assert cfg.status_code == 200
    cfg_j = cfg.json()
    assert cfg_j["framework"] == "slime"
    assert cfg_j["launch_args"]["use_rollout_routing_replay"] is True
    assert "train.py --use-rollout-routing-replay" in cfg_j["launch_command_str"]

    diag = tc.get("/api/runs/miles-parity-run/diagnostics")
    assert diag.status_code == 200
    diag_j = diag.json()
    assert diag_j["parity"]["count"] == 1
    assert diag_j["parity"]["latest"]["r3_enabled"] is True
    assert diag_j["parity"]["latest"]["lp_mae"] > 0
    assert len(diag_j["parity"]["worst_samples"]) == 2
    assert diag_j["parity"]["worst_samples"][0]["sample_id"] == 1
    assert diag_j["buffer"]["summary"]["total_generated"] == 10
    assert diag_j["buffer"]["summary"]["total_kept"] == 4
    assert diag_j["buffer"]["summary"]["total_dropped"] == 5
    assert diag_j["buffer"]["drop_reasons"][0]["reason"] == "zero_std_reward"

    # Verify JSON export via HTTP API
    exp_json = tc.get("/api/runs/miles-parity-run/export/slime-debug?step=3&format=json")
    assert exp_json.status_code == 200
    payload = exp_json.json()
    assert payload["rollout_id"] == 3
    assert len(payload["samples"]) == 4
    s0 = payload["samples"][0]
    assert s0["index"] == 0
    assert s0["tokens"] == [101, 102, 103, 104, 201, 202, 203, 204]
    assert s0["loss_mask"] == [1, 1, 1, 1]
    assert s0["rollout_log_probs"] == [-0.5, -0.4, -0.3, -0.2]
    assert s0["status"] == "completed"
    assert payload["samples"][3]["status"] == "truncated"

    # Verify CLI export (json) & direct payload builder
    out_json = tmp_path / "exported_rollout_3.json"
    rc = cli_main(["export-slime-debug", str(run_dir), str(out_json), "--step", "3", "--format", "json"])
    assert rc == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["rollout_id"] == 3 and len(loaded["samples"]) == 4

    # If torch is installed in this environment, verify real `.pt` roundtrip too!
    try:
        import importlib

        torch = importlib.import_module("torch")
    except ImportError:
        torch = None
    if torch is not None:
        out_pt = tmp_path / "exported_rollout_3.pt"
        res = export_slime_debug_rollout_data(run_dir, out_pt, step=3, fmt="pt")
        assert res["sample_count"] == 4
        loaded_pt = torch.load(out_pt, weights_only=False)
        assert loaded_pt["rollout_id"] == 3
        assert len(loaded_pt["samples"]) == 4
        assert loaded_pt["samples"][0]["rollout_log_probs"] == [-0.5, -0.4, -0.3, -0.2]
        exp_pt = tc.get("/api/runs/miles-parity-run/export/slime-debug?step=3&format=pt")
        assert exp_pt.status_code == 200
        assert len(exp_pt.content) > 64


def test_diagnostics_preserves_latest_steps(tmp_path: Path):
    """Ensure parity/buffer queries return the newest steps even when total steps exceed limit."""
    run_dir = tmp_path / "long-run"
    client = InsightClient(run_dir, "long-run", metadata={"framework": "slime"}, background=False)
    for st in range(15):
        client.emit_parity(
            ParityFact(
                ts=1000.0 + st,
                trainer_step=st,
                rollout_id=st,
                n_samples=8,
                n_tokens=128,
                lp_mae=0.001 * (st + 1),
                status="ok",
            )
        )
        client.emit_buffer_event(
            BufferEventRecord(
                ts=1000.0 + st,
                trainer_step=st,
                rollout_id=st,
                stage="dynamic_sampling",
                total_generated=16,
                kept=8,
                dropped=8,
                keep_rate=0.5,
            )
        )
    client.close()

    reg = RunRegistry(runs={"long-run": run_dir})
    handle = reg.resolve("long-run")
    con = handle.catalog.connect(read_only=True)
    try:
        assert con.execute("SELECT count(*) FROM shards").fetchone()[0] >= 1
    finally:
        con.close()

    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")
    resp = tc.get("/api/runs/long-run/diagnostics?limit=5")
    assert resp.status_code == 200
    body = resp.json()
    steps_p = [x["step"] for x in body["parity"]["series"]]
    steps_b = [x["step"] for x in body["buffer"]["series"]]
    assert steps_p == [10, 11, 12, 13, 14]
    assert steps_b == [10, 11, 12, 13, 14]
    assert body["parity"]["latest"]["step"] == 14
