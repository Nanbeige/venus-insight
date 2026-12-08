"""Mathematical unit & API tests for algorithmic MFU, Sweep-Line Bubble, and MAD Outlier detection."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from venus_insight import InsightClient
from venus_insight.query.compute import (
    query_compute_analytics,
    sweep_line_lane_breakdown,
)
from venus_insight.schema.records import PhaseEvent
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def test_sweep_line_interval_union_is_exact():
    # Lane 0: [0, 4] rollout, nested [1, 3] train (overlaps rollout), [6, 10] train => union active = 8s / 10s = 80%, idle = 20%
    # Exclusive partition: [0,1] rollout(1s) + [1,3] train(2s, higher priority) + [3,4] rollout(1s) + [6,10] train(4s) => train=6s(60%), rollout=2s(20%), idle=2s(20%)
    spans = [
        ("n0:0", "rollout", "generate", 0.0, 4.0),
        ("n0:0", "actor", "forward_backward", 1.0, 3.0),
        ("n0:0", "actor", "optimizer_step", 6.0, 10.0),
    ]
    res = sweep_line_lane_breakdown(spans)
    assert res["available"] is True
    assert math.isclose(res["wall_time_s"], 10.0, abs_tol=1e-6)
    assert math.isclose(res["active_fraction"], 0.8, abs_tol=1e-5)
    assert math.isclose(res["idle_bubble_fraction"], 0.2, abs_tol=1e-5)
    assert math.isclose(res["stage_shares"]["train"], 0.6, abs_tol=1e-5)
    assert math.isclose(res["stage_shares"]["rollout"], 0.2, abs_tol=1e-5)


def test_algorithmic_mfu_bubble_and_mad_outliers_end_to_end(tmp_path):
    run_dir = tmp_path / "compute-algo-run"
    client = InsightClient(
        run_dir,
        "compute-algo-run",
        background=False,
        metadata={
            "model": "Qwen3-8B",
            "active_params": 8e9,
            "num_gpus": 8,
            "gpu_peak_tflops": 989.0,
        },
    )
    t0 = 1_700_000_000.0
    # 20 steps with tight normal step_time ~10.0s except step 14 which is a 25.0s rollout outlier (+15s)
    for s in range(20):
        rollout_s = 21.0 if s == 14 else 6.0 + (s % 3) * 0.05
        train_s = 3.0 + (s % 2) * 0.03
        sync_s = 0.5
        step_s = rollout_s + train_s + sync_s + 0.5  # 0.5s residual bubble
        client.emit_metrics(
            {
                "perf/step_time": step_s,
                "perf/rollout_time": rollout_s,
                "perf/train_time": train_s,
                "perf/weight_sync_time": sync_s,
                "perf/tokens_per_sec": 40000.0,
            },
            step=s,
            ts=t0 + s * 12.0,
        )
        # Emit two ranks with exact straggler tail: rank 0 takes 3.0s, rank 1 takes 5.0s -> mean=4.0, max=5.0, tail=0.20
        client.emit_phase(PhaseEvent(name="forward_backward", t0=t0 + s * 12.0, t1=t0 + s * 12.0 + 3.0, node="n0", rank=0, role="actor", step=s))
        client.emit_phase(PhaseEvent(name="forward_backward", t0=t0 + s * 12.0, t1=t0 + s * 12.0 + 5.0, node="n0", rank=1, role="actor", step=s))
    client.close()

    reg = RunRegistry(runs_dir=tmp_path)
    run = reg.resolve("compute-algo-run")
    report = query_compute_analytics(run)

    # 1. Exact MFU check: (6 + 2) * 8e9 * 40000 / (8 * 989 * 1e12) = 2.56e15 / 7.912e15 = 0.32356
    expected_mfu = (8.0 * 8e9 * 40000.0) / (8 * 989.0 * 1e12)
    assert report["mfu"]["available"] is True
    assert report["mfu"]["method"] == "transformer_flops_formula"
    assert math.isclose(report["mfu"]["summary"]["mean"], expected_mfu, rel_tol=1e-4)

    # 2. Exact Barrier Straggler Tail check: (5.0 - 4.0) / 5.0 = 0.20
    assert report["bubbles"]["straggler_tail"]["available"] is True
    assert math.isclose(report["bubbles"]["straggler_tail"]["mean_tail_bubble"], 0.20, abs_tol=1e-4)

    # 3. Exact MAD Outlier check: step 14 must be flagged with rollout as dominant linear contributor
    assert report["outliers"]["available"] is True
    flagged_steps = [o["step"] for o in report["outliers"]["outliers"]]
    assert 14 in flagged_steps
    o14 = next(o for o in report["outliers"]["outliers"] if o["step"] == 14)
    assert o14["direction"] == "slow"
    assert o14["dominant_stage"] == "rollout"
    assert o14["modified_z"] > 10.0

    # 4. REST API check
    tc = TestClient(create_app(reg), base_url="http://localhost")
    resp = tc.get("/api/runs/compute-algo-run/compute")
    assert resp.status_code == 200
    assert resp.json()["outliers"]["outlier_count"] >= 1
