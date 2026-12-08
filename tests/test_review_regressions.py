"""Regression tests covering storage durability, query accuracy, timeline bounds, and API safety."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from venus_insight.ingest.client import InsightClient
from venus_insight.query.metrics import metric_series
from venus_insight.query.rollouts import query_rollout_groups, query_rollouts
from venus_insight.query.timeline import timeline_for
from venus_insight.query.timeline.engine import index_bytes
from venus_insight.schema.records import PhaseEvent, SampleTerminalRecord, TrajectoryEvent
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def test_sampler_replacement_stops_old_thread(tmp_path: Path):
    client = InsightClient(tmp_path / "samp-run", "samp-run", live_head_interval_s=0.0, background=False)
    calls_old = 0
    calls_new = 0

    def fn_old(_c):
        nonlocal calls_old
        calls_old += 1

    def fn_new(_c):
        nonlocal calls_new
        calls_new += 1

    client.start_sampler("sglang", fn_old, interval_s=0.05)
    t_old = client._samplers["sglang"][0]
    client.start_sampler("sglang", fn_new, interval_s=0.05)
    assert not t_old.is_alive()
    assert len(client._samplers) == 1
    client.close()


def test_rollouts_sql_search_truncated_and_zero_std_before_pagination(tmp_path: Path):
    c = InsightClient(tmp_path / "ro-run", "ro-run", live_head_interval_s=0.0, background=False)
    t0 = 1700000000.0
    # 12 samples across 3 groups: g0 (zero-std), g1 (non-zero std), g2 (zero-std); 2 truncated samples with needle text
    for i in range(12):
        gid = i // 4
        rew = 1.0 if gid != 1 else float(i % 2)
        trunc = i in (3, 11)
        prompt = f"prompt-{i} needle-alpha" if i == 11 else f"prompt-{i}"
        c.emit_sample_terminal(
            SampleTerminalRecord(
                record_id=f"r-{i}",
                ts=t0 + i,
                sample_id=i,
                group_id=gid,
                trainer_step=0,
                prompt=prompt,
                response=f"resp-{i}",
                reward=rew,
                truncated=trunc,
                sample_status="truncated" if trunc else "completed",
                response_tokens=64,
            )
        )
    c.close()

    handle = RunRegistry(runs_dir=tmp_path).resolve("ro-run")
    # Search hits sample #11 even with limit=1
    res_search = query_rollouts(handle, search="needle-alpha", limit=1, offset=0)
    assert res_search["total"] == 1
    assert len(res_search["items"]) == 1
    assert res_search["items"][0]["sample_id"] == 11

    # Truncated filter applied before pagination
    res_trunc = query_rollouts(handle, truncated=True, limit=1, offset=0)
    assert res_trunc["total"] == 2
    assert len(res_trunc["items"]) == 1
    assert res_trunc["items"][0]["truncated"] is True

    # only_zero_std pushed into SQL HAVING before LIMIT
    grps = query_rollout_groups(handle, only_zero_std=True, limit=1)
    assert len(grps["groups"]) == 1
    assert grps["groups"][0]["zero_std"] is True


def test_metrics_smooth_before_downsample_and_minmax_spikes(tmp_path: Path):
    c = InsightClient(tmp_path / "m-run", "m-run", live_head_interval_s=0.0, background=False)
    t0 = 1700000000.0
    for s in range(100):
        val = 10.0 if s == 40 else (-10.0 if s == 42 else 0.0)
        c.emit_metrics({"train/loss": val}, step=s, ts=t0 + s)
    c.close()

    handle = RunRegistry(runs_dir=tmp_path).resolve("m-run")
    # Downsample to 20 points: BOTH +10 and -10 spikes in the same bucket must survive
    ds = metric_series(handle, ["train/loss"], max_points=20, smooth=0.5)["series"]["train/loss"]
    assert 10.0 in ds["raw"]
    assert -10.0 in ds["raw"]
    # Smoothed value at step 40 must match full-series EMA regardless of downsampling
    full = metric_series(handle, ["train/loss"], max_points=200, smooth=0.5)["series"]["train/loss"]
    idx_ds = ds["steps"].index(40)
    idx_full = full["steps"].index(40)
    assert abs(ds["values"][idx_ds] - full["values"][idx_full]) < 1e-9


def test_timeline_bounds_404_index_bytes_and_spa_missing_asset_404(tmp_path: Path):
    c = InsightClient(tmp_path / "tl-run", "tl-run", live_head_interval_s=0.0, background=False)
    t0 = 1700000000.0
    c.emit_phase(PhaseEvent(name="actor_train", t0=t0, t1=t0 + 2.0, node="n0", gpus=[0], rank=0, step=0))
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 0.1, kind="gen_start", sample_index=0, group_index=0, operation_id="op1"))
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 0.5, kind="gen_end", sample_index=0, group_index=0, operation_id="op1"))
    c.close()

    reg = RunRegistry(runs_dir=tmp_path)
    tl = timeline_for(reg.resolve("tl-run"))
    tl.manifest()
    est = index_bytes(tl.index)
    assert 0 < est < 50 * 1024 * 1024, f"Unrealistic index_bytes estimate: {est}"

    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")
    assert tc.get("/api/runs/tl-run/timeline/requests?engine=9999").status_code == 404
    assert tc.get("/api/runs/tl-run/timeline/requests?engine=-2").status_code == 404
    assert tc.get("/api/runs/tl-run/timeline/phases?lane=9999").status_code == 404
    assert tc.get("/api/runs/tl-run/timeline/telemetry?ids=9999").status_code == 404
    # Missing static asset with extension must return 404, not index.html
    assert tc.get("/nonexistent/assets/missing.js").status_code == 404
