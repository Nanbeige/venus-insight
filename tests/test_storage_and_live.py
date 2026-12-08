"""Storage durability, live/head.parquet streaming, concurrent query, and TensorBoard importer tests."""

from __future__ import annotations

import concurrent.futures
import struct
import time
from pathlib import Path

from fastapi.testclient import TestClient

from venus_insight import AdvantageFact, InsightClient, PhaseEvent, RewardFact, SampleTerminalRecord
from venus_insight.importers.tensorboard import import_tensorboard_dir
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def test_live_head_visibility_and_exact_drain_on_close(tmp_path: Path):
    run_dir = tmp_path / "live-run"
    # Long shard flush interval so data sits in buffer + live/head.parquet first
    client = InsightClient(
        run_dir,
        "live-run",
        flush_interval_s=60.0,
        live_head_interval_s=0.1,
        background=True,
    )
    t0 = time.time()
    for i in range(24):
        client.emit_sample_terminal(
            SampleTerminalRecord(
                record_id=f"r:0:{i}",
                ts=t0 + i * 0.01,
                trainer_step=0,
                sample_id=i,
                group_id=i // 4,
                prompt=f"p{i}",
                response=f"a{i}",
                reward=float(i % 2),
                prompt_tokens=10,
                response_tokens=20,
                total_tokens=30,
            )
        )
        client.emit_reward_fact(RewardFact(record_id=f"rew:0:{i}", ts=t0 + i * 0.01, sample_id=i, trainer_step=0, raw_reward=float(i % 2), reward=float(i % 2)))
        client.emit_advantage_fact(
            AdvantageFact(
                record_id=f"adv:0:{i}",
                ts=t0 + i * 0.01,
                sample_id=i,
                trainer_step=0,
                advantage_masked_sum=1.0,
                advantage_masked_squared_sum=1.0,
                advantage_masked_count=4,
                advantage_min=0.25,
                advantage_max=0.25,
            )
        )
    client.emit_metrics({"rollout/raw_reward": 0.5, "train/ppo_kl": 0.01}, step=0, step_key="rollout/step")
    client.emit_phase(PhaseEvent(name="actor_train", t0=t0, t1=t0 + 1.0, node="n0", gpus=[0], rank=0, step=0))

    # Wait briefly for live/head.parquet to materialize before full commit
    deadline = time.time() + 4.0
    while time.time() < deadline and not (run_dir / "live" / "head.parquet").exists():
        time.sleep(0.05)
    time.sleep(0.2)
    assert (run_dir / "live" / "head.parquet").exists(), "live/head.parquet was not written"

    reg = RunRegistry(runs={"live-run": run_dir})
    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")
    cat_live = tc.get("/api/runs/live-run/metrics/catalog").json()
    assert any(m["name"] == "rollout/raw_reward" for m in cat_live["metrics"])

    # Now close and verify exact drain of all 24 terminals + 24 rewards + 24 advantages and cleanup of live head
    client.close()
    assert not (run_dir / "live" / "head.parquet").exists()

    ro = tc.get("/api/runs/live-run/rollouts?limit=50").json()
    assert ro["total"] == 24
    det = tc.get("/api/runs/live-run/rollouts/5").json()
    assert det["reward_fact"] is not None
    assert det["advantage_summary"]["masked_count"] == 4


def test_concurrent_api_queries_under_bounded_semaphore(tmp_path: Path):
    runs_root = tmp_path / "runs"
    for rname, fw in [("run-grpo", "slime"), ("run-vllm", "vllm"), ("run-opd", "venus")]:
        c = InsightClient(runs_root / rname, rname, live_head_interval_s=0.0, background=False, metadata={"framework": fw})
        t0 = 1700000000.0
        for step in range(8):
            c.emit_metrics({"rollout/raw_reward": 0.1 * step, "rollout/truncated_ratio": 0.05}, step=step, ts=t0 + step * 5)
            c.emit_phase(PhaseEvent(name="actor_train", t0=t0 + step * 5, t1=t0 + step * 5 + 3.0, node="n0", gpus=[0], rank=0, step=step))
        for sid in range(16):
            ts_s = t0 + sid
            c.emit_sample_terminal(SampleTerminalRecord(record_id=f"{rname}-t-{sid}", ts=ts_s, sample_id=sid, group_id=sid // 4, trainer_step=sid // 8, prompt=f"p{sid}", response=f"r{sid}", reward=float(sid % 2), truncated=False, response_tokens=32))
            c.emit_reward_fact(RewardFact(record_id=f"{rname}-r-{sid}", ts=ts_s, sample_id=sid, trainer_step=sid // 8, raw_reward=float(sid % 2), reward=float(sid % 2)))
            c.emit_advantage_fact(AdvantageFact(record_id=f"{rname}-a-{sid}", ts=ts_s, sample_id=sid, trainer_step=sid // 8, dp_rank=0, cp_rank=0, cp_size=1, advantage_masked_sum=0.5, advantage_masked_squared_sum=0.25, advantage_masked_count=4, advantage_min=-0.2, advantage_max=0.4))
        c.close()

    reg = RunRegistry(runs_dir=runs_root)
    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")

    urls = [
        "/api/runs",
        "/api/runs/run-grpo/metrics/catalog",
        "/api/runs/run-grpo/rollouts?limit=20",
        "/api/runs/run-grpo/rollouts/groups?limit=20",
        "/api/runs/run-grpo/fleet",
        "/api/runs/run-vllm/fleet",
        "/api/runs/run-opd/metrics/catalog",
        "/api/runs/run-grpo/metrics/series?names=rollout/raw_reward,rollout/truncated_ratio",
    ]
    latencies = []

    def _hit(u: str) -> int:
        t0 = time.perf_counter()
        r = tc.get(u)
        latencies.append((time.perf_counter() - t0) * 1000)
        return r.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        codes = list(ex.map(_hit, urls * 2))
    assert all(c == 200 for c in codes), f"Unexpected status codes: {codes}"
    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    assert p95 < 1500.0, f"p95 too slow: {p95:.1f}ms"


def _encode_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _make_tfevent_record(wall_time: float, step: int, tag: str, val: float) -> bytes:
    tag_b = tag.encode("utf-8")
    val_msg = b"\x0a" + _encode_varint(len(tag_b)) + tag_b + b"\x15" + struct.pack("<f", val)
    summary_msg = b"\x0a" + _encode_varint(len(val_msg)) + val_msg
    event_msg = (
        b"\x09" + struct.pack("<d", wall_time)
        + b"\x10" + _encode_varint(step)
        + b"\x2a" + _encode_varint(len(summary_msg)) + summary_msg
    )
    length_bytes = struct.pack("<Q", len(event_msg))
    return length_bytes + struct.pack("<I", 0) + event_msg + struct.pack("<I", 0)


def test_tensorboard_importer_roundtrip(tmp_path: Path):
    tb_dir = tmp_path / "tb"
    tb_dir.mkdir()
    ev = _make_tfevent_record(1700000000.0, 0, "rollout/raw_reward", 0.25) + _make_tfevent_record(1700000010.0, 1, "rollout/raw_reward", 0.75) + _make_tfevent_record(1700000010.0, 1, "train/ppo_kl", 0.011)
    (tb_dir / "events.out.tfevents.1700000000.host").write_bytes(ev)

    out_dir = tmp_path / "imported"
    n = import_tensorboard_dir(tb_dir, out_dir, run_id="tb-run")
    assert n == 3

    reg = RunRegistry(runs={"tb-run": out_dir})
    app = create_app(reg, prewarm_timeline=False)
    tc = TestClient(app, base_url="http://localhost")
    ser = tc.get("/api/runs/tb-run/metrics/series?names=rollout/raw_reward,train/ppo_kl").json()
    assert ser["series"]["rollout/raw_reward"]["values"] == [0.25, 0.75]
    import pytest

    assert ser["series"]["train/ppo_kl"]["values"][0] == pytest.approx(0.011, rel=1e-5)
