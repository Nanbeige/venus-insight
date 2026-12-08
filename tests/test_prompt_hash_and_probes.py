"""Tests for deterministic prompt_hash cross-run matching and ad-hoc probe() API."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from venus_insight import InsightClient
from venus_insight.schema.records import SampleTerminalRecord, compute_prompt_hash
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def test_prompt_hash_and_probes_roundtrip(tmp_path):
    t0 = time.time() - 10.0
    shared_prompt = "Solve x^2 - 5x + 6 = 0"
    expected_hash = compute_prompt_hash(shared_prompt)
    assert len(expected_hash) == 12

    for rid, rew, grad in [("run-a", 0.0, 0.12), ("run-b", 1.0, 0.34)]:
        c = InsightClient(tmp_path / rid, rid, background=False)
        c.emit_sample_terminal(
            SampleTerminalRecord(
                record_id=f"{rid}-s0",
                ts=t0 + 1.0,
                trainer_step=1,
                sample_id=0,
                group_id=0,
                prompt=shared_prompt,
                response="x=2 or x=3" if rew > 0 else "x=1",
                reward=rew,
            )
        )
        c.probe("layer12_grad", {"norm": grad, "update_ratio": grad * 1e-3}, step=1, sample_id=0)
        c.probe("router_entropy", 1.42, step=1)
        c.close()

    reg = RunRegistry(runs_dir=tmp_path)
    tc = TestClient(create_app(reg), base_url="http://localhost")

    ra = tc.get("/api/runs/run-a/rollouts", params={"prompt_hash": expected_hash}).json()
    rb = tc.get("/api/runs/run-b/rollouts", params={"prompt_hash": expected_hash}).json()
    assert ra["total"] == 1 and rb["total"] == 1
    assert ra["items"][0]["prompt_hash"] == expected_hash
    assert rb["items"][0]["prompt_hash"] == expected_hash
    assert ra["items"][0]["reward"] == 0.0 and rb["items"][0]["reward"] == 1.0

    probes = tc.get("/api/runs/run-b/probes", params={"name": "layer12_grad"}).json()
    assert probes["count"] == 1
    assert probes["items"][0]["name"] == "layer12_grad"
    assert probes["items"][0]["data"]["norm"] == 0.34

    all_probes = tc.get("/api/runs/run-b/probes").json()
    assert all_probes["count"] == 2
