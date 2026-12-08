"""Verify live_fingerprint() and SSE /events/stream push updates on live writes."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from venus_insight.ingest.writer import ParquetRunWriter
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import RunRegistry


def test_live_fingerprint_and_sse_stream(tmp_path: Path) -> None:
    run_dir = tmp_path / "live-sse-run"
    writer = ParquetRunWriter(
        run_dir,
        run_id="live-sse-run",
        flush_interval_s=30.0,
        live_head_interval_s=0.3,
        metadata={"framework": "slime", "status": "running", "model": "Qwen3-8B"},
    )
    try:
        writer.append_row(
            stream="metrics",
            record_type="metric_step",
            ts=time.time(),
            step=1,
            payload={"rollout/reward": 0.25, "train/loss": 1.1},
        )
        time.sleep(0.6)

        reg = RunRegistry(runs_dir=tmp_path)
        handle = reg.resolve("live-sse-run")
        fp1 = handle.catalog.live_fingerprint()
        assert fp1[2] > 0 and fp1[3] > 0  # live/head.parquet exists and non-empty

        app = create_app(reg, prewarm_timeline=False)
        events: list[dict] = []

        def _mutate() -> None:
            time.sleep(0.5)
            writer.append_row(
                stream="metrics",
            record_type="metric_step",
                ts=time.time(),
                step=2,
                payload={"rollout/reward": 0.55, "train/loss": 0.8},
            )

        t = threading.Thread(target=_mutate, daemon=True)
        t.start()

        with TestClient(app, base_url="http://localhost") as client:
            # Verify no-store header on /api/runs
            r_runs = client.get("/api/runs")
            assert r_runs.status_code == 200
            assert "no-store" in r_runs.headers.get("cache-control", "")
            assert r_runs.json()["runs"][0]["is_live"] is True

            with client.stream("GET", "/api/runs/live-sse-run/events/stream?poll_s=0.25&max_events=2") as resp:
                assert resp.status_code == 200
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:]))
                        if len(events) >= 2:
                            break

        t.join(timeout=3.0)
        assert len(events) >= 2
        assert events[0]["revision"] != events[1]["revision"]
        assert events[1]["is_live"] is True
        assert events[1]["has_live_head"] is True
    finally:
        writer.close()
