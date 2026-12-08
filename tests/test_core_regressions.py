"""Regression tests covering ingest, storage, SQL sandboxing, timeline, exporters, and integrations."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from venus_insight.exporters.slime_debug import build_slime_debug_rollout_payload
from venus_insight.ingest.client import InsightClient
from venus_insight.ingest.writer import ParquetRunWriter
from venus_insight.integrations._base_adapter import BaseInsightAdapter
from venus_insight.integrations._common import _NodeTelemetryBuffer
from venus_insight.integrations.slime import runtime as slime_rt
from venus_insight.integrations.slime.adapter import SlimeInsightAdapter
from venus_insight.integrations.verl import runtime as verl_rt
from venus_insight.integrations.verl.adapter import VerlInsightAdapter
from venus_insight.query import runs as runs_mod
from venus_insight.query.sql import execute_readonly_sql
from venus_insight.query.timeline import TimelineIndex, timeline_for
from venus_insight.query.timeline.cache import _parse_ids, index_bytes
from venus_insight.schema.errors import SqlValidationError
from venus_insight.schema.records import (
    AdvantageFact,
    CpuSample,
    CustomFact,
    GpuProcessSample,
    GpuSample,
    PhaseEvent,
    SampleTerminalRecord,
    TrajectoryEvent,
)
from venus_insight.server.app import create_app
from venus_insight.storage.catalog import ParquetCatalog, RunRegistry
from venus_insight.storage.reader import RunReader


def _decode_frame(blob: bytes) -> tuple[dict, bytes]:
    hdr_len = struct.unpack("<I", blob[:4])[0]
    header = json.loads(blob[4 : 4 + hdr_len].decode("utf-8"))
    return header, blob[4 + hdr_len :]


def _decode_array(header: dict, body: bytes, name: str) -> np.ndarray:
    offset, dtype_str, count = header["arrays"][name]
    return np.frombuffer(body, dtype=np.dtype(dtype_str), count=count, offset=offset)


def test_remote_node_telemetry_buffer_and_ingest_columnar_fields(tmp_path: Path):
    """Remote Ray sampler buffer uses to_dict(), canonical record_types, and columnar fields."""
    buf = _NodeTelemetryBuffer()
    now = 1_700_000_000.0
    buf.emit_gpu_sample(GpuSample(ts=now, node="worker-1", gpu=2, util=87.5, mem_mb=40960.0, power_w=310.5))
    buf.emit_gpu_process(GpuProcessSample(ts=now, node="worker-1", gpu=2, pid=4321, name="python3", mem_mb=38000.0))
    buf.emit_cpu_sample(CpuSample(ts=now, node="worker-1", cpu_util_percent=42.25, mem_total_bytes=1024))

    assert [r["record_type"] for r in buf.rows] == ["GpuSample", "GpuProcessSample", "CpuSample"]
    assert buf.rows[0]["util"] == 87.5
    assert buf.rows[0]["mem_mb"] == 40960.0
    assert buf.rows[0]["power_w"] == 310.5
    assert buf.rows[0]["payload"]["util"] == 87.5
    assert buf.rows[1]["phase_name"] == "python3"
    assert buf.rows[1]["mem_mb"] == 38000.0
    assert buf.rows[2]["util"] == 42.25

    adapter = BaseInsightAdapter(
        tmp_path / "remote-run",
        "remote-run",
        framework="verl",
        live_head_interval_s=0.0,
        enable_samplers=False,
        background=False,
    )
    adapter.ingest_node_telemetry(buf.rows)
    adapter.close()

    handle = RunRegistry(runs_dir=tmp_path).resolve("remote-run")
    summary = RunReader(handle.catalog).read_gpu_summary()
    assert len(summary) == 1
    assert summary[0]["node"] == "worker-1"
    assert summary[0]["gpu"] == 2
    assert summary[0]["avg_util"] == 87.5
    assert summary[0]["avg_mem_mb"] == 40960.0
    assert summary[0]["avg_power_w"] == 310.5

    tl = timeline_for(handle)
    manifest = tl.manifest()
    assert len(manifest["lanes"]) == 1
    assert manifest["lanes"][0]["processes"][0]["name"] == "python3"
    assert manifest["lanes"][0]["processes"][0]["mem_mb"] == 38000.0


def test_sql_sandbox_blocks_file_read_and_mutations_while_allowing_safe_queries(tmp_path: Path):
    """POST /api/sql blocks external file reads, COPY/ATTACH/SET/DML/DDL, and allows safe read/TEMP SQL."""
    c = InsightClient(tmp_path / "sql-run", "sql-run", live_head_interval_s=0.0, background=False)
    c.emit_metrics({"train/loss": 0.42}, step=0, ts=1_700_000_000.0)
    c.close()

    reg = RunRegistry(runs_dir=tmp_path)
    tc = TestClient(create_app(reg, prewarm_timeline=False), base_url="http://localhost")

    # Safe queries MUST succeed
    for ok_sql in (
        "SELECT count(*) FROM telemetry",
        "PRAGMA database_list",
        "DESCRIBE telemetry",
        "EXPLAIN SELECT count(*) FROM telemetry",
        "CREATE TEMP TABLE t AS SELECT 42 AS v; SELECT v FROM t",
        "/* lead */ CREATE TEMPORARY VIEW v AS SELECT 7 AS x; SELECT x FROM v",
    ):
        resp = tc.post("/api/sql", json={"run_ids": ["sql-run"], "sql": ok_sql})
        assert resp.status_code == 200, f"Safe SQL failed ({ok_sql}): {resp.status_code} {resp.text}"

    # Blocked statement types MUST raise SqlValidationError / HTTP 400
    out_csv = tmp_path / "escape.csv"
    evil_db = tmp_path / "evil.duckdb"
    for blocked_stmt in (
        f"COPY (SELECT 1) TO '{out_csv}'",
        f"ATTACH '{evil_db}' AS e",
        "DETACH memory",
        f"EXPORT DATABASE '{tmp_path / 'exp'}'",
        "LOAD httpfs",
        "SET enable_external_access = true",
        "PRAGMA enable_external_access = true",
        "CALL pragma_database_list()",
        "CREATE TABLE persist_t AS SELECT 1",
        "INSERT INTO terminal_index (run_id) VALUES ('x')",
        "UPDATE terminal_index SET reward = 1.0",
        "DELETE FROM terminal_index",
        "DROP VIEW telemetry",
        "ALTER TABLE terminal_index ADD COLUMN z INT",
    ):
        with pytest.raises(SqlValidationError):
            execute_readonly_sql(reg, sql=blocked_stmt, run_ids=["sql-run"])
        resp = tc.post("/api/sql", json={"run_ids": ["sql-run"], "sql": blocked_stmt})
        assert resp.status_code == 400, f"Expected 400 for {blocked_stmt}, got {resp.status_code}"
    assert not out_csv.exists()
    assert not evil_db.exists()

    # External host file reads MUST be blocked by DuckDB sandbox
    for host_read in (
        "SELECT * FROM read_text('/etc/hostname')",
        "SELECT * FROM read_blob('/etc/hostname')",
        "SELECT * FROM glob('/etc/*')",
    ):
        with pytest.raises(ValueError):
            execute_readonly_sql(reg, sql=host_read, run_ids=["sql-run"])
        resp = tc.post("/api/sql", json={"run_ids": ["sql-run"], "sql": host_read})
        assert resp.status_code == 400, f"Expected 400 for {host_read}, got {resp.status_code}"


def test_sql_timer_close_race_never_raises_connection_closed(tmp_path: Path):
    """Concurrent timer interrupt vs con.close() must never raise ConnectionException."""
    c = InsightClient(tmp_path / "race-run", "race-run", live_head_interval_s=0.0, background=False)
    c.emit_metrics({"train/loss": 0.1}, step=0, ts=1_700_000_000.0)
    c.close()
    reg = RunRegistry(runs_dir=tmp_path)

    for _ in range(15):
        try:
            execute_readonly_sql(
                reg,
                sql="SELECT sum(i) FROM range(200000) t(i)",
                run_ids=["race-run"],
                timeout_s=0.05,
            )
        except TimeoutError:
            pass


def test_timeline_rejects_shard_path_traversal_and_escaping_symlinks(tmp_path: Path):
    """Timeline catalog ingestion rejects absolute, .., NUL, and escaping-symlink relative_path entries."""
    c = InsightClient(tmp_path / "safe-run", "safe-run", live_head_interval_s=0.0, background=False)
    t0 = 1_700_000_000.0
    c.emit_phase(PhaseEvent(name="actor_train", t0=t0, t1=t0 + 1.0, node="n0", gpus=[0], rank=0, step=0))
    c.close()

    # Create an external parquet file outside the run root and a symlink inside shards/ pointing to it
    outside = InsightClient(tmp_path / "other-run", "other-run", live_head_interval_s=0.0, background=False)
    outside.emit_phase(PhaseEvent(name="secret_phase", t0=t0, t1=t0 + 1.0, node="secret-node", gpus=[7], rank=0, step=0))
    outside.close()
    other_shard = next((tmp_path / "other-run" / "shards").rglob("*.parquet"))

    escape_link = tmp_path / "safe-run" / "shards" / "escape.parquet"
    os.symlink(other_shard, escape_link)

    cat = ParquetCatalog(tmp_path / "safe-run", "safe-run")
    con = cat.connect(read_only=False)
    try:
        for rev, bad_rel in enumerate(
            [
                str(other_shard),
                f"../other-run/{other_shard.relative_to(tmp_path / 'other-run').as_posix()}",
                "shards/bad\x00.parquet",
                "shards/escape.parquet",
            ],
            start=100,
        ):
            con.execute(
                "INSERT INTO shards (run_id, minute, revision, relative_path) VALUES (?, ?, ?, ?)",
                ("safe-run", 999999, rev, bad_rel),
            )
    finally:
        con.close()

    assert cat.resolve_shard_path("shards/escape.parquet") is None
    assert all("other-run" not in f and "escape.parquet" not in f for f in cat.shard_files())

    idx = TimelineIndex(cat)
    idx.refresh(force=True)
    nodes = {node for node, _gpu in idx.lane_ids}
    assert nodes == {"n0"}
    assert "secret-node" not in nodes


def test_timeline_renders_multigpu_rank_none_driver_phases(tmp_path: Path):
    """Multi-GPU verl driver phases (rank=None, gpus=[0..3]) must resolve GPUs and render on all lanes."""
    c = InsightClient(tmp_path / "verl-driver", "verl-driver", live_head_interval_s=0.0, background=False)
    t0 = 1_700_000_000.0
    c.emit_phase(
        PhaseEvent(name="gen", t0=t0, t1=t0 + 1.0, node="n0", gpus=[0, 1, 2, 3], rank=None, role="driver", step=0)
    )
    c.emit_phase(
        PhaseEvent(name="update_actor", t0=t0 + 1.0, t1=t0 + 3.5, node="n0", gpus=[0, 1, 2, 3], rank=None, role="driver", step=0)
    )
    c.close()

    handle = RunRegistry(runs_dir=tmp_path).resolve("verl-driver")
    tl = timeline_for(handle)
    manifest = tl.manifest()
    assert len(manifest["lanes"]) == 4
    assert "update_actor" in manifest["phase_types"]
    actor_ptype = manifest["phase_types"].index("update_actor")
    for lane in manifest["lanes"]:
        hdr, body = _decode_frame(tl.phases(lane["id"], start_ms=-2000, end_ms=5000))
        assert hdr["lane"] == lane["id"]
        d0 = _decode_array(hdr, body, "d0")
        assert len(d0) == 6  # both [t0, t1, ptype] int32 triples rendered
        assert actor_ptype in d0[2::3].tolist()


def test_timeline_cross_shard_reused_operation_id_non_negative_and_atomic_commit(tmp_path: Path):
    """Reused operation_id across shards pairs chronologically (FIFO) with non-negative duration."""
    run_dir = tmp_path / "reuse-run"
    c = InsightClient(run_dir, "reuse-run", live_head_interval_s=0.0, background=False)
    t0 = 1_700_000_000.0
    # Shard 1: start_1 in minute 0
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 10.0, kind="gen_start", sample_index=1, operation_id="op-reuse"))
    c.flush()

    handle = RunRegistry(runs_dir=tmp_path).resolve("reuse-run")
    idx = TimelineIndex(handle.catalog)
    idx.refresh(force=True)
    assert ("gen", "op-reuse") in idx._open_starts

    # Shard 2: end_1 closes start_1, then start_2 + end_2 in minute 1
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 72.0, kind="gen_end", sample_index=1, operation_id="op-reuse"))
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 80.0, kind="gen_start", sample_index=2, operation_id="op-reuse"))
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 85.0, kind="gen_end", sample_index=2, operation_id="op-reuse"))
    # Also test end_a + open start_b remaining open across shards
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 90.0, kind="gen_start", sample_index=3, operation_id="op-open"))
    c.close()

    idx.refresh(force=True)
    req = idx.request_table()
    closed_mask = ~req["open"]
    t0s = req["t0"][closed_mask]
    t1s = req["t1"][closed_mask]
    assert len(t0s) == 2
    assert np.all(t1s >= t0s), f"Found inverted negative-duration spans: t0={t0s}, t1={t1s}"
    pairs = sorted((round(float(a - t0), 1), round(float(b - t0), 1)) for a, b in zip(t0s, t1s, strict=True))
    assert pairs == [(10.0, 72.0), (80.0, 85.0)]
    assert ("gen", "op-reuse") not in idx._open_starts
    assert ("gen", "op-open") in idx._open_starts

    # Failed shard ingest must NOT mutate _open_starts
    open_snapshot = {k: list(v) for k, v in idx._open_starts.items()}
    orig_ingest = idx._ingest_files

    def _boom(*args, **kwargs):
        if kwargs.get("open_starts") is not None:
            kwargs["open_starts"].clear()
        raise RuntimeError("simulated transient duckdb failure")

    idx._ingest_files = _boom  # type: ignore[method-assign]
    idx._known_shards.clear()
    with pytest.raises(RuntimeError):
        idx._ingest_committed()
    idx._ingest_files = orig_ingest  # type: ignore[method-assign]
    assert list(idx._open_starts.keys()) == list(open_snapshot.keys())


def test_live_head_unlink_race_retries_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Unlinking live/head.parquet mid-query retries cleanly in execute_over_shards and execute_readonly_sql."""
    run_dir = tmp_path / "live-race"
    c = InsightClient(run_dir, "live-race", live_head_interval_s=0.0, background=False)
    c.emit_metrics({"train/loss": 0.5}, step=0, ts=1_700_000_000.0)
    c.flush()
    # Stage a live head snapshot too
    c.emit_metrics({"train/loss": 0.4}, step=1, ts=1_700_000_001.0)
    c.writer._write_live_head()
    assert c.writer.live_head_path.exists()

    reg = RunRegistry(runs_dir=tmp_path)
    handle = reg.resolve("live-race")
    stale_files = handle.catalog.all_files_with_live()
    assert any(f.endswith("head.parquet") for f in stale_files)

    # Simulate writer flushing and unlinking live/head.parquet right before DuckDB opens stale_files
    c.flush()
    assert not c.writer.live_head_path.exists()

    rows = handle.catalog.execute_over_shards(
        stale_files,
        "SELECT count(*) FROM telemetry WHERE stream = 'metrics'",
        as_arrow=False,
    )
    assert rows == [(2,)]

    # Also test execute_readonly_sql retry when all_files_with_live returns a vanished head on attempt 1
    orig_all_files = handle.catalog.all_files_with_live
    calls = {"n": 0}

    def _flaky_files(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return stale_files
        return orig_all_files(*args, **kwargs)

    monkeypatch.setattr(handle.catalog, "all_files_with_live", _flaky_files)
    res = execute_readonly_sql(reg, sql="SELECT count(*) FROM telemetry WHERE stream = 'metrics'", run_ids=["live-race"])
    assert res["rows"] == [[2]]
    assert calls["n"] >= 2
    c.close()


def test_writer_transactional_commit_rolls_back_and_unlinks_staged_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A failure mid-commit rolls back DuckDB catalog inserts and unlinks staged parquet shards."""
    w = ParquetRunWriter(tmp_path / "tx-run", "tx-run", live_head_interval_s=0.0, background=False)
    w.append_row(
        stream="sample_terminals",
        record_type="SampleTerminalRecord",
        ts=1_700_000_000.0,
        step=0,
        sample_id=1,
        payload={"record_id": "t1", "sample_id": 1, "trainer_step": 0, "prompt": "p", "response": "r"},
    )

    import venus_insight.ingest.writer as writer_mod

    orig_connect = writer_mod._connect_rw_retry

    class _FailingConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, *args, **kwargs):
            return self._inner.execute(*args, **kwargs)

        def executemany(self, sql: str, *args, **kwargs):
            if "INSERT INTO terminal_index" in sql:
                raise duckdb.IOException("injected failure on terminal_index")
            return self._inner.executemany(sql, *args, **kwargs)

        def close(self):
            return self._inner.close()

    monkeypatch.setattr(writer_mod, "_connect_rw_retry", lambda p, **kw: _FailingConn(orig_connect(p, **kw)))
    with pytest.raises(duckdb.IOException):
        w.flush()

    monkeypatch.setattr(writer_mod, "_connect_rw_retry", orig_connect)
    # Neither shards nor shard_stream_stats may contain partial rows, and no orphan shard parquet may remain
    con = duckdb.connect(str(w.catalog_path), read_only=True)
    try:
        assert con.execute("SELECT count(*) FROM shards").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM shard_stream_stats").fetchone()[0] == 0
    finally:
        con.close()
    assert list(w.shards_dir.rglob("*.parquet")) == []

    # Subsequent healthy close commits the retried buffered row cleanly
    w.close()
    con = duckdb.connect(str(w.catalog_path), read_only=True)
    try:
        assert con.execute("SELECT count(*) FROM shards").fetchone()[0] == 1
        assert con.execute("SELECT count(*) FROM terminal_index").fetchone()[0] == 1
    finally:
        con.close()


def test_writer_concurrent_flush_meta_and_close(tmp_path: Path):
    """Concurrent append_row, flush, update_metadata, and close must not race, hang, or corrupt meta.json."""
    w = ParquetRunWriter(
        tmp_path / "conc-run",
        "conc-run",
        flush_interval_s=0.5,
        live_head_interval_s=0.0,
        background=True,
    )
    errors: list[Exception] = []
    appended_before_close = {"count": 0}
    lock = threading.Lock()

    def _producer(tid: int) -> None:
        try:
            for i in range(40):
                w.append_row(
                    stream="metrics",
                    record_type="MetricsRecord",
                    ts=1_700_000_000.0 + tid * 100 + i * 0.01,
                    step=tid * 100 + i,
                    payload={"metrics": {"x": float(i)}},
                )
                with lock:
                    if not w._closed:
                        appended_before_close["count"] += 1
                if i % 10 == 0:
                    w.flush(timeout_s=5.0)
                    w.update_metadata({f"k_{tid}": i})
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_producer, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    w.close(timeout_s=10.0)
    assert not errors
    meta = json.loads(w.meta_path.read_text(encoding="utf-8"))
    assert meta["status"] == "finished"
    assert list(w.root.glob(".meta.*.tmp")) == []

    handle = RunRegistry(runs_dir=tmp_path).resolve("conc-run")
    records = RunReader(handle.catalog).read_metrics_records()
    assert len(records) == 160


def test_timeline_ids_all_dedup_and_int32_clipping(tmp_path: Path):
    """ids=all returns all lanes' telemetry, duplicate ids deduplicate, and wide timestamps clip safely."""
    assert _parse_ids("all") is None
    assert _parse_ids("2,0,2,1,0") == [2, 0, 1]

    c = InsightClient(tmp_path / "tl-ids", "tl-ids", live_head_interval_s=0.0, background=False)
    t0 = 1_700_000_000.0
    # Wide span (> 30 days > 2^31 ms) to verify int32 clipping without OverflowError or wraparound
    far_t = t0 + 30.0 * 86400.0
    for gpu in (0, 1):
        c.emit_gpu_sample(GpuSample(ts=t0 + 1.0, node="n0", gpu=gpu, util=50.0 + gpu, mem_mb=1024.0, power_w=100.0))
        c.emit_phase(PhaseEvent(name="train", t0=t0, t1=far_t, node="n0", gpus=[gpu], rank=gpu, step=0))
    c.emit_trajectory(TrajectoryEvent(ts=t0 + 1.0, kind="gen_start", sample_index=1, operation_id="wide-op"))
    c.emit_trajectory(TrajectoryEvent(ts=far_t, kind="gen_end", sample_index=1, operation_id="wide-op"))
    c.close()

    reg = RunRegistry(runs_dir=tmp_path)
    tc = TestClient(create_app(reg, prewarm_timeline=False), base_url="http://localhost")

    r_all = tc.get("/api/runs/tl-ids/timeline/telemetry?ids=all")
    assert r_all.status_code == 200
    hdr_all, _ = _decode_frame(r_all.content)
    assert hdr_all["lanes"] == [0, 1]

    r_dup = tc.get("/api/runs/tl-ids/timeline/telemetry?ids=1,0,1,1,0")
    assert r_dup.status_code == 200
    hdr_dup, _ = _decode_frame(r_dup.content)
    assert hdr_dup["lanes"] == [1, 0]

    # Phases and requests frames with >2^31 ms span succeed and clip cleanly to int32 max
    r_ph = tc.get("/api/runs/tl-ids/timeline/phases?lane=0")
    assert r_ph.status_code == 200
    ph_hdr, ph_body = _decode_frame(r_ph.content)
    d0 = _decode_array(ph_hdr, ph_body, "d0")
    assert int(d0[1]) == (1 << 31) - 1

    r_req = tc.get("/api/runs/tl-ids/timeline/requests?engine=0")
    assert r_req.status_code == 200
    req_hdr, req_body = _decode_frame(r_req.content)
    arr = _decode_array(req_hdr, req_body, "req")
    assert int(arr[1]) == (1 << 31) - 1


def test_custom_fact_header_preservation_and_slime_debug_export(tmp_path: Path):
    """CustomFact preserves canonical headers, and slime_debug exports advantage_mean & non-run_id dirs."""
    cf = CustomFact(
        record_id="rec-1",
        ts=123.0,
        fact_type="probe:grad",
        sample_id=9,
        trainer_step=3,
        payload={"record_id": "spoof", "fact_type": "spoof", "sample_id": 999, "layer": 4},
    )
    d = cf.to_dict()
    assert d["record_id"] == "rec-1"
    assert d["fact_type"] == "probe:grad"
    assert d["sample_id"] == 9
    assert d["layer"] == 4

    # Directory name containing spaces/parens (not a valid run_id)
    weird_dir = tmp_path / "run dir (debug)"
    c = InsightClient(weird_dir, "valid-run", live_head_interval_s=0.0, background=False)
    t0 = 1_700_000_000.0
    for step in (0, 1):
        c.emit_sample_terminal(
            SampleTerminalRecord(
                record_id=f"s-{step}",
                ts=t0 + step,
                trainer_step=step,
                sample_id=10 + step,
                group_id=0,
                rollout_id=step,
                prompt=f"p{step}",
                response=f"r{step}",
                reward=1.0,
            )
        )
        c.emit_advantage_fact(
            AdvantageFact(
                record_id=f"a-{step}",
                ts=t0 + step,
                sample_id=10 + step,
                trainer_step=step,
                advantage_masked_sum=3.0,
                advantage_masked_count=4,
            )
        )
    c.close()

    exported = build_slime_debug_rollout_payload(weird_dir, step=1)
    assert exported["rollout_id"] == 1
    assert len(exported["samples"]) == 1
    assert exported["samples"][0]["index"] == 11
    assert exported["samples"][0]["metadata"]["advantage_mean"] == pytest.approx(0.75)

    reg = RunRegistry(runs={"valid-run": weird_dir})
    tc = TestClient(create_app(reg, prewarm_timeline=False), base_url="http://localhost")
    resp = tc.get("/api/runs/valid-run/export/slime-debug?step=1&format=json")
    assert resp.status_code == 200
    body = resp.json()
    assert body["samples"][0]["metadata"]["advantage_mean"] == pytest.approx(0.75)


def test_hygiene_lru_cache_adapters_atexit_and_raw_path_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify runs LRU eviction, index_bytes catalog exclusion, adapter schemas, atexit unregister, and raw_path=None."""
    # 1. _RUN_SUMMARY_CACHE_MAX LRU eviction
    monkeypatch.setattr(runs_mod, "_RUN_SUMMARY_CACHE_MAX", 2)
    runs_mod._RUN_SUMMARY_CACHE.clear()
    for rid in ("r1", "r2", "r3"):
        c = InsightClient(tmp_path / rid, rid, live_head_interval_s=0.0, background=False)
        c.emit_metrics({"train/loss": 1.0}, step=0, ts=1_700_000_000.0)
        c.close()
    reg = RunRegistry(runs_dir=tmp_path)
    runs_mod.summarize_run(reg.resolve("r1"))
    runs_mod.summarize_run(reg.resolve("r2"))
    runs_mod.summarize_run(reg.resolve("r1"))  # refresh r1 as MRU
    runs_mod.summarize_run(reg.resolve("r3"))  # should evict r2
    assert len(runs_mod._RUN_SUMMARY_CACHE) == 2
    assert str(reg.resolve("r2").root) not in runs_mod._RUN_SUMMARY_CACHE
    assert str(reg.resolve("r1").root) in runs_mod._RUN_SUMMARY_CACHE

    # 2. index_bytes excludes catalog reference
    idx = TimelineIndex(reg.resolve("r1").catalog)
    idx.refresh(force=True)
    idx.catalog._dummy_heavy = bytearray(2 * 1024 * 1024)  # type: ignore[attr-defined]
    assert index_bytes(idx) < 512 * 1024

    # 3. VerlInsightAdapter TopologySnapshot nodes uses list[dict]
    va = VerlInsightAdapter(tmp_path / "va-run", "va-run", live_head_interval_s=0.0, enable_samplers=False, background=False)
    va.log_topology(engines=[])
    va.close()
    topos = RunReader(RunRegistry(runs_dir=tmp_path).resolve("va-run").catalog).read_topology_snapshots()
    assert topos[0]["nodes"] == [{"node": va.node}]

    # 4. SlimeInsightAdapter handles dict reward
    sa = SlimeInsightAdapter(tmp_path / "sa-run", "sa-run", live_head_interval_s=0.0, enable_samplers=False, background=False)
    sa.log_rollout_samples(
        [{"index": 0, "prompt": "hi", "response": "ok", "reward": {"score": 0.9, "format": 1.0}}],
        rollout_id=0,
    )
    sa.close()
    sa_handle = RunRegistry(runs_dir=tmp_path).resolve("sa-run")
    items, total = RunReader(sa_handle.catalog).read_terminal_index()
    assert total == 1
    assert items[0]["reward"] == pytest.approx(0.9)

    # 5. InsightClient.close unregisters atexit callback
    unregistered: list[object] = []
    orig_unreg = atexit.unregister

    def _track_unreg(fn):
        unregistered.append(fn)
        return orig_unreg(fn)

    monkeypatch.setattr(atexit, "unregister", _track_unreg)
    c_atexit = InsightClient(tmp_path / "ax-run", "ax-run", live_head_interval_s=0.0, background=False)
    c_atexit.close()
    assert c_atexit.close in unregistered

    # 6. ASGI raw_path=None middleware safety
    app = create_app(reg, prewarm_timeline=False)
    sent: list[dict] = []

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg):
        sent.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/health",
        "raw_path": None,
        "query_string": b"",
        "headers": [(b"host", b"localhost")],
        "client": ("127.0.0.1", 12345),
        "server": ("localhost", 80),
    }
    asyncio.run(app(scope, _receive, _send))
    assert any(m.get("type") == "http.response.start" and m.get("status") == 200 for m in sent)


def test_runtime_hot_path_isolation_and_cancellation(tmp_path: Path):
    """verl & slime runtime traced wrappers isolate malformed payloads and close spans on CancelledError."""
    # --- verl runtime ---
    cfg = SimpleNamespace(trainer=SimpleNamespace(logger=["venus_insight"], experiment_name="iso-verl"))
    tracker = verl_rt.init_insight(
        experiment_name="iso-verl",
        config=cfg,
        run_dir=tmp_path / "iso-verl",
        live_head_interval_s=0.0,
        enable_samplers=False,
        background=False,
    )

    class _DiffusionOutput:
        # Deliberately lacks token_ids and has non-dict extra_fields
        extra_fields = ["not-a-dict"]

    async def _gen_diffusion():
        return _DiffusionOutput()

    out = asyncio.run(verl_rt.traced_generate(cfg, "127.0.0.1:8000", "r1", None, _gen_diffusion))
    assert isinstance(out, _DiffusionOutput)

    async def _tool_none():
        return ("ok-result", 0.5)

    tool_out = asyncio.run(verl_rt.traced_tool_call(cfg, None, {"a": 1}, SimpleNamespace(), _tool_none))
    assert tool_out == ("ok-result", 0.5)

    async def _cancel_fn():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(verl_rt.traced_generate(cfg, "127.0.0.1:8000", "r2", [1, 2], _cancel_fn))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(verl_rt.traced_tool_call(cfg, "bash", {}, SimpleNamespace(), _cancel_fn))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(verl_rt.traced_reward_call(cfg, None, None, _cancel_fn))

    tracker.finish()
    handle = RunRegistry(runs_dir=tmp_path).resolve("iso-verl")
    trajs = RunReader(handle.catalog).read_stream_payloads("trajectories")
    kinds = [t["kind"] for t in trajs]
    assert kinds.count("gen_start") == 2 and kinds.count("gen_end") == 2
    assert kinds.count("reward_start") == 1 and kinds.count("reward_end") == 1
    assert any(t["kind"] == "gen_end" and t.get("detail") == "cancelled" for t in trajs)
    assert any(t["kind"] == "reward_end" and t.get("detail") == "cancelled" for t in trajs)

    # --- slime runtime ---
    s_args = SimpleNamespace(
        use_insight=True,
        insight_dir=str(tmp_path),
        insight_run_name="iso-slime",
        insight_live_interval=0.0,
        insight_enable_samplers=False,
    )
    slime_rt.init_insight(s_args, primary=True, background=False)

    async def _weird_post(url, payload, headers=None, return_headers=True):
        return ("non-dict-output", None)

    res = asyncio.run(slime_rt.traced_post(s_args, None, "http://x", {}, None, 10, _weird_post))
    assert res == "non-dict-output"

    async def _cancel_post(url, payload, headers=None, return_headers=True):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(slime_rt.traced_post(s_args, None, "http://x", {}, None, 10, _cancel_post))

    slime_rt.finish_insight(s_args)
    s_handle = RunRegistry(runs_dir=tmp_path).resolve("iso-slime")
    s_trajs = RunReader(s_handle.catalog).read_stream_payloads("trajectories")
    assert [t["kind"] for t in s_trajs].count("gen_start") == 2
    assert [t["kind"] for t in s_trajs].count("gen_end") == 2
    assert any(t["kind"] == "gen_end" and t.get("detail") == "cancelled" for t in s_trajs)
