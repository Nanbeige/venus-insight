"""Single-track Zstd Parquet + DuckDB run writer with atomic live/head.parquet snapshots.

No legacy JSONL or dual-store paths. Thread-safe bounded queue with deterministic drain on close().
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from venus_insight.schema.records import SCHEMA_VERSION, compute_prompt_hash

logger = logging.getLogger(__name__)

SHARD_ARROW_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("stream", pa.string()),
        ("record_type", pa.string()),
        ("ts", pa.float64()),
        ("minute", pa.int64()),
        ("sequence", pa.int64()),
        ("step", pa.int64()),
        ("node", pa.string()),
        ("gpu", pa.int64()),
        ("rank", pa.int64()),
        ("metric_name", pa.string()),
        ("value_f64", pa.float64()),
        ("addr", pa.string()),
        ("labels_json", pa.string()),
        ("util", pa.float64()),
        ("mem_mb", pa.float64()),
        ("power_w", pa.float64()),
        ("phase_name", pa.string()),
        ("t0", pa.float64()),
        ("t1", pa.float64()),
        ("role", pa.string()),
        ("sample_id", pa.int64()),
        ("operation_id", pa.string()),
        ("payload_json", pa.string()),
        ("format_version", pa.int64()),
    ]
)

_DDL = """
CREATE TABLE IF NOT EXISTS shards (
    run_id VARCHAR,
    minute BIGINT,
    revision BIGINT,
    relative_path VARCHAR,
    rows BIGINT,
    min_ts DOUBLE,
    max_ts DOUBLE,
    bytes BIGINT,
    checksum VARCHAR,
    committed_ns BIGINT,
    format_version BIGINT,
    PRIMARY KEY (run_id, minute, revision)
);
CREATE TABLE IF NOT EXISTS shard_stream_stats (
    run_id VARCHAR,
    minute BIGINT,
    revision BIGINT,
    stream VARCHAR,
    rows BIGINT
);
CREATE TABLE IF NOT EXISTS terminal_index (
    run_id VARCHAR,
    record_id VARCHAR,
    ts DOUBLE,
    minute BIGINT,
    revision BIGINT,
    trainer_step BIGINT,
    sample_id BIGINT,
    group_id BIGINT,
    outcome VARCHAR,
    eval_name VARCHAR,
    eval_step BIGINT,
    environment VARCHAR,
    label VARCHAR,
    reward DOUBLE,
    reward_metrics VARCHAR,
    prompt_tokens BIGINT,
    response_tokens BIGINT,
    total_tokens BIGINT,
    rollout_id BIGINT,
    prompt_hash VARCHAR
);
CREATE TABLE IF NOT EXISTS fact_index (
    run_id VARCHAR,
    record_id VARCHAR,
    ts DOUBLE,
    schema_version BIGINT,
    fact_type VARCHAR,
    trainer_step BIGINT,
    sample_id BIGINT,
    rollout_id BIGINT,
    raw_reward DOUBLE,
    reward DOUBLE,
    advantage_masked_sum DOUBLE,
    advantage_masked_squared_sum DOUBLE,
    advantage_masked_count BIGINT,
    advantage_min DOUBLE,
    advantage_max DOUBLE,
    advantage_values_truncated BOOLEAN,
    producer_stage VARCHAR,
    dp_rank BIGINT,
    cp_rank BIGINT,
    cp_size BIGINT,
    teacher_values_truncated BOOLEAN
);
ALTER TABLE terminal_index ADD COLUMN IF NOT EXISTS prompt_hash VARCHAR;
CREATE TABLE IF NOT EXISTS engine_metric_catalog (
    run_id VARCHAR,
    metric_name VARCHAR,
    PRIMARY KEY (run_id, metric_name)
);
"""


@dataclass(slots=True)
class TelemetryRow:
    """Normalized Parquet row matching `PARQUET_ARROW_SCHEMA`."""

    run_id: str
    stream: str
    record_type: str
    ts: float
    sequence: int
    payload: dict[str, Any]
    step: int | None = None
    node: str | None = None
    gpu: int | None = None
    rank: int | None = None
    metric_name: str | None = None
    value_f64: float | None = None
    addr: str | None = None
    labels: dict[str, Any] | None = None
    util: float | None = None
    mem_mb: float | None = None
    power_w: float | None = None
    phase_name: str | None = None
    t0: float | None = None
    t1: float | None = None
    role: str | None = None
    sample_id: int | None = None
    operation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "stream": self.stream,
            "record_type": self.record_type,
            "ts": float(self.ts),
            "minute": int(self.ts // 60) * 60,
            "sequence": self.sequence,
            "step": int(self.step) if self.step is not None else None,
            "node": str(self.node) if self.node else None,
            "gpu": int(self.gpu) if self.gpu is not None else None,
            "rank": int(self.rank) if self.rank is not None else None,
            "metric_name": str(self.metric_name) if self.metric_name else None,
            "value_f64": float(self.value_f64) if self.value_f64 is not None else None,
            "addr": str(self.addr) if self.addr else None,
            "labels_json": json.dumps(self.labels, ensure_ascii=False, separators=(",", ":")) if self.labels else None,
            "util": float(self.util) if self.util is not None else None,
            "mem_mb": float(self.mem_mb) if self.mem_mb is not None else None,
            "power_w": float(self.power_w) if self.power_w is not None else None,
            "phase_name": str(self.phase_name) if self.phase_name else None,
            "t0": float(self.t0) if self.t0 is not None else None,
            "t1": float(self.t1) if self.t1 is not None else None,
            "role": str(self.role) if self.role else None,
            "sample_id": int(self.sample_id) if self.sample_id is not None else None,
            "operation_id": str(self.operation_id) if self.operation_id else None,
            "payload_json": json.dumps(self.payload, ensure_ascii=False, separators=(",", ":")),
            "format_version": SCHEMA_VERSION,
        }



def _connect_rw_retry(path: Path, *, attempts: int = 15, base_delay_s: float = 0.05) -> duckdb.DuckDBPyConnection:
    last_err: Exception | None = None
    for i in range(attempts):
        try:
            return duckdb.connect(str(path))
        except (OSError, duckdb.Error) as exc:
            last_err = exc
            time.sleep(min(0.6, base_delay_s * (1.35 ** i)))
    assert last_err is not None
    raise last_err


class ParquetRunWriter:
    """Async buffered Parquet + DuckDB writer with atomic live/head.parquet snapshots."""

    def __init__(
        self,
        root_dir: str | Path,
        run_id: str,
        *,
        flush_interval_s: float = 10.0,
        live_head_interval_s: float = 5.0,
        max_buffer_rows: int = 8192,
        queue_size: int = 65536,
        metadata: dict[str, Any] | None = None,
        background: bool = True,
    ) -> None:
        self.root = Path(root_dir).resolve()
        self.run_id = run_id
        self.flush_interval_s = max(0.5, float(flush_interval_s))
        self.live_head_interval_s = max(0.0, float(live_head_interval_s))
        self.max_buffer_rows = max(64, int(max_buffer_rows))

        self.shards_dir = self.root / "shards"
        self.live_dir = self.root / "live"
        self.live_head_path = self.live_dir / "head.parquet"
        self.catalog_path = self.root / "insight.duckdb"
        self.meta_path = self.root / "meta.json"

        self.root.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.live_dir.mkdir(parents=True, exist_ok=True)

        self._seq = 0
        self._state_lock = threading.Lock()
        self._inflight_cond = threading.Condition(self._state_lock)
        self._inflight_appends = 0
        self._revisions: dict[int, int] = defaultdict(int)
        self._buffer: list[dict[str, Any]] = []
        self._buf_lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self._closed = False
        self._dropped_rows: int = 0
        self._last_flush = time.monotonic()
        self._last_live_head = 0.0
        self._next_live_head_interval = self.live_head_interval_s

        self._init_catalog()
        self._write_meta(metadata or {})

        self._queue: queue.Queue[dict[str, Any] | threading.Event] = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._background = background
        self._worker: threading.Thread | None = None
        if background:
            self._worker = threading.Thread(target=self._run_loop, name=f"insight-writer-{run_id}", daemon=True)
            self._worker.start()

    def _init_catalog(self) -> None:
        with self._db_lock:
            con = _connect_rw_retry(self.catalog_path)
            try:
                con.execute(_DDL)
                rows = con.execute(
                    "SELECT minute, max(revision) FROM shards WHERE run_id = ? GROUP BY minute",
                    [self.run_id],
                ).fetchall()
                for minute, rev in rows:
                    self._revisions[int(minute)] = int(rev)
            finally:
                con.close()

    def _write_meta(self, extra: dict[str, Any]) -> None:
        with self._meta_lock:
            existing: dict[str, Any] = {}
            if self.meta_path.exists():
                try:
                    existing = json.loads(self.meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    existing = {}
            now = time.time()
            meta = {
                **existing,
                "run_id": self.run_id,
                "schema_version": SCHEMA_VERSION,
                "created_at": existing.get("created_at", now),
                "updated_at": now,
                **extra,
            }
            tmp = self.root / f".meta.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self.meta_path)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

    def update_metadata(self, extra: dict[str, Any]) -> None:
        self._write_meta(extra)

    def append_row(self, **kwargs: Any) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._seq += 1
            seq = self._seq
            self._inflight_appends += 1
        try:
            row = TelemetryRow(run_id=self.run_id, sequence=seq, **kwargs).to_dict()
            if not self._background:
                with self._buf_lock:
                    self._buffer.append(row)
                    if len(self._buffer) >= self.max_buffer_rows:
                        self._flush_locked()
                return
            try:
                self._queue.put(row, timeout=2.0)
            except queue.Full:
                logger.warning("Venus Insight writer queue full; dropping %s row", kwargs.get("stream"))
        finally:
            with self._state_lock:
                self._inflight_appends -= 1
                if self._inflight_appends == 0:
                    self._inflight_cond.notify_all()

    def _drain_queue_batch(self) -> tuple[list[dict[str, Any]], threading.Event | None]:
        item = self._queue.get(timeout=0.15)
        batch: list[dict[str, Any]] = []
        drain_event: threading.Event | None = None
        while True:
            if isinstance(item, threading.Event):
                drain_event = item
            else:
                batch.append(item)
            if len(batch) >= self.max_buffer_rows or drain_event is not None:
                break
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
        return batch, drain_event

    def _run_loop(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            need_flush = False
            try:
                batch, drain_event = self._drain_queue_batch()
                if batch:
                    with self._buf_lock:
                        self._buffer.extend(batch)
                        need_flush = len(self._buffer) >= self.max_buffer_rows
                if drain_event is not None:
                    try:
                        self._flush_now()
                    except Exception:
                        logger.warning("ParquetRunWriter drain flush failed; continuing", exc_info=True)
                    finally:
                        drain_event.set()
                    continue
            except queue.Empty:
                pass

            now = time.monotonic()
            if need_flush or (now - self._last_flush >= self.flush_interval_s):
                try:
                    self._flush_now()
                except Exception:
                    logger.warning("Venus Insight transient flush error (will retry)", exc_info=True)
            elif self.live_head_interval_s > 0 and (now - self._last_live_head >= self._next_live_head_interval):
                try:
                    self._write_live_head()
                except Exception:
                    logger.debug("Venus Insight transient live_head error", exc_info=True)

        try:
            self._flush_now()
        except Exception:
            logger.warning("Venus Insight final flush failed", exc_info=True)
        while True:
            try:
                leftover = self._queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(leftover, threading.Event):
                leftover.set()

    def _write_live_head(self) -> None:
        with self._buf_lock:
            if not self._buffer:
                return
            snapshot = list(self._buffer)
        t0 = time.perf_counter()
        try:
            table = pa.Table.from_pylist(snapshot, schema=SHARD_ARROW_SCHEMA)
            tmp = self.live_dir / ".head.parquet.tmp"
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, self.live_head_path)
            elapsed = time.perf_counter() - t0
            self._last_live_head = time.monotonic()
            # Adaptive throttle: never spend >20% wall time snapshotting
            self._next_live_head_interval = max(self.live_head_interval_s, elapsed * 5.0)
        except Exception as exc:
            logger.debug("live head write failed: %s", exc)

    def _flush_now(self) -> None:
        with self._buf_lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            self._last_flush = time.monotonic()
            return
        rows = self._buffer
        self._buffer = []
        self._last_flush = time.monotonic()
        try:
            self._commit_rows(rows)
        except Exception:
            # Keep rows in buffer (capped) so next flush cycle retries without losing data
            combined = rows + self._buffer
            cap = max(self.max_buffer_rows * 4, 20000)
            if len(combined) > cap:
                dropped = len(combined) - cap
                self._dropped_rows += dropped
                logger.warning("ParquetRunWriter dropped %d oldest buffered rows after commit failure (total=%d)", dropped, self._dropped_rows)
            self._buffer = combined[-cap:]
            raise

    def _build_terminal_record(self, r: dict[str, Any], minute: int, rev: int) -> tuple[Any, ...]:
        p = json.loads(r["payload_json"])
        return (
            self.run_id,
            str(p.get("record_id", "")),
            float(r["ts"]),
            minute,
            rev,
            p.get("trainer_step"),
            p.get("sample_id"),
            p.get("group_id"),
            p.get("outcome", "kept"),
            p.get("eval_name"),
            p.get("eval_step"),
            p.get("environment"),
            p.get("label"),
            p.get("reward"),
            json.dumps(p["reward_metrics"], ensure_ascii=False) if p.get("reward_metrics") is not None else None,
            p.get("prompt_tokens"),
            p.get("response_tokens"),
            p.get("total_tokens"),
            p.get("rollout_id"),
            str(p.get("prompt_hash") or compute_prompt_hash(str(p.get("prompt") or ""), messages=p.get("messages")) or ""),
        )

    def _build_fact_record(self, r: dict[str, Any]) -> tuple[Any, ...]:
        p = json.loads(r["payload_json"])
        return (
            self.run_id,
            str(p.get("record_id", "")),
            float(r["ts"]),
            int(p.get("schema_version", SCHEMA_VERSION)),
            str(p.get("fact_type", "unknown")),
            p.get("trainer_step"),
            p.get("sample_id"),
            p.get("rollout_id"),
            p.get("raw_reward"),
            p.get("reward"),
            p.get("advantage_masked_sum"),
            p.get("advantage_masked_squared_sum"),
            p.get("advantage_masked_count"),
            p.get("advantage_min"),
            p.get("advantage_max"),
            bool(p.get("advantage_values_truncated", False)),
            p.get("producer_stage"),
            p.get("dp_rank"),
            p.get("cp_rank"),
            p.get("cp_size"),
            bool(p.get("teacher_values_truncated", False)),
        )

    def _write_catalog_transaction(
        self,
        shard_records: list[tuple[Any, ...]],
        stream_stats: list[tuple[Any, ...]],
        terminals: list[tuple[Any, ...]],
        facts: list[tuple[Any, ...]],
        engine_metrics: set[str],
    ) -> None:
        with self._db_lock:
            con = _connect_rw_retry(self.catalog_path)
            try:
                con.execute("BEGIN TRANSACTION")
                try:
                    con.executemany(
                        "INSERT OR REPLACE INTO shards VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        shard_records,
                    )
                    con.executemany("INSERT INTO shard_stream_stats VALUES (?, ?, ?, ?, ?)", stream_stats)
                    if terminals:
                        con.executemany(
                            "INSERT INTO terminal_index VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            terminals,
                        )
                    if facts:
                        con.executemany(
                            "INSERT INTO fact_index VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            facts,
                        )
                    if engine_metrics:
                        con.executemany(
                            "INSERT OR IGNORE INTO engine_metric_catalog VALUES (?, ?)",
                            [(self.run_id, m) for m in sorted(engine_metrics)],
                        )
                    con.execute("COMMIT")
                except Exception:
                    try:
                        con.execute("ROLLBACK")
                    except duckdb.Error:
                        logger.debug("DuckDB rollback failed after commit error", exc_info=True)
                    raise
            finally:
                con.close()

    def _commit_rows(self, rows: list[dict[str, Any]]) -> None:
        by_minute: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_minute[int(row["minute"])].append(row)

        committed_ns = time.time_ns()
        shard_records: list[tuple[Any, ...]] = []
        stream_stats: list[tuple[Any, ...]] = []
        terminals: list[tuple[Any, ...]] = []
        facts: list[tuple[Any, ...]] = []
        engine_metrics: set[str] = set()

        for minute, mrows in sorted(by_minute.items()):
            self._revisions[minute] += 1
            rev = self._revisions[minute]
            dt = datetime.fromtimestamp(minute, tz=timezone.utc)
            rel_dir = Path("shards") / f"date={dt.strftime('%Y-%m-%d')}" / f"hour={dt.strftime('%H')}"
            abs_dir = self.root / rel_dir
            abs_dir.mkdir(parents=True, exist_ok=True)
            rel_path = (rel_dir / f"minute={minute}_rev={rev:06d}.parquet").as_posix()
            abs_path = self.root / rel_path
            tmp_path = abs_path.with_suffix(".parquet.tmp")

            table = pa.Table.from_pylist(mrows, schema=SHARD_ARROW_SCHEMA)
            pq.write_table(table, tmp_path, compression="zstd")
            os.replace(tmp_path, abs_path)

            size_bytes = abs_path.stat().st_size
            checksum = hashlib.sha256(abs_path.read_bytes()).hexdigest()[:16]
            min_ts = min(r["ts"] for r in mrows)
            max_ts = max(r["ts"] for r in mrows)
            shard_records.append(
                (self.run_id, minute, rev, rel_path, len(mrows), min_ts, max_ts, size_bytes, checksum, committed_ns, SCHEMA_VERSION)
            )

            counts: dict[str, int] = defaultdict(int)
            for r in mrows:
                st = r["stream"]
                counts[st] += 1
                if st == "engine_series" and r.get("metric_name"):
                    engine_metrics.add(str(r["metric_name"]))
                elif st == "sample_terminals":
                    terminals.append(self._build_terminal_record(r, minute, rev))
                elif st == "sample_train_facts":
                    facts.append(self._build_fact_record(r))
            for st, cnt in counts.items():
                stream_stats.append((self.run_id, minute, rev, st, cnt))

        # Clear live head before catalog commit so readers never double-count committed rows
        if self.live_head_path.exists():
            try:
                self.live_head_path.unlink()
            except OSError:
                pass

        try:
            self._write_catalog_transaction(shard_records, stream_stats, terminals, facts, engine_metrics)
        except Exception:
            for rec in shard_records:
                try:
                    (self.root / str(rec[3])).unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _enqueue_drain(self, timeout_s: float) -> None:
        if not self._background:
            self._flush_now()
            return
        worker = self._worker
        if worker is None or not worker.is_alive():
            self._flush_now()
            return
        done = threading.Event()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        try:
            self._queue.put(done, timeout=max(0.0, deadline - time.monotonic()))
        except queue.Full:
            logger.warning("ParquetRunWriter flush timed out waiting for queue space")
            return
        done.wait(timeout=max(0.0, deadline - time.monotonic()))

    def flush(self, timeout_s: float = 30.0) -> None:
        with self._state_lock:
            if self._closed:
                return
        self._enqueue_drain(timeout_s)

    def close(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            while self._inflight_appends > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._inflight_cond.wait(timeout=rem)

        self._enqueue_drain(max(0.0, deadline - time.monotonic()))
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=max(0.0, deadline - time.monotonic()))
        if self.live_head_path.exists():
            try:
                self.live_head_path.unlink()
            except OSError:
                pass
        self._write_meta({"status": "finished", "finished_at": time.time(), "dropped_rows": self._dropped_rows})
