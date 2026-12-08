"""Incremental Parquet shard & live-head ingestion for `TimelineIndex`.

Committed minute shards are immutable and ingested once per run; the rolling
`live/head.parquet` is re-scanned into an ephemeral `_Layer` so live runs update
within seconds without duplicating committed minutes.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from venus_insight.query.timeline.primitives import (
    _OUTCOME_STATUS,
    _PROFILE,
    FAMILY_GEN,
    FAMILY_REWARD,
    REFRESH_MIN_INTERVAL_S,
    REQ_PENDING,
    _as_int,
    _Layer,
    _log_transient,
    _retry_locked,
)

logger = logging.getLogger(__name__)


def _insert_sorted(q: deque[dict[str, Any]], row: dict[str, Any], ts_key: str) -> None:
    ts_val = row[ts_key]
    if not q or q[-1][ts_key] <= ts_val:
        q.append(row)
        return
    items = list(q)
    idx = len(items)
    while idx > 0 and items[idx - 1][ts_key] > ts_val:
        idx -= 1
    items.insert(idx, row)
    q.clear()
    q.extend(items)


def _pop_earliest_orphan_end(orphan_q: deque[dict[str, Any]], start_ts: float) -> dict[str, Any] | None:
    if not orphan_q:
        return None
    if orphan_q[0]["t1"] >= start_ts:
        return orphan_q.popleft()
    for idx, end_row in enumerate(orphan_q):
        if end_row["t1"] >= start_ts:
            del orphan_q[idx]
            return end_row
    return None


class _TimelineIngestMixin:
    """Shard discovery, DuckDB stream ingestion, and request start/end pairing."""

    def refresh(self, *, force: bool = False) -> bool:
        """Ingest newly committed shards and the current live head."""
        now = time.monotonic()
        if not force and now - self._last_refresh < REFRESH_MIN_INTERVAL_S:
            return False
        with self._refresh_lock:
            if not force and time.monotonic() - self._last_refresh < REFRESH_MIN_INTERVAL_S:
                return False
            try:
                changed = self._ingest_committed()
            except Exception as error:  # noqa: BLE001 - e.g. catalog locked by a committing writer
                _log_transient("committed shards", error)
                changed = False
            # committed open starts live in the ephemeral layer: rebuild it too
            try:
                changed = self._ingest_head(force=changed) or changed
            except Exception as error:  # noqa: BLE001 - keep the previous head; retry next refresh
                _log_transient("live head", error)
            self._last_refresh = time.monotonic()
            if changed:
                with self._lock:
                    self.generation += 1
                    self._derived.clear()
            return changed

    def _resolve_shard(self, rel_path: str) -> Path | None:
        resolver = getattr(self.parquet, "resolve_shard_path", None)
        if resolver is not None:
            return resolver(rel_path)
        rel_str = str(rel_path)
        if not rel_str or "\x00" in rel_str:
            return None
        p_rel = Path(rel_str)
        if p_rel.is_absolute() or ".." in p_rel.parts:
            return None
        root_resolved = self.parquet.root.resolve()
        resolved = (root_resolved / p_rel).resolve()
        if not resolved.is_relative_to(root_resolved) or not resolved.exists():
            return None
        return resolved

    def _catalog_shards(self) -> dict[str, set[str]]:
        """Committed shard paths with the streams each one holds."""
        return _retry_locked(self._catalog_shards_once)

    def _catalog_shards_once(self) -> dict[str, set[str]]:
        connection = self.parquet.connect(read_only=True)
        try:
            rows = connection.execute(
                "SELECT s.relative_path, st.stream FROM shards s LEFT JOIN shard_stream_stats st "
                "ON st.run_id = s.run_id AND st.minute = s.minute AND st.revision = s.revision "
                "WHERE s.run_id=? ORDER BY s.minute, s.revision",
                [self.parquet.run_id],
            ).fetchall()
        finally:
            connection.close()
        out: dict[str, set[str]] = {}
        for path, stream in rows:
            rel_str = str(path)
            if self._resolve_shard(rel_str) is None:
                continue
            out.setdefault(rel_str, set())
            if stream is not None:
                out[rel_str].add(stream)
        return out

    def _ingest_committed(self) -> bool:
        catalog = self._catalog_shards()
        new: list[str] = []
        files: list[str] = []
        streams: dict[str, set[str]] = {}
        for path in catalog:
            if path in self._known_shards:
                continue
            resolved = self._resolve_shard(path)
            if resolved is None:
                continue
            resolved_str = str(resolved)
            new.append(path)
            files.append(resolved_str)
            streams[resolved_str] = catalog[path]
        if not files:
            return False

        layer = _Layer()
        open_starts = {op: deque(q) for op, q in self._open_starts.items()}
        orphan_ends = {op: deque(q) for op, q in self._orphan_ends.items()}
        self._ingest_files(
            files,
            layer,
            committed=True,
            streams=streams,
            open_starts=open_starts,
            orphan_ends=orphan_ends,
        )
        if len(files) > 20:
            # A bulk ingest leaves large scan buffers in the pooled in-memory
            # DuckDB connections; drop the idle ones so they do not pin memory.
            trim = getattr(getattr(self.parquet, "_query_pool", None), "trim", None)
            if trim is not None:
                trim()
        with self._lock:
            self._merge_layer(self.committed, layer)
            self._open_starts = open_starts
            self._orphan_ends = orphan_ends
            self._known_shards.update(new)
            self._refresh_terminal_outcomes()
        return True

    def _ingest_head(self, *, force: bool = False) -> bool:
        head = _retry_locked(self.parquet.live_head) if hasattr(self.parquet, "live_head") else None
        key = None if head is None else (head[0], head[1], frozenset(head[2]))
        if key == self._head_key and not force:
            return False
        layer = _Layer()
        if head is not None:
            path, written_at_ns, superseded = head
            try:
                self._ingest_files([path], layer, committed=False, skip_minutes=superseded)
            except Exception:  # noqa: BLE001 - replaced mid-read; next refresh retries
                logger.debug("Live head replaced mid-read for run %s; will retry", self.parquet.run_id, exc_info=True)
                return False
            self.head_written_at = written_at_ns / 1e9
        else:
            self._pair_requests([], layer, committed=False)
            self.head_written_at = None
        with self._lock:
            self.head = layer
            self._head_key = key
        return True

    @staticmethod
    def _merge_layer(dst: _Layer, src: _Layer) -> None:
        for name in ("phases", "telemetry", "requests"):
            arrays = getattr(src, name).arrays()
            if len(next(iter(arrays.values()))):
                getattr(dst, name).append(**arrays)
        dst.runtime.extend(src.runtime)
        for s_int, (ft0, ft1) in src.metric_steps.items():
            prev = dst.metric_steps.get(s_int)
            dst.metric_steps[s_int] = (ft0, ft1) if prev is None else (min(prev[0], ft0), max(prev[1], ft1))
        for key, value in src.processes.items():
            entry = dst.processes.setdefault(key, {"first": value["first"], "last": value["last"], "mem": 0.0, "n": 0})
            entry["first"] = min(entry["first"], value["first"])
            entry["last"] = max(entry["last"], value["last"])
            entry["mem"] = max(entry["mem"], value["mem"])
            entry["n"] += value["n"]
        dst.topology.extend(src.topology)
        dst.observe(src.min_ts, src.max_ts)

    def _query(
        self,
        files: list[str],
        sql: str,
        parameters: list[Any] | None = None,
        *,
        retry_on_live_unlink: bool = False,
    ):
        if not files:
            import pyarrow as pa

            return pa.table({})
        started = time.perf_counter()
        table = self.parquet.execute_over_shards(
            files,
            sql,
            parameters or [],
            as_arrow=True,
            retry_on_live_unlink=retry_on_live_unlink,
        )
        if _PROFILE:
            label = " ".join(sql.split())[:90]
            print(
                f"[timeline] {time.perf_counter() - started:6.2f}s files={len(files)} rows={table.num_rows} {label}"
            )
        return table

    def _ingest_files(
        self,
        files: list[str],
        layer: _Layer,
        *,
        committed: bool,
        skip_minutes: set[int] | None = None,
        streams: dict[str, set[str]] | None = None,
        open_starts: dict[tuple[str, str], deque[dict[str, Any]]] | None = None,
        orphan_ends: dict[tuple[str, str], deque[dict[str, Any]]] | None = None,
    ) -> None:
        """Scan Parquet shards into `layer`, pruning shards per stream using catalog stats."""
        def holding(stream: str) -> list[str]:
            if streams is None:
                return files
            return [path for path in files if not streams.get(path) or stream in streams[path]]

        skip = sorted(skip_minutes or ())
        minute_filter = " AND minute NOT IN (" + ",".join("?" * len(skip)) + ")" if skip else ""
        params: list[Any] = list(skip)

        bounds = self._query(files, f"SELECT min(ts) lo, max(ts) hi FROM telemetry WHERE true{minute_filter}", params)
        if bounds.num_rows:
            layer.observe(bounds.column("lo")[0].as_py(), bounds.column("hi")[0].as_py())

        self._ingest_phases(holding("phases"), layer, minute_filter, params)
        self._ingest_gpu_telemetry(holding("gpu_util"), layer, minute_filter, params)
        self._ingest_gpu_processes(holding("gpu_processes"), layer, minute_filter, params)
        self._ingest_topology(holding("topology"), layer, minute_filter, params)
        self._ingest_payload_streams(
            holding,
            layer,
            minute_filter,
            params,
            committed=committed,
            open_starts=open_starts,
            orphan_ends=orphan_ends,
        )

    def _ingest_phases(self, files: list[str], layer: _Layer, minute_filter: str, params: list[Any]) -> None:
        # Reading `payload_json` for every shard is the dominant cost, so GPUs come from the
        # `gpu` column (newer writers) or a (node, rank) -> GPUs map learned from a small sample.
        table = self._query(
            files,
            f"""
            SELECT node, rank, phase_name, CAST(t0 AS DOUBLE) AS p0, CAST(t1 AS DOUBLE) AS p1, gpu
            FROM telemetry WHERE stream = 'phases' AND phase_name IS NOT NULL{minute_filter}""",
            params,
        )
        if not table.num_rows:
            return
        rows = table.to_pydict()
        need = {
            (n, r)
            for n, r, g in zip(rows["node"], rows["rank"], rows["gpu"], strict=False)
            if g is None and n is not None
        }
        gpu_map = self._phase_gpu_map(files, need, minute_filter, params) if need else {}
        lanes, t0s, t1s, ptypes, ranks = [], [], [], [], []
        for node, rank, name, p0, p1, gpu in zip(
            rows["node"], rows["rank"], rows["phase_name"], rows["p0"], rows["p1"], rows["gpu"], strict=False
        ):
            if node is None or p0 is None or p1 is None or p1 < p0:
                continue
            gpus = [gpu] if gpu is not None else gpu_map.get((node, rank), [])
            ptype = self._ptype(name)
            for g in gpus:
                lane = self._lane(node, g)
                lanes.append(lane)
                t0s.append(p0)
                t1s.append(p1)
                ptypes.append(ptype)
                ranks.append(-1 if rank is None else rank)
                if rank is not None and rank >= 0:
                    self._lane_ranks.setdefault(lane, set()).add(int(rank))
        layer.phases.append(
            lane=np.asarray(lanes, np.int32),
            t0=np.asarray(t0s, np.float64),
            t1=np.asarray(t1s, np.float64),
            ptype=np.asarray(ptypes, np.int32),
            rank=np.asarray(ranks, np.int32),
        )

    def _ingest_gpu_telemetry(self, files: list[str], layer: _Layer, minute_filter: str, params: list[Any]) -> None:
        table = self._query(
            files,
            f"""
            SELECT node, gpu, ts, util, mem_mb, power_w FROM telemetry
            WHERE stream = 'gpu_util' AND node IS NOT NULL AND gpu IS NOT NULL{minute_filter}""",
            params,
        )
        if not table.num_rows:
            return
        nodes = table.column("node").to_pylist()
        gpus = table.column("gpu").to_pylist()
        lanes = np.fromiter(
            (self._lane(n, g) for n, g in zip(nodes, gpus, strict=False)), dtype=np.int32, count=len(nodes)
        )

        def col(name: str) -> np.ndarray:
            return table.column(name).to_numpy(zero_copy_only=False).astype(np.float32)

        layer.telemetry.append(
            lane=lanes,
            ts=table.column("ts").to_numpy(zero_copy_only=False),
            util=col("util"),
            mem=col("mem_mb"),
            power=col("power_w"),
        )

    def _ingest_gpu_processes(self, files: list[str], layer: _Layer, minute_filter: str, params: list[Any]) -> None:
        table = self._query(
            files,
            f"""
            SELECT node, gpu, phase_name AS pname, min(ts) AS first_ts, max(ts) AS last_ts,
                   max(mem_mb) AS mem, count(*) AS n
            FROM telemetry WHERE stream = 'gpu_processes' AND node IS NOT NULL AND gpu IS NOT NULL{minute_filter}
            GROUP BY 1, 2, 3""",
            params,
        )
        for row in table.to_pylist():
            lane = self._lane(row["node"], row["gpu"])
            key = (lane, str(row["pname"] or "?"))
            entry = layer.processes.setdefault(
                key, {"first": row["first_ts"], "last": row["last_ts"], "mem": 0.0, "n": 0}
            )
            entry["first"] = min(entry["first"], row["first_ts"])
            entry["last"] = max(entry["last"], row["last_ts"])
            entry["mem"] = max(entry["mem"], float(row["mem"] or 0))
            entry["n"] += int(row["n"])

    def _ingest_topology(self, files: list[str], layer: _Layer, minute_filter: str, params: list[Any]) -> None:
        table = self._query(
            files,
            f"SELECT ts, payload_json FROM telemetry WHERE stream = 'topology'{minute_filter}",
            params,
        )
        for row in table.to_pylist():
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, ValueError):
                continue
            layer.topology.append({"ts": float(row["ts"]), "engines": payload.get("engines") or []})
            for engine in payload.get("engines") or []:
                for node, gpu in engine.get("gpus") or []:
                    self._lane(node, gpu)

    def _ingest_payload_streams(
        self,
        holding,
        layer: _Layer,
        minute_filter: str,
        params: list[Any],
        *,
        committed: bool,
        open_starts: dict[tuple[str, str], deque[dict[str, Any]]] | None = None,
        orphan_ends: dict[tuple[str, str], deque[dict[str, Any]]] | None = None,
    ) -> None:
        # Runtime events, trajectories, and metric step bounds all decompress `payload_json`;
        # execute the three DuckDB scans concurrently to hide I/O and decompression latency.
        from concurrent.futures import ThreadPoolExecutor

        runtime_sql = f"""SELECT ts, payload_json FROM telemetry
            WHERE stream = 'runtime_events'{minute_filter} ORDER BY ts"""
        request_sql = f"""
            WITH raw AS (
              SELECT ts, operation_id AS op, sample_id,
                     json_extract_string(payload_json, ['$.kind', '$.group_index', '$.server_url',
                       '$.weight_version', '$.time_to_first_token', '$.prompt_tokens', '$.completion_tokens']) AS x
              FROM telemetry
              WHERE stream = 'trajectories' AND operation_id IS NOT NULL AND operation_id != ''{minute_filter}
            ), ev AS (
              SELECT ts, op, sample_id, x[1] AS kind, try_cast(x[2] AS BIGINT) AS grp, x[3] AS url, x[4] AS wv,
                     try_cast(x[5] AS DOUBLE) AS ttft, try_cast(x[6] AS BIGINT) AS ptok, try_cast(x[7] AS BIGINT) AS ctok
              FROM raw WHERE x[1] IN ('gen_start', 'gen_end', 'reward_start', 'reward_end')
            )
            SELECT split_part(kind, '_', 1) AS fam, op, kind, ts, sample_id AS sample, grp,
                   nullif(url, '') AS url, nullif(wv, '') AS wv, ttft, ptok, ctok
            FROM ev
            WHERE ts IS NOT NULL AND NOT isnan(ts)
            ORDER BY fam, op, ts"""
        metric_steps_sql = f"""
            SELECT step, min(ts) AS t0, max(ts) AS t1
            FROM telemetry
            WHERE stream = 'metrics' AND step IS NOT NULL AND ts IS NOT NULL
              AND coalesce(json_extract_string(payload_json, '$.step_key'), '') NOT LIKE 'synthesis/%'
              AND coalesce(json_extract_string(payload_json, '$.step_key'), '') NOT IN ('synthesis/request', 'eval/step'){minute_filter}
            GROUP BY step"""
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="timeline-ingest") as pool:
            runtime_future = pool.submit(self._query, holding("runtime_events"), runtime_sql, params)
            request_future = pool.submit(self._query, holding("trajectories"), request_sql, params)
            mstep_future = pool.submit(self._query, holding("metrics"), metric_steps_sql, params)
            runtime_table = runtime_future.result()
            table = request_future.result()
            mstep_table = mstep_future.result()

        for row in mstep_table.to_pylist():
            st, t0, t1 = row.get("step"), row.get("t0"), row.get("t1")
            if st is None or t0 is None:
                continue
            s_int, ft0 = int(st), float(t0)
            ft1 = float(t1) if t1 is not None else ft0
            prev = layer.metric_steps.get(s_int)
            layer.metric_steps[s_int] = (ft0, ft1) if prev is None else (min(prev[0], ft0), max(prev[1], ft1))
        for row in runtime_table.to_pylist():
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, ValueError):
                continue
            payload["ts"] = float(row["ts"])
            layer.runtime.append(payload)
        request_rows = table.to_pylist() if table.num_rows else []
        if request_rows or not committed:
            # The ephemeral layer always re-renders committed starts still open.
            self._pair_requests(
                request_rows,
                layer,
                committed=committed,
                open_starts=open_starts,
                orphan_ends=orphan_ends,
            )

    def _phase_gpu_map(
        self, files: list[str], need: set[tuple[str, int | None]], minute_filter: str, params: list[Any]
    ) -> dict[tuple[str, int | None], list[int]]:
        """Learn which GPUs each (node, rank) phase covers."""
        found: dict[tuple[str, int | None], set[tuple[int, ...]]] = {}
        step = max(1, len(files) // 24)
        samples = [files[i] for i in range(0, len(files), step)] + files[-2:]
        for subset in (sorted(set(samples)), files):
            table = self._query(
                subset,
                f"""
                SELECT DISTINCT node, rank, json_extract_string(payload_json, '$.gpus') AS g
                FROM telemetry WHERE stream = 'phases' AND gpu IS NULL{minute_filter}""",
                params,
            )
            for node, rank, text in zip(*table.to_pydict().values(), strict=False):
                try:
                    gpus = tuple(int(x) for x in json.loads(text or "[]"))
                except (TypeError, ValueError):
                    continue
                if gpus:
                    found.setdefault((node, rank), set()).add(gpus)
            unresolved = {key for key in need if len(found.get(key, ())) != 1}
            if not unresolved or subset is files:
                break
            # an ambiguous or unseen key needs every payload: fall back to the full scan
            found = {}
        return {key: sorted({g for option in options for g in option}) for key, options in found.items()}

    def _pair_op_events(
        self,
        events: list[dict[str, Any]],
        open_q: deque[dict[str, Any]],
        orphan_q: deque[dict[str, Any]],
        closed: list[dict[str, Any]],
    ) -> None:
        events.sort(key=lambda r: float(r["ts"]))
        idx = 0
        total = len(events)
        while idx < total:
            cur_ts = float(events[idx]["ts"])
            starts: deque[dict[str, Any]] = deque()
            ends: deque[dict[str, Any]] = deque()
            while idx < total and float(events[idx]["ts"]) == cur_ts:
                ev = events[idx]
                if str(ev["kind"]).endswith("_start"):
                    starts.append({**ev, "t0": cur_ts, "t1": None})
                else:
                    ends.append({**ev, "t0": None, "t1": cur_ts})
                idx += 1

            while open_q and ends and open_q[0]["t0"] <= cur_ts:
                closed.append(self._join(open_q.popleft(), ends.popleft()))
            while starts and ends:
                closed.append(self._join(starts.popleft(), ends.popleft()))
            for st in starts:
                end = _pop_earliest_orphan_end(orphan_q, st["t0"])
                if end is not None:
                    closed.append(self._join(st, end))
                else:
                    _insert_sorted(open_q, st, "t0")
            for ed in ends:
                _insert_sorted(orphan_q, ed, "t1")

    def _pair_requests(
        self,
        rows: list[dict[str, Any]],
        layer: _Layer,
        *,
        committed: bool,
        open_starts: dict[tuple[str, str], deque[dict[str, Any]]] | None = None,
        orphan_ends: dict[tuple[str, str], deque[dict[str, Any]]] | None = None,
    ) -> None:
        closed: list[dict[str, Any]] = []
        if open_starts is None:
            open_starts = {op: deque(q) for op, q in self._open_starts.items()}
        if orphan_ends is None:
            orphan_ends = {op: deque(q) for op, q in self._orphan_ends.items()}

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            key = (row.get("fam") or "gen", row["op"])
            grouped.setdefault(key, []).append(row)

        for key, events in grouped.items():
            open_q = open_starts.setdefault(key, deque())
            orphan_q = orphan_ends.setdefault(key, deque())
            self._pair_op_events(events, open_q, orphan_q, closed)
            if not open_q:
                open_starts.pop(key, None)
            if not orphan_q:
                orphan_ends.pop(key, None)

        if not committed:
            # Starts that are still open (committed or head) render as in-flight.
            closed.extend(dict(row, t1=float("nan")) for q in open_starts.values() for row in q)
        if closed:
            layer.requests.append(**self._request_columns(closed))

    @staticmethod
    def _join(start: dict[str, Any], end: dict[str, Any]) -> dict[str, Any]:
        merged = dict(start)
        merged["t1"] = end["t1"]
        for key in ("url", "wv", "ttft", "ctok", "grp", "ptok"):
            if end.get(key) is not None:
                merged[key] = end[key]
        if merged.get("sample") is None and end.get("sample") is not None:
            merged["sample"] = end["sample"]
        return merged

    def _request_columns(self, rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        def num(key: str, default: float) -> list[float]:
            return [default if row.get(key) is None else row[key] for row in rows]

        return {
            "t0": np.asarray(num("t0", math.nan), dtype=np.float64),
            "t1": np.asarray(num("t1", math.nan), dtype=np.float64),
            "ttft": np.asarray(num("ttft", math.nan), dtype=np.float32),
            "ptok": np.asarray(num("ptok", -1), dtype=np.int32),
            "ctok": np.asarray(num("ctok", -1), dtype=np.int32),
            "sample": np.asarray(num("sample", -1), dtype=np.int64),
            "group": np.asarray(num("grp", -1), dtype=np.int64),
            "url": np.asarray([self._url(row.get("url")) for row in rows], dtype=np.int32),
            "wv": np.asarray(
                [(_as_int(row.get("wv")) if _as_int(row.get("wv")) is not None else -1) for row in rows],
                dtype=np.int64,
            ),
            "op": np.asarray([self._op(row["op"]) for row in rows], dtype=np.int64),
            "fam": np.asarray(
                [FAMILY_REWARD if row.get("fam") == "reward" else FAMILY_GEN for row in rows], dtype=np.int8
            ),
        }

    def _refresh_terminal_outcomes(self) -> None:
        try:
            connection = self.parquet.connect(read_only=True)
        except Exception:  # noqa: BLE001
            logger.debug("Could not open catalog for terminal outcomes (%s)", self.parquet.run_id, exc_info=True)
            return
        try:
            rows = connection.execute(
                "SELECT sample_id, outcome FROM terminal_index WHERE run_id=? AND eval_name IS NULL",
                [self.parquet.run_id],
            ).fetchall()
        except Exception:  # noqa: BLE001 - older catalogs have no terminal index
            logger.debug("terminal_index unavailable for run %s", self.parquet.run_id, exc_info=True)
            rows = []
        finally:
            connection.close()
        self._terminal_outcomes = {int(sample): str(outcome) for sample, outcome in rows if sample is not None}
        samples = [sample for sample in self._terminal_outcomes if sample >= 0]
        if samples and max(samples) < 50_000_000:
            lut = np.full(max(samples) + 1, REQ_PENDING, dtype=np.int32)
            for sample, outcome in self._terminal_outcomes.items():
                if sample >= 0:
                    lut[sample] = _OUTCOME_STATUS.get(outcome, REQ_PENDING)
            self._terminal_lut = lut
        else:
            self._terminal_lut = None
