"""Pure columnar readers over ParquetCatalog (zero UI/API projection logic)."""

from __future__ import annotations

import json
import logging
from typing import Any

import duckdb

from venus_insight.storage.catalog import ParquetCatalog

logger = logging.getLogger(__name__)


class RunReader:
    def __init__(self, catalog: ParquetCatalog) -> None:
        self.catalog = catalog

    def read_metrics_records(self) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="metrics")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            "SELECT ts, step, payload_json FROM telemetry WHERE stream = 'metrics' ORDER BY ts, sequence",
            as_arrow=False,
            retry_live_stream="metrics",
        )
        out: list[dict[str, Any]] = []
        for ts, step, payload_json in rows:
            if not payload_json:
                continue
            try:
                p = json.loads(payload_json)
            except (TypeError, ValueError):
                continue
            if isinstance(p, dict) and isinstance(p.get("metrics"), dict):
                p.setdefault("ts", ts)
                if step is not None:
                    p.setdefault("step", int(step))
                out.append(p)
        return out

    def read_terminal_index(
        self,
        *,
        step: int | None = None,
        outcome: str | None = None,
        group_id: int | None = None,
        min_reward: float | None = None,
        max_reward: float | None = None,
        sample_ids: list[int] | None = None,
        prompt_hash: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        if not self.catalog.catalog_path.exists():
            return ([], 0)
        clauses = ["run_id = ?"]
        params: list[Any] = [self.catalog.run_id]
        if step is not None:
            clauses.append("trainer_step = ?")
            params.append(step)
        if outcome:
            clauses.append("outcome = ?")
            params.append(outcome)
        if group_id is not None:
            clauses.append("group_id = ?")
            params.append(group_id)
        if min_reward is not None:
            clauses.append("reward >= ?")
            params.append(min_reward)
        if max_reward is not None:
            clauses.append("reward <= ?")
            params.append(max_reward)
        if sample_ids is not None:
            if not sample_ids:
                return ([], 0)
            placeholders = ",".join("?" * len(sample_ids))
            clauses.append(f"sample_id IN ({placeholders})")
            params.extend(int(x) for x in sample_ids)
        where = " AND ".join(clauses)

        con = self.catalog.connect(read_only=True)
        try:
            existing_cols = {str(r[0]) for r in con.execute("DESCRIBE terminal_index").fetchall()}
            has_ph = "prompt_hash" in existing_cols
            if prompt_hash:
                if not has_ph:
                    return ([], 0)
                clauses.append("prompt_hash = ?")
                params.append(prompt_hash)
                where = " AND ".join(clauses)
            # If the run has rollout:* terminal rows, hide orphan harness:* duplicates (which use
            # separate hashed sample_ids and lack trainer_step/token counts), including under search/truncated.
            if step is None:
                has_rollout = con.execute(
                    "SELECT 1 FROM terminal_index WHERE run_id = ? AND record_id NOT LIKE 'harness:%' LIMIT 1",
                    [self.catalog.run_id],
                ).fetchone()
                if has_rollout:
                    clauses.append("record_id NOT LIKE 'harness:%'")
                    where = " AND ".join(clauses)
            total = int(con.execute(f"SELECT count(*) FROM terminal_index WHERE {where}", params).fetchone()[0])
            cols = [
                "record_id", "ts", "trainer_step", "sample_id", "group_id", "outcome",
                "eval_name", "eval_step", "environment", "label", "reward", "reward_metrics",
                "prompt_tokens", "response_tokens", "total_tokens", "rollout_id",
            ]
            if has_ph:
                cols.append("prompt_hash")
            rows = con.execute(
                f"SELECT {', '.join(cols)} FROM terminal_index WHERE {where} ORDER BY trainer_step DESC NULLS LAST, sample_id ASC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        except (duckdb.Error, TypeError, ValueError):
            logger.warning("Failed reading terminal_index for run %s", self.catalog.run_id, exc_info=True)
            return ([], 0)
        finally:
            con.close()

        items = [dict(zip(cols, r)) for r in rows]
        return (items, total)

    def read_sample_terminal_payloads(self, sample_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not sample_ids:
            return {}
        files = self.catalog.all_files_with_live(stream="sample_terminals")
        if not files:
            return {}
        placeholders = ",".join("?" * len(sample_ids))
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT sample_id, payload_json FROM telemetry WHERE stream = 'sample_terminals' AND sample_id IN ({placeholders}) ORDER BY ts DESC",
            [int(s) for s in sample_ids],
            as_arrow=False,
            retry_live_stream="sample_terminals",
        )
        out: dict[int, dict[str, Any]] = {}
        for sid, pj in rows:
            if sid is None or int(sid) in out or not pj:
                continue
            try:
                out[int(sid)] = json.loads(pj)
            except (TypeError, ValueError):
                continue
        return out

    def read_all_sample_terminal_segments(self, sample_id: int) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="sample_terminals")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            "SELECT ts, payload_json FROM telemetry WHERE stream = 'sample_terminals' AND sample_id = ? ORDER BY ts ASC",
            [int(sample_id)],
            as_arrow=False,
            retry_live_stream="sample_terminals",
        )
        seen: set[tuple[str, str, int | None, int | None]] = set()
        out: list[dict[str, Any]] = []
        for _ts, pj in rows:
            if not pj:
                continue
            try:
                obj = json.loads(pj)
            except (TypeError, ValueError):
                continue
            if not isinstance(obj, dict):
                continue
            key = (
                str(obj.get("prompt") or "")[:256],
                str(obj.get("response") or "")[:256],
                obj.get("prompt_tokens"),
                obj.get("response_tokens"),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(obj)
        return out

    def filter_terminal_sample_ids(
        self,
        *,
        search: str | None = None,
        truncated: bool | None = None,
    ) -> list[int] | None:
        """Push text search & truncated filtering into DuckDB over sample_terminals before pagination."""
        q = (search or "").strip()
        if not q and truncated is None:
            return None
        files = self.catalog.all_files_with_live(stream="sample_terminals")
        if not files:
            return []
        clauses = ["stream = 'sample_terminals'", "sample_id IS NOT NULL"]
        params: list[Any] = []
        if q:
            like = f"%{q}%"
            clauses.append(
                "(CAST(sample_id AS VARCHAR) = ? "
                "OR coalesce(json_extract_string(payload_json, '$.prompt'), '') ILIKE ? "
                "OR coalesce(json_extract_string(payload_json, '$.response'), '') ILIKE ?)"
            )
            params.extend([q, like, like])
        if truncated is True:
            clauses.append(
                "(coalesce(CAST(json_extract(payload_json, '$.truncated') AS BOOLEAN), FALSE) "
                "OR coalesce(json_extract_string(payload_json, '$.sample_status'), '') IN ('truncated', 'length_limit'))"
            )
        elif truncated is False:
            clauses.append(
                "NOT (coalesce(CAST(json_extract(payload_json, '$.truncated') AS BOOLEAN), FALSE) "
                "OR coalesce(json_extract_string(payload_json, '$.sample_status'), '') IN ('truncated', 'length_limit'))"
            )
        where = " AND ".join(clauses)
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT DISTINCT sample_id FROM telemetry WHERE {where}",
            params,
            as_arrow=False,
            retry_live_stream="sample_terminals",
        )
        return [int(r[0]) for r in rows if r and r[0] is not None]

    def read_sample_facts(self, sample_id: int) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="sample_train_facts")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            "SELECT payload_json FROM telemetry WHERE stream = 'sample_train_facts' AND sample_id = ? ORDER BY ts",
            [int(sample_id)],
            as_arrow=False,
            retry_live_stream="sample_train_facts",
        )
        out: list[dict[str, Any]] = []
        for (pj,) in rows:
            if not pj:
                continue
            try:
                out.append(json.loads(pj))
            except (TypeError, ValueError):
                continue
        return out

    def read_topology_snapshots(self) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="topology")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            "SELECT payload_json FROM telemetry WHERE stream = 'topology' ORDER BY ts DESC LIMIT 20",
            as_arrow=False,
            retry_live_stream="topology",
        )
        out = []
        for (pj,) in rows:
            if pj:
                try:
                    out.append(json.loads(pj))
                except (TypeError, ValueError):
                    logger.debug("Skipping malformed JSON payload in run %s", self.catalog.run_id)
        return out

    def read_runtime_events(self, *, limit: int = 200) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="runtime_events")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT payload_json FROM telemetry WHERE stream = 'runtime_events' ORDER BY ts DESC LIMIT {int(limit)}",
            as_arrow=False,
            retry_live_stream="runtime_events",
        )
        out = []
        for (pj,) in rows:
            if pj:
                try:
                    out.append(json.loads(pj))
                except (TypeError, ValueError):
                    logger.debug("Skipping malformed JSON payload in run %s", self.catalog.run_id)
        return out

    def read_gpu_summary(self) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="gpu_util")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            """
            SELECT node, gpu,
                   avg(CAST(util AS DOUBLE)) AS avg_util,
                   max(CAST(util AS DOUBLE)) AS max_util,
                   avg(CAST(mem_mb AS DOUBLE)) AS avg_mem_mb,
                   max(CAST(mem_mb AS DOUBLE)) AS max_mem_mb,
                   avg(CAST(power_w AS DOUBLE)) AS avg_power_w,
                   max(ts) AS last_ts,
                   count(*) AS samples
            FROM telemetry
            WHERE stream = 'gpu_util' AND node IS NOT NULL AND gpu IS NOT NULL
            GROUP BY node, gpu
            ORDER BY node, gpu
            """,
            as_arrow=False,
            retry_live_stream="gpu_util",
        )
        return [
            {
                "node": r[0],
                "gpu": int(r[1]),
                "avg_util": round(float(r[2] or 0), 1),
                "max_util": round(float(r[3] or 0), 1),
                "avg_mem_mb": round(float(r[4] or 0), 0),
                "max_mem_mb": round(float(r[5] or 0), 0),
                "avg_power_w": round(float(r[6] or 0), 1),
                "last_ts": r[7],
                "samples": int(r[8]),
            }
            for r in rows
        ]

    def read_engine_metrics_summary(self) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="engine_series")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            """
            SELECT addr, metric_name,
                   arg_max(CAST(value_f64 AS DOUBLE), ts) AS latest,
                   avg(CAST(value_f64 AS DOUBLE)) AS mean,
                   max(CAST(value_f64 AS DOUBLE)) AS max_val,
                   max(ts) AS last_ts,
                   count(*) AS samples
            FROM telemetry
            WHERE stream = 'engine_series' AND metric_name IS NOT NULL
            GROUP BY addr, metric_name
            ORDER BY addr, metric_name
            """,
            as_arrow=False,
            retry_live_stream="engine_series",
        )
        return [
            {
                "addr": r[0] or "unknown",
                "metric": r[1],
                "latest": float(r[2]) if r[2] is not None else None,
                "mean": float(r[3]) if r[3] is not None else None,
                "max": float(r[4]) if r[4] is not None else None,
                "last_ts": r[5],
                "samples": int(r[6]),
            }
            for r in rows
        ]

    def read_agent_steps(
        self,
        *,
        sample_id: int | None = None,
        tool_name: str | None = None,
        status: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream="agent_steps")
        if not files:
            return []
        clauses = ["stream = 'agent_steps'"]
        params: list[Any] = []
        if sample_id is not None:
            clauses.append("sample_id = ?")
            params.append(int(sample_id))
        if tool_name:
            clauses.append("json_extract_string(payload_json, '$.tool_name') = ?")
            params.append(tool_name)
        if status:
            clauses.append("json_extract_string(payload_json, '$.status') = ?")
            params.append(status)
        where = " AND ".join(clauses)
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT ts, sample_id, step, payload_json FROM telemetry WHERE {where} ORDER BY ts ASC LIMIT ?",
            [*params, int(limit)],
            as_arrow=False,
            retry_live_stream="agent_steps",
        )
        out: list[dict[str, Any]] = []
        for ts, sid, step, pj in rows:
            if not pj:
                continue
            try:
                d = json.loads(pj)
            except (TypeError, ValueError):
                continue
            if isinstance(d, dict):
                d.setdefault("ts", ts)
                if sid is not None:
                    d.setdefault("sample_id", int(sid))
                if step is not None:
                    d.setdefault("trainer_step", int(step))
                out.append(d)
        out.sort(key=lambda x: (int(x.get("turn_index") or 0), float(x.get("t0") or x.get("ts") or 0.0)))
        return out

    def read_agent_step_counts(self, sample_ids: list[int]) -> dict[int, int]:
        if not sample_ids:
            return {}
        files = self.catalog.all_files_with_live(stream="agent_steps")
        if not files:
            return {}
        placeholders = ",".join("?" * len(sample_ids))
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT sample_id, count(*) FROM telemetry WHERE stream = 'agent_steps' AND sample_id IN ({placeholders}) GROUP BY sample_id",
            [int(x) for x in sample_ids],
            as_arrow=False,
            retry_live_stream="agent_steps",
        )
        return {int(sid): int(cnt) for sid, cnt in rows if sid is not None}

    def read_stream_payloads(
        self,
        stream: str,
        *,
        step: int | None = None,
        limit: int = 50000,
        newest_first: bool = False,
    ) -> list[dict[str, Any]]:
        files = self.catalog.all_files_with_live(stream=stream)
        if not files:
            return []
        clauses = ["stream = ?"]
        params: list[Any] = [stream]
        if step is not None:
            clauses.append("step = ?")
            params.append(int(step))
        where = " AND ".join(clauses)
        order = "DESC" if newest_first else "ASC"
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT ts, sample_id, step, payload_json FROM telemetry WHERE {where} ORDER BY ts {order} LIMIT ?",
            [*params, int(limit)],
            as_arrow=False,
            retry_live_stream=stream,
        )
        out: list[dict[str, Any]] = []
        for ts, sid, st, pj in rows:
            if not pj:
                continue
            try:
                d = json.loads(pj)
            except (TypeError, ValueError):
                continue
            if isinstance(d, dict):
                d.setdefault("ts", ts)
                if sid is not None:
                    d.setdefault("sample_id", int(sid))
                if st is not None:
                    d.setdefault("trainer_step", int(st))
                out.append(d)
        return out

    def read_parity_facts(self, *, step: int | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        out = self.read_stream_payloads("parity_facts", step=step, limit=limit, newest_first=True)
        out.sort(key=lambda x: (int(x.get("trainer_step") or 0), float(x.get("ts") or 0.0)))
        return out

    def read_buffer_events(self, *, step: int | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        out = self.read_stream_payloads("buffer_events", step=step, limit=limit, newest_first=True)
        out.sort(key=lambda x: (int(x.get("trainer_step") or 0), float(x.get("ts") or 0.0)))
        return out


    def read_logs(
        self,
        *,
        level: str | None = None,
        component: str | None = None,
        node: str | None = None,
        rank: int | None = None,
        step: int | None = None,
        search: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        order: str = "desc",
        limit: int = 200,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        files = self.catalog.all_files_with_live(stream="logs")
        if not files:
            return 0, []
        clauses = ["stream = 'logs'"]
        params: list[Any] = []
        if level:
            clauses.append("UPPER(COALESCE(json_extract_string(payload_json, '$.level'), 'INFO')) = UPPER(?)")
            params.append(level)
        if component:
            clauses.append("COALESCE(json_extract_string(payload_json, '$.component'), role, '') = ?")
            params.append(component)
        if node:
            clauses.append("COALESCE(node, json_extract_string(payload_json, '$.node'), '') = ?")
            params.append(node)
        if rank is not None:
            clauses.append("rank = ?")
            params.append(int(rank))
        if step is not None:
            clauses.append("step = ?")
            params.append(int(step))
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(float(since_ts))
        if until_ts is not None:
            clauses.append("ts <= ?")
            params.append(float(until_ts))
        if search:
            pat = f"%{search}%"
            clauses.append(
                "(COALESCE(json_extract_string(payload_json, '$.message'), '') ILIKE ? "
                "OR COALESCE(json_extract_string(payload_json, '$.logger_name'), '') ILIKE ? "
                "OR COALESCE(json_extract_string(payload_json, '$.component'), '') ILIKE ? "
                "OR COALESCE(payload_json, '') ILIKE ?)"
            )
            params.extend([pat, pat, pat, pat])
        where = " AND ".join(clauses)
        dir_sql = "ASC" if str(order).lower() == "asc" else "DESC"

        total_rows = self.catalog.execute_over_shards(
            files,
            f"SELECT count(*) FROM telemetry WHERE {where}",
            params,
            as_arrow=False,
            retry_live_stream="logs",
        )
        total = int(total_rows[0][0]) if total_rows else 0
        if total == 0:
            return 0, []

        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT ts, sequence, step, node, rank, role, payload_json FROM telemetry "
            f"WHERE {where} ORDER BY ts {dir_sql}, sequence {dir_sql} LIMIT ? OFFSET ?",
            [*params, int(limit), int(offset)],
            as_arrow=False,
            retry_live_stream="logs",
        )
        items: list[dict[str, Any]] = []
        for ts, seq, st, nd, rk, rl, pj in rows:
            try:
                d = json.loads(pj) if pj else {}
            except (TypeError, ValueError):
                d = {}
            if not isinstance(d, dict):
                d = {}
            items.append(
                {
                    "ts": float(d.get("ts") if d.get("ts") is not None else ts),
                    "sequence": int(seq) if seq is not None else 0,
                    "level": str(d.get("level") or "INFO").upper(),
                    "message": str(d.get("message") or ""),
                    "component": str(d.get("component") or rl or "trainer"),
                    "logger_name": str(d.get("logger_name") or ""),
                    "node": str(d.get("node") or nd or ""),
                    "rank": int(d["rank"]) if d.get("rank") is not None else (int(rk) if rk is not None else None),
                    "step": int(d["step"]) if d.get("step") is not None else (int(st) if st is not None else None),
                    "fields": d.get("fields") if isinstance(d.get("fields"), dict) else {},
                }
            )
        return total, items

    def read_log_facets(self) -> dict[str, Any]:
        files = self.catalog.all_files_with_live(stream="logs")
        if not files:
            return {"total": 0, "levels": {}, "components": {}, "nodes": {}, "ranks": []}

        lvl_rows = self.catalog.execute_over_shards(
            files,
            "SELECT UPPER(COALESCE(json_extract_string(payload_json, '$.level'), 'INFO')) AS k, count(*) "
            "FROM telemetry WHERE stream = 'logs' GROUP BY k",
            as_arrow=False,
            retry_live_stream="logs",
        )
        comp_rows = self.catalog.execute_over_shards(
            files,
            "SELECT COALESCE(json_extract_string(payload_json, '$.component'), role, 'trainer') AS k, count(*) "
            "FROM telemetry WHERE stream = 'logs' GROUP BY k ORDER BY count(*) DESC LIMIT 64",
            as_arrow=False,
            retry_live_stream="logs",
        )
        node_rows = self.catalog.execute_over_shards(
            files,
            "SELECT COALESCE(node, json_extract_string(payload_json, '$.node'), '') AS k, count(*) "
            "FROM telemetry WHERE stream = 'logs' GROUP BY k ORDER BY count(*) DESC LIMIT 128",
            as_arrow=False,
            retry_live_stream="logs",
        )
        rank_rows = self.catalog.execute_over_shards(
            files,
            "SELECT DISTINCT rank FROM telemetry WHERE stream = 'logs' AND rank IS NOT NULL ORDER BY rank ASC LIMIT 128",
            as_arrow=False,
            retry_live_stream="logs",
        )
        levels = {str(k): int(c) for k, c in lvl_rows if k}
        components = {str(k): int(c) for k, c in comp_rows if k}
        nodes = {str(k): int(c) for k, c in node_rows if k}
        ranks = [int(r[0]) for r in rank_rows if r[0] is not None]
        total = sum(levels.values())
        return {
            "total": total,
            "levels": levels,
            "components": components,
            "nodes": nodes,
            "ranks": ranks,
        }


    def read_phase_step_stats(self) -> list[dict[str, Any]]:
        """Exact per-(step, role, phase_name) duration stats across all ranks/nodes via DuckDB."""
        files = self.catalog.all_files_with_live(stream="phases")
        if not files:
            return []
        rows = self.catalog.execute_over_shards(
            files,
            "SELECT step, COALESCE(role, 'actor'), COALESCE(phase_name, 'unknown'), "
            "MIN(t0), MAX(t1), MIN(t1 - t0), AVG(t1 - t0), MAX(t1 - t0), COUNT(*) "
            "FROM telemetry WHERE stream = 'phases' AND t0 IS NOT NULL AND t1 IS NOT NULL AND t1 > t0 "
            "GROUP BY 1, 2, 3 ORDER BY 1 ASC NULLS LAST",
            as_arrow=False,
            retry_live_stream="phases",
        )
        return [
            {
                "step": int(r[0]) if r[0] is not None else None,
                "role": str(r[1]),
                "phase_name": str(r[2]),
                "min_t0": float(r[3]),
                "max_t1": float(r[4]),
                "min_dur": float(r[5]),
                "mean_dur": float(r[6]),
                "max_dur": float(r[7]),
                "count": int(r[8]),
            }
            for r in rows
        ]

    def read_phase_lane_spans(self, *, max_lanes: int = 64) -> tuple[int, int, list[tuple[str, str, str, float, float]]]:
        """Return (total_lanes, sampled_lanes, [(lane_key, role, phase_name, t0, t1), ...]) deterministically."""
        files = self.catalog.all_files_with_live(stream="phases")
        if not files:
            return 0, 0, []
        lane_rows = self.catalog.execute_over_shards(
            files,
            "SELECT DISTINCT COALESCE(node, '') AS nd, COALESCE(rank, gpu, 0) AS rid "
            "FROM telemetry WHERE stream = 'phases' AND t0 IS NOT NULL AND t1 IS NOT NULL AND t1 > t0 "
            "ORDER BY nd ASC, rid ASC",
            as_arrow=False,
            retry_live_stream="phases",
        )
        all_lanes = [(str(r[0]), int(r[1])) for r in lane_rows]
        total_lanes = len(all_lanes)
        if total_lanes == 0:
            return 0, 0, []
        if total_lanes <= max_lanes:
            chosen = all_lanes
        else:
            stride = total_lanes / max_lanes
            chosen = [all_lanes[min(total_lanes - 1, int(i * stride))] for i in range(max_lanes)]
        chosen_set = set(chosen)
        chosen_nodes = sorted({nd for nd, _ in chosen})
        placeholders = ",".join("?" * len(chosen_nodes))
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT COALESCE(node, ''), COALESCE(rank, gpu, 0), COALESCE(role, 'actor'), "
            f"COALESCE(phase_name, 'unknown'), t0, t1 "
            f"FROM telemetry WHERE stream = 'phases' AND t0 IS NOT NULL AND t1 IS NOT NULL AND t1 > t0 "
            f"AND COALESCE(node, '') IN ({placeholders}) ORDER BY t0 ASC",
            chosen_nodes,
            as_arrow=False,
            retry_live_stream="phases",
        )
        spans: list[tuple[str, str, str, float, float]] = []
        for nd, rid, role, pname, t0, t1 in rows:
            key_pair = (str(nd), int(rid))
            if key_pair in chosen_set:
                spans.append((f"{key_pair[0]}:{key_pair[1]}", str(role), str(pname), float(t0), float(t1)))
        return total_lanes, len(chosen), spans


    def read_probes(
        self,
        *,
        name: str | None = None,
        step: int | None = None,
        sample_id: int | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Read ad-hoc probe() records emitted via CustomFact (fact_type LIKE 'probe:%')."""
        files = self.catalog.all_files_with_live(stream="sample_train_facts")
        if not files:
            return []
        clauses = ["stream = 'sample_train_facts'"]
        params: list[Any] = []
        if name:
            clauses.append("json_extract_string(payload_json, '$.fact_type') = ?")
            params.append(f"probe:{name}")
        else:
            clauses.append("COALESCE(json_extract_string(payload_json, '$.fact_type'), '') LIKE 'probe:%'")
        if step is not None:
            clauses.append("step = ?")
            params.append(int(step))
        if sample_id is not None:
            clauses.append("sample_id = ?")
            params.append(int(sample_id))
        where = " AND ".join(clauses)
        rows = self.catalog.execute_over_shards(
            files,
            f"SELECT ts, step, sample_id, payload_json FROM telemetry WHERE {where} ORDER BY ts DESC LIMIT ?",
            [*params, int(limit)],
            as_arrow=False,
            retry_live_stream="sample_train_facts",
        )
        out: list[dict[str, Any]] = []
        for ts, st, sid, pj in rows:
            if not pj:
                continue
            try:
                d = json.loads(pj)
            except (TypeError, ValueError):
                continue
            if not isinstance(d, dict):
                continue
            ft = str(d.get("fact_type") or "")
            probe_name = ft[6:] if ft.startswith("probe:") else ft
            out.append(
                {
                    "record_id": d.get("record_id"),
                    "name": probe_name,
                    "ts": float(d.get("ts") if d.get("ts") is not None else ts),
                    "step": int(d["trainer_step"]) if d.get("trainer_step") is not None else (int(st) if st is not None else None),
                    "sample_id": int(d["sample_id"]) if d.get("sample_id") is not None else (int(sid) if sid is not None else None),
                    "stage": d.get("producer_stage") or "probe",
                    "data": {k: v for k, v in d.items() if k not in {"record_id", "ts", "fact_type", "sample_id", "trainer_step", "rollout_id", "producer_stage", "schema_version"}},
                }
            )
        out.reverse()
        return out
