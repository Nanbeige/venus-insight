"""Self-describing run schema and sandboxed multi-run DuckDB SQL query endpoint."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb

from venus_insight.schema.errors import SqlValidationError
from venus_insight.storage.catalog import (
    _CONCURRENCY,
    _DUCKDB_MEM_LIMIT,
    RunHandle,
    RunRegistry,
    query_slot,
)
from venus_insight.storage.reader import RunReader

logger = logging.getLogger(__name__)

_ALLOWED_STATEMENT_TYPES = frozenset(
    {
        duckdb.StatementType.SELECT,
        duckdb.StatementType.EXPLAIN,
        duckdb.StatementType.PRAGMA,
        duckdb.StatementType.CREATE,
    }
)
_TEMP_CREATE_RE = re.compile(
    r"^CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP|TEMPORARY)\s+(?:TABLE|VIEW)\b",
    re.IGNORECASE,
)

_TERMINAL_INDEX_COLS = (
    "run_id",
    "record_id",
    "ts",
    "minute",
    "revision",
    "trainer_step",
    "sample_id",
    "group_id",
    "outcome",
    "eval_name",
    "eval_step",
    "environment",
    "label",
    "reward",
    "reward_metrics",
    "prompt_tokens",
    "response_tokens",
    "total_tokens",
    "rollout_id",
    "prompt_hash",
)
_FACT_INDEX_COLS = (
    "run_id",
    "record_id",
    "ts",
    "schema_version",
    "fact_type",
    "trainer_step",
    "sample_id",
    "rollout_id",
    "raw_reward",
    "reward",
    "advantage_masked_sum",
    "advantage_masked_squared_sum",
    "advantage_masked_count",
    "advantage_min",
    "advantage_max",
    "advantage_values_truncated",
    "producer_stage",
    "dp_rank",
    "cp_rank",
    "cp_size",
    "teacher_values_truncated",
)


def _fetch_arrow(cursor: duckdb.DuckDBPyConnection):
    if hasattr(cursor, "to_arrow_table"):
        return cursor.to_arrow_table()
    return cursor.fetch_arrow_table()


def _json_cell(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _quote_sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _strip_leading_sql_comments(sql: str) -> str:
    """Strip leading whitespace, `--` line comments, and `/* ... */` block comments."""
    s = sql.lstrip()
    while True:
        if s.startswith("--"):
            nl = s.find("\n")
            s = "" if nl == -1 else s[nl + 1 :].lstrip()
        elif s.startswith("/*"):
            end = s.find("*/", 2)
            if end == -1:
                return ""
            s = s[end + 2 :].lstrip()
        else:
            return s


def _validate_statements(con: duckdb.DuckDBPyConnection, sql: str) -> None:
    """Reject non-read-only or non-temporary DDL statements using DuckDB's parser."""
    stmts = con.extract_statements(sql)
    if not stmts:
        raise SqlValidationError("SQL query must contain at least one statement")
    for stmt in stmts:
        if stmt.type not in _ALLOWED_STATEMENT_TYPES:
            raise SqlValidationError(f"SQL statement type {stmt.type.name} is not allowed in read-only mode")
        if stmt.type == duckdb.StatementType.CREATE:
            cleaned = _strip_leading_sql_comments(stmt.query)
            if not _TEMP_CREATE_RE.match(cleaned):
                raise SqlValidationError("Only TEMP/TEMPORARY TABLE or VIEW creation is allowed")


def _configure_resource_limits(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"SET threads TO {min(4, _CONCURRENCY)}")
    con.execute(f"SET memory_limit = '{_DUCKDB_MEM_LIMIT}'")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET allow_community_extensions = false")
    con.execute("SET autoinstall_known_extensions = false")
    con.execute("SET autoload_known_extensions = false")


def _configure_sandbox(con: duckdb.DuckDBPyConnection, runs: list[RunHandle]) -> None:
    """Lock DuckDB external file access strictly to the mounted run root directories."""
    allowed_dirs = sorted({str(r.root.resolve()) for r in runs})
    dirs_sql = ", ".join(_quote_sql_str(d) for d in allowed_dirs)
    con.execute(f"SET allowed_directories = [{dirs_sql}]")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")


def _load_catalog_index_tables(
    runs: list[RunHandle],
    *,
    need_terminal: bool,
    need_fact: bool,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[Any], list[Any]]:
    term_tables: list[Any] = []
    fact_tables: list[Any] = []
    for run in runs:
        if cancel_check is not None and cancel_check():
            raise duckdb.InterruptException("SQL query timed out while mounting views")
        if not run.catalog.catalog_path.exists():
            continue
        rc = run.catalog.connect(read_only=True)
        rid_lit = _quote_sql_str(run.run_id)
        try:
            if need_terminal:
                t_cols = {str(r[0]) for r in rc.execute("DESCRIBE terminal_index").fetchall()}
                has_ph = "prompt_hash" in t_cols
                rest_t = ", ".join(c for c in _TERMINAL_INDEX_COLS[1:] if c != "prompt_hash")
                ph_expr = "COALESCE(prompt_hash, '')" if has_ph else "''"
                tbl = _fetch_arrow(
                    rc.execute(
                        f"SELECT {rid_lit} AS run_id, {rest_t}, {ph_expr} AS prompt_hash FROM terminal_index"
                    )
                )
                if tbl.num_rows > 0:
                    term_tables.append(tbl)
            if need_fact:
                rest_f = ", ".join(_FACT_INDEX_COLS[1:])
                ftbl = _fetch_arrow(
                    rc.execute(f"SELECT {rid_lit} AS run_id, {rest_f} FROM fact_index")
                )
                if ftbl.num_rows > 0:
                    fact_tables.append(ftbl)
        except Exception:
            logger.warning("Failed mounting catalog index tables for run %s", run.run_id, exc_info=True)
        finally:
            rc.close()
    return term_tables, fact_tables


def _mount_views(
    con: duckdb.DuckDBPyConnection,
    runs: list[RunHandle],
    *,
    need_terminal: bool = True,
    need_fact: bool = True,
    cancel_check: Callable[[], bool] | None = None,
    mounted_live: set[str] | None = None,
) -> set[str]:
    """Create unified views (telemetry, terminal_index, fact_index) across selected runs.

    Populates `mounted_live` before executing `CREATE VIEW` so callers can detect live-head unlink races.
    """
    import pyarrow as pa

    telemetry_parts: list[str] = []
    if mounted_live is None:
        mounted_live = set()
    for run in runs:
        if cancel_check is not None and cancel_check():
            raise duckdb.InterruptException("SQL query timed out while mounting views")
        files = run.catalog.all_files_with_live()
        if not files:
            continue
        live_resolved = str(run.catalog.live_head_path.resolve())
        for f in files:
            if f == live_resolved or Path(f).resolve() == run.catalog.live_head_path.resolve():
                mounted_live.add(f)
        file_list = ", ".join(_quote_sql_str(f) for f in files)
        rid_lit = _quote_sql_str(run.run_id)
        telemetry_parts.append(
            f"SELECT {rid_lit} AS run_id, * EXCLUDE (run_id) "
            f"FROM read_parquet([{file_list}], union_by_name=true)"
        )
    if telemetry_parts:
        con.execute("CREATE VIEW telemetry AS " + " UNION ALL ".join(telemetry_parts))
    else:
        con.execute(
            "CREATE VIEW telemetry AS SELECT "
            "CAST(NULL AS VARCHAR) AS run_id, CAST(NULL AS VARCHAR) AS stream, "
            "CAST(NULL AS VARCHAR) AS record_type, CAST(NULL AS DOUBLE) AS ts, "
            "CAST(NULL AS BIGINT) AS step, CAST(NULL AS VARCHAR) AS payload_json WHERE 1=0"
        )

    term_tables: list[pa.Table] = []
    fact_tables: list[pa.Table] = []
    if need_terminal or need_fact:
        term_tables, fact_tables = _load_catalog_index_tables(
            runs,
            need_terminal=need_terminal,
            need_fact=need_fact,
            cancel_check=cancel_check,
        )

    if term_tables:
        con.register("terminal_index", pa.concat_tables(term_tables))
    else:
        con.execute(
            "CREATE TABLE terminal_index ("
            "run_id VARCHAR, record_id VARCHAR, ts DOUBLE, minute BIGINT, revision BIGINT, "
            "trainer_step BIGINT, sample_id BIGINT, group_id BIGINT, outcome VARCHAR, "
            "eval_name VARCHAR, eval_step BIGINT, environment VARCHAR, label VARCHAR, reward DOUBLE, "
            "reward_metrics VARCHAR, prompt_tokens BIGINT, response_tokens BIGINT, total_tokens BIGINT, "
            "rollout_id BIGINT, prompt_hash VARCHAR)"
        )

    if fact_tables:
        con.register("fact_index", pa.concat_tables(fact_tables))
    else:
        con.execute(
            "CREATE TABLE fact_index ("
            "run_id VARCHAR, record_id VARCHAR, ts DOUBLE, schema_version BIGINT, fact_type VARCHAR, "
            "trainer_step BIGINT, sample_id BIGINT, rollout_id BIGINT, raw_reward DOUBLE, reward DOUBLE, "
            "advantage_masked_sum DOUBLE, advantage_masked_squared_sum DOUBLE, advantage_masked_count BIGINT, "
            "advantage_min DOUBLE, advantage_max DOUBLE, advantage_values_truncated BOOLEAN, "
            "producer_stage VARCHAR, dp_rank BIGINT, cp_rank BIGINT, cp_size BIGINT, "
            "teacher_values_truncated BOOLEAN)"
        )
    return mounted_live


def _is_live_head_io_race(exc: duckdb.IOException, mounted_live: set[str]) -> bool:
    if not mounted_live:
        return False
    if "head.parquet" in str(exc):
        return True
    return any(not Path(p).exists() for p in mounted_live)


def _describe_run_views(run: RunHandle) -> dict[str, list[dict[str, str]]]:
    for attempt in range(3):
        with query_slot():
            con = duckdb.connect(":memory:")
            mounted_live: set[str] = set()
            try:
                _configure_resource_limits(con)
                _mount_views(con, [run], need_terminal=False, need_fact=False, mounted_live=mounted_live)
                views_meta: dict[str, list[dict[str, str]]] = {}
                for vname in ("telemetry", "terminal_index", "fact_index"):
                    desc = con.execute(f"DESCRIBE {vname}").fetchall()
                    views_meta[vname] = [{"name": str(r[0]), "type": str(r[1])} for r in desc]
                return views_meta
            except duckdb.IOException as exc:
                if attempt < 2 and _is_live_head_io_race(exc, mounted_live):
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise
            finally:
                con.close()
    return {}


def query_run_schema(run: RunHandle) -> dict[str, Any]:
    """Return self-describing schema (views, streams, metric names, probes, payload keys) for a run."""
    reader = RunReader(run.catalog)
    streams = run.catalog.stream_counts()

    metric_names: set[str] = set()
    for rec in reader.read_metrics_records():
        m = rec.get("metrics")
        if isinstance(m, dict):
            metric_names.update(str(k) for k in m.keys())

    probe_items = reader.read_probes(limit=5000)
    probe_stats: dict[str, dict[str, Any]] = {}
    for p in probe_items:
        nm = str(p.get("name") or "")
        st = probe_stats.setdefault(nm, {"name": nm, "count": 0, "sample_keys": set()})
        st["count"] += 1
        data = p.get("data")
        if isinstance(data, dict):
            st["sample_keys"].update(str(k) for k in data.keys())
    probes_out = [
        {"name": v["name"], "count": v["count"], "sample_keys": sorted(v["sample_keys"])}
        for _, v in sorted(probe_stats.items())
    ]

    sample_payload_keys: dict[str, list[str]] = {}
    files = run.catalog.all_files_with_live()
    if files:
        try:
            rows = run.catalog.execute_over_shards(
                files,
                "SELECT stream, ANY_VALUE(payload_json) FROM telemetry WHERE payload_json IS NOT NULL GROUP BY stream",
                as_arrow=False,
            )
            for st_name, pj in rows:
                try:
                    d = json.loads(pj)
                    if isinstance(d, dict):
                        sample_payload_keys[str(st_name)] = sorted(str(k) for k in d.keys())
                except Exception:
                    logger.debug("Skipping malformed payload_json sample for stream %s", st_name)
        except Exception:
            logger.warning("Failed sampling payload_json keys for run %s", run.run_id, exc_info=True)

    views_meta = _describe_run_views(run)

    return {
        "run_id": run.run_id,
        "views": views_meta,
        "streams": streams,
        "metric_names": sorted(metric_names),
        "probes": probes_out,
        "log_facets": reader.read_log_facets(),
        "sample_payload_keys": sample_payload_keys,
    }


def _parse_sql_params(
    sql: str,
    limit: int | None,
    timeout_s: float | None,
) -> tuple[int | None, float | None]:
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query must be a non-empty string")
    if limit is not None:
        if isinstance(limit, bool):
            raise ValueError("limit must be an integer")
        bounded_limit: int | None = max(1, int(limit))
    else:
        bounded_limit = None

    if timeout_s is not None:
        if isinstance(timeout_s, bool):
            raise ValueError("timeout_s must be a finite positive number")
        raw_timeout = float(timeout_s)
        if not math.isfinite(raw_timeout) or raw_timeout <= 0 or raw_timeout > 300.0:
            raise ValueError("timeout_s must be a finite number in (0, 300]")
        bounded_timeout: float | None = max(0.05, raw_timeout)
    else:
        bounded_timeout = None
    return bounded_limit, bounded_timeout


def _run_sql_once(
    runs: list[RunHandle],
    sql: str,
    bounded_limit: int | None,
    bounded_timeout: float | None,
) -> tuple[list[str], list[tuple[Any, ...]]]:
    with query_slot():
        con = duckdb.connect(":memory:")
        con_lock = threading.Lock()
        con_closed = False
        timed_out = False

        def _interrupt() -> None:
            nonlocal timed_out
            with con_lock:
                timed_out = True
                if not con_closed:
                    try:
                        con.interrupt()
                    except duckdb.Error:
                        pass

        timer = threading.Timer(bounded_timeout, _interrupt) if bounded_timeout is not None else None
        mounted_live: set[str] = set()
        try:
            _configure_resource_limits(con)
            if timer is not None:
                timer.start()
            _mount_views(
                con,
                runs,
                need_terminal=True,
                need_fact=True,
                cancel_check=lambda: timed_out,
                mounted_live=mounted_live,
            )
            if timed_out:
                raise duckdb.InterruptException("SQL query timed out")
            _validate_statements(con, sql)
            _configure_sandbox(con, runs)
            cursor = con.execute(sql)
            cols = [str(d[0]) for d in (cursor.description or [])]
            if not cursor.description:
                raw_rows: list[tuple[Any, ...]] = []
            elif bounded_limit is not None:
                raw_rows = cursor.fetchmany(bounded_limit + 1)
            else:
                raw_rows = cursor.fetchall()
            return cols, raw_rows
        except duckdb.IOException as exc:
            if _is_live_head_io_race(exc, mounted_live):
                raise _LiveHeadRetryError(str(exc)) from exc
            raise
        finally:
            if timer is not None:
                timer.cancel()
            with con_lock:
                con_closed = True
                con.close()


class _LiveHeadRetryError(Exception):
    """Internal sentinel signaling that a mounted live/head.parquet disappeared mid-query."""


def execute_readonly_sql(
    registry: RunRegistry,
    *,
    sql: str,
    run_ids: list[str] | None = None,
    limit: int | None = 1000,
    timeout_s: float | None = 30.0,
) -> dict[str, Any]:
    """Execute read-only DuckDB SQL over mounted run views (telemetry, terminal_index, fact_index)."""
    bounded_limit, bounded_timeout = _parse_sql_params(sql, limit, timeout_s)
    runs = list(registry.runs) if (not run_ids or run_ids == ["*"]) else [registry.resolve(rid) for rid in run_ids]

    t0 = time.monotonic()
    cols: list[str] = []
    raw_rows: list[tuple[Any, ...]] = []
    for attempt in range(3):
        try:
            cols, raw_rows = _run_sql_once(runs, sql, bounded_limit, bounded_timeout)
            break
        except _LiveHeadRetryError as exc:
            if attempt < 2:
                time.sleep(0.05 * (attempt + 1))
                continue
            raise ValueError(f"DuckDB SQL error: {exc}") from exc
        except duckdb.InterruptException as exc:
            raise TimeoutError(f"SQL query exceeded timeout of {bounded_timeout:g}s") from exc
        except (duckdb.OutOfMemoryException, MemoryError) as exc:
            raise ValueError(f"SQL query exceeded memory limit: {exc}") from exc
        except duckdb.Error as exc:
            raise ValueError(f"DuckDB SQL error: {exc}") from exc

    truncated = bounded_limit is not None and len(raw_rows) > bounded_limit
    if truncated and bounded_limit is not None:
        raw_rows = raw_rows[:bounded_limit]
    rows = [[_json_cell(cell) for cell in r] for r in raw_rows]

    return {
        "run_ids": [r.run_id for r in runs],
        "columns": cols,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
