"""Single-track DuckDB + Parquet catalog and bounded concurrency pool.

Strictly unidirectional: depends only on venus_insight.schema (never query or server).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from venus_insight.schema.errors import InvalidRunIdError, UnknownRunIdError

logger = logging.getLogger(__name__)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CONCURRENCY = max(1, int(os.environ.get("VENUS_INSIGHT_QUERY_CONCURRENCY", "4")))
_QUERY_SEM = threading.BoundedSemaphore(_CONCURRENCY)
_DUCKDB_MEM_LIMIT = os.environ.get("VENUS_INSIGHT_DUCKDB_MEMORY_LIMIT", "512MB")


def validate_run_id(run_id: str) -> str:
    if not run_id or not _RUN_ID_RE.match(run_id):
        raise InvalidRunIdError(f"Invalid run_id: {run_id!r}")
    return run_id


@contextmanager
def query_slot():
    _QUERY_SEM.acquire()
    try:
        yield
    finally:
        _QUERY_SEM.release()


def _retry_connect(path: Path, *, read_only: bool = True, attempts: int = 10) -> duckdb.DuckDBPyConnection:
    last_err: Exception | None = None
    for i in range(attempts):
        try:
            con = duckdb.connect(str(path), read_only=read_only)
            con.execute(f"SET threads TO {min(4, _CONCURRENCY)}")
            con.execute(f"SET memory_limit = '{_DUCKDB_MEM_LIMIT}'")
            con.execute("SET preserve_insertion_order = false")
            return con
        except (OSError, duckdb.Error) as exc:
            last_err = exc
            time.sleep(0.03 * (i + 1))
    assert last_err is not None
    raise last_err


class ParquetCatalog:
    """Read-only Parquet + DuckDB catalog for a single run."""

    def __init__(self, root: Path, run_id: str) -> None:
        self.root = root.resolve()
        self.run_id = run_id
        self.catalog_path = self.root / "insight.duckdb"
        self.live_head_path = self.root / "live" / "head.parquet"
        self.meta_path = self.root / "meta.json"

    def connect(self, *, read_only: bool = True) -> duckdb.DuckDBPyConnection:
        return _retry_connect(self.catalog_path, read_only=read_only)

    def _connect(self, *, read_only: bool = True) -> duckdb.DuckDBPyConnection:
        return self.connect(read_only=read_only)

    def read_meta(self) -> dict[str, Any]:
        if not self.meta_path.exists():
            return {"run_id": self.run_id}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"run_id": self.run_id}

    def live_fingerprint(self) -> tuple[int, int, int, int, int]:
        """Fast stat-only fingerprint (zero DuckDB opens) for SSE change detection."""
        def _stat(p: Path) -> tuple[int, int]:
            try:
                st = p.stat()
                return (st.st_mtime_ns, st.st_size)
            except OSError:
                return (0, 0)

        c_mt, c_sz = _stat(self.catalog_path)
        h_mt, h_sz = _stat(self.live_head_path)
        m_mt, _ = _stat(self.meta_path)
        return (c_mt, c_sz, h_mt, h_sz, m_mt)

    def live_head(self) -> tuple[str, int, set[int]] | None:
        if not self.live_head_path.exists():
            return None
        root_resolved = self.root.resolve()
        resolved_head = self.live_head_path.resolve()
        if not resolved_head.is_relative_to(root_resolved):
            logger.warning("Skipping live_head path escaping run root for run %s: %r", self.run_id, str(self.live_head_path))
            return None
        try:
            st = resolved_head.stat()
            if st.st_size <= 0:
                return None
            written_ns = st.st_mtime_ns
        except OSError:
            return None
        superseded: set[int] = set()
        if self.catalog_path.exists():
            try:
                con = self.connect(read_only=True)
                try:
                    rows = con.execute(
                        "SELECT DISTINCT minute FROM shards WHERE run_id = ? AND committed_ns >= ?",
                        [self.run_id, written_ns],
                    ).fetchall()
                    superseded = {int(r[0]) for r in rows if r[0] is not None}
                finally:
                    con.close()
            except Exception:
                logger.debug("Unable to read superseded live_head minutes for run %s", self.run_id, exc_info=True)
        return (str(resolved_head), written_ns, superseded)

    def shard_files(self, *, stream: str | None = None) -> list[str]:
        if not self.catalog_path.exists():
            return []
        con = self.connect(read_only=True)
        try:
            if stream:
                rows = con.execute(
                    """
                    SELECT DISTINCT s.relative_path
                    FROM shards s
                    JOIN shard_stream_stats st
                      ON s.run_id = st.run_id AND s.minute = st.minute AND s.revision = st.revision
                    WHERE s.run_id = ? AND st.stream = ? AND st.rows > 0
                    ORDER BY s.relative_path
                    """,
                    [self.run_id, stream],
                ).fetchall()
                if not rows:
                    # Only fall back to scanning all shards if shard_stream_stats has not been populated
                    has_stats = con.execute(
                        "SELECT 1 FROM shard_stream_stats WHERE run_id = ? LIMIT 1",
                        [self.run_id],
                    ).fetchone()
                    if not has_stats:
                        rows = con.execute(
                            "SELECT relative_path FROM shards WHERE run_id = ? ORDER BY minute, revision",
                            [self.run_id],
                        ).fetchall()
            else:
                rows = con.execute(
                    "SELECT relative_path FROM shards WHERE run_id = ? ORDER BY minute, revision",
                    [self.run_id],
                ).fetchall()
        finally:
            con.close()
        out: list[str] = []
        for (rel,) in rows:
            p = self.resolve_shard_path(str(rel))
            if p is not None:
                out.append(str(p))
        return out

    def resolve_shard_path(self, rel_path: str, *, must_exist: bool = True) -> Path | None:
        """Resolve a catalog relative_path strictly inside `self.root`, rejecting traversal/symlinks."""
        rel_str = str(rel_path)
        if not rel_str or "\x00" in rel_str:
            logger.warning("Skipping unsafe shard path in catalog for run %s: %r", self.run_id, rel_str)
            return None
        p_rel = Path(rel_str)
        if p_rel.is_absolute() or ".." in p_rel.parts:
            logger.warning("Skipping unsafe shard path in catalog for run %s: %r", self.run_id, rel_str)
            return None
        root_resolved = self.root.resolve()
        try:
            resolved = (root_resolved / p_rel).resolve()
        except OSError:
            logger.warning("Skipping unresolvable shard path in catalog for run %s: %r", self.run_id, rel_str)
            return None
        if not resolved.is_relative_to(root_resolved):
            logger.warning("Skipping shard path escaping run root for run %s: %r", self.run_id, rel_str)
            return None
        if must_exist and not resolved.exists():
            return None
        return resolved

    def _is_live_head_file(self, path_str: str) -> bool:
        try:
            return Path(path_str).resolve() == self.live_head_path.resolve()
        except OSError:
            return str(path_str) == str(self.live_head_path)

    def all_files_with_live(self, *, stream: str | None = None) -> list[str]:
        files = self.shard_files(stream=stream)
        head = self.live_head()
        if head is not None:
            files.append(head[0])
        return files

    def _run_over_files(
        self,
        files: list[str],
        sql: str,
        parameters: list[Any] | None,
        *,
        as_arrow: bool,
    ) -> Any:
        with query_slot():
            con = duckdb.connect(":memory:")
            try:
                con.execute(f"SET threads TO {min(4, _CONCURRENCY)}")
                con.execute(f"SET memory_limit = '{_DUCKDB_MEM_LIMIT}'")
                con.execute("SET preserve_insertion_order = false")
                file_literals = ", ".join("'" + str(f).replace("'", "''") + "'" for f in files)
                con.execute(
                    f"CREATE VIEW telemetry AS SELECT * FROM read_parquet([{file_literals}], union_by_name=true)"
                )
                cur = con.execute(sql, parameters or [])
                return cur.to_arrow_table() if as_arrow else cur.fetchall()
            finally:
                con.close()

    def execute_over_shards(
        self,
        files: list[str],
        sql: str,
        parameters: list[Any] | None = None,
        *,
        as_arrow: bool = True,
        retry_live_stream: str | None = None,
        retry_on_live_unlink: bool = True,
    ) -> Any:
        current_files = list(files)
        for attempt in range(3):
            if not current_files:
                return pa.table({}) if as_arrow else []
            try:
                return self._run_over_files(current_files, sql, parameters, as_arrow=as_arrow)
            except duckdb.IOException as exc:
                has_live = any(self._is_live_head_file(f) for f in current_files)
                if not retry_on_live_unlink or not has_live or attempt == 2:
                    raise
                logger.debug(
                    "Retrying query after live head unlink race for run %s (attempt %d): %s",
                    self.run_id,
                    attempt + 1,
                    exc,
                )
                time.sleep(0.05 * (attempt + 1))
                current_files = self.all_files_with_live(stream=retry_live_stream)
        return pa.table({}) if as_arrow else []

    def _execute_over_shards(self, *args: Any, **kwargs: Any) -> Any:
        return self.execute_over_shards(*args, **kwargs)

    def stream_counts(self) -> dict[str, int]:
        if not self.catalog_path.exists():
            return {}
        con = self.connect(read_only=True)
        try:
            rows = con.execute(
                "SELECT stream, CAST(SUM(rows) AS BIGINT) FROM shard_stream_stats WHERE run_id = ? GROUP BY stream",
                [self.run_id],
            ).fetchall()
            return {str(s): int(c) for s, c in rows if s}
        except duckdb.Error:
            return {}
        finally:
            con.close()

    def time_bounds(self) -> tuple[float | None, float | None, int]:
        if not self.catalog_path.exists():
            return (None, None, 0)
        con = self.connect(read_only=True)
        try:
            row = con.execute(
                "SELECT min(min_ts), max(max_ts), CAST(COALESCE(sum(rows), 0) AS BIGINT) FROM shards WHERE run_id = ?",
                [self.run_id],
            ).fetchone()
            if not row:
                return (None, None, 0)
            return (row[0], row[1], int(row[2] or 0))
        finally:
            con.close()


class RunHandle:
    """Lightweight handle for one discovered Insight run."""

    def __init__(self, run_id: str, root: Path) -> None:
        self.run_id = validate_run_id(run_id)
        self.root = root.resolve()
        # Detect internal run_id stored in catalog (may differ from display directory name)
        catalog_run_id = self._detect_catalog_run_id(self.root, self.run_id)
        self.catalog = ParquetCatalog(self.root, catalog_run_id)

    @staticmethod
    def _detect_catalog_run_id(root: Path, fallback: str) -> str:
        db = root / "insight.duckdb"
        if db.exists():
            try:
                con = _retry_connect(db, read_only=True)
                try:
                    row = con.execute("SELECT DISTINCT run_id FROM shards LIMIT 1").fetchone()
                    if row and row[0]:
                        return str(row[0])
                finally:
                    con.close()
            except Exception:
                logger.debug("Falling back from catalog run_id lookup in %s", root, exc_info=True)
        meta = root / "meta.json"
        if meta.exists():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                if data.get("run_id"):
                    return str(data["run_id"])
            except Exception:
                logger.debug("Falling back from meta.json run_id lookup in %s", root, exc_info=True)
        return fallback


class RunRegistry:
    """Registry managing explicit runs and auto-discovered run directories."""

    def __init__(
        self,
        *,
        runs: dict[str, str | Path] | None = None,
        runs_dir: str | Path | None = None,
    ) -> None:
        self._explicit: dict[str, Path] = {}
        self._runs_dir = Path(runs_dir).resolve() if runs_dir else None
        self._handles: dict[str, RunHandle] = {}
        self._lock = threading.Lock()
        for rid, path in (runs or {}).items():
            self.register(rid, path)
        self.refresh()

    def register(self, run_id: str, path: str | Path) -> RunHandle:
        rid = validate_run_id(run_id)
        p = Path(path).resolve()
        if (p / "insights" / "insight.duckdb").exists() and not (p / "insight.duckdb").exists():
            p = p / "insights"
        handle = RunHandle(rid, p)
        with self._lock:
            self._explicit[rid] = p
            self._handles[rid] = handle
            return handle

    def _discover_run_dirs(self, base: dict[str, Path]) -> dict[str, Path]:
        discovered = dict(base)
        if self._runs_dir and self._runs_dir.exists():
            for child in sorted(self._runs_dir.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                target = child
                if (child / "insights" / "insight.duckdb").exists() and not (child / "insight.duckdb").exists():
                    target = child / "insights"
                if (target / "insight.duckdb").exists() or (target / "live" / "head.parquet").exists():
                    try:
                        rid = validate_run_id(child.name)
                    except InvalidRunIdError:
                        continue
                    discovered.setdefault(rid, target)
        return discovered

    def refresh(self) -> list[RunHandle]:
        with self._lock:
            explicit_snapshot = dict(self._explicit)
            existing_roots = {rid: h.root for rid, h in self._handles.items()}
        discovered = self._discover_run_dirs(explicit_snapshot)
        new_handles = {
            rid: RunHandle(rid, p)
            for rid, p in discovered.items()
            if existing_roots.get(rid) != p.resolve()
        }
        with self._lock:
            for rid, p in self._explicit.items():
                discovered.setdefault(rid, p)
            for rid, handle in new_handles.items():
                explicit_p = self._explicit.get(rid)
                if explicit_p is not None and explicit_p.resolve() != handle.root:
                    continue
                existing = self._handles.get(rid)
                if existing is None or existing.root != handle.root:
                    self._handles[rid] = handle
            for rid in list(self._handles):
                if rid not in discovered and rid not in self._explicit:
                    del self._handles[rid]
            return list(self._handles.values())

    @property
    def runs(self) -> list[RunHandle]:
        return self.refresh()

    def resolve(self, run_id: str) -> RunHandle:
        rid = validate_run_id(run_id)
        with self._lock:
            if rid in self._handles:
                return self._handles[rid]
        self.refresh()
        with self._lock:
            if rid in self._handles:
                return self._handles[rid]
        raise UnknownRunIdError(f"Unknown run_id: {rid}")
