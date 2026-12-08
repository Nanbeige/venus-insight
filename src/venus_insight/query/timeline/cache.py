"""Lease-based LRU cache and prewarming helpers for per-run `TimelineIndex` instances."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from venus_insight.query.timeline.index import TimelineIndex
from venus_insight.query.timeline.primitives import LIVE_SHARDS_FRESH_S, MAX_BUCKETS, _Chunks, _Layer
from venus_insight.query.timeline.view import TimelineView

# Cache budget is retained index ownership, not a process RSS limit: DuckDB,
# temporary build arrays and concurrent/live queries can exceed it. 512 MiB
# leaves room for those allocations on a 4 GiB Insight server.
DEFAULT_INDEX_BUDGET_BYTES = 512 * 1024 * 1024


def index_bytes(index: TimelineIndex) -> int:
    """Conservative sampled size of index-owned Python objects and NumPy buffers.

    Excludes the externally owned store/query pool and locks. Large identity
    tables use the largest of 32 samples (spread across random-access lists), keeping accounting
    bounded as the history grows. Shared arrays/objects may be overcounted in
    sampled containers; this is an estimate, not an RSS measurement.
    """
    seen: set[int] = set()

    def size(value):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        base = sys.getsizeof(value)
        if isinstance(value, np.ndarray):
            return base + (value.nbytes if value.base is not None else 0)
        if isinstance(value, (_Chunks, _Layer)):
            return base + size(vars(value))
        if isinstance(value, dict):
            values = value.items()

            def item_size(item):
                key, child = item
                return size(key) + size(child)

        elif isinstance(value, (list, tuple, set, frozenset, deque)):
            values = value
            item_size = size
        else:
            return base
        count = len(value)
        if count > 2048:
            from itertools import islice

            if isinstance(value, (list, tuple)):
                samples = [value[i * (count - 1) // 63] for i in range(64)]
            else:
                samples = list(islice(values, 64))
            sample_sizes = [item_size(v) for v in samples]
            avg = (sum(sample_sizes) / len(sample_sizes)) if sample_sizes else 0
            return base + int(count * avg)
        return base + sum(item_size(v) for v in values)

    return size(
        {
            key: value
            for key, value in vars(index).items()
            if key not in {"store", "catalog", "parquet", "_lock", "_refresh_lock"}
        }
    )


@dataclass
class _IndexEntry:
    index: TimelineIndex
    lock: Any = field(default_factory=threading.RLock)
    users: int = 0
    bytes: int = 0


class TimelineCache:
    """LRU ownership with leases: no eviction while a query/build is active.

    The manager lock protects metadata only. Per-run locks serialize refresh,
    projection and accounting, while different runs can build concurrently.
    Eviction drops ownership; it never clears an index in place.
    """

    def __init__(self, budget_bytes: int | None = None):
        self.budget_bytes = max(
            0,
            (
                int(os.environ.get("VENUS_TIMELINE_BUDGET_BYTES", DEFAULT_INDEX_BUDGET_BYTES))
                if budget_bytes is None
                else budget_bytes
            ),
        )
        self._lock = threading.RLock()
        self._entries: OrderedDict[int, _IndexEntry] = OrderedDict()
        self._builds = 0
        self._evictions = 0
        self._over_budget = False

    @contextmanager
    def acquire(self, run: Any):
        catalog = run.catalog
        if catalog is None:
            raise TypeError("Timeline requires a Parquet Insight run")
        key = id(catalog)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = _IndexEntry(TimelineIndex(catalog))
                self._entries[key] = entry
                self._builds += 1
            entry.users += 1
            self._entries.move_to_end(key)
        try:
            with entry.lock:
                try:
                    if entry.index._last_refresh == 0:
                        entry.index.refresh(force=True)
                    yield entry.index
                finally:
                    # Account after derived projections as well as ingestion.
                    measured = index_bytes(entry.index)
                    with self._lock:
                        entry.bytes = measured
        finally:
            with self._lock:
                entry.users -= 1
                self.trim()

    @staticmethod
    def _live(index: TimelineIndex) -> bool:
        if index.live():
            return True
        # A following run may have advanced on disk since its last query. Do
        # not evict it merely because the in-memory timestamp has gone stale.
        if getattr(index.catalog, "_timeline_following", False):
            for name in ("live_head_path", "catalog_path"):
                path = getattr(index.parquet, name, None)
                try:
                    if path is not None and time.time() - path.stat().st_mtime < LIVE_SHARDS_FRESH_S:
                        return True
                except OSError:
                    continue
        return False

    def trim(self) -> None:
        import logging

        with self._lock:
            total = sum(entry.bytes for entry in self._entries.values())
            for key, entry in list(self._entries.items()):
                if total <= self.budget_bytes or len(self._entries) <= 1:
                    break
                if entry.users:
                    continue
                if not entry.lock.acquire(blocking=False):
                    continue
                try:
                    is_live = self._live(entry.index)
                finally:
                    entry.lock.release()
                if is_live:
                    continue
                del self._entries[key]
                total -= entry.bytes
                self._evictions += 1
            over = total > self.budget_bytes
            if over and not self._over_budget:
                logging.getLogger(__name__).warning(
                    "Timeline cache exceeds budget (live/in-use indexes): %s", self.stats()
                )
            self._over_budget = over

    def stats(self) -> dict[str, int]:
        with self._lock:
            total = sum(entry.bytes for entry in self._entries.values())
            return {
                "bytes": total,
                "budget_bytes": self.budget_bytes,
                "over_budget_bytes": max(0, total - self.budget_bytes),
                "runs": len(self._entries),
                "builds": self._builds,
                "evictions": self._evictions,
                "in_use": sum(entry.users for entry in self._entries.values()),
            }


_INDEX_CACHE = TimelineCache()


def cache_stats() -> dict[str, int]:
    """Current estimated retained bytes, limit, active leases and eviction totals."""
    return _INDEX_CACHE.stats()


class _ManagedTimeline:
    """A reusable handle retains the run, never an evictable index."""

    def __init__(self, run: Any):
        self.run_id = run.run_id
        self._run = run

    @property
    def index(self) -> TimelineIndex:
        # Compatibility for internal diagnostics/tests. Direct callers retaining
        # this reference own its lifetime; HTTP queries always use leased calls.
        with _INDEX_CACHE.acquire(self._run) as index:
            return index

    def __getattr__(self, name):
        attribute = getattr(TimelineView, name)
        if not callable(attribute):
            with _INDEX_CACHE.acquire(self._run) as index:
                return getattr(TimelineView(self.run_id, index), name)

        def call(*args, **kwargs):
            with _INDEX_CACHE.acquire(self._run) as index:
                return getattr(TimelineView(self.run_id, index), name)(*args, **kwargs)

        return call


def timeline_for(run: Any) -> _ManagedTimeline:
    if not hasattr(run, "catalog"):
        raise TypeError("Timeline requires a Parquet Insight run")
    return _ManagedTimeline(run)


def prewarm(registry: Any, *, follow: bool = False) -> threading.Thread:
    """Prewarm only the most recent N Parquet runs (default 2; zero disables)."""
    import logging

    def recent(run):
        try:
            return max(path.stat().st_mtime_ns for path in (run.catalog.root, run.catalog.catalog_path))
        except (AttributeError, OSError):
            return 0

    def run_all() -> None:
        limit = max(0, int(os.environ.get("VENUS_TIMELINE_PREWARM_RUNS", "2")))
        runs = [run for run in registry.runs if hasattr(run, "catalog")]
        for run in sorted(runs, key=recent, reverse=True)[:limit]:
            started = time.perf_counter()
            try:
                with _INDEX_CACHE.acquire(run):
                    pass
            except Exception as error:  # noqa: BLE001 - prewarm must never break serving
                logging.getLogger(__name__).warning("Timeline prewarm of %s failed: %s", run.run_id, error)
                continue
            logging.getLogger(__name__).info(
                "Timeline index for %s ready in %.1fs; cache=%s",
                run.run_id,
                time.perf_counter() - started,
                cache_stats(),
            )

    thread = threading.Thread(target=run_all, daemon=True, name="timeline-prewarm")
    thread.start()
    return thread


def _parse_ids(text: str | None) -> list[int] | None:
    if text is None or text in ("", "all"):
        return None
    parts = text.split(",")
    if len(parts) > MAX_BUCKETS:
        raise ValueError("lane selection exceeds the allowed range")
    out: list[int] = []
    max_id = (1 << 63) - 1
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi < lo or hi > max_id or hi - lo + 1 > MAX_BUCKETS - len(out):
                raise ValueError("lane selection exceeds the allowed range")
            out.extend(range(lo, hi + 1))
        else:
            value = int(part)
            if value < 0 or value > max_id or len(out) >= MAX_BUCKETS:
                raise ValueError("lane selection exceeds the allowed range")
            out.append(value)
    return list(dict.fromkeys(out))
