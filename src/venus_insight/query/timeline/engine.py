"""Backwards-compatible facade re-exporting Venus Insight Timeline modules.

Implementation is split across:
- `primitives.py`: state taxonomy, binary frame encoder, interval math, `_Chunks`/`_Layer`
- `ingest.py`: incremental DuckDB shard & live-head ingestion (`_TimelineIngestMixin`)
- `index.py`: two-layer in-memory `TimelineIndex`
- `view.py`: windowed JSON & binary frame projections (`TimelineView`)
- `cache.py`: lease-based LRU `TimelineCache`, `index_bytes`, and prewarm helpers
"""

from __future__ import annotations

from venus_insight.query.timeline.cache import (
    DEFAULT_INDEX_BUDGET_BYTES,
    TimelineCache,
    _parse_ids,
    cache_stats,
    index_bytes,
    prewarm,
    timeline_for,
)
from venus_insight.query.timeline.index import TimelineIndex
from venus_insight.query.timeline.primitives import (
    MAX_BUCKETS,
    MAX_REQUEST_ROWS,
    N_STATES,
    STATE_NAMES,
    coverage_mask,
    encode_frame,
    intersect_intervals,
    mean_overlap,
    phase_state,
    run_length,
    union_intervals,
)
from venus_insight.query.timeline.view import TimelineView

__all__ = [
    "DEFAULT_INDEX_BUDGET_BYTES",
    "MAX_BUCKETS",
    "MAX_REQUEST_ROWS",
    "N_STATES",
    "STATE_NAMES",
    "TimelineCache",
    "TimelineIndex",
    "TimelineView",
    "_parse_ids",
    "cache_stats",
    "coverage_mask",
    "encode_frame",
    "index_bytes",
    "intersect_intervals",
    "mean_overlap",
    "phase_state",
    "prewarm",
    "run_length",
    "timeline_for",
    "union_intervals",
]
