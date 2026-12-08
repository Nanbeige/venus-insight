"""Timeline state taxonomy, binary frame encoding, interval math, and columnar chunk primitives.

Wire contract with `web/src/features/timeline/`:
- Times on the wire are integer milliseconds relative to `manifest.t0`.
- `encode_frame()` packs `[u32 header_len][utf8 json header][8-byte-aligned numpy buffers]`.
- `STATE_NAMES` (13 codes) and `PAINT_ORDER` ensure short critical phases (SYNC/CKPT/ERROR)
  remain visible even when zoomed out to coarse buckets.
"""

from __future__ import annotations

import json
import logging
import math
import re
import struct
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# State taxonomy (codes are part of the wire contract with web/timeline)
# ---------------------------------------------------------------------------

NONE, IDLE, ROLLOUT, TRAIN, SYNC, OFFLOAD, PREP, CKPT, AUX, ERROR, RESTART, CONC, UNKNOWN = range(13)
STATE_NAMES = [
    "none",
    "idle",
    "rollout",
    "train",
    "weight sync",
    "offload / wake",
    "preprocess",
    "checkpoint",
    "aux inference",
    "error",
    "restarting",
    "train + infer (concurrent)",
    "unknown occupant",
]
N_STATES = len(STATE_NAMES)
# Paint order, low to high: short critical states must survive coarse buckets.
PAINT_ORDER = (IDLE, ROLLOUT, AUX, UNKNOWN, PREP, OFFLOAD, TRAIN, CONC, CKPT, SYNC, RESTART, ERROR)

# Trainer phases that only mean "waiting for the next batch" are not a state.
IGNORED_PHASES = frozenset({"train_wait"})
_PHASE_RULES: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"save|ckpt|checkpoint"), CKPT),
    (re.compile(r"update_weights|weight_sync|broadcast|publish"), SYNC),
    (re.compile(r"sleep|wake|offload|onload"), OFFLOAD),
    (re.compile(r"preprocess|data_|dataload|prepare"), PREP),
)


def phase_state(name: str) -> int:
    """Map a trainer phase name to a lane state (unknown trainer work is TRAIN)."""
    lowered = name.lower()
    for pattern, state in _PHASE_RULES:
        if pattern.search(lowered):
            return state
    return TRAIN


# Request status codes carried in the request frame.
REQ_PENDING, REQ_KEPT, REQ_DISCARDED, REQ_EVAL, REQ_CANCELLED, REQ_OPEN = range(6)
FAMILY_GEN, FAMILY_REWARD = 0, 1
_OUTCOME_STATUS = {"kept": REQ_KEPT, "discarded": REQ_DISCARDED, "eval": REQ_EVAL, "cancelled": REQ_CANCELLED}

AUX_UTIL_THRESHOLD = 10.0  # percent: an unregistered GPU counts as active above this
TELEMETRY_GAP_FACTOR = 5.0  # samples further apart than k * cadence leave a NONE gap
MIN_TELEMETRY_GAP_S = 6.0
LIVE_HEAD_FRESH_S = 30.0
LIVE_SHARDS_FRESH_S = 180.0  # minute shards lag ~1-2 min behind a running collector
REFRESH_MIN_INTERVAL_S = 1.0
MAX_BUCKETS = 20_000
MAX_REQUEST_ROWS = 60_000
REQ_STRIDE = 10  # t0 t1 ttft slot ptok ctok sample group status id
_PROFILE = bool(__import__("os").environ.get("VENUS_TIMELINE_PROFILE"))


def _retry_locked(fn, attempts: int = 5, delay: float = 0.05):
    """Catalog reads race the writer's commit lock on shared filesystems; retry briefly."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001
            if "lock" not in str(error).lower() or attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))
    return None


def _log_transient(what: str, error: Exception) -> None:
    import logging

    logging.getLogger(__name__).warning("Timeline refresh of %s skipped, retrying next pass: %s", what, error)


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _short_detail(detail: str | None, limit: int = 160) -> str:
    """First line of a runtime detail without terminal colors (tracebacks stay in the event)."""
    if not detail:
        return ""
    line = _ANSI.sub("", str(detail)).strip().splitlines()[0] if str(detail).strip() else ""
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _norm_url(url: str | None) -> str | None:
    if not url:
        return None
    url = url.strip().rstrip("/").lower()
    for suffix in ("/generate", "/v1/completions", "/v1/chat/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url or None


def _as_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


# ---------------------------------------------------------------------------
# Binary framing: <u32 header length><JSON header><8-byte aligned arrays>
# ---------------------------------------------------------------------------


def encode_frame(header: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
    blob = bytearray()
    manifest = {}
    for name, array in arrays.items():
        array = np.ascontiguousarray(array)
        blob += b"\0" * ((-len(blob)) % 8)
        manifest[name] = [len(blob), str(array.dtype), int(array.size)]
        blob += array.tobytes()
    head = json.dumps({**header, "arrays": manifest}, separators=(",", ":"), allow_nan=False).encode()
    head += b" " * ((-(len(head) + 4)) % 8)
    return struct.pack("<I", len(head)) + head + bytes(blob)


# ---------------------------------------------------------------------------
# Interval helpers
# ---------------------------------------------------------------------------


def union_intervals(t0: np.ndarray, t1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge possibly overlapping intervals; returns sorted disjoint starts/ends."""
    if len(t0) == 0:
        return np.empty(0), np.empty(0)
    order = np.argsort(t0, kind="stable")
    s, e = t0[order], t1[order]
    run_end = np.maximum.accumulate(e)
    breaks = np.empty(len(s), dtype=bool)
    breaks[0] = True
    breaks[1:] = s[1:] > run_end[:-1]
    idx = np.flatnonzero(breaks)
    starts = s[idx]
    ends = np.maximum.reduceat(e, idx)
    return starts, ends


def intersect_intervals(a0, a1, b0, b1) -> tuple[np.ndarray, np.ndarray]:
    """Intersection of two disjoint sorted interval sets."""
    out0, out1 = [], []
    i = j = 0
    while i < len(a0) and j < len(b0):
        lo, hi = max(a0[i], b0[j]), min(a1[i], b1[j])
        if hi > lo:
            out0.append(lo)
            out1.append(hi)
        if a1[i] < b1[j]:
            i += 1
        else:
            j += 1
    return np.asarray(out0, dtype=np.float64), np.asarray(out1, dtype=np.float64)


def coverage_mask(nb: int, a: float, w: float, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Buckets touched by any interval (any overlap paints the bucket)."""
    if len(s) == 0:
        return np.zeros(nb, dtype=bool)
    keep = (e > a) & (s < a + nb * w)
    if not keep.any():
        return np.zeros(nb, dtype=bool)
    s, e = s[keep], e[keep]
    with np.errstate(over="ignore", invalid="ignore"):
        i0 = np.clip(np.floor((s - a) / w), 0, nb - 1).astype(np.int64)
        i1 = np.clip(np.ceil((e - a) / w), 1, nb).astype(np.int64)
    i1 = np.maximum(i1, i0 + 1)
    diff = np.bincount(i0, minlength=nb + 1) - np.bincount(i1, minlength=nb + 1)
    return np.cumsum(diff[:nb]) > 0


def mean_overlap(s: np.ndarray, e: np.ndarray, a: float, w: float, nb: int) -> np.ndarray:
    """Time-weighted count of intervals per bucket (e.g. mean in-flight requests).

    With ``G(x) = sum_j clip(x - s_j, 0, e_j - s_j)`` in bucket units, bucket ``i``
    holds ``G(i + 1) - G(i)``; ``G`` at integer points needs only sorted
    starts/ends and their prefix sums.
    """
    if len(s) == 0:
        return np.zeros(nb, dtype=np.float64)
    su = np.sort((s - a) / w)
    eu = np.sort((e - a) / w)
    x = np.arange(nb + 1, dtype=np.float64)
    cs = np.concatenate([[0.0], np.cumsum(su)])
    ce = np.concatenate([[0.0], np.cumsum(eu)])
    ns = np.searchsorted(su, x, side="left")
    ne = np.searchsorted(eu, x, side="left")
    g = (ns * x - cs[ns]) - (ne * x - ce[ne])
    return np.maximum(np.diff(g), 0.0)


def run_length(states: np.ndarray, a: float, w: float, origin: float) -> np.ndarray:
    """Encode bucket states as flat int32 ``[t0_ms, t1_ms, state]`` triples, NONE dropped."""
    if len(states) == 0:
        return np.empty(0, dtype=np.int32)
    change = np.flatnonzero(np.diff(states)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(states)]])
    values = states[starts]
    keep = values != NONE
    starts, ends, values = starts[keep], ends[keep], values[keep]
    i32_min, i32_max = -(1 << 31), (1 << 31) - 1
    t0 = np.clip(np.round((a + starts * w - origin) * 1000.0), i32_min, i32_max)
    t1 = np.clip(np.round((a + ends * w - origin) * 1000.0), i32_min, i32_max)
    out = np.empty(len(values) * 3, dtype=np.int32)
    out[0::3] = t0
    out[1::3] = t1
    out[2::3] = values
    return out


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------


class _Chunks:
    """Append-only columnar chunks, concatenated lazily."""

    def __init__(self, columns: dict[str, Any]):
        self._dtypes = columns
        self._chunks: dict[str, list[np.ndarray]] = {name: [] for name in columns}
        self._cache: dict[str, np.ndarray] | None = None

    def append(self, **columns: np.ndarray) -> None:
        lengths = {len(np.asarray(v)) for v in columns.values()}
        if lengths == {0}:
            return
        assert len(lengths) == 1, lengths
        for name, dtype in self._dtypes.items():
            self._chunks[name].append(np.asarray(columns[name], dtype=dtype))
        self._cache = None

    def arrays(self) -> dict[str, np.ndarray]:
        if self._cache is None:
            self._cache = {
                name: (np.concatenate(chunks) if chunks else np.empty(0, dtype=self._dtypes[name]))
                for name, chunks in self._chunks.items()
            }
            # keep one materialized chunk so later appends stay cheap
            self._chunks = {name: [array] if len(array) else [] for name, array in self._cache.items()}
        return self._cache


@dataclass
class _Layer:
    """One ingestion layer: committed shards, or the ephemeral live head."""

    phases: _Chunks = field(
        default_factory=lambda: _Chunks(
            {"lane": np.int32, "t0": np.float64, "t1": np.float64, "ptype": np.int32, "rank": np.int32}
        )
    )
    telemetry: _Chunks = field(
        default_factory=lambda: _Chunks(
            {"lane": np.int32, "ts": np.float64, "util": np.float32, "mem": np.float32, "power": np.float32}
        )
    )
    requests: _Chunks = field(
        default_factory=lambda: _Chunks(
            {
                "t0": np.float64,
                "t1": np.float64,
                "ttft": np.float32,
                "ptok": np.int32,
                "ctok": np.int32,
                "sample": np.int64,
                "group": np.int64,
                "url": np.int32,
                "wv": np.int64,
                "op": np.int64,
                "fam": np.int8,
            }
        )
    )
    runtime: list[dict[str, Any]] = field(default_factory=list)
    metric_steps: dict[int, tuple[float, float]] = field(default_factory=dict)
    processes: dict[tuple[int, str], dict[str, float]] = field(default_factory=dict)
    topology: list[dict[str, Any]] = field(default_factory=list)
    max_ts: float | None = None
    min_ts: float | None = None

    def observe(self, lo: float | None, hi: float | None) -> None:
        if lo is not None and math.isfinite(lo):
            self.min_ts = lo if self.min_ts is None else min(self.min_ts, lo)
        if hi is not None and math.isfinite(hi):
            self.max_ts = hi if self.max_ts is None else max(self.max_ts, hi)

