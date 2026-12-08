"""HTTP/binary projection views over a `TimelineIndex` (`TimelineView`).

Projects indexed arrays onto requested `[start_ms, end_ms]` windows and bucket grids,
packing binary frames via `encode_frame()` for the Canvas2D frontend.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from venus_insight.query.timeline.index import TimelineIndex
from venus_insight.query.timeline.primitives import (
    IGNORED_PHASES,
    MAX_BUCKETS,
    MAX_REQUEST_ROWS,
    N_STATES,
    REQ_STRIDE,
    STATE_NAMES,
    encode_frame,
    mean_overlap,
    run_length,
)

logger = logging.getLogger(__name__)

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1


def _clip_i32_scalar(value: int | None) -> int:
    if value is None:
        return 0
    return max(_I32_MIN, min(_I32_MAX, int(value)))


def _clip_i32_array(values: np.ndarray) -> np.ndarray:
    finite = np.nan_to_num(values, nan=0.0, posinf=float(_I32_MAX), neginf=float(_I32_MIN))
    return np.clip(finite, _I32_MIN, _I32_MAX)


class TimelineView:
    """Stateless request handlers over one :class:`TimelineIndex`."""

    def __init__(self, run_id: str, index: TimelineIndex):
        self.run_id = run_id
        self.index = index

    @property
    def t0(self) -> float:
        bounds = self.index.bounds()
        return bounds[0] if bounds else 0.0

    def ms(self, ts: float | None) -> int | None:
        return None if ts is None or not math.isfinite(ts) else int(round((ts - self.t0) * 1000.0))

    def _window(self, start_ms: float | None, end_ms: float | None) -> tuple[float, float]:
        edge = self.index.now_edge()
        a = self.t0 if start_ms is None else self.t0 + float(start_ms) / 1000.0
        b = edge if end_ms is None else self.t0 + float(end_ms) / 1000.0
        span = b - a
        if (
            not (
                math.isfinite(a)
                and math.isfinite(b)
                and math.isfinite(span)
                and math.isfinite(span * 1000.0)
                and math.isfinite((a - self.t0) * 1000.0)
                and math.isfinite((b - self.t0) * 1000.0)
            )
            or b <= a
        ):
            raise ValueError("window must be finite and ordered")
        return a, b

    @staticmethod
    def _buckets(a: float, b: float, buckets: int | None, res_ms: float | None) -> tuple[int, float]:
        span = b - a
        if not math.isfinite(span) or span <= 0.0:
            raise ValueError("window must be finite and ordered")
        if res_ms is not None:
            if not math.isfinite(res_ms) or res_ms <= 0:
                raise ValueError("res_ms/bin_ms must be finite and positive")
            span_ms = span * 1000.0
            if not math.isfinite(span_ms):
                raise ValueError("window span overflow")
            raw_nb = span_ms / res_ms
            if not math.isfinite(raw_nb) or raw_nb >= MAX_BUCKETS:
                nb = MAX_BUCKETS
            else:
                nb = int(math.ceil(raw_nb))
        else:
            nb = int(buckets or 2000)
        nb = max(1, min(MAX_BUCKETS, nb))
        w = span / nb
        if not (math.isfinite(w) and w > 0.0 and math.isfinite(w * 1000.0)):
            raise ValueError("window bucket width out of finite positive range")
        return nb, w

    # -- manifest
    def manifest(self) -> dict[str, Any]:
        index = self.index
        index.refresh()
        bounds = index.bounds()
        engines = index.engines()
        tenants = index.lane_tenants()
        table = index.request_table()
        n_engines = len(engines)
        generation = table["engine"] <= n_engines
        attributed = int(np.sum(table["engine"] < n_engines)) if len(table["engine"]) else 0
        total = int(np.sum(generation))
        lanes = []
        keys = {value: key for key, value in index.lane_ids.items()}
        for order, lane in enumerate(index.lane_order()):
            node, gpu = keys[lane]
            tenant = tenants.get(lane, {"kind": "idle", "ranks": [], "engines": [], "processes": []})
            lanes.append(
                {
                    "id": lane,
                    "order": order,
                    "node": node,
                    "gpu": gpu,
                    "tenant": tenant["kind"],
                    "ranks": tenant["ranks"],
                    "engines": tenant["engines"],
                    "processes": [
                        {**p, "first": self.ms(p["first"]), "last": self.ms(p["last"])} for p in tenant["processes"]
                    ],
                }
            )
        nodes = sorted({lane["node"] for lane in lanes})
        engine_rows = []
        for engine in engines:
            req = index.engine_requests(engine["id"])
            engine_rows.append(
                {
                    "id": engine["id"],
                    "addr": engine["addr"],
                    "worker_type": engine["worker_type"],
                    "engine_rank": engine["engine_rank"],
                    "lanes": engine["lanes"],
                    "n": int(len(req["t0"])),
                }
            )
        unattributed = index.engine_requests(n_engines)
        if len(unattributed["t0"]):
            engine_rows.append(
                {
                    "id": n_engines,
                    "addr": None,
                    "worker_type": "unattributed",
                    "engine_rank": None,
                    "lanes": [lane for engine in engines for lane in engine["lanes"]],
                    "n": int(len(unattributed["t0"])),
                }
            )
        rewards = index.engine_requests(n_engines + 1)
        if len(rewards["t0"]):
            engine_rows.append(
                {
                    "id": n_engines + 1,
                    "addr": None,
                    "worker_type": "reward",
                    "engine_rank": None,
                    "lanes": [],
                    "n": int(len(rewards["t0"])),
                }
            )
        steps = [{"step": s["step"], **{k: self.ms(v) for k, v in s.items() if k != "step"}} for s in index.steps()]
        return {
            "run_id": self.run_id,
            "t0_epoch": self.t0,
            "duration_ms": self.ms(index.now_edge()) if bounds else 0,
            "data_end_ms": self.ms(bounds[1]) if bounds else 0,
            "generation": index.generation,
            "live": index.live(),
            "live_source": index.live_source(),
            "live_head_age_s": (
                None if index.head_written_at is None else max(0.0, time.time() - index.head_written_at)
            ),
            "states": STATE_NAMES,
            "phase_types": index.phase_types,
            "nodes": nodes,
            "lanes": lanes,
            "engines": engine_rows,
            "attribution": {
                "requests": total,
                "attributed": attributed,
                "mode": "none" if total and not attributed else "partial" if attributed < total else "full",
            },
            "steps": steps,
            "marks": [{**m, "t": self.ms(m["t"])} for m in index.marks()],
            "anomalies": [
                {**a, **({"t0": self.ms(a["t0"]), "t1": self.ms(a["t1"])} if "t0" in a else {})}
                for a in index.anomalies()
            ],
            "request_status": ["pending", "kept", "discarded", "eval", "cancelled", "open"],
        }

    # -- lane states
    def lanes(
        self, *, start_ms=None, end_ms=None, buckets=None, res_ms=None, lanes: Iterable[int] | None = None
    ) -> bytes:
        index = self.index
        a, b = self._window(start_ms, end_ms)
        nb, w = self._buckets(a, b, buckets, res_ms)
        ids = (
            list(index.lane_order()) if lanes is None else [lane for lane in lanes if 0 <= lane < len(index.lane_ids)]
        )
        segments, counts = [], []
        for lane in ids:
            seg = run_length(index.paint_lane(lane, a, w, nb), a, w, self.t0)
            segments.append(seg)
            counts.append(len(seg) // 3)
        data = np.concatenate(segments) if segments else np.empty(0, dtype=np.int32)
        header = {
            "start_ms": self.ms(a),
            "end_ms": self.ms(b),
            "buckets": nb,
            "bucket_ms": w * 1000.0,
            "lanes": ids,
            "counts": counts,
            "generation": index.generation,
        }
        return encode_frame(header, {"segs": data.astype(np.int32)})

    def fleet(self, *, start_ms=None, end_ms=None, buckets=1600, oversample=8) -> bytes:
        index = self.index
        a, b = self._window(start_ms, end_ms)
        nb = max(1, min(4000, int(buckets)))
        sub = nb * max(1, min(32, int(oversample)))
        w = (b - a) / sub
        if not (math.isfinite(w) and w > 0.0):
            raise ValueError("window bucket width out of finite positive range")
        hist = np.zeros((nb, N_STATES), dtype=np.float64)
        lanes = index.lane_order()
        for lane in lanes:
            states = index.paint_lane(lane, a, w, sub).reshape(nb, -1)
            for state in range(N_STATES):
                hist[:, state] += np.count_nonzero(states == state, axis=1)
        norm = float(max(1, len(lanes)) * (sub // nb))
        hist /= norm
        return encode_frame(
            {
                "start_ms": self.ms(a),
                "end_ms": self.ms(b),
                "buckets": nb,
                "states": N_STATES,
                "generation": index.generation,
            },
            {"hist": hist.astype(np.float32).ravel()},
        )

    # -- phases of one lane
    def phases(self, lane: int, *, start_ms=None, end_ms=None, min_ms: float = 0.0) -> bytes:
        index = self.index
        a, b = self._window(start_ms, end_ms)
        ph = index.lane_phase_arrays(int(lane))
        ignored = {i for i, name in enumerate(index.phase_types) if name in IGNORED_PHASES}
        keep = (
            (ph["t1"] > a)
            & (ph["t0"] < b)
            & ~np.isin(ph["ptype"], list(ignored))
            & ((ph["t1"] - ph["t0"]) * 1000.0 >= float(min_ms))
        )
        t0, t1, pt = ph["t0"][keep], ph["t1"][keep], ph["ptype"][keep]
        # nesting by containment (producer depth tags are optional)
        levels: list[list[int]] = [[], [], [], []]
        stack: list[float] = []
        for s, e, p in zip(t0.tolist(), t1.tolist(), pt.tolist(), strict=False):
            while stack and stack[-1] <= s:
                stack.pop()
            while stack and stack[-1] < e:
                stack.pop()
            depth = min(3, len(stack))
            levels[depth].extend((_clip_i32_scalar(self.ms(s)), _clip_i32_scalar(self.ms(e)), _clip_i32_scalar(p)))
            stack.append(e)
        arrays = {f"d{d}": np.asarray(level, dtype=np.int32) for d, level in enumerate(levels)}
        return encode_frame(
            {
                "lane": int(lane),
                "start_ms": self.ms(a),
                "end_ms": self.ms(b),
                "generation": index.generation,
                "phase_types": index.phase_types,
            },
            arrays,
        )

    # -- telemetry
    def telemetry(
        self,
        lanes: Iterable[int] | None,
        *,
        start_ms=None,
        end_ms=None,
        bin_ms: float | None = None,
        buckets: int | None = None,
    ) -> bytes:
        index = self.index
        n_lanes = len(index.lane_tenants())
        req_lanes = list(index.lane_order()) if lanes is None else list(dict.fromkeys(int(x) for x in lanes))
        # Internal trusted workbench: allow arbitrary lane counts
        for lane in req_lanes:
            if lane < 0 or lane >= n_lanes:
                raise KeyError(f"lane {lane} out of range")
        a, b = self._window(start_ms, end_ms)
        nb, w = self._buckets(a, b, buckets, bin_ms)
        tel_all = index._telemetry_by_lane()
        arrays, ids = {}, []
        for lane in req_lanes:
            tel = tel_all.get(lane)
            ids.append(lane)
            for metric, key in (("util", "util"), ("mem", "mem"), ("power", "power")):
                out = np.full(nb, np.nan, dtype=np.float32)
                if tel is not None and len(tel["ts"]):
                    sel = (tel["ts"] >= a) & (tel["ts"] < b)
                    if sel.any():
                        vals = tel[key][sel].astype(np.float64)
                        fin = np.isfinite(vals)
                        if fin.any():
                            idx = np.clip(((tel["ts"][sel][fin] - a) / w).astype(np.int64), 0, nb - 1)
                            total = np.bincount(idx, weights=vals[fin], minlength=nb)
                            count = np.bincount(idx, minlength=nb)
                            with np.errstate(invalid="ignore", divide="ignore"):
                                out = np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)
                arrays[f"{metric}{lane}"] = out
        return encode_frame(
            {
                "start_ms": self.ms(a),
                "end_ms": self.ms(b),
                "buckets": nb,
                "bin_ms": w * 1000.0,
                "lanes": ids,
                "generation": index.generation,
            },
            arrays,
        )

    # -- requests
    def requests(self, engine: int, *, start_ms=None, end_ms=None, limit: int = MAX_REQUEST_ROWS) -> bytes:
        index = self.index
        a, b = self._window(start_ms, end_ms)
        engine = int(engine)
        req = index.engine_requests(engine)
        slots, n_slots, max_dur = index.engine_slots(engine)
        lo = int(np.searchsorted(req["t0"], a - max_dur, side="left"))
        hi = int(np.searchsorted(req["t0"], b, side="left"))
        idx = np.arange(lo, hi)
        idx = idx[req["t1"][idx] >= a]
        truncated = len(idx) > limit
        if truncated:
            idx = idx[:0]
        out = np.empty((len(idx), REQ_STRIDE), dtype=np.int64)
        if len(idx):
            out[:, 0] = _clip_i32_array(np.round((req["t0"][idx] - self.t0) * 1000.0))
            out[:, 1] = _clip_i32_array(np.round((req["t1"][idx] - self.t0) * 1000.0))
            ttft = req["ttft"][idx]
            ttft_ms = np.where(np.isfinite(ttft), np.round(ttft.astype(np.float64) * 1000.0), -1.0)
            out[:, 2] = _clip_i32_array(ttft_ms)
            out[:, 3] = np.clip(slots[idx], _I32_MIN, _I32_MAX)
            out[:, 4] = np.clip(req["ptok"][idx], _I32_MIN, _I32_MAX)
            out[:, 5] = np.clip(req["ctok"][idx], _I32_MIN, _I32_MAX)
            out[:, 6] = np.clip(req["sample"][idx], -1, _I32_MAX)
            out[:, 7] = np.clip(req["group"][idx], -1, _I32_MAX)
            out[:, 8] = np.clip(req["status"][idx], _I32_MIN, _I32_MAX)
            out[:, 9] = np.clip(req["op"][idx], _I32_MIN, _I32_MAX)
        return encode_frame(
            {
                "engine": engine,
                "start_ms": self.ms(a),
                "end_ms": self.ms(b),
                "n": int(len(idx)),
                "slots": int(n_slots),
                "max_dur_ms": max_dur * 1000.0,
                "truncated": truncated,
                "in_window": int(hi - lo),
                "stride": REQ_STRIDE,
                "generation": index.generation,
            },
            {"req": out.astype(np.int32).ravel()},
        )

    def inflight(
        self, *, start_ms=None, end_ms=None, bin_ms: float | None = None, buckets: int | None = None
    ) -> bytes:
        index = self.index
        a, b = self._window(start_ms, end_ms)
        nb, w = self._buckets(a, b, buckets, bin_ms)
        table = index.request_table()
        n_rows = len(table["offsets"]) - 1
        arrays = {}
        for engine in range(n_rows):
            req = index.engine_requests(engine)
            if not len(req["t0"]):
                continue
            level = mean_overlap(req["t0"], req["t1"], a, w, nb)
            arrays[f"e{engine}"] = level.astype(np.float32)
        return encode_frame(
            {
                "start_ms": self.ms(a),
                "end_ms": self.ms(b),
                "buckets": nb,
                "bin_ms": w * 1000.0,
                "engines": [int(k[1:]) for k in arrays],
                "generation": index.generation,
            },
            arrays,
        )

    def fleet_series(self, *, start_ms=None, end_ms=None, buckets: int = 1200) -> bytes:
        """Fleet-wide continuous tracks: mean GPU util and total in-flight requests."""
        index = self.index
        a, b = self._window(start_ms, end_ms)
        nb, w = self._buckets(a, b, buckets, None)
        tel = index._combined("telemetry")
        util = np.full(nb, np.nan, dtype=np.float32)
        if len(tel["ts"]):
            sel = (tel["ts"] >= a) & (tel["ts"] < b)
            if sel.any():
                idx = np.clip(((tel["ts"][sel] - a) / w).astype(np.int64), 0, nb - 1)
                total = np.bincount(idx, weights=tel["util"][sel].astype(np.float64), minlength=nb)
                count = np.bincount(idx, minlength=nb)
                with np.errstate(invalid="ignore", divide="ignore"):
                    util = np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)
        table = index.request_table()
        inflight = np.zeros(nb, dtype=np.float32)
        gen = table["engine"] <= len(index.engines())
        if gen.any():
            inflight = mean_overlap(table["t0"][gen], table["t1"][gen], a, w, nb).astype(np.float32)
        return encode_frame(
            {
                "start_ms": self.ms(a),
                "end_ms": self.ms(b),
                "buckets": nb,
                "bin_ms": w * 1000.0,
                "generation": index.generation,
            },
            {"fleet/gpu_util": util, "fleet/requests_in_flight": inflight},
        )

    def request_detail(self, op: int) -> dict[str, Any]:
        index = self.index
        table = index.request_table()
        hits = np.flatnonzero(table["op"] == int(op))
        if not len(hits):
            raise KeyError(f"unknown request {op}")
        i = int(hits[0])
        engines = index.engines()
        engine = int(table["engine"][i])
        sample = int(table["sample"][i])
        terminal = None
        if sample >= 0:
            try:
                connection = index.parquet.connect(read_only=True)
                try:
                    row = connection.execute(
                        "SELECT outcome, reward, eval_name, eval_step, trainer_step, group_id, prompt_tokens, "
                        "response_tokens, reward_metrics FROM terminal_index WHERE run_id=? AND sample_id=? "
                        "ORDER BY eval_name NULLS FIRST LIMIT 1",
                        [index.parquet.run_id, sample],
                    ).fetchone()
                finally:
                    connection.close()
                if row is not None:
                    terminal = dict(
                        zip(
                            (
                                "outcome",
                                "reward",
                                "eval_name",
                                "eval_step",
                                "trainer_step",
                                "group_id",
                                "prompt_tokens",
                                "response_tokens",
                                "reward_metrics",
                            ),
                            row,
                            strict=False,
                        )
                    )
            except Exception:  # noqa: BLE001 - terminal details are optional
                logger.debug("Optional terminal detail query failed for sample %s", sample, exc_info=True)
                terminal = None
        status_names = ["pending", "kept", "discarded", "eval", "cancelled", "open"]
        ttft = float(table["ttft"][i])
        return {
            "id": int(op),
            "operation_id": index.op_ids[int(op)],
            "engine": engine,
            "engine_addr": engines[engine]["addr"] if engine < len(engines) else None,
            "start_ms": self.ms(float(table["t0"][i])),
            "end_ms": self.ms(float(table["t1"][i])),
            "open": bool(table["open"][i]),
            "ttft_ms": None if not math.isfinite(ttft) else ttft * 1000.0,
            "prompt_tokens": int(table["ptok"][i]),
            "completion_tokens": int(table["ctok"][i]),
            "sample_id": sample if sample >= 0 else None,
            "group_id": int(table["group"][i]) if table["group"][i] >= 0 else None,
            "weight_version": int(table["wv"][i]) if table["wv"][i] >= 0 else None,
            "status": status_names[int(table["status"][i])],
            "terminal": terminal,
        }

