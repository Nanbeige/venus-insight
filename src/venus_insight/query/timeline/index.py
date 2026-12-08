"""In-memory two-layer timeline index (`committed` + ephemeral `live` head).

Builds GPU lanes, serving engine inventories, request slot tracks, step boundaries,
lifecycle markers, and straggler/anomaly diagnostics directly from observed Parquet facts.
"""

from __future__ import annotations

import heapq
import math
import re
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from venus_insight.query.timeline.ingest import _TimelineIngestMixin
from venus_insight.query.timeline.primitives import (
    AUX,
    AUX_UTIL_THRESHOLD,
    CKPT,
    CONC,
    ERROR,
    FAMILY_REWARD,
    IDLE,
    IGNORED_PHASES,
    LIVE_HEAD_FRESH_S,
    LIVE_SHARDS_FRESH_S,
    MIN_TELEMETRY_GAP_S,
    NONE,
    OFFLOAD,
    PAINT_ORDER,
    PREP,
    REQ_EVAL,
    REQ_OPEN,
    REQ_PENDING,
    RESTART,
    ROLLOUT,
    SYNC,
    TELEMETRY_GAP_FACTOR,
    TRAIN,
    UNKNOWN,
    _Layer,
    _norm_url,
    _short_detail,
    coverage_mask,
    intersect_intervals,
    phase_state,
    union_intervals,
)


class TimelineIndex(_TimelineIngestMixin):
    """Incremental timeline index of one Parquet-backed run."""

    def __init__(self, catalog: Any):
        self.store = catalog
        self.catalog = catalog
        self.parquet = catalog
        self._lock = threading.RLock()
        self._refresh_lock = threading.Lock()
        self._last_refresh = 0.0
        self.generation = 0
        self._known_shards: set[str] = set()
        self.committed = _Layer()
        self.head = _Layer()
        self._head_key: tuple[str, int, frozenset[int]] | None = None
        self.head_written_at: float | None = None
        # identity tables (append-only, shared by both layers)
        self.lane_ids: dict[tuple[str, int], int] = {}
        self.phase_types: list[str] = []
        self._phase_type_ids: dict[str, int] = {}
        self.urls: list[str] = []
        self._url_ids: dict[str, int] = {}
        self.op_ids: list[str] = []
        self._op_index: dict[str, int] = {}
        self._lane_ranks: dict[int, set[int]] = {}
        # committed open request starts / ends whose partner is not committed yet
        self._open_starts: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self._orphan_ends: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self._terminal_outcomes: dict[int, str] = {}
        self._terminal_lut: np.ndarray | None = None
        self._derived: dict[Any, Any] = {}

    # ------------------------------------------------------------------ ids
    def _lane(self, node: Any, gpu: Any) -> int | None:
        if node is None or gpu is None:
            return None
        key = (str(node), int(gpu))
        lane = self.lane_ids.get(key)
        if lane is None:
            lane = self.lane_ids[key] = len(self.lane_ids)
        return lane

    def _ptype(self, name: str) -> int:
        idx = self._phase_type_ids.get(name)
        if idx is None:
            idx = self._phase_type_ids[name] = len(self.phase_types)
            self.phase_types.append(name)
        return idx

    def _url(self, url: str | None) -> int:
        url = _norm_url(url)
        if url is None:
            return -1
        idx = self._url_ids.get(url)
        if idx is None:
            idx = self._url_ids[url] = len(self.urls)
            self.urls.append(url)
        return idx

    def _op(self, op: str) -> int:
        idx = self._op_index.get(op)
        if idx is None:
            idx = self._op_index[op] = len(self.op_ids)
            self.op_ids.append(op)
        return idx

    # ------------------------------------------------------------- refresh

    # --------------------------------------------------------------- views
    def _cached(self, key: Any, build):
        with self._lock:
            hit = self._derived.get(key)
            if hit is not None:
                return hit
        value = build()
        with self._lock:
            self._derived[key] = value
        return value

    def bounds(self) -> tuple[float, float] | None:
        lo = [x for x in (self.committed.min_ts, self.head.min_ts) if x is not None]
        hi = [x for x in (self.committed.max_ts, self.head.max_ts) if x is not None]
        if not lo or not hi:
            return None
        return min(lo), max(hi)

    def live(self) -> bool:
        return self.live_source() is not None

    def live_source(self) -> str | None:
        """``head``: seconds-fresh rows from the collector; ``shards``: only minute shards still growing."""
        if self.head_written_at is not None and time.time() - self.head_written_at < LIVE_HEAD_FRESH_S:
            return "head"
        bounds = self.bounds()
        if bounds is not None and time.time() - bounds[1] < LIVE_SHARDS_FRESH_S:
            return "shards"
        return None

    def now_edge(self) -> float:
        bounds = self.bounds()
        edge = bounds[1] if bounds else time.time()
        if self.live_source() == "head":
            edge = max(edge, min(time.time(), (self.head_written_at or edge) + 5.0))
        return edge

    def _combined(self, name: str) -> dict[str, np.ndarray]:
        a = getattr(self.committed, name).arrays()
        b = getattr(self.head, name).arrays()
        if not len(next(iter(b.values()))):
            return a
        return {key: np.concatenate([a[key], b[key]]) for key in a}

    def runtime_events(self) -> list[dict[str, Any]]:
        return self.committed.runtime + self.head.runtime

    def topology(self) -> list[dict[str, Any]]:
        return self.committed.topology + self.head.topology

    # ---- engines
    def engines(self) -> list[dict[str, Any]]:
        def build():
            engines: dict[str, dict[str, Any]] = {}
            for snapshot in sorted(self.topology(), key=lambda item: item["ts"]):
                for engine in snapshot["engines"]:
                    addr = _norm_url(engine.get("addr"))
                    if addr is None:
                        continue
                    entry = engines.setdefault(
                        addr,
                        {
                            "addr": addr,
                            "worker_type": engine.get("worker_type") or "regular",
                            "engine_rank": engine.get("engine_rank"),
                            "lanes": [],
                            "first_seen": snapshot["ts"],
                        },
                    )
                    for node, gpu in engine.get("gpus") or []:
                        lane = self._lane(node, gpu)
                        if lane not in entry["lanes"]:
                            entry["lanes"].append(lane)
            # ids follow first appearance so a replacement engine (new port after
            # recovery) appends instead of renumbering the engines already shown
            ordered = sorted(
                engines.values(),
                key=lambda item: (
                    item["first_seen"],
                    item["engine_rank"] if item["engine_rank"] is not None else 1 << 30,
                    item["addr"],
                ),
            )
            for index, entry in enumerate(ordered):
                entry["id"] = index
            return ordered

        return self._cached(("engines", self.generation), build)

    def request_table(self) -> dict[str, np.ndarray]:
        """All requests with resolved engine ids, status and open ends."""

        def build():
            req = self._combined("requests")
            engines = self.engines()
            by_addr = {engine["addr"]: engine["id"] for engine in engines}
            url_engine = np.asarray([by_addr.get(url, -1) for url in self.urls] + [-1], dtype=np.int32)
            engine = url_engine[req["url"]] if len(req["url"]) else np.empty(0, dtype=np.int32)
            n_engines = len(engines)
            unattributed = n_engines  # pseudo engine id for requests without observed engine
            engine = np.where(engine < 0, unattributed, engine).astype(np.int32)
            # reward-model calls are a separate row (the RM is not a rollout engine)
            engine = np.where(req["fam"] == FAMILY_REWARD, n_engines + 1, engine).astype(np.int32)
            status = np.full(len(req["t0"]), REQ_PENDING, dtype=np.int32)
            lut = self._terminal_lut
            if lut is not None and len(status):
                sample = req["sample"]
                known = (sample >= 0) & (sample < len(lut))
                status[known] = lut[sample[known]]
            for e0, e1 in self.eval_windows():
                inside = (req["t0"] >= e0) & (req["t0"] <= e1) & (status == REQ_PENDING)
                status[inside] = REQ_EVAL
            open_mask = ~np.isfinite(req["t1"])
            status[open_mask] = REQ_OPEN
            t1 = np.where(open_mask, self.now_edge(), req["t1"])
            order = np.lexsort((req["op"], req["t0"], engine))
            out = {key: value[order] for key, value in req.items()}
            out["t1"] = t1[order]
            out["engine"] = engine[order]
            out["status"] = status[order]
            out["open"] = open_mask[order]
            counts = (
                np.bincount(out["engine"], minlength=n_engines + 2) if len(order) else np.zeros(n_engines + 2, int)
            )
            out["offsets"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
            return out

        return self._cached(("requests", self.generation), build)

    def engine_requests(self, engine: int) -> dict[str, np.ndarray]:
        table = self.request_table()
        offsets = table["offsets"]
        if engine < 0 or engine + 1 >= len(offsets):
            raise KeyError(f"engine {engine} out of range")
        lo, hi = int(offsets[engine]), int(offsets[engine + 1])
        return {key: value[lo:hi] for key, value in table.items() if key != "offsets"}

    def engine_slots(self, engine: int) -> tuple[np.ndarray, int, float]:
        """Sticky slot lanes per request (lowest free slot at start)."""

        def build():
            req = self.engine_requests(engine)
            t0, t1 = req["t0"], req["t1"]
            slots = np.empty(len(t0), dtype=np.int32)
            free: list[int] = []
            busy: list[tuple[float, int]] = []
            used = 0
            for i in range(len(t0)):
                start = t0[i]
                while busy and busy[0][0] <= start:
                    heapq.heappush(free, heapq.heappop(busy)[1])
                slot = heapq.heappop(free) if free else used
                if slot == used:
                    used += 1
                slots[i] = slot
                heapq.heappush(busy, (t1[i], slot))
            max_dur = float(np.max(t1 - t0)) if len(t0) else 0.0
            return slots, used, max_dur

        return self._cached(("slots", self.generation, engine), build)

    def engine_busy(self, engine: int) -> tuple[np.ndarray, np.ndarray]:
        def build():
            req = self.engine_requests(engine)
            return union_intervals(req["t0"], req["t1"])

        return self._cached(("busy", self.generation, engine), build)

    # ---- lanes
    def lane_phase_arrays(self, lane: int) -> dict[str, np.ndarray]:
        if lane < 0 or lane >= len(self.lane_tenants()):
            raise KeyError(f"lane {lane} out of range")

        def build():
            ph = self._combined("phases")
            sel = ph["lane"] == lane
            out = {key: value[sel] for key, value in ph.items()}
            order = np.lexsort((-out["t1"], out["t0"]))
            return {key: value[order] for key, value in out.items()}

        return self._cached(("phases", self.generation, lane), build)

    def lane_telemetry(self, lane: int) -> dict[str, np.ndarray]:
        if lane < 0 or lane >= len(self.lane_tenants()):
            raise KeyError(f"lane {lane} out of range")

        def build():
            tel = self._combined("telemetry")
            sel = tel["lane"] == lane
            out = {key: value[sel] for key, value in tel.items()}
            order = np.argsort(out["ts"], kind="stable")
            return {key: value[order] for key, value in out.items()}

        return self._cached(("telemetry", self.generation, lane), build)

    def _telemetry_by_lane(self) -> dict[int, dict[str, np.ndarray]]:
        def build():
            tel = self._combined("telemetry")
            if not len(tel["lane"]):
                return {}
            order = np.lexsort((tel["ts"], tel["lane"]))
            sorted_tel = {key: value[order] for key, value in tel.items()}
            lanes, starts = np.unique(sorted_tel["lane"], return_index=True)
            ends = np.append(starts[1:], len(order))
            return {
                int(lane): {key: value[s:e] for key, value in sorted_tel.items()}
                for lane, s, e in zip(lanes, starts, ends, strict=False)
            }

        return self._cached(("telemetry_all", self.generation), build)

    def _phases_by_lane(self) -> dict[int, dict[str, np.ndarray]]:
        def build():
            ph = self._combined("phases")
            if not len(ph["lane"]):
                return {}
            order = np.lexsort((ph["t0"], ph["lane"]))
            sorted_ph = {key: value[order] for key, value in ph.items()}
            lanes, starts = np.unique(sorted_ph["lane"], return_index=True)
            ends = np.append(starts[1:], len(order))
            return {
                int(lane): {key: value[s:e] for key, value in sorted_ph.items()}
                for lane, s, e in zip(lanes, starts, ends, strict=False)
            }

        return self._cached(("phases_all", self.generation), build)

    def eval_windows(self) -> list[tuple[float, float]]:
        def build():
            windows, open_at = [], None
            for event in sorted(self.runtime_events(), key=lambda item: item["ts"]):
                if event.get("category") != "orchestrator" or event.get("event_type") != "eval":
                    continue
                if event.get("phase") == "start":
                    open_at = event["ts"]
                elif event.get("phase") == "end" and open_at is not None:
                    windows.append((open_at, event["ts"]))
                    open_at = None
            if open_at is not None:
                windows.append((open_at, self.now_edge()))
            return windows

        return self._cached(("eval", self.generation), build)

    def lane_tenants(self) -> dict[int, dict[str, Any]]:
        def build():
            engines = self.engines()
            hosted: dict[int, list[int]] = {}
            for engine in engines:
                for lane in engine["lanes"]:
                    hosted.setdefault(lane, []).append(engine["id"])
            processes: dict[int, list[dict[str, Any]]] = {}
            for (lane, name), info in {**self.committed.processes, **self.head.processes}.items():
                processes.setdefault(lane, []).append({"name": name, **info})
            tel = self._telemetry_by_lane()
            tenants = {}
            for lane in range(len(self.lane_ids)):
                ranks = sorted(self._lane_ranks.get(lane, ()))
                hosts = hosted.get(lane, [])
                procs = sorted(processes.get(lane, []), key=lambda item: -item["n"])
                if ranks and hosts:
                    kind = "colocated"
                elif ranks:
                    kind = "trainer"
                elif hosts:
                    kind = "engine"
                elif any(re.search(r"sglang|vllm|scheduler|tensorrt|triton", p["name"], re.I) for p in procs):
                    kind = "aux_inference"
                elif procs:
                    kind = "unknown"
                elif lane in tel and float(np.nanmax(tel[lane]["util"], initial=0.0)) > AUX_UTIL_THRESHOLD:
                    kind = "unknown"
                else:
                    kind = "idle"
                tenants[lane] = {
                    "kind": kind,
                    "ranks": ranks,
                    "engines": hosts,
                    "processes": [
                        {"name": p["name"], "mem_mb": p["mem"], "first": p["first"], "last": p["last"]}
                        for p in procs[:6]
                    ],
                }
            return tenants

        return self._cached(("tenants", self.generation), build)

    def lifecycle(self) -> list[dict[str, Any]]:
        """Fault / restart windows from runtime events, resolved to lanes."""

        def build():
            by_node: dict[str, list[int]] = {}
            for (node, _gpu), lane in self.lane_ids.items():
                by_node.setdefault(node, []).append(lane)
            engine_lanes: dict[str, set[int]] = {}
            for snapshot in self.topology():
                for engine in snapshot["engines"]:
                    addr = _norm_url(engine.get("addr"))
                    if addr is not None:
                        engine_lanes.setdefault(addr, set()).update(
                            self._lane(node, gpu) for node, gpu in engine.get("gpus") or []
                        )
            out, open_restarts = [], {}
            for event in sorted(self.runtime_events(), key=lambda item: item["ts"]):
                event_type = str(event.get("event_type") or "")
                outcome = str(event.get("outcome") or "")
                phase = str(event.get("phase") or "")
                fault = (
                    event_type.endswith("_fault")
                    or event_type in {"fault", "failure"}
                    or (
                        outcome in {"failure", "error", "fault", "crashed", "timeout"}
                        and event.get("category") == "infra"
                    )
                )
                restart = "restart" in event_type
                if not fault and not restart:
                    continue
                node, gpus = event.get("node"), event.get("gpus") or []
                resource = _norm_url(event.get("resource_id"))
                if resource in engine_lanes:
                    # engine faults are emitted by the monitor, not the engine:
                    # the engine URL is the identity that maps to GPUs
                    lanes = sorted(engine_lanes[resource])
                elif node is not None and gpus:
                    lanes = sorted(
                        {self.lane_ids[(str(node), int(g))] for g in gpus if (str(node), int(g)) in self.lane_ids}
                    )
                elif node is not None and event_type.startswith("node_"):
                    lanes = sorted(by_node.get(str(node), []))
                else:
                    lanes = []
                # a replacement engine may come back on another port: pair by slot detail
                key = (event_type, event.get("detail") or event.get("resource_id"), str(node), tuple(gpus))
                if restart and phase == "start":
                    open_restarts[key] = (event, lanes)
                    continue
                if restart and phase == "end":
                    start, start_lanes = open_restarts.pop(key, (None, []))
                    # the replacement may listen on a new URL: keep the GPUs of both ends
                    out.append(
                        {
                            "kind": "restart",
                            "t0": start["ts"] if start else event["ts"],
                            "t1": event["ts"],
                            "lanes": sorted(set(lanes) | set(start_lanes)),
                            "event_type": event_type,
                            "detail": event.get("detail"),
                            "outcome": outcome or None,
                        }
                    )
                    continue
                out.append(
                    {
                        "kind": "restart" if restart else "fault",
                        "t0": event["ts"],
                        "t1": event["ts"],
                        "lanes": lanes,
                        "event_type": event_type,
                        "detail": event.get("detail"),
                        "outcome": outcome or None,
                        "error_type": event.get("error_type"),
                    }
                )
            for key, (start, start_lanes) in open_restarts.items():
                out.append(
                    {
                        "kind": "restart",
                        "t0": start["ts"],
                        "t1": self.now_edge(),
                        "lanes": start_lanes,
                        "event_type": key[0],
                        "detail": start.get("detail"),
                        "open": True,
                    }
                )
            # a fault holds its lanes in ERROR until the following restart (or 1 s)
            faults = [item for item in out if item["kind"] == "fault"]
            restarts = sorted((item for item in out if item["kind"] == "restart"), key=lambda item: item["t0"])
            for fault in faults:
                nxt = next(
                    (r for r in restarts if r["t0"] >= fault["t0"] and set(r["lanes"]) & set(fault["lanes"])), None
                )
                fault["t1"] = nxt["t0"] if nxt else fault["t0"] + 1.0
            return out

        return self._cached(("lifecycle", self.generation), build)

    # ---- state painting
    def _lane_layers(self, lane: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """Intervals per state for one lane, in paint order."""

        def build():
            layers: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
            tel = self._telemetry_by_lane().get(lane)
            tenant = self.lane_tenants().get(lane, {"kind": "idle", "engines": []})
            bounds = self.bounds()
            # base: IDLE wherever telemetry shows the GPU alive
            if tel is not None and len(tel["ts"]):
                ts = tel["ts"]
                cadence = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
                gap = max(MIN_TELEMETRY_GAP_S, TELEMETRY_GAP_FACTOR * cadence)
                breaks = np.flatnonzero(np.diff(ts) > gap)
                starts = np.concatenate([[ts[0]], ts[breaks + 1]])
                ends = np.concatenate([ts[breaks], [ts[-1]]]) + cadence
                layers.setdefault(IDLE, []).append((starts, ends))
                if tenant["kind"] in ("aux_inference", "unknown"):
                    active = tel["util"] > AUX_UTIL_THRESHOLD
                    if active.any():
                        state = AUX if tenant["kind"] == "aux_inference" else UNKNOWN
                        a = ts[active]
                        layers.setdefault(state, []).append(union_intervals(a, a + cadence))
            elif bounds is not None and (self._lane_ranks.get(lane) or tenant["engines"]):
                layers.setdefault(IDLE, []).append((np.asarray([bounds[0]]), np.asarray([bounds[1]])))
            ph = self._phases_by_lane().get(lane)
            train_union = (np.empty(0), np.empty(0))
            if ph is not None and len(ph["t0"]):
                states = np.asarray(
                    [
                        phase_state(self.phase_types[p]) if self.phase_types[p] not in IGNORED_PHASES else NONE
                        for p in ph["ptype"]
                    ],
                    dtype=np.int32,
                )
                for state in (PREP, OFFLOAD, TRAIN, CKPT, SYNC):
                    sel = states == state
                    if sel.any():
                        layers.setdefault(state, []).append(union_intervals(ph["t0"][sel], ph["t1"][sel]))
                sel = states == TRAIN
                if sel.any():
                    train_union = union_intervals(ph["t0"][sel], ph["t1"][sel])
            busy = [self.engine_busy(engine) for engine in tenant["engines"]]
            if tenant["engines"] and not any(len(b[0]) for b in busy):
                # Only fall back to unattributed pool when the run has no per-engine attribution at all
                n_eng = len(self.engines())
                any_attributed = any(len(self.engine_busy(e)[0]) > 0 for e in range(n_eng))
                if not any_attributed:
                    busy = [self.engine_busy(n_eng)]
            if busy:
                b0 = np.concatenate([b[0] for b in busy]) if busy else np.empty(0)
                b1 = np.concatenate([b[1] for b in busy]) if busy else np.empty(0)
                b0, b1 = union_intervals(b0, b1)
            else:
                b0, b1 = np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
            # Resilience fallback: if an engine lane has rollout windows with active GPU util
            # where per-request GEN_START/GEN_END spans are missing (e.g. observer cutoff mid-run),
            # paint ROLLOUT from per-GPU util intersected with observed rollout windows.
            if tenant["engines"] and tel is not None and len(tel["ts"]):
                ts_u = tel["ts"]
                cad_u = float(np.median(np.diff(ts_u))) if len(ts_u) > 1 else 1.0
                active_u = tel["util"] > AUX_UTIL_THRESHOLD
                if active_u.any():
                    a_u = ts_u[active_u]
                    u0, u1 = union_intervals(a_u, a_u + cad_u)
                    r_wins = [
                        (float(st["r0"]), float(st["r1"]))
                        for st in self.steps()
                        if "r0" in st and "r1" in st and st["r1"] > st["r0"]
                    ]
                    if r_wins:
                        rw0 = np.asarray([w[0] for w in r_wins], dtype=np.float64)
                        rw1 = np.asarray([w[1] for w in r_wins], dtype=np.float64)
                        rw0, rw1 = union_intervals(rw0, rw1)
                        f0, f1 = intersect_intervals(u0, u1, rw0, rw1)
                        if len(f0):
                            b0 = np.concatenate([b0, f0]) if len(b0) else f0
                            b1 = np.concatenate([b1, f1]) if len(b1) else f1
                            b0, b1 = union_intervals(b0, b1)
            if len(b0):
                layers.setdefault(ROLLOUT, []).append((b0, b1))
                if len(train_union[0]):
                    layers.setdefault(CONC, []).append(intersect_intervals(train_union[0], train_union[1], b0, b1))
            for item in self.lifecycle():
                if lane in item["lanes"]:
                    state = ERROR if item["kind"] == "fault" else RESTART
                    layers.setdefault(state, []).append(
                        (np.asarray([item["t0"]]), np.asarray([max(item["t1"], item["t0"] + 1e-3)]))
                    )
            ordered = []
            for state in PAINT_ORDER:
                for s, e in layers.get(state, []):
                    if len(s):
                        ordered.append((state, np.asarray(s, dtype=np.float64), np.asarray(e, dtype=np.float64)))
            return ordered

        return self._cached(("layers", self.generation, lane), build)

    def paint_lane(self, lane: int, a: float, w: float, nb: int) -> np.ndarray:
        out = np.zeros(nb, dtype=np.uint8)
        for state, s, e in self._lane_layers(lane):
            out[coverage_mask(nb, a, w, s, e)] = state
        return out

    def lane_order(self) -> list[int]:
        return [lane for _, lane in sorted(self.lane_ids.items(), key=lambda item: (item[0][0], item[0][1]))]

    # ---- steps / marks / anomalies
    def steps(self) -> list[dict[str, Any]]:
        def build():
            keys = {
                ("rollout", "start"): "r0",
                ("rollout", "end"): "r1",
                ("train", "start"): "t0",
                ("train", "end"): "t1",
                ("weight_sync", "start"): "w0",
                ("weight_sync", "end"): "w1",
                ("eval", "start"): "e0",
                ("eval", "end"): "e1",
            }
            steps: dict[int, dict[str, float]] = {}
            for event in self.runtime_events():
                step = event.get("step")
                key = keys.get((event.get("event_type"), event.get("phase")))
                if step is None or key is None:
                    continue
                entry = steps.setdefault(int(step), {})
                if key == "w0":
                    # A step can have an initial pre-rollout weight_sync and a post-train weight_sync;
                    # keep the latest weight_sync start so w0..w1 does not span the whole step.
                    entry[key] = max(entry.get(key, -math.inf), event["ts"])
                elif key.endswith("0"):
                    entry[key] = min(entry.get(key, math.inf), event["ts"])
                else:
                    entry[key] = max(entry.get(key, -math.inf), event["ts"])
            # Fallback/enrich step anchors from scalar metrics stream so discrete step metrics
            # (e.g. rollout/raw_reward, perf/step_time) always align onto the timeline X axis.
            merged_msteps: dict[int, tuple[float, float]] = dict(self.committed.metric_steps)
            for s_int, (ft0, ft1) in self.head.metric_steps.items():
                prev = merged_msteps.get(s_int)
                merged_msteps[s_int] = (ft0, ft1) if prev is None else (min(prev[0], ft0), max(prev[1], ft1))
            for s_int, (ft0, ft1) in merged_msteps.items():
                entry = steps.setdefault(s_int, {})
                if "r0" not in entry and "t0" not in entry:
                    entry["r0"] = ft0
                if "t1" not in entry and ft1 > ft0 + 0.5:
                    entry["t1"] = ft1

            out = []
            for step, entry in sorted(steps.items()):
                if "w0" in entry and "w1" in entry and entry["w1"] < entry["w0"]:
                    # An in-progress post-train weight_sync started after an earlier completed pre-rollout sync;
                    # drop the stale earlier w1 so we never emit an inverted interval (w0 > w1).
                    entry.pop("w1", None)
                anchor = entry.get("r0", entry.get("t0"))
                if anchor is None:
                    continue
                out.append({"step": step, **{k: v for k, v in entry.items() if math.isfinite(v)}, "anchor": anchor})
            return out

        return self._cached(("steps", self.generation), build)

    def marks(self) -> list[dict[str, Any]]:
        out = []
        interesting = {"checkpoint", "eval", "task_controller", "qat_weight_publish_complete"}
        for event in self.runtime_events():
            event_type = str(event.get("event_type") or "")
            if event_type in interesting and event.get("phase") in ("start", "instant", None):
                out.append({"t": event["ts"], "type": event_type, "step": event.get("step")})
        for item in self.lifecycle():
            out.append(
                {
                    "t": item["t0"],
                    "type": item["kind"] + ":" + item["event_type"],
                    "detail": _short_detail(item.get("detail")),
                }
            )
        return sorted(out, key=lambda item: item["t"])

    def anomalies(self) -> list[dict[str, Any]]:
        def build():
            out: list[dict[str, Any]] = []
            tenants = self.lane_tenants()
            for lane, tenant in tenants.items():
                if tenant["kind"] == "unknown":
                    names = ", ".join(p["name"] for p in tenant["processes"][:3]) or "no process record"
                    out.append({"kind": "unknown", "lanes": [lane], "text": f"untracked GPU occupant ({names})"})
            for item in self.lifecycle():
                out.append(
                    {
                        "kind": "failure" if item["kind"] == "fault" else "restart",
                        "lanes": item["lanes"],
                        "t0": item["t0"],
                        "t1": item["t1"],
                        "text": f"{item['event_type']} {_short_detail(item.get('detail'))}".strip(),
                    }
                )
            # telemetry that stopped while the run kept going
            bounds = self.bounds()
            tel = self._telemetry_by_lane()
            if bounds is not None and tel:
                last = {lane: float(arrays["ts"][-1]) for lane, arrays in tel.items() if len(arrays["ts"])}
                newest = max(last.values())
                for lane, ts in last.items():
                    if newest - ts > 120.0:
                        out.append(
                            {
                                "kind": "telemetry_gap",
                                "lanes": [lane],
                                "t0": ts,
                                "t1": newest,
                                "text": f"telemetry stopped {newest - ts:.0f}s before the latest sample",
                            }
                        )
            # stragglers: per-step compute time per trainer lane vs the median lane
            compute = self._straggler_scores()
            if compute:
                median = float(np.median(list(compute.values())))
                for lane, score in compute.items():
                    if median > 0 and score > 1.15 * median:
                        out.append(
                            {
                                "kind": "straggler",
                                "lanes": [lane],
                                "text": f"compute phases ×{score / median:.2f} of the median trainer GPU",
                            }
                        )
            # concurrent train + inference on one GPU
            for lane in tenants:
                for state, s, e in self._lane_layers(lane):
                    if state == CONC and len(s) and float(np.sum(e - s)) > 1.0:
                        out.append(
                            {
                                "kind": "concurrent",
                                "lanes": [lane],
                                "t0": float(s[0]),
                                "t1": float(e[-1]),
                                "text": f"train and inference overlap {float(np.sum(e - s)):.1f}s",
                            }
                        )
                        break
            return out

        return self._cached(("anomalies", self.generation), build)

    def _straggler_scores(self) -> dict[int, float]:
        compute_names = {
            i
            for i, name in enumerate(self.phase_types)
            if re.fullmatch(r"forward|backward|forward-backward|log_probs|ref_log_probs", name)
        }
        if not compute_names:
            return {}
        ph = self._combined("phases")
        sel = np.isin(ph["ptype"], list(compute_names))
        if not sel.any():
            return {}
        lanes = ph["lane"][sel]
        durations = (ph["t1"] - ph["t0"])[sel]
        totals = np.bincount(lanes, weights=durations)
        present = np.flatnonzero(np.bincount(lanes))
        if len(present) < 2:
            return {}
        return {int(lane): float(totals[lane]) for lane in present}

