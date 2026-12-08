"""Pure metric query, downsampling, smoothing, and multi-run comparison projections."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict, defaultdict
from typing import Any

from venus_insight.schema.registry import MetricFamilyRegistry, default_metric_registry
from venus_insight.storage.catalog import RunHandle
from venus_insight.storage.reader import RunReader


def _registry_for(handle: RunHandle) -> MetricFamilyRegistry:
    meta = handle.catalog.read_meta()
    items = meta.get("metric_families")
    if isinstance(items, list) and items:
        try:
            return MetricFamilyRegistry.from_meta(items)
        except (TypeError, ValueError, KeyError):
            pass
    return default_metric_registry()



_SERIES_CACHE_LOCK = threading.Lock()
_SERIES_CACHE: OrderedDict[str, tuple[tuple[int, int, int, int, int], tuple[dict[str, list[tuple[int, float, float]]], dict[str, str]]]] = OrderedDict()
_SERIES_CACHE_MAX = 32

def _extract_series_map(handle: RunHandle) -> tuple[dict[str, list[tuple[int, float, float]]], dict[str, str]]:
    """Return {metric_name: [(step, ts, value), ...]} and {metric_name: step_key}. Cached by stat fingerprint."""
    key = str(handle.root)
    fp = handle.catalog.live_fingerprint()
    with _SERIES_CACHE_LOCK:
        cached = _SERIES_CACHE.get(key)
        if cached is not None and cached[0] == fp:
            _SERIES_CACHE.move_to_end(key)
            return cached[1]
    reader = RunReader(handle.catalog)
    records = reader.read_metrics_records()
    by_metric_step: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    step_keys: dict[str, str] = {}
    for rec in records:
        ts = float(rec.get("ts") or 0.0)
        step = int(rec.get("step") or 0)
        sk = str(rec.get("step_key") or "train/step")
        metrics = rec.get("metrics") or {}
        for name, val in metrics.items():
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                continue
            by_metric_step[name][step] = (ts, float(val))
            step_keys.setdefault(name, sk)

    out: dict[str, list[tuple[int, float, float]]] = {}
    for name, smap in by_metric_step.items():
        pts = [(step, ts, val) for step, (ts, val) in sorted(smap.items())]
        if pts:
            out[name] = pts
    result = (out, step_keys)
    with _SERIES_CACHE_LOCK:
        _SERIES_CACHE[key] = (fp, result)
        _SERIES_CACHE.move_to_end(key)
        while len(_SERIES_CACHE) > _SERIES_CACHE_MAX:
            _SERIES_CACHE.popitem(last=False)
    return result


def _downsample(points: list[tuple[int, float, float, float]], max_points: int) -> list[tuple[int, float, float, float]]:
    """Min-max envelope downsampling preserving BOTH high and low spikes per bucket in chronological order."""
    if max_points <= 0 or len(points) <= max_points:
        return points
    if max_points <= 2:
        return [points[0], points[-1]]
    n_buckets = max(1, (max_points - 2) // 2)
    bucket_size = (len(points) - 2) / n_buckets
    out = [points[0]]
    for i in range(n_buckets):
        lo = 1 + int(i * bucket_size)
        hi = min(len(points) - 1, 1 + int((i + 1) * bucket_size))
        if hi <= lo:
            continue
        chunk = points[lo:hi]
        lo_idx = min(range(len(chunk)), key=lambda j: chunk[j][2])
        hi_idx = max(range(len(chunk)), key=lambda j: chunk[j][2])
        if lo_idx == hi_idx:
            out.append(chunk[lo_idx])
        elif lo_idx < hi_idx:
            out.append(chunk[lo_idx])
            out.append(chunk[hi_idx])
        else:
            out.append(chunk[hi_idx])
            out.append(chunk[lo_idx])
    out.append(points[-1])
    return out


def _smooth_ema(values: list[float], alpha: float) -> list[float]:
    if alpha <= 0.0 or len(values) <= 1:
        return values
    alpha = min(0.99, max(0.0, alpha))
    out: list[float] = []
    acc = values[0]
    for v in values:
        acc = alpha * acc + (1.0 - alpha) * v
        out.append(acc)
    return out


def metric_catalog(handle: RunHandle) -> dict[str, Any]:
    series_map, step_keys = _extract_series_map(handle)
    reg = _registry_for(handle)
    metrics_list: list[dict[str, Any]] = []
    families_seen: dict[str, dict[str, Any]] = {}

    for name in sorted(series_map):
        pts = series_map[name]
        fam = reg.classify(name)
        if fam.id not in families_seen:
            families_seen[fam.id] = {
                "id": fam.id,
                "label": fam.label,
                "priority": fam.priority,
                "description": fam.description,
                "count": 0,
            }
        families_seen[fam.id]["count"] += 1
        vals = [p[2] for p in pts]
        metrics_list.append(
            {
                "name": name,
                "family": fam.id,
                "family_label": fam.label,
                "step_key": step_keys.get(name, "train/step"),
                "count": len(pts),
                "min_step": pts[0][0],
                "max_step": pts[-1][0],
                "latest": vals[-1],
                "min": min(vals),
                "max": max(vals),
            }
        )

    families = sorted(families_seen.values(), key=lambda f: (f["priority"], f["label"]))
    return {
        "run_id": handle.run_id,
        "families": families,
        "metrics": metrics_list,
    }


def metric_series(
    handle: RunHandle,
    names: list[str],
    *,
    max_points: int = 800,
    smooth: float = 0.0,
) -> dict[str, Any]:
    series_map, step_keys = _extract_series_map(handle)
    out: dict[str, Any] = {}
    for name in names:
        pts = series_map.get(name)
        if not pts:
            out[name] = {"step_key": step_keys.get(name, "train/step"), "steps": [], "ts": [], "values": [], "raw": []}
            continue
        full_raw = [p[2] for p in pts]
        full_vals = _smooth_ema(full_raw, smooth) if smooth > 0 else full_raw
        combined = [(p[0], p[1], p[2], v) for p, v in zip(pts, full_vals)]
        sampled = _downsample(combined, max_points)
        steps = [p[0] for p in sampled]
        ts = [p[1] for p in sampled]
        raw = [p[2] for p in sampled]
        vals = [p[3] for p in sampled]
        out[name] = {
            "step_key": step_keys.get(name, "train/step"),
            "steps": steps,
            "ts": ts,
            "values": vals,
            "raw": raw,
        }
    return {"run_id": handle.run_id, "series": out}


def metric_step_series(handle: RunHandle, metric_names: list[str], *, max_points: int = 2000) -> dict[str, Any]:
    """Step-indexed metric rows for Timeline metric overlay tracks."""
    series_map, _ = _extract_series_map(handle)
    rows: list[dict[str, Any]] = []
    for name in metric_names:
        for s, t, v in _downsample(series_map.get(name, []), max_points):
            rows.append({"metric_name": name, "step": s, "ts": t, "value": v})
    return {"run_id": handle.run_id, "metrics": rows}


def compare_metrics(
    handles: list[RunHandle],
    names: list[str],
    *,
    max_points: int = 600,
    smooth: float = 0.0,
) -> dict[str, Any]:
    runs_out: dict[str, Any] = {}
    for h in handles:
        runs_out[h.run_id] = metric_series(h, names, max_points=max_points, smooth=smooth)["series"]
    return {"metrics": names, "runs": runs_out}


def metric_catalog_multi(handles: list[RunHandle]) -> dict[str, Any]:
    """Return the merged union of metric catalogs across multiple runs."""
    by_name: dict[str, dict[str, Any]] = {}
    fam_order_map: dict[str, int] = {}
    for h in handles:
        cat = metric_catalog(h)
        for idx, fam in enumerate(cat.get("families", [])):
            fam_order_map.setdefault(fam["id"], fam.get("order", idx))
        for m in cat["metrics"]:
            name = m["name"]
            cur = by_name.get(name)
            if cur is None:
                by_name[name] = {**m, "run_count": 1}
            else:
                cur["run_count"] += 1
                cur["count"] = max(cur["count"], m["count"])
                if m["max_step"] >= cur["max_step"]:
                    cur["max_step"] = m["max_step"]
                    cur["latest"] = m["latest"]
                cur["min_step"] = min(cur["min_step"], m["min_step"])
                if m["min"] is not None:
                    cur["min"] = m["min"] if cur["min"] is None else min(cur["min"], m["min"])
                if m["max"] is not None:
                    cur["max"] = m["max"] if cur["max"] is None else max(cur["max"], m["max"])

    items = sorted(by_name.values(), key=lambda x: (fam_order_map.get(x["family"], 99), x["name"]))
    fam_counts: dict[str, dict[str, Any]] = {}
    for item in items:
        fid = item["family"]
        if fid not in fam_counts:
            fam_counts[fid] = {"id": fid, "label": item["family_label"], "order": fam_order_map.get(fid, 99), "count": 0}
        fam_counts[fid]["count"] += 1
    families = sorted(fam_counts.values(), key=lambda x: (x["order"], x["label"]))
    return {
        "run_ids": [h.run_id for h in handles],
        "families": families,
        "metrics": items,
    }
