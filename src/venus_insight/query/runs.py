"""Run discovery, KPI summary, and sparkline projections."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any

from venus_insight.query.metrics import _extract_series_map
from venus_insight.storage.catalog import RunHandle

logger = logging.getLogger(__name__)


def _pick_first(
    series_map: dict[str, list[tuple[int, float, float]]], candidates: tuple[str, ...]
) -> tuple[str | None, list[tuple[int, float, float]]]:
    for c in candidates:
        if c in series_map and series_map[c]:
            return c, series_map[c]
    for name, pts in series_map.items():
        for c in candidates:
            if name.endswith(c) and pts:
                return name, pts
    return None, []


_RUN_SUMMARY_LOCK = threading.Lock()
_RUN_SUMMARY_CACHE: OrderedDict[str, tuple[tuple[int, int, int, int, int], str, dict[str, Any]]] = OrderedDict()
_RUN_SUMMARY_CACHE_MAX = 256
_TERMINAL_STATUSES = frozenset({"finished", "completed", "failed", "cancelled"})


def _refresh_cached_live_status(
    cached: dict[str, Any], fp: tuple[int, int, int, int, int]
) -> dict[str, Any]:
    now = time.time()
    raw_s = str(cached.get("_raw_status") or "")
    head_ns = fp[2]
    max_ts_v = cached.get("max_ts")
    if head_ns > 0 and fp[3] > 0:
        age = max(0.0, now - head_ns / 1e9)
        is_l = age < 120.0
        cached["live_age_s"] = round(age, 2)
        cached["is_live"] = is_l
        cached["status"] = "live" if is_l else (raw_s or "finished")
    elif max_ts_v is not None and raw_s not in _TERMINAL_STATUSES:
        age = max(0.0, now - float(max_ts_v))
        is_l = age < (180.0 if raw_s == "running" else 90.0)
        cached["live_age_s"] = round(age, 2)
        cached["is_live"] = is_l
        cached["status"] = "live" if is_l else (raw_s or "finished")
    cached.pop("_raw_status", None)
    return cached


def _compute_max_step(series_map: dict[str, list[tuple[int, float, float]]]) -> int:
    max_step = 0
    for name, pts in series_map.items():
        if not name.startswith("synthesis/") and pts and pts[-1][0] > max_step:
            max_step = pts[-1][0]
    if max_step == 0:
        for pts in series_map.values():
            if pts and pts[-1][0] > max_step:
                max_step = pts[-1][0]
    return max_step


def _count_samples_and_gpus(
    handle: RunHandle, meta: dict[str, Any], streams: dict[str, int]
) -> tuple[int, int]:
    sample_count = streams.get("sample_terminals", 0)
    if handle.catalog.catalog_path.exists():
        try:
            con = handle.catalog.connect(read_only=True)
            try:
                r = con.execute(
                    "SELECT count(*) FROM terminal_index WHERE run_id = ?",
                    [handle.catalog.run_id],
                ).fetchone()
                if r and r[0]:
                    sample_count = int(r[0])
            except Exception:
                logger.debug("Failed counting samples in terminal_index", exc_info=True)
            finally:
                con.close()
        except Exception:
            logger.debug("Failed connecting catalog for sample count", exc_info=True)

    gpu_count = 0
    if isinstance(meta.get("num_gpus"), int):
        gpu_count = int(meta["num_gpus"])
    elif streams.get("gpu_util", 0) > 0:
        files = handle.catalog.shard_files(stream="gpu_util")
        if files:
            try:
                rows = handle.catalog.execute_over_shards(
                    files[:1],
                    "SELECT count(DISTINCT (node, gpu)) FROM telemetry WHERE stream = 'gpu_util'",
                    as_arrow=False,
                )
                if rows and rows[0][0]:
                    gpu_count = int(rows[0][0])
            except Exception:
                logger.debug("Failed counting distinct GPUs for run summary", exc_info=True)
    return sample_count, gpu_count


def summarize_run(handle: RunHandle, ui_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    cache_key = str(handle.root)
    fp = handle.catalog.live_fingerprint()
    ui_sig = json.dumps(ui_meta or {}, sort_keys=True, ensure_ascii=False)
    with _RUN_SUMMARY_LOCK:
        hit = _RUN_SUMMARY_CACHE.get(cache_key)
        if hit is not None and hit[0] == fp and hit[1] == ui_sig:
            _RUN_SUMMARY_CACHE.move_to_end(cache_key)
            return _refresh_cached_live_status(dict(hit[2]), fp)

    meta = handle.catalog.read_meta()
    min_ts, max_ts, total_rows = handle.catalog.time_bounds()
    streams = handle.catalog.stream_counts()
    live_head = handle.catalog.live_head()
    now = time.time()

    live_age_s: float | None = None
    is_live = False
    raw_status = str(meta.get("status") or "").lower()
    if live_head is not None:
        live_age_s = max(0.0, now - live_head[1] / 1e9)
        is_live = live_age_s < 120.0
    elif max_ts is not None and raw_status not in _TERMINAL_STATUSES:
        live_age_s = max(0.0, now - max_ts)
        is_live = live_age_s < (180.0 if raw_status == "running" else 90.0)

    status = "live" if is_live else str(meta.get("status") or "finished")

    series_map, _ = _extract_series_map(handle)
    reward_name, reward_pts = _pick_first(
        series_map,
        (
            "rollout/raw_reward",
            "rollout/reward",
            "rollout/score",
            "critic/score/mean",
            "critic/rewards/mean",
            "train/reward",
            "eval/accuracy",
            "eval/pass@1",
        ),
    )
    kl_name, kl_pts = _pick_first(
        series_map,
        (
            "train/ppo_kl",
            "train/kl_loss",
            "actor/ppo_kl",
            "actor/kl_loss",
            "rollout/mismatch_kl",
            "rollout/opd_reverse_kl",
        ),
    )
    len_name, len_pts = _pick_first(
        series_map,
        ("rollout/response_len/mean", "rollout/response_length", "rollout/tokens/mean"),
    )
    trunc_name, trunc_pts = _pick_first(
        series_map,
        ("rollout/truncated_ratio", "response_length/clip_ratio", "rollout/clip_ratio", "train/pg_clipfrac"),
    )

    max_step = _compute_max_step(series_map)
    sample_count, gpu_count = _count_samples_and_gpus(handle, meta, streams)
    sparkline = [p[2] for p in reward_pts[-32:]] if reward_pts else []
    duration_s = (max_ts - min_ts) if (min_ts is not None and max_ts is not None and max_ts >= min_ts) else 0.0

    ui = ui_meta or {}
    out = {
        "run_id": handle.run_id,
        "display_name": ui.get("display_name") or meta.get("display_name") or handle.run_id,
        "color": ui.get("color"),
        "pinned": bool(ui.get("pinned", False)),
        "notes": ui.get("notes") or "",
        "tags": ui.get("tags") or meta.get("tags") or [],
        "status": status,
        "is_live": is_live,
        "live_age_s": round(live_age_s, 2) if live_age_s is not None else None,
        "framework": meta.get("framework") or meta.get("source") or "slime",
        "model": meta.get("model") or "",
        "created_at": meta.get("created_at") or min_ts,
        "min_ts": min_ts,
        "max_ts": max_ts,
        "duration_s": round(duration_s, 1),
        "total_rows": total_rows,
        "max_step": max_step,
        "metric_count": len(series_map),
        "sample_count": sample_count,
        "gpu_count": gpu_count,
        "has_timeline": bool(
            streams.get("phases", 0) or streams.get("trajectories", 0) or streams.get("gpu_util", 0)
        ),
        "streams": streams,
        "kpis": {
            "reward": reward_pts[-1][2] if reward_pts else None,
            "reward_metric": reward_name,
            "kl": kl_pts[-1][2] if kl_pts else None,
            "kl_metric": kl_name,
            "response_len": len_pts[-1][2] if len_pts else None,
            "response_len_metric": len_name,
            "truncation": trunc_pts[-1][2] if trunc_pts else None,
            "truncation_metric": trunc_name,
        },
        "sparkline": sparkline,
        "_raw_status": raw_status,
    }
    with _RUN_SUMMARY_LOCK:
        _RUN_SUMMARY_CACHE[cache_key] = (fp, ui_sig, dict(out))
        _RUN_SUMMARY_CACHE.move_to_end(cache_key)
        while len(_RUN_SUMMARY_CACHE) > _RUN_SUMMARY_CACHE_MAX:
            _RUN_SUMMARY_CACHE.popitem(last=False)
    out.pop("_raw_status", None)
    return out


def summarize_runs(handles: list[RunHandle], ui_meta_map: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    umap = ui_meta_map or {}
    items = [summarize_run(h, umap.get(h.run_id)) for h in handles]
    items.sort(key=lambda r: (not r["pinned"], not r["is_live"], -(r["max_ts"] or 0.0), r["run_id"]))
    return items
