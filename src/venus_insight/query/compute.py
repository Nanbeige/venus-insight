"""Algorithmic Compute Efficiency Analytics: MFU, Sweep-Line Bubble Breakdown, and Statistical Outlier Detection.

Zero ad-hoc heuristics:
1. MFU: Exact Transformer FLOPs model (6*N*T_train + 2*N*T_gen) / (G * P_peak * dt),
   paired with direct trainer-reported perf/mfu statistics when present.
2. Bubble Breakdown: Exact O(N log N) sweep-line interval union & elementary event-boundary
   partitioning over per-lane phase spans, plus exact barrier straggler tail bubble
   (max_r(d) - mean_r(d)) / max_r(d).
3. Outlier Detection: Iglewicz-Hoaglin centered rolling Modified Z-Score (0.6745 * (x - median) / MAD,
   threshold |M| > 3.5) with Tukey IQR fence fallback when MAD == 0, plus exact linear stage-delta
   attribution (delta_stage / delta_total).
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from collections import defaultdict
from typing import Any

from venus_insight.storage.catalog import RunHandle
from venus_insight.storage.reader import RunReader

logger = logging.getLogger(__name__)

# Published dense BF16/FP16 Tensor Core peak TFLOPS (non-sparse)
_GPU_PEAK_BF16_TFLOPS: tuple[tuple[str, float, str], ...] = (
    ("gb200", 2250.0, "NVIDIA GB200 (2250 TFLOPS BF16)"),
    ("b200", 2250.0, "NVIDIA B200 (2250 TFLOPS BF16)"),
    ("h200", 989.0, "NVIDIA H200 SXM (989 TFLOPS BF16)"),
    ("h100-pcie", 756.0, "NVIDIA H100 PCIe (756 TFLOPS BF16)"),
    ("h100", 989.0, "NVIDIA H100 SXM (989 TFLOPS BF16)"),
    ("h800-pcie", 756.0, "NVIDIA H800 PCIe (756 TFLOPS BF16)"),
    ("h800", 989.0, "NVIDIA H800 SXM (989 TFLOPS BF16)"),
    ("a100", 312.0, "NVIDIA A100 (312 TFLOPS BF16)"),
    ("a800", 312.0, "NVIDIA A800 (312 TFLOPS BF16)"),
    ("l40s", 362.0, "NVIDIA L40S (362 TFLOPS BF16)"),
    ("l40", 181.0, "NVIDIA L40 (181 TFLOPS BF16)"),
    ("4090", 330.0, "NVIDIA RTX 4090 (330 TFLOPS BF16)"),
)

_MODIFIED_Z_CONST = 0.6744897501960817  # Phi^{-1}(0.75)
_MODIFIED_Z_THRESHOLD = 3.5

_STAGE_PRIORITY: dict[str, int] = {
    "train": 6,
    "rollout": 5,
    "weight_sync": 4,
    "reward": 3,
    "ref_logprob": 2,
    "checkpoint": 1,
    "eval": 1,
    "other": 0,
}


def classify_stage(role: str, phase_name: str) -> str:
    """Deterministic mapping from (role, phase_name) to mutually exclusive RL pipeline stage."""
    p = f"{role}/{phase_name}".lower()
    if any(k in p for k in ("weight_sync", "update_weight", "broadcast_weight", "sync_weight")):
        return "weight_sync"
    if any(k in p for k in ("checkpoint", "save_ckpt", "save_checkpoint")):
        return "checkpoint"
    if any(k in p for k in ("reward", "rm_", "/rm", "verifier", "score")):
        return "reward"
    if any(k in p for k in ("ref_logprob", "ref_fwd", "reference", "old_logprob")):
        return "ref_logprob"
    if any(k in p for k in ("eval", "benchmark")):
        return "eval"
    if any(k in p for k in ("rollout", "generate", "sglang", "vllm", "infer", "agent")):
        return "rollout"
    if any(k in p for k in ("train", "actor", "forward", "backward", "optim", "ppo", "grpo", "megatron")):
        return "train"
    return "other"


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _resolve_gpu_peak(meta: dict[str, Any], launch_cfg: dict[str, Any]) -> tuple[float | None, str]:
    explicit = meta.get("gpu_peak_tflops")
    if isinstance(explicit, (int, float)) and explicit > 0:
        return float(explicit), f"Explicit meta ({explicit:g} TFLOPS)"
    candidates: list[str] = []
    for src in (meta, launch_cfg.get("hardware") if isinstance(launch_cfg, dict) else {}):
        if isinstance(src, dict):
            for k in ("gpu_model", "gpu_name", "device_name", "accelerator"):
                v = src.get(k)
                if isinstance(v, str) and v.strip():
                    candidates.append(v.strip())
    for raw in candidates:
        low = raw.lower().replace(" ", "-")
        for token, tflops, label in _GPU_PEAK_BF16_TFLOPS:
            if token in low:
                return tflops, label
    return None, "Unknown GPU peak TFLOPS"


def _resolve_active_params(meta: dict[str, Any], launch_cfg: dict[str, Any]) -> tuple[float | None, str]:
    for key in ("active_params", "model_active_params", "num_params", "model_params"):
        v = meta.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return float(v), f"meta.{key}"
    # Parse explicit MoE active parameter notation (e.g. Qwen3-235B-A22B -> 22e9) or dense (e.g. Qwen3-8B -> 8e9)
    model_name = str(meta.get("model") or meta.get("model_name") or "")
    if not model_name and isinstance(launch_cfg, dict):
        args = launch_cfg.get("launch_args") or {}
        if isinstance(args, dict):
            model_name = str(args.get("hf_checkpoint") or args.get("model") or "")
    if model_name:
        m_moe = re.search(r"[-_/]A(\d+(?:\.\d+)?)([BMbm])\b", model_name)
        if m_moe:
            val = float(m_moe.group(1))
            unit = m_moe.group(2).upper()
            return val * (1e9 if unit == "B" else 1e6), f"model_name:{model_name} (MoE active)"
        m_dense = re.search(r"[-_/](\d+(?:\.\d+)?)([BMbm])(?:\b|[-_])", model_name)
        if m_dense:
            val = float(m_dense.group(1))
            unit = m_dense.group(2).upper()
            return val * (1e9 if unit == "B" else 1e6), f"model_name:{model_name}"
    return None, "unavailable"


def compute_mfu_analytics(
    meta: dict[str, Any],
    launch_cfg: dict[str, Any],
    metric_series_by_name: dict[str, list[tuple[int, float, float]]],
    gpu_count: int,
) -> dict[str, Any]:
    """Exact Transformer FLOPs MFU calculator + direct logged perf/mfu aggregation."""
    active_params, param_source = _resolve_active_params(meta, launch_cfg)
    peak_tflops, gpu_spec_label = _resolve_gpu_peak(meta, launch_cfg)
    effective_gpus = int(meta.get("num_gpus") or gpu_count or 0)

    # Check if activation checkpointing / recompute is explicitly enabled
    recompute = bool(meta.get("recompute_activations") or meta.get("gradient_checkpointing"))
    c_train = 8.0 if recompute else 6.0
    c_gen = 2.0

    # Collect per-step logged metrics
    logged_mfu_pts = (
        metric_series_by_name.get("perf/mfu")
        or metric_series_by_name.get("train/mfu")
        or metric_series_by_name.get("mfu")
        or []
    )
    if not logged_mfu_pts and peak_tflops:
        tflops_pts = metric_series_by_name.get("perf/actor_train_tflops") or []
        if tflops_pts:
            logged_mfu_pts = [(s, ts, max(0.0, min(1.0, v / peak_tflops))) for s, ts, v in tflops_pts]
    tps_pts = (
        metric_series_by_name.get("perf/tokens_per_sec")
        or metric_series_by_name.get("train/tokens_per_sec")
        or []
    )
    step_time_pts = metric_series_by_name.get("perf/step_time") or metric_series_by_name.get("train/step_time") or []
    train_time_pts = metric_series_by_name.get("perf/train_time") or []
    rollout_time_pts = metric_series_by_name.get("perf/rollout_time") or []

    tps_map = {s: v for s, _, v in tps_pts}
    st_map = {s: v for s, _, v in step_time_pts}
    tt_map = {s: v for s, _, v in train_time_pts}
    rt_map = {s: v for s, _, v in rollout_time_pts}
    logged_map = {s: (ts, v) for s, ts, v in logged_mfu_pts}

    # Exact formula-derived MFU whenever active_params + peak_tflops + effective_gpus + throughput exist
    derived_series: list[dict[str, Any]] = []
    if active_params and peak_tflops and effective_gpus > 0 and tps_map:
        cluster_peak_flops_s = effective_gpus * peak_tflops * 1e12
        all_steps = sorted(set(tps_map.keys()) | set(logged_map.keys()))
        for step in all_steps:
            tps = tps_map.get(step)
            if tps is None or tps <= 0:
                continue
            # Combined RL step FLOPs/sec: (C_train + C_gen) * tokens/sec when both rollout & train run on tokens
            total_flops_s = (c_train + c_gen) * active_params * tps
            e2e_mfu = total_flops_s / cluster_peak_flops_s
            st = st_map.get(step)
            tt = tt_map.get(step)
            rt = rt_map.get(step)
            train_mfu = (c_train * active_params * tps * (st / tt) / cluster_peak_flops_s) if (st and tt and tt > 0) else None
            rollout_mfu = (c_gen * active_params * tps * (st / rt) / cluster_peak_flops_s) if (st and rt and rt > 0) else None
            derived_series.append(
                {
                    "step": step,
                    "e2e_mfu": round(e2e_mfu, 5),
                    "train_mfu": round(train_mfu, 5) if train_mfu is not None else None,
                    "rollout_mfu": round(rollout_mfu, 5) if rollout_mfu is not None else None,
                    "logged_mfu": round(logged_map[step][1], 5) if step in logged_map else None,
                    "achieved_tflops_per_gpu": round(total_flops_s / (effective_gpus * 1e12), 2),
                }
            )

    logged_vals = sorted(v for _, _, v in logged_mfu_pts if math.isfinite(v) and v >= 0)
    derived_vals = sorted(x["e2e_mfu"] for x in derived_series if x["e2e_mfu"] is not None)
    primary_vals = derived_vals if derived_vals else logged_vals
    method = (
        "transformer_flops_formula"
        if derived_vals
        else ("trainer_reported_mfu" if logged_vals else "unavailable")
    )

    series_out: list[dict[str, Any]]
    if derived_series:
        series_out = derived_series
    elif logged_mfu_pts:
        series_out = [{"step": s, "e2e_mfu": round(v, 5), "logged_mfu": round(v, 5)} for s, _, v in logged_mfu_pts]
    else:
        series_out = []

    # Downsample chart series deterministically to <= 200 points for compact payload while preserving stats exact
    if len(series_out) > 200:
        stride = len(series_out) / 200
        sampled_series = [series_out[min(len(series_out) - 1, int(i * stride))] for i in range(200)]
    else:
        sampled_series = series_out

    return {
        "available": bool(primary_vals),
        "method": method,
        "formula": f"({int(c_train)} + {int(c_gen)}) * N_active * tokens_per_sec / (num_gpus * gpu_peak_tflops * 1e12)",
        "assumptions": {
            "active_params": active_params,
            "param_source": param_source,
            "num_gpus": effective_gpus,
            "gpu_peak_tflops": peak_tflops,
            "gpu_spec": gpu_spec_label,
            "flops_per_train_token_coeff": c_train,
            "flops_per_gen_token_coeff": c_gen,
        },
        "summary": {
            "steps": len(primary_vals),
            "mean": round(sum(primary_vals) / len(primary_vals), 5) if primary_vals else None,
            "p50": round(_percentile(primary_vals, 0.50), 5) if primary_vals else None,
            "p95": round(_percentile(primary_vals, 0.95), 5) if primary_vals else None,
            "min": round(primary_vals[0], 5) if primary_vals else None,
            "max": round(primary_vals[-1], 5) if primary_vals else None,
            "logged_mean": round(sum(logged_vals) / len(logged_vals), 5) if logged_vals else None,
        },
        "series": sampled_series,
    }


def sweep_line_lane_breakdown(
    spans: list[tuple[str, str, str, float, float]],
) -> dict[str, Any]:
    """Exact O(N log N) sweep-line interval union and exclusive stage partitioning per lane."""
    if not spans:
        return {
            "available": False,
            "wall_time_s": 0.0,
            "active_fraction": 0.0,
            "idle_bubble_fraction": 0.0,
            "stage_shares": {},
            "stage_gpu_seconds": {},
        }

    by_lane: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    global_t0 = math.inf
    global_t1 = -math.inf
    for lane, role, pname, t0, t1 in spans:
        if t1 <= t0:
            continue
        stage = classify_stage(role, pname)
        by_lane[lane].append((t0, t1, stage))
        if t0 < global_t0:
            global_t0 = t0
        if t1 > global_t1:
            global_t1 = t1

    wall_s = max(0.0, global_t1 - global_t0)
    if wall_s <= 0 or not by_lane:
        return {
            "available": False,
            "wall_time_s": 0.0,
            "active_fraction": 0.0,
            "idle_bubble_fraction": 0.0,
            "stage_shares": {},
            "stage_gpu_seconds": {},
        }

    stage_seconds: dict[str, float] = defaultdict(float)
    total_active_s = 0.0

    for lane_spans in by_lane.values():
        # Sweep-line events: (time, +1 start / -1 end, stage)
        events: list[tuple[float, int, str]] = []
        for t0, t1, st in lane_spans:
            events.append((t0, 1, st))
            events.append((t1, -1, st))
        events.sort(key=lambda e: (e[0], -e[1]))

        active_counts: dict[str, int] = defaultdict(int)
        prev_t = events[0][0]
        i = 0
        n = len(events)
        while i < n:
            cur_t = events[i][0]
            dt = cur_t - prev_t
            if dt > 0 and active_counts:
                # Choose single highest-priority active stage for mutually exclusive partition
                best_stage = max(
                    active_counts.keys(),
                    key=lambda s: (_STAGE_PRIORITY.get(s, 0), active_counts[s], s),
                )
                stage_seconds[best_stage] += dt
                total_active_s += dt
            while i < n and events[i][0] == cur_t:
                _, delta, st = events[i]
                active_counts[st] += delta
                if active_counts[st] <= 0:
                    del active_counts[st]
                i += 1
            prev_t = cur_t

    total_allocated_s = len(by_lane) * wall_s
    active_fraction = min(1.0, total_active_s / total_allocated_s) if total_allocated_s > 0 else 0.0
    idle_bubble_fraction = max(0.0, 1.0 - active_fraction)
    stage_shares = {
        st: round(sec / total_allocated_s, 5)
        for st, sec in sorted(stage_seconds.items(), key=lambda kv: -kv[1])
    }
    return {
        "available": True,
        "wall_time_s": round(wall_s, 3),
        "active_fraction": round(active_fraction, 5),
        "idle_bubble_fraction": round(idle_bubble_fraction, 5),
        "stage_shares": stage_shares,
        "stage_gpu_seconds": {st: round(sec, 2) for st, sec in sorted(stage_seconds.items(), key=lambda kv: -kv[1])},
    }


def compute_bubble_analytics(
    reader: RunReader,
    metric_series_by_name: dict[str, list[tuple[int, float, float]]],
) -> dict[str, Any]:
    """Combine exact sweep-line GPU lane union, step-metric stage breakdown, and barrier straggler tail bubble."""
    total_lanes, sampled_lanes, lane_spans = reader.read_phase_lane_spans(max_lanes=64)
    sweep = sweep_line_lane_breakdown(lane_spans)

    # Exact barrier straggler tail bubble over ALL phase records via DuckDB GROUP BY
    phase_stats = reader.read_phase_step_stats()
    tail_fractions: list[float] = []
    worst_stragglers: list[dict[str, Any]] = []
    for row in phase_stats:
        if row["count"] < 2 or row["max_dur"] <= 0:
            continue
        tail = max(0.0, (row["max_dur"] - row["mean_dur"]) / row["max_dur"])
        tail_fractions.append(tail)
        worst_stragglers.append(
            {
                "step": row["step"],
                "stage": classify_stage(row["role"], row["phase_name"]),
                "phase_name": row["phase_name"],
                "min_s": round(row["min_dur"], 3),
                "mean_s": round(row["mean_dur"], 3),
                "max_s": round(row["max_dur"], 3),
                "tail_bubble_fraction": round(tail, 5),
                "ranks": row["count"],
            }
        )
    tail_fractions.sort()
    worst_stragglers.sort(key=lambda x: (-x["tail_bubble_fraction"], -x["max_s"]))

    # Step-level wall-clock decomposition from perf/* step metrics (when emitted)
    step_time = {s: v for s, _, v in (metric_series_by_name.get("perf/step_time") or []) if v > 0}
    stage_metric_keys = {
        "rollout": "perf/rollout_time",
        "train": "perf/train_time",
        "weight_sync": "perf/weight_sync_time",
        "reward": "perf/reward_time",
        "ref_logprob": "perf/ref_time",
    }
    stage_maps = {
        st: {s: v for s, _, v in (metric_series_by_name.get(k) or []) if v >= 0}
        for st, k in stage_metric_keys.items()
    }
    step_breakdown: dict[str, Any] = {"available": False, "steps": 0, "stage_shares": {}, "unaccounted_bubble_share": 0.0}
    if step_time:
        totals = defaultdict(float)
        total_step_s = 0.0
        for s, st_s in step_time.items():
            total_step_s += st_s
            known = 0.0
            for st_name, mp in stage_maps.items():
                v = mp.get(s)
                if v is not None:
                    totals[st_name] += v
                    known += v
            residual = max(0.0, st_s - known)
            totals["_bubble"] += residual
        if total_step_s > 0:
            shares = {
                st: round(sec / total_step_s, 5)
                for st, sec in sorted(totals.items(), key=lambda kv: -kv[1])
                if st != "_bubble" and sec > 0
            }
            step_breakdown = {
                "available": True,
                "steps": len(step_time),
                "mean_step_s": round(total_step_s / len(step_time), 3),
                "stage_shares": shares,
                "unaccounted_bubble_share": round(totals["_bubble"] / total_step_s, 5),
            }

    return {
        "available": sweep["available"] or step_breakdown["available"],
        "algorithm": "O(N log N) sweep-line interval union + exact barrier tail (max-mean)/max",
        "lane_coverage": {"total_lanes": total_lanes, "analyzed_lanes": sampled_lanes},
        "sweep_line": sweep,
        "step_decomposition": step_breakdown,
        "straggler_tail": {
            "available": bool(tail_fractions),
            "observations": len(tail_fractions),
            "mean_tail_bubble": round(sum(tail_fractions) / len(tail_fractions), 5) if tail_fractions else None,
            "p95_tail_bubble": round(_percentile(tail_fractions, 0.95), 5) if tail_fractions else None,
            "max_tail_bubble": round(tail_fractions[-1], 5) if tail_fractions else None,
            "worst_steps": worst_stragglers[:12],
        },
    }


def detect_step_outliers(
    metric_series_by_name: dict[str, list[tuple[int, float, float]]],
    phase_stats: list[dict[str, Any]],
    *,
    z_threshold: float = _MODIFIED_Z_THRESHOLD,
) -> dict[str, Any]:
    """Iglewicz-Hoaglin rolling Modified Z-Score (MAD) + Tukey IQR fallback + linear stage-delta attribution."""
    step_pts = metric_series_by_name.get("perf/step_time") or metric_series_by_name.get("train/step_time") or []
    source_metric = "perf/step_time" if step_pts else "phases_step_wall_time"

    step_durations: list[tuple[int, float]] = []
    if step_pts:
        step_durations = [(int(s), float(v)) for s, _, v in step_pts if math.isfinite(v) and v > 0]
    else:
        # Derive exact per-step wall span [min(t0), max(t1)] directly from phases
        by_step: dict[int, tuple[float, float]] = {}
        for row in phase_stats:
            st = row["step"]
            if st is None:
                continue
            prev = by_step.get(st)
            if prev is None:
                by_step[st] = (row["min_t0"], row["max_t1"])
            else:
                by_step[st] = (min(prev[0], row["min_t0"]), max(prev[1], row["max_t1"]))
        step_durations = [(s, max(0.0, t1 - t0)) for s, (t0, t1) in sorted(by_step.items()) if t1 > t0]

    n = len(step_durations)
    if n < 5:
        return {
            "available": False,
            "algorithm": "Rolling Modified Z-Score (Iglewicz-Hoaglin MAD, |M| > 3.5) with Tukey IQR fallback",
            "source_metric": source_metric,
            "total_steps": n,
            "outlier_count": 0,
            "outlier_rate": 0.0,
            "global_median_s": round(statistics.median([v for _, v in step_durations]), 3) if step_durations else None,
            "global_mad_s": None,
            "outliers": [],
        }

    vals = [v for _, v in step_durations]
    global_med = statistics.median(vals)
    global_mad = statistics.median([abs(v - global_med) for v in vals])

    # Per-stage maps for exact linear delta attribution
    stage_maps: dict[str, dict[int, float]] = {}
    for st_name, mkey in (
        ("rollout", "perf/rollout_time"),
        ("train", "perf/train_time"),
        ("weight_sync", "perf/weight_sync_time"),
        ("reward", "perf/reward_time"),
        ("ref_logprob", "perf/ref_time"),
    ):
        pts = metric_series_by_name.get(mkey)
        if pts:
            stage_maps[st_name] = {int(s): float(v) for s, _, v in pts if math.isfinite(v)}
    if not stage_maps and phase_stats:
        by_st_step: dict[str, dict[int, float]] = defaultdict(dict)
        for row in phase_stats:
            if row["step"] is not None:
                st = classify_stage(row["role"], row["phase_name"])
                by_st_step[st][int(row["step"])] = by_st_step[st].get(int(row["step"]), 0.0) + row["max_dur"]
        stage_maps = dict(by_st_step)

    stage_medians = {
        st: statistics.median(list(mp.values()))
        for st, mp in stage_maps.items()
        if mp
    }

    # Centered rolling window size: odd integer in [7, 31], or global for short runs
    win = n if n < 12 else min(31, max(7, (n // 10) | 1))
    half = win // 2

    outliers: list[dict[str, Any]] = []
    for idx, (step, val) in enumerate(step_durations):
        lo = max(0, idx - half)
        hi = min(n, lo + win)
        lo = max(0, hi - win)
        window_vals = vals[lo:hi]
        med = statistics.median(window_vals)
        mad = statistics.median([abs(x - med) for x in window_vals])

        is_outlier = False
        method_used = "modified_z_mad"
        score = 0.0
        if mad > 1e-9:
            score = _MODIFIED_Z_CONST * (val - med) / mad
            is_outlier = abs(score) > z_threshold
        else:
            # Tukey IQR fence fallback when local MAD == 0
            method_used = "tukey_iqr"
            sw = sorted(window_vals)
            q1 = _percentile(sw, 0.25)
            q3 = _percentile(sw, 0.75)
            iqr = q3 - q1
            if iqr > 1e-9:
                if val > q3 + 1.5 * iqr or val < q1 - 1.5 * iqr:
                    is_outlier = True
                    score = (val - med) / iqr
            elif med > 0 and abs(val - med) / med > 0.25:
                is_outlier = True
                score = (val - med) / med

        if not is_outlier:
            continue

        excess_s = val - med
        # Exact linear stage-delta decomposition
        stage_deltas: list[dict[str, Any]] = []
        for st_name, mp in stage_maps.items():
            if step not in mp or st_name not in stage_medians:
                continue
            d_stage = mp[step] - stage_medians[st_name]
            share = (d_stage / excess_s) if abs(excess_s) > 1e-9 else 0.0
            stage_deltas.append(
                {
                    "stage": st_name,
                    "actual_s": round(mp[step], 3),
                    "baseline_s": round(stage_medians[st_name], 3),
                    "delta_s": round(d_stage, 3),
                    "contribution_share": round(share, 4),
                }
            )
        stage_deltas.sort(key=lambda x: -abs(x["delta_s"]))
        dominant_stage = stage_deltas[0]["stage"] if stage_deltas else None

        outliers.append(
            {
                "step": step,
                "actual_s": round(val, 3),
                "baseline_s": round(med, 3),
                "excess_s": round(excess_s, 3),
                "modified_z": round(score, 3),
                "direction": "slow" if excess_s > 0 else "fast",
                "method": method_used,
                "dominant_stage": dominant_stage,
                "stage_deltas": stage_deltas[:4],
            }
        )

    outliers.sort(key=lambda x: -abs(x["modified_z"]))
    return {
        "available": True,
        "algorithm": f"Rolling Modified Z-Score (Iglewicz-Hoaglin MAD, window={win}, |M| > {z_threshold:g}) + Tukey IQR fallback",
        "source_metric": source_metric,
        "window_size": win,
        "z_threshold": z_threshold,
        "total_steps": n,
        "outlier_count": len(outliers),
        "outlier_rate": round(len(outliers) / n, 5),
        "global_median_s": round(global_med, 3),
        "global_mad_s": round(global_mad, 3),
        "outliers": outliers[:50],
    }


def query_compute_analytics(run: RunHandle, *, z_threshold: float = _MODIFIED_Z_THRESHOLD) -> dict[str, Any]:
    """Compute full algorithmic MFU, Sweep-Line Bubble Breakdown, and Statistical Outlier report for a run."""
    reader = RunReader(run.catalog)
    meta = dict(run.catalog.read_meta() or {})
    launch_cfg = meta.get("launch_config") if isinstance(meta.get("launch_config"), dict) else {}
    if not meta.get("gpu_model") and not meta.get("gpu_name"):
        try:
            inv_rows = reader.read_stream_payloads("node_inventory", limit=5, newest_first=False)
            for inv in inv_rows:
                gpus_list = inv.get("gpus") if isinstance(inv, dict) else None
                if isinstance(gpus_list, list) and gpus_list:
                    g0 = gpus_list[0]
                    if isinstance(g0, dict):
                        gname = g0.get("name") or g0.get("gpu_name") or g0.get("model")
                        if gname:
                            meta["gpu_name"] = str(gname)
                            break
        except Exception:
            logger.debug("Failed inferring gpu_name from topology", exc_info=True)

    # Read metric series map cleanly from RunReader
    records = reader.read_metrics_records()
    by_metric_step: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for rec in records:
        ts = float(rec.get("ts") or 0.0)
        step = int(rec.get("step") or 0)
        metrics = rec.get("metrics") or {}
        for name, val in metrics.items():
            if isinstance(val, (int, float)) and math.isfinite(val):
                by_metric_step[name][step] = (ts, float(val))
    series_map = {
        name: [(s, ts, val) for s, (ts, val) in sorted(smap.items())]
        for name, smap in by_metric_step.items()
    }

    gpu_summary = reader.read_gpu_summary()
    phase_stats = reader.read_phase_step_stats()

    mfu = compute_mfu_analytics(meta, launch_cfg, series_map, len(gpu_summary))
    bubbles = compute_bubble_analytics(reader, series_map)
    outliers = detect_step_outliers(series_map, phase_stats, z_threshold=z_threshold)

    return {
        "run_id": run.run_id,
        "mfu": mfu,
        "bubbles": bubbles,
        "outliers": outliers,
    }
