"""Diagnostics queries: Log-Prob Parity, MoE R3 Routing Replay, Data Buffer Filter Funnel, and Launch Config."""

from __future__ import annotations

from typing import Any

from venus_insight.storage.catalog import RunHandle
from venus_insight.storage.reader import RunReader


def query_launch_config(handle: RunHandle) -> dict[str, Any]:
    """Return full persisted training launch configuration, CLI command, full env, and runtime metadata."""
    meta = dict(handle.catalog.read_meta() or {})
    lc = meta.get("launch_config")
    if isinstance(lc, dict):
        launch_args = lc.get("launch_args") if isinstance(lc.get("launch_args"), dict) else {}
        launch_command = lc.get("launch_command") if isinstance(lc.get("launch_command"), list) else []
        launch_command_str = str(lc.get("launch_command_str") or "")
        launch_env = lc.get("launch_env") if isinstance(lc.get("launch_env"), dict) else {}
        runtime = lc.get("runtime") if isinstance(lc.get("runtime"), dict) else {}
        framework = str(lc.get("framework") or meta.get("framework") or "unknown")
    else:
        # Backward-compatible fallback for older runs created before launch_config capture
        launch_args = {
            k: v
            for k, v in meta.items()
            if k not in ("metric_families", "run_id", "created_at", "updated_at")
        }
        launch_command = []
        launch_command_str = ""
        launch_env = {}
        runtime = {}
        framework = str(meta.get("framework") or "unknown")

    return {
        "run_id": handle.run_id,
        "framework": framework,
        "model": meta.get("model") or launch_args.get("hf_checkpoint") or launch_args.get("model") or "",
        "status": meta.get("status") or "unknown",
        "arg_count": len(launch_args),
        "launch_args": launch_args,
        "launch_command": launch_command,
        "launch_command_str": launch_command_str,
        "launch_env": launch_env,
        "runtime": runtime,
        "metadata": {
            k: v for k, v in meta.items() if k not in ("launch_config", "metric_families")
        },
    }


def query_diagnostics(handle: RunHandle, *, limit: int = 1000) -> dict[str, Any]:
    """Aggregate rollout-vs-trainer log-prob parity, MoE R3 replay, and Data Buffer filter funnel."""
    reader = RunReader(handle.catalog)
    parity_rows = reader.read_parity_facts(limit=limit)
    buffer_rows = reader.read_buffer_events(limit=limit)

    parity_series: list[dict[str, Any]] = []
    worst_samples: list[dict[str, Any]] = []
    latest_parity: dict[str, Any] | None = None

    for row in parity_rows:
        step = int(row.get("trainer_step") or 0)
        entry = {
            "step": step,
            "rollout_id": row.get("rollout_id"),
            "ts": row.get("ts"),
            "n_samples": int(row.get("n_samples") or 0),
            "n_tokens": int(row.get("n_tokens") or 0),
            "lp_mae": row.get("lp_mae"),
            "lp_max_abs_diff": row.get("lp_max_abs_diff"),
            "lp_kl_approx": row.get("lp_kl_approx"),
            "is_ratio_mean": row.get("is_ratio_mean"),
            "is_ratio_p95": row.get("is_ratio_p95"),
            "is_ratio_max": row.get("is_ratio_max"),
            "tis_clip_frac": row.get("tis_clip_frac"),
            "r3_enabled": bool(row.get("r3_enabled")),
            "r3_mode": row.get("r3_mode"),
            "r3_expert_layers": row.get("r3_expert_layers"),
            "r3_topk": row.get("r3_topk"),
            "r3_token_coverage": row.get("r3_token_coverage"),
            "r3_replay_match_rate": row.get("r3_replay_match_rate"),
            "r3_expert_entropy": row.get("r3_expert_entropy"),
            "status": str(row.get("status") or "ok"),
        }
        parity_series.append(entry)
        latest_parity = entry
        for s in row.get("samples") or []:
            if isinstance(s, dict):
                item = dict(s)
                item.setdefault("trainer_step", step)
                worst_samples.append(item)

    worst_samples.sort(key=lambda x: -(float(x.get("lp_max_diff") or x.get("lp_mae") or 0.0)))
    worst_samples = worst_samples[:32]

    total_gen = 0
    total_kept = 0
    total_dropped = 0
    total_aborted = 0
    drop_reasons_agg: dict[str, int] = {}
    buffer_series: list[dict[str, Any]] = []
    latest_buffer: dict[str, Any] | None = None

    for row in buffer_rows:
        g = int(row.get("total_generated") or 0)
        k = int(row.get("kept") or 0)
        d = int(row.get("dropped") or 0)
        a = int(row.get("aborted") or 0)
        if g == 0 and (k + d + a) > 0:
            g = k + d + a
        total_gen += g
        total_kept += k
        total_dropped += d
        total_aborted += a
        reasons = row.get("drop_reasons") or {}
        if isinstance(reasons, dict):
            for rk, rv in reasons.items():
                try:
                    drop_reasons_agg[str(rk)] = drop_reasons_agg.get(str(rk), 0) + int(rv)
                except (TypeError, ValueError):
                    pass
        entry = {
            "step": int(row.get("trainer_step") or 0),
            "rollout_id": row.get("rollout_id"),
            "ts": row.get("ts"),
            "stage": str(row.get("stage") or "rollout_filter"),
            "total_generated": g,
            "kept": k,
            "dropped": d,
            "aborted": a,
            "keep_rate": float(row.get("keep_rate") if row.get("keep_rate") is not None else (k / g if g > 0 else 1.0)),
            "drop_reasons": reasons if isinstance(reasons, dict) else {},
            "queue_pending": row.get("queue_pending"),
            "queue_ready": row.get("queue_ready"),
            "buffer_size": row.get("buffer_size"),
            "staleness_mean": row.get("staleness_mean"),
            "staleness_max": row.get("staleness_max"),
        }
        buffer_series.append(entry)
        latest_buffer = entry

    drop_reasons_sorted = [
        {
            "reason": rk,
            "count": rv,
            "share": round(rv / max(1, total_dropped + total_aborted), 4),
        }
        for rk, rv in sorted(drop_reasons_agg.items(), key=lambda x: -x[1])
    ]

    return {
        "run_id": handle.run_id,
        "parity": {
            "latest": latest_parity,
            "series": parity_series,
            "worst_samples": worst_samples,
            "count": len(parity_series),
        },
        "buffer": {
            "summary": {
                "total_generated": total_gen,
                "total_kept": total_kept,
                "total_dropped": total_dropped,
                "total_aborted": total_aborted,
                "overall_keep_rate": round(total_kept / max(1, total_gen), 4) if total_gen > 0 else None,
                "latest": latest_buffer,
            },
            "drop_reasons": drop_reasons_sorted,
            "series": buffer_series,
            "count": len(buffer_series),
        },
    }
