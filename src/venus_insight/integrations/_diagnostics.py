"""Shared pure-stdlib helpers for Log-Prob Parity, MoE R3 Routing Replay, and Buffer Funnel."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any


def to_float_list(obj: Any) -> list[float]:
    if obj is None:
        return []
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for x in obj:
            try:
                v = float(x)
                if math.isfinite(v):
                    out.append(v)
            except (TypeError, ValueError):
                continue
        return out
    try:
        v = float(obj)
        return [v] if math.isfinite(v) else []
    except (TypeError, ValueError):
        return []


def to_int_list(obj: Any, *, max_len: int = 8192) -> list[int]:
    if obj is None:
        return []
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        out: list[int] = []
        for x in obj[:max_len]:
            try:
                out.append(int(x))
            except (TypeError, ValueError):
                continue
        return out
    return []


def summarize_routed_experts(
    routed_experts_seq: Any,
    *,
    num_experts: int | None = None,
    mode: str = "R3",
) -> dict[str, Any]:
    """Compute lightweight MoE R3 routing replay stats without importing torch."""
    if routed_experts_seq is None:
        return {
            "r3_enabled": False,
            "r3_mode": "none",
            "r3_token_coverage": 0.0,
        }

    items = list(routed_experts_seq) if isinstance(routed_experts_seq, (list, tuple)) else [routed_experts_seq]
    total = len(items)
    present = 0
    layers: int | None = None
    topk: int | None = None
    counts: Counter[int] = Counter()

    # Sample up to 16 trajectories to keep overhead negligible (<1ms)
    for idx, item in enumerate(items):
        if item is None:
            continue
        present += 1
        if idx >= 16:
            continue
        obj = item
        if hasattr(obj, "detach"):
            obj = obj.detach()
        shape = getattr(obj, "shape", None)
        if shape is not None and len(shape) >= 2:
            if len(shape) == 3:
                layers = int(shape[1])
                topk = int(shape[2])
            elif len(shape) == 2:
                layers = int(shape[0])
                topk = int(shape[1])
        if hasattr(obj, "cpu"):
            obj = obj.cpu()
        if hasattr(obj, "tolist"):
            try:
                raw = obj.tolist()
            except (TypeError, ValueError, RuntimeError):
                raw = None
        else:
            raw = obj
        if isinstance(raw, list) and raw:
            # Flatten up to first 64 tokens for expert load entropy estimation
            sample_tokens = raw[:64]
            if isinstance(sample_tokens[0], list) and sample_tokens[0]:
                if isinstance(sample_tokens[0][0], list):
                    layers = layers or len(sample_tokens[0])
                    topk = topk or len(sample_tokens[0][0])
                    for tok in sample_tokens:
                        for lay in tok[:8]:
                            for eid in lay:
                                if isinstance(eid, int) and eid >= 0:
                                    counts[eid] += 1
                else:
                    topk = topk or len(sample_tokens[0])
                    for row in sample_tokens:
                        for eid in row:
                            if isinstance(eid, int) and eid >= 0:
                                counts[eid] += 1

    entropy_norm: float | None = None
    total_hits = sum(counts.values())
    if total_hits > 0:
        h = 0.0
        for c in counts.values():
            p = c / total_hits
            if p > 0:
                h -= p * math.log(p)
        denom = math.log(max(2, num_experts or len(counts)))
        entropy_norm = round(min(1.0, max(0.0, h / denom)), 4) if denom > 0 else 1.0

    return {
        "r3_enabled": True,
        "r3_mode": mode,
        "r3_expert_layers": layers,
        "r3_topk": topk,
        "r3_token_coverage": round(present / max(1, total), 4) if total > 0 else 0.0,
        "r3_expert_entropy": entropy_norm,
    }


def compute_parity_payload(
    *,
    step: int,
    rollout_id: int | None = None,
    rollout_log_probs: Sequence[Any] | None = None,
    actor_log_probs: Sequence[Any] | None = None,
    loss_masks: Sequence[Any] | None = None,
    sample_ids: Sequence[int] | None = None,
    group_ids: Sequence[int | None] | None = None,
    r3_summary: dict[str, Any] | None = None,
    tis_clip_threshold: float = 2.0,
    max_samples: int = 16,
    max_tokens_per_sample: int = 256,
    ts: float | None = None,
) -> dict[str, Any] | None:
    """Compute step-level and sampled per-token rollout-vs-trainer log-prob parity + R3 summary."""
    import time

    r3 = dict(r3_summary or {})
    has_lps = rollout_log_probs is not None and actor_log_probs is not None
    if not has_lps and not r3.get("r3_enabled"):
        return None

    abs_diffs: list[float] = []
    kl_vals: list[float] = []
    is_ratios: list[float] = []
    tis_clipped = 0
    total_tokens = 0
    per_sample: list[dict[str, Any]] = []

    if has_lps:
        n = min(len(rollout_log_probs), len(actor_log_probs))
        lo_bound = 1.0 / max(1.01, tis_clip_threshold)
        hi_bound = max(1.01, tis_clip_threshold)
        for i in range(n):
            rlp = to_float_list(rollout_log_probs[i])
            alp = to_float_list(actor_log_probs[i])
            m = min(len(rlp), len(alp))
            if m <= 0:
                continue
            mask: list[float] | None = None
            if loss_masks is not None and i < len(loss_masks):
                mask = to_float_list(loss_masks[i])
            s_diffs: list[float] = []
            s_abs: list[float] = []
            s_kl: list[float] = []
            s_is: list[float] = []
            for j in range(m):
                if mask is not None and j < len(mask) and mask[j] <= 0:
                    continue
                diff = alp[j] - rlp[j]
                ad = abs(diff)
                # Clamped exponent to avoid overflow on extreme divergence
                clamped = max(-20.0, min(20.0, diff))
                ratio = math.exp(clamped)
                # K3 non-negative KL approximation: exp(log_p_ref - log_p) - (log_p_ref - log_p) - 1
                kl_t = math.exp(max(-20.0, min(20.0, -diff))) - (-diff) - 1.0
                abs_diffs.append(ad)
                kl_vals.append(kl_t)
                is_ratios.append(ratio)
                if ratio > hi_bound or ratio < lo_bound:
                    tis_clipped += 1
                total_tokens += 1
                s_diffs.append(round(diff, 4))
                s_abs.append(ad)
                s_kl.append(kl_t)
                s_is.append(ratio)
            if s_abs:
                sid = int(sample_ids[i]) if (sample_ids is not None and i < len(sample_ids)) else i
                gid = group_ids[i] if (group_ids is not None and i < len(group_ids)) else None
                per_sample.append(
                    {
                        "sample_id": sid,
                        "group_id": gid,
                        "n_tokens": len(s_abs),
                        "lp_mae": round(sum(s_abs) / len(s_abs), 6),
                        "lp_max_diff": round(max(s_abs), 6),
                        "kl_approx": round(sum(s_kl) / len(s_kl), 6),
                        "is_ratio_mean": round(sum(s_is) / len(s_is), 5),
                        "token_diffs": s_diffs[:max_tokens_per_sample],
                    }
                )

    per_sample.sort(key=lambda x: -(x["lp_max_diff"] or 0.0))
    lp_mae = round(sum(abs_diffs) / len(abs_diffs), 6) if abs_diffs else None
    lp_max = round(max(abs_diffs), 6) if abs_diffs else None
    lp_kl = round(sum(kl_vals) / len(kl_vals), 6) if kl_vals else None
    is_mean: float | None = None
    is_p95: float | None = None
    is_max: float | None = None
    if is_ratios:
        sr = sorted(is_ratios)
        is_mean = round(sum(sr) / len(sr), 5)
        is_p95 = round(sr[int(0.95 * (len(sr) - 1))], 5)
        is_max = round(sr[-1], 5)
    tis_clip_frac = round(tis_clipped / max(1, total_tokens), 5) if total_tokens > 0 else None

    status = "ok"
    if lp_mae is not None:
        if lp_mae >= 0.2 or (lp_max is not None and lp_max >= 2.0):
            status = "critical"
        elif lp_mae >= 0.05 or (tis_clip_frac is not None and tis_clip_frac >= 0.05):
            status = "warn"

    return {
        "ts": ts if ts is not None else time.time(),
        "trainer_step": int(step),
        "rollout_id": int(rollout_id) if rollout_id is not None else int(step),
        "n_samples": len(per_sample),
        "n_tokens": total_tokens,
        "lp_mae": lp_mae,
        "lp_max_abs_diff": lp_max,
        "lp_kl_approx": lp_kl,
        "is_ratio_mean": is_mean,
        "is_ratio_p95": is_p95,
        "is_ratio_max": is_max,
        "tis_clip_frac": tis_clip_frac,
        "r3_enabled": bool(r3.get("r3_enabled", False)),
        "r3_mode": r3.get("r3_mode"),
        "r3_expert_layers": r3.get("r3_expert_layers"),
        "r3_topk": r3.get("r3_topk"),
        "r3_token_coverage": r3.get("r3_token_coverage"),
        "r3_replay_match_rate": r3.get("r3_replay_match_rate"),
        "r3_expert_entropy": r3.get("r3_expert_entropy"),
        "status": status,
        "samples": per_sample[:max_samples],
    }
