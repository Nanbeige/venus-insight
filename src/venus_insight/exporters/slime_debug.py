"""Export a Venus Insight run step to slime's `--save-debug-rollout-data` format.

Output format matches `slime.ray.rollout.RolloutManager._save_debug_rollout_data`:
    {"rollout_id": <int>, "samples": [<Sample.to_dict()>, ...]}

Compatible with `slime --load-debug-rollout-data` and `slime/tools/trace_timeline_viewer.py`.
Zero static dependency on torch: loads torch dynamically only when writing `.pt`.
"""

from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
from typing import Any

from venus_insight.storage.catalog import ParquetCatalog, RunHandle
from venus_insight.storage.reader import RunReader

_STATUS_MAP = {
    "pending": "pending",
    "completed": "completed",
    "ok": "completed",
    "truncated": "truncated",
    "aborted": "aborted",
    "cancelled": "aborted",
    "failed": "failed",
    "error": "failed",
}


def _normalize_status(raw_status: Any, truncated: bool = False) -> str:
    s = str(raw_status or "").strip().lower()
    if s in _STATUS_MAP:
        return _STATUS_MAP[s]
    return "truncated" if truncated else "completed"


def _resolve_catalog(run_dir: str | Path | None, handle: RunHandle | None) -> ParquetCatalog:
    if handle is not None:
        return handle.catalog
    if run_dir is None:
        raise ValueError("Either run_dir or handle must be provided")
    rpath = Path(run_dir).resolve()
    catalog_run_id = RunHandle._detect_catalog_run_id(rpath, rpath.name)
    return ParquetCatalog(rpath, catalog_run_id)


def _extract_advantage_mean(fact: dict[str, Any]) -> float | None:
    if fact.get("advantage_mean") is not None:
        return float(fact["advantage_mean"])
    raw_adv = fact.get("advantage")
    if raw_adv is not None and not isinstance(raw_adv, (list, dict, bool)):
        return float(raw_adv)
    masked_sum = fact.get("advantage_masked_sum")
    masked_cnt = fact.get("advantage_masked_count")
    if masked_sum is not None and masked_cnt:
        return float(masked_sum) / float(masked_cnt)
    return None


def _select_terminals(
    terminals: list[dict[str, Any]],
    *,
    step: int | None,
    rollout_id: int | None,
    include_discarded: bool,
) -> tuple[list[dict[str, Any]], int | None, int | None]:
    target_step = step
    target_rid = rollout_id
    if target_step is None and target_rid is None:
        steps = [int(r["trainer_step"]) for r in terminals if r.get("trainer_step") is not None]
        if steps:
            target_step = max(steps)
        else:
            rids = [int(r["rollout_id"]) for r in terminals if r.get("rollout_id") is not None]
            target_rid = max(rids) if rids else 0

    selected: list[dict[str, Any]] = []
    for r in terminals:
        if not include_discarded and str(r.get("outcome") or "kept").lower() == "discarded":
            continue
        if target_rid is not None:
            rid_val = r.get("rollout_id")
            if rid_val is None:
                rid_val = r.get("trainer_step")
            if rid_val != target_rid:
                continue
        elif target_step is not None and r.get("trainer_step") != target_step:
            continue
        selected.append(r)

    selected.sort(
        key=lambda r: (
            r.get("group_id") if r.get("group_id") is not None else -1,
            int(r.get("sample_id") or 0),
        )
    )
    return selected, target_step, target_rid


def _index_train_facts(
    train_facts: list[dict[str, Any]], target_step: int | None
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    rewards_by_sid: dict[int, dict[str, Any]] = {}
    adv_by_sid: dict[int, dict[str, Any]] = {}
    for f in train_facts:
        sid = f.get("sample_id")
        if sid is None:
            continue
        if target_step is not None and f.get("trainer_step") not in (None, target_step):
            continue
        ft = str(f.get("fact_type") or "")
        if ft == "advantage" or "advantage_mean" in f or "advantage" in f or "advantage_masked_sum" in f:
            adv_by_sid[int(sid)] = f
        elif ft == "reward" or "reward" in f or "raw_reward" in f:
            rewards_by_sid[int(sid)] = f
    return rewards_by_sid, adv_by_sid


def _build_sample_dict(
    r: dict[str, Any],
    *,
    run_id: str,
    rewards_by_sid: dict[int, dict[str, Any]],
    adv_by_sid: dict[int, dict[str, Any]],
    agent_steps_by_sid: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    sid = int(r.get("sample_id") or 0)
    extra = r.get("extra") if isinstance(r.get("extra"), dict) else {}
    slime_extra = extra.get("slime_sample") if isinstance(extra.get("slime_sample"), dict) else {}

    tokens = slime_extra.get("tokens")
    if not isinstance(tokens, list):
        tokens = extra.get("tokens") if isinstance(extra.get("tokens"), list) else []

    loss_mask = slime_extra.get("loss_mask")
    if not isinstance(loss_mask, list):
        loss_mask = extra.get("loss_mask") if isinstance(extra.get("loss_mask"), list) else None

    weight_versions = slime_extra.get("weight_versions")
    if not isinstance(weight_versions, list):
        wv = r.get("weight_version")
        weight_versions = [str(wv)] if wv else []

    reward_val = r.get("reward")
    if reward_val is None and sid in rewards_by_sid:
        reward_val = rewards_by_sid[sid].get("reward", rewards_by_sid[sid].get("raw_reward"))
    if r.get("reward_metrics") and isinstance(r["reward_metrics"], dict) and reward_val is None:
        reward_val = dict(r["reward_metrics"])

    metadata: dict[str, Any] = {}
    if isinstance(slime_extra.get("metadata"), dict):
        metadata.update(slime_extra["metadata"])
    metadata["venus_insight_run_id"] = run_id
    metadata["trainer_step"] = r.get("trainer_step")
    if sid in adv_by_sid:
        metadata["advantage_mean"] = _extract_advantage_mean(adv_by_sid[sid])
    if sid in agent_steps_by_sid:
        metadata["agent_steps"] = agent_steps_by_sid[sid]

    resp_len = int(r.get("response_tokens") or slime_extra.get("response_length") or 0)
    return {
        "group_index": r.get("group_id"),
        "index": sid,
        "prompt": r.get("prompt") or "",
        "tokens": tokens,
        "multimodal_inputs": slime_extra.get("multimodal_inputs"),
        "multimodal_train_inputs": slime_extra.get("multimodal_train_inputs"),
        "response": r.get("response") or "",
        "response_length": resp_len,
        "label": r.get("label"),
        "reward": reward_val,
        "loss_mask": loss_mask,
        "weight_versions": weight_versions,
        "rollout_log_probs": r.get("rollout_log_probs"),
        "rollout_routed_experts": slime_extra.get("rollout_routed_experts"),
        "remove_sample": bool(str(r.get("outcome") or "kept").lower() == "discarded"),
        "teacher_log_probs": slime_extra.get("teacher_log_probs"),
        "status": _normalize_status(r.get("sample_status"), bool(r.get("truncated"))),
        "metadata": metadata,
        "generate_function_path": slime_extra.get("generate_function_path"),
        "custom_rm_path": slime_extra.get("custom_rm_path"),
        "train_metadata": slime_extra.get("train_metadata"),
        "session_id": slime_extra.get("session_id"),
        "non_generation_time": float(slime_extra.get("non_generation_time") or 0.0),
        "spec_info": slime_extra.get("spec_info")
        or {
            "spec_accept_token_num": 0,
            "spec_draft_token_num": 0,
            "spec_verify_ct": 0,
            "completion_token_num": resp_len,
        },
        "prefix_cache_info": slime_extra.get("prefix_cache_info")
        or {
            "cached_tokens": 0,
            "total_prompt_tokens": int(r.get("prompt_tokens") or 0),
        },
    }


def build_slime_debug_rollout_payload(
    run_dir: str | Path | None = None,
    *,
    handle: RunHandle | None = None,
    step: int | None = None,
    rollout_id: int | None = None,
    include_discarded: bool = False,
) -> dict[str, Any]:
    """Build a slime-compatible `{"rollout_id": int, "samples": list[dict]}` payload from an Insight run."""
    catalog = _resolve_catalog(run_dir, handle)
    reader = RunReader(catalog)

    terminals = reader.read_stream_payloads("sample_terminals", step=step)
    if not terminals:
        target_rid = rollout_id if rollout_id is not None else (step if step is not None else 0)
        return {"rollout_id": int(target_rid), "samples": []}

    selected, target_step, target_rid = _select_terminals(
        terminals,
        step=step,
        rollout_id=rollout_id,
        include_discarded=include_discarded,
    )
    train_facts = reader.read_stream_payloads("sample_train_facts", step=target_step)
    rewards_by_sid, adv_by_sid = _index_train_facts(train_facts, target_step)

    agent_steps_by_sid: dict[int, list[dict[str, Any]]] = {}
    for st in reader.read_agent_steps(limit=10000):
        if target_step is not None and st.get("trainer_step") != target_step:
            continue
        sid = st.get("sample_id")
        if sid is not None:
            agent_steps_by_sid.setdefault(int(sid), []).append(st)

    resolved_rid = target_rid if target_rid is not None else (target_step if target_step is not None else 0)
    samples_out: list[dict[str, Any]] = []
    for r in selected:
        if r.get("rollout_id") is not None and target_rid is None:
            resolved_rid = int(r["rollout_id"])
        samples_out.append(
            _build_sample_dict(
                r,
                run_id=catalog.run_id,
                rewards_by_sid=rewards_by_sid,
                adv_by_sid=adv_by_sid,
                agent_steps_by_sid=agent_steps_by_sid,
            )
        )

    return {
        "rollout_id": int(resolved_rid),
        "samples": samples_out,
    }


def serialize_slime_debug_payload(payload: dict[str, Any], *, fmt: str = "pt") -> tuple[bytes, str]:
    """Serialize payload to `.pt` (via dynamic torch.save) or `.json` bytes. Returns (bytes, content_type)."""
    fmt_l = fmt.strip().lower()
    if fmt_l == "json":
        data = json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")
        return data, "application/json"
    if fmt_l != "pt":
        raise ValueError(f"Unsupported export format {fmt!r}; expected 'pt' or 'json'")
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`torch`) is required to serialize `.pt` files. Install torch or export with format='json'."
        ) from exc
    buf = io.BytesIO()
    torch_mod.save(payload, buf)
    return buf.getvalue(), "application/octet-stream"


def export_slime_debug_rollout_data(
    run_dir: str | Path,
    output_path: str | Path,
    *,
    handle: RunHandle | None = None,
    step: int | None = None,
    rollout_id: int | None = None,
    include_discarded: bool = False,
    fmt: str | None = None,
) -> dict[str, Any]:
    """Export one step/rollout_id from an Insight run to a slime `--save-debug-rollout-data` file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    resolved_fmt = fmt or ("json" if out.suffix.lower() == ".json" else "pt")
    payload = build_slime_debug_rollout_payload(
        run_dir,
        handle=handle,
        step=step,
        rollout_id=rollout_id,
        include_discarded=include_discarded,
    )
    raw_bytes, _ = serialize_slime_debug_payload(payload, fmt=resolved_fmt)
    out.write_bytes(raw_bytes)
    return {
        "output_path": str(out),
        "format": resolved_fmt,
        "rollout_id": payload["rollout_id"],
        "sample_count": len(payload["samples"]),
        "bytes": len(raw_bytes),
    }
