"""Rollout sample list, GRPO group aggregation, and detailed sample inspection."""

from __future__ import annotations

import json
import logging
import math
from typing import Any

from venus_insight.schema.records import compute_prompt_hash
from venus_insight.storage.catalog import RunHandle
from venus_insight.storage.reader import RunReader

logger = logging.getLogger(__name__)


def query_rollouts(
    handle: RunHandle,
    *,
    step: int | None = None,
    outcome: str | None = None,
    group_id: int | None = None,
    prompt_hash: str | None = None,
    min_reward: float | None = None,
    max_reward: float | None = None,
    search: str | None = None,
    truncated: bool | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    reader = RunReader(handle.catalog)
    matched_ids = reader.filter_terminal_sample_ids(search=search, truncated=truncated)
    items, total = reader.read_terminal_index(
        step=step,
        outcome=outcome,
        group_id=group_id,
        prompt_hash=prompt_hash,
        min_reward=min_reward,
        max_reward=max_reward,
        sample_ids=matched_ids,
        limit=min(200, max(1, limit)),
        offset=max(0, offset),
    )
    sample_ids = [int(it["sample_id"]) for it in items if it.get("sample_id") is not None]
    payloads = reader.read_sample_terminal_payloads(sample_ids)
    step_counts = reader.read_agent_step_counts(sample_ids)

    enriched: list[dict[str, Any]] = []
    for it in items:
        sid = it.get("sample_id")
        p = payloads.get(int(sid), {}) if sid is not None else {}
        prompt = str(p.get("prompt") or "")
        response = str(p.get("response") or "")
        rm = it.get("reward_metrics")
        if isinstance(rm, str):
            try:
                rm = json.loads(rm)
            except (TypeError, ValueError):
                rm = None
        enriched.append(
            {
                "record_id": it.get("record_id"),
                "sample_id": sid,
                "group_id": it.get("group_id"),
                "prompt_hash": it.get("prompt_hash") or p.get("prompt_hash") or compute_prompt_hash(prompt, messages=p.get("messages")),
                "trainer_step": it.get("trainer_step"),
                "rollout_id": it.get("rollout_id"),
                "ts": it.get("ts"),
                "outcome": it.get("outcome") or "kept",
                "sample_status": p.get("sample_status") or "completed",
                "reward": it.get("reward"),
                "raw_reward": p.get("raw_reward", it.get("reward")),
                "reward_metrics": rm,
                "label": it.get("label"),
                "environment": it.get("environment"),
                "eval_name": it.get("eval_name"),
                "prompt_tokens": it.get("prompt_tokens") or p.get("prompt_tokens"),
                "response_tokens": it.get("response_tokens") or p.get("response_tokens"),
                "total_tokens": it.get("total_tokens") or p.get("total_tokens"),
                "truncated": bool(p.get("truncated") or p.get("sample_status") in ("truncated", "length_limit")),
                "weight_version": p.get("weight_version"),
                "agent_step_count": (
                    step_counts.get(int(sid), 0)
                    if sid is not None and step_counts.get(int(sid), 0) > 0
                    else response.count("<tool_call>")
                ),
                "prompt_preview": prompt[:220],
                "response_preview": response[:280],
            }
        )

    # Available steps for filter dropdown
    steps: list[int] = []
    if handle.catalog.catalog_path.exists():
        try:
            con = handle.catalog.connect(read_only=True)
            try:
                rows = con.execute(
                    "SELECT DISTINCT trainer_step FROM terminal_index WHERE run_id = ? AND trainer_step IS NOT NULL ORDER BY trainer_step DESC LIMIT 1000",
                    [handle.catalog.run_id],
                ).fetchall()
                steps = [int(r[0]) for r in rows]
            finally:
                con.close()
        except Exception:
            logger.debug("Failed reading distinct steps from terminal_index", exc_info=True)

    return {
        "run_id": handle.run_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "steps": steps,
        "items": enriched,
    }


def query_rollout_groups(
    handle: RunHandle,
    *,
    step: int | None = None,
    only_zero_std: bool = False,
    limit: int = 50,
) -> dict[str, Any]:
    if not handle.catalog.catalog_path.exists():
        return {"run_id": handle.run_id, "groups": []}
    con = handle.catalog.connect(read_only=True)
    try:
        clauses = ["run_id = ?", "group_id IS NOT NULL"]
        params: list[Any] = [handle.catalog.run_id]
        if step is not None:
            clauses.append("trainer_step = ?")
            params.append(step)
        where = " AND ".join(clauses)
        having_clause = "HAVING coalesce(stddev_pop(reward), 0) < 1e-9" if only_zero_std else ""
        rows = con.execute(
            f"""
            SELECT trainer_step, group_id,
                   count(*) AS n,
                   avg(reward) AS mean_reward,
                   stddev_pop(reward) AS std_reward,
                   min(reward) AS min_reward,
                   max(reward) AS max_reward,
                   avg(response_tokens) AS avg_resp_tok,
                   max(response_tokens) AS max_resp_tok,
                   sum(CASE WHEN outcome = 'kept' THEN 1 ELSE 0 END) AS kept_n
            FROM terminal_index
            WHERE {where}
            GROUP BY trainer_step, group_id
            {having_clause}
            ORDER BY trainer_step DESC NULLS LAST, group_id ASC
            LIMIT ?
            """,
            [*params, min(500, limit * 3)],
        ).fetchall()
    except Exception:
        logger.debug("Failed querying rollout groups from terminal_index", exc_info=True)
        return {"run_id": handle.run_id, "groups": []}
    finally:
        con.close()

    groups = []
    for r in rows:
        std_val = float(r[4]) if r[4] is not None and math.isfinite(float(r[4])) else 0.0
        is_zero_std = std_val < 1e-9
        if only_zero_std and not is_zero_std:
            continue
        groups.append(
            {
                "trainer_step": r[0],
                "group_id": int(r[1]),
                "size": int(r[2]),
                "mean_reward": round(float(r[3]), 4) if r[3] is not None else None,
                "std_reward": round(std_val, 4),
                "min_reward": float(r[5]) if r[5] is not None else None,
                "max_reward": float(r[6]) if r[6] is not None else None,
                "zero_std": is_zero_std,
                "avg_response_tokens": round(float(r[7]), 1) if r[7] is not None else None,
                "max_response_tokens": int(r[8]) if r[8] is not None else None,
                "kept_count": int(r[9] or 0),
            }
        )
        if len(groups) >= limit:
            break

    return {"run_id": handle.run_id, "groups": groups}


def query_rollout_detail(handle: RunHandle, sample_id: int) -> dict[str, Any] | None:
    reader = RunReader(handle.catalog)
    payloads = reader.read_sample_terminal_payloads([sample_id])
    payload = payloads.get(int(sample_id))
    facts = reader.read_sample_facts(sample_id)

    if payload is None and not facts:
        return None

    # Aggregate CP/DP advantage facts if present
    adv_sum = 0.0
    adv_sq = 0.0
    adv_cnt = 0
    adv_min: float | None = None
    adv_max: float | None = None
    reward_fact: dict[str, Any] | None = None
    custom_facts: list[dict[str, Any]] = []

    for f in facts:
        ft = f.get("fact_type")
        if ft == "reward":
            reward_fact = f
        elif ft == "advantage":
            s = f.get("advantage_masked_sum")
            sq = f.get("advantage_masked_squared_sum")
            c = f.get("advantage_masked_count")
            if s is not None and c:
                adv_sum += float(s)
                adv_sq += float(sq or 0.0)
                adv_cnt += int(c)
            if f.get("advantage_min") is not None:
                v = float(f["advantage_min"])
                adv_min = v if adv_min is None else min(adv_min, v)
            if f.get("advantage_max") is not None:
                v = float(f["advantage_max"])
                adv_max = v if adv_max is None else max(adv_max, v)
        else:
            custom_facts.append(f)

    adv_summary = None
    if adv_cnt > 0:
        mean = adv_sum / adv_cnt
        var = max(0.0, adv_sq / adv_cnt - mean * mean)
        adv_summary = {
            "mean": round(mean, 6),
            "std": round(math.sqrt(var), 6),
            "min": adv_min,
            "max": adv_max,
            "masked_count": adv_cnt,
        }

    # Fetch sibling sample ids in same group
    siblings: list[dict[str, Any]] = []
    gid = payload.get("group_id") if payload else None
    step = payload.get("trainer_step") if payload else None
    if gid is not None:
        sib_items, _ = reader.read_terminal_index(step=step, group_id=int(gid), limit=32)
        siblings = [
            {
                "sample_id": s["sample_id"],
                "reward": s["reward"],
                "outcome": s["outcome"],
                "response_tokens": s["response_tokens"],
            }
            for s in sib_items
        ]

    segments = reader.read_all_sample_terminal_segments(sample_id)
    if segments and payload is None:
        payload = segments[-1]
    return {
        "run_id": handle.run_id,
        "sample_id": sample_id,
        "terminal": payload,
        "segments": segments,
        "reward_fact": reward_fact,
        "advantage_summary": adv_summary,
        "facts": facts,
        "custom_facts": custom_facts,
        "siblings": siblings,
            "agent_steps": reader.read_agent_steps(sample_id=sample_id, limit=200),
    }
