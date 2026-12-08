"""Official Slime adapter translating Slime runtime objects into Venus Insight records.

Inherits framework-neutral telemetry methods from `BaseInsightAdapter` and implements
only Slime-specific sample, advantage, metric, and SGLang topology translation.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from venus_insight.ingest.samplers import make_sglang_sampler
from venus_insight.integrations._base_adapter import BaseInsightAdapter
from venus_insight.integrations._common import to_float as _to_float
from venus_insight.schema.records import (
    AdvantageFact,
    RewardFact,
    SampleTerminalRecord,
    TopologySnapshot,
)


def _extract_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_reward_value(val: Any, reward_key: str | None = None) -> tuple[float | None, dict[str, Any] | None]:
    if isinstance(val, dict):
        metrics = dict(val)
        for k in (reward_key, "score", "reward", "total_reward"):
            if k and k in val:
                fv = _to_float(val[k])
                if fv is not None:
                    return fv, metrics
        for v in val.values():
            fv = _to_float(v)
            if fv is not None:
                return fv, metrics
        return None, metrics
    return _to_float(val), None


class SlimeInsightAdapter(BaseInsightAdapter):
    """Thin, framework-native adapter called via `venus_insight.integrations.slime`."""

    _default_role = "actor"
    _default_buffer_stage = "rollout_filter"

    def __init__(
        self,
        run_dir: str | Path,
        run_id: str,
        *,
        live_head_interval_s: float = 5.0,
        enable_samplers: bool = True,
        sampler_interval_s: float = 2.0,
        sglang_endpoints: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
        background: bool = True,
    ) -> None:
        super().__init__(
            run_dir,
            run_id,
            framework="slime",
            live_head_interval_s=live_head_interval_s,
            enable_samplers=enable_samplers,
            sampler_interval_s=sampler_interval_s,
            metadata=metadata,
            background=background,
        )
        self._sglang_endpoints: list[str] = list(sglang_endpoints)
        if enable_samplers and self._sglang_endpoints:
            self.client.start_sampler(
                "sglang",
                make_sglang_sampler(self._sglang_endpoints),
                interval_s=sampler_interval_s,
            )

    def log_metrics(self, metrics: dict[str, Any], *, step_key: str = "train/step", step: int | None = None) -> None:
        resolved_step = step if step is not None else int(metrics.get(step_key, 0))
        numeric: dict[str, float] = {}
        for k, v in metrics.items():
            if k == step_key:
                continue
            fv = _to_float(v)
            if fv is not None:
                numeric[k] = fv
        if numeric:
            self.client.emit_metrics(numeric, step=resolved_step, step_key=step_key)

    def log_rollout_samples(
        self,
        samples: Sequence[Any],
        *,
        rollout_id: int,
        trainer_step: int | None = None,
        eval_name: str | None = None,
        outcome: str | None = None,
        reward_key: str | None = None,
    ) -> int:
        now = time.time()
        emitted = 0
        for idx, sample in enumerate(samples):
            sid = _extract_attr(sample, "index", None)
            if sid is None:
                sid = rollout_id * max(1, len(samples)) + idx
            gid = _extract_attr(sample, "group_index", None)
            prompt = str(_extract_attr(sample, "prompt", "") or "")
            response = str(_extract_attr(sample, "response", "") or "")
            raw_reward, reward_metrics = _extract_reward_value(_extract_attr(sample, "reward", None), reward_key)
            status_obj = _extract_attr(sample, "status", "completed")
            status_str = getattr(status_obj, "value", str(status_obj)).lower()
            truncated = status_str in ("truncated", "length", "length_limit")
            tokens = _extract_attr(sample, "tokens", None) or []
            resp_len = _extract_attr(sample, "response_length", None)
            total_tok = len(tokens) if isinstance(tokens, (list, tuple)) and tokens else None
            prompt_tok = (total_tok - int(resp_len)) if (total_tok is not None and resp_len is not None) else None
            wver = _extract_attr(sample, "weight_versions", None) or _extract_attr(sample, "weight_version", None)
            if isinstance(wver, (list, tuple)):
                wver = ",".join(str(x) for x in wver)
            resolved_outcome = outcome or ("eval" if eval_name else ("cancelled" if status_str == "aborted" else "kept"))
            step_val = trainer_step if trainer_step is not None else rollout_id

            self.client.emit_sample_terminal(
                SampleTerminalRecord(
                    record_id=f"rollout:{rollout_id}:sample:{sid}",
                    ts=now,
                    trainer_step=step_val,
                    sample_id=int(sid),
                    group_id=int(gid) if gid is not None else None,
                    rollout_id=int(rollout_id),
                    outcome=resolved_outcome,
                    sample_status=status_str,
                    prompt=prompt,
                    response=response,
                    reward=raw_reward,
                    raw_reward=raw_reward,
                    reward_metrics=reward_metrics,
                    label=str(_extract_attr(sample, "label", "")) or None,
                    eval_name=eval_name,
                    eval_step=rollout_id if eval_name else None,
                    prompt_tokens=prompt_tok,
                    response_tokens=int(resp_len) if resp_len is not None else None,
                    total_tokens=total_tok,
                    truncated=truncated,
                    weight_version=str(wver) if wver is not None else None,
                )
            )
            if raw_reward is not None and eval_name is None:
                self.client.emit_reward_fact(
                    RewardFact(
                        record_id=f"reward:{step_val}:{sid}",
                        ts=now,
                        sample_id=int(sid),
                        trainer_step=step_val,
                        rollout_id=int(rollout_id),
                        raw_reward=raw_reward,
                        reward=raw_reward,
                        producer_stage="slime.rollout",
                    )
                )
            emitted += 1
        return emitted

    def log_advantages(
        self,
        *,
        step: int,
        sample_ids: Sequence[int],
        advantages: Sequence[Sequence[float]],
        loss_masks: Sequence[Sequence[float]] | None = None,
        dp_rank: int | None = None,
        cp_rank: int | None = None,
        cp_size: int | None = None,
    ) -> int:
        now = time.time()
        emitted = 0
        for idx, (sid, adv_seq) in enumerate(zip(sample_ids, advantages)):
            mask_seq = loss_masks[idx] if loss_masks is not None and idx < len(loss_masks) else None
            vals: list[float] = []
            for j, a in enumerate(adv_seq):
                if mask_seq is not None and j < len(mask_seq) and float(mask_seq[j]) == 0.0:
                    continue
                fa = _to_float(a)
                if fa is not None:
                    vals.append(fa)
            if not vals:
                continue
            s = sum(vals)
            sq = sum(v * v for v in vals)
            self.client.emit_advantage_fact(
                AdvantageFact(
                    record_id=f"adv:{step}:{sid}:{dp_rank or 0}:{cp_rank or 0}",
                    ts=now,
                    sample_id=int(sid),
                    trainer_step=int(step),
                    advantage_masked_sum=s,
                    advantage_masked_squared_sum=sq,
                    advantage_masked_count=len(vals),
                    advantage_min=min(vals),
                    advantage_max=max(vals),
                    advantage_values=vals[:64],
                    advantage_values_truncated=len(vals) > 64,
                    dp_rank=dp_rank,
                    cp_rank=cp_rank,
                    cp_size=cp_size,
                )
            )
            emitted += 1
        return emitted

    def log_topology(self, engines: list[dict[str, Any]], actors: list[dict[str, Any]] | None = None) -> None:
        self.client.emit_topology(TopologySnapshot(ts=time.time(), engines=engines, actors=actors or []))
        if not self._enable_samplers:
            return
        new_urls = [
            str(e["addr"]) for e in engines if e.get("addr") and str(e["addr"]) not in self._sglang_endpoints
        ]
        if new_urls:
            self._sglang_endpoints.extend(new_urls)
            self.client.start_sampler(
                "sglang",
                make_sglang_sampler(list(self._sglang_endpoints)),
                interval_s=self._sampler_interval_s,
            )
