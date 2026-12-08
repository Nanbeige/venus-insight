"""Official verl adapter translating verl runtime objects into Venus Insight records.

Inherits framework-neutral telemetry methods from `BaseInsightAdapter` and implements
only verl-specific sample, metric, and vLLM/SGLang topology translation.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from venus_insight.ingest.samplers import make_sglang_sampler, make_vllm_sampler
from venus_insight.integrations._base_adapter import BaseInsightAdapter
from venus_insight.integrations._common import to_float as _to_float
from venus_insight.schema.records import (
    AdvantageFact,
    RewardFact,
    SampleTerminalRecord,
    TopologySnapshot,
)


def _to_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "tolist"):
        out = val.tolist()
        return out if isinstance(out, list) else [out]
    return list(val) if isinstance(val, (list, tuple)) else [val]


class VerlInsightAdapter(BaseInsightAdapter):
    """Framework-native adapter bridging verl PPO/GRPO/agent runs into Venus Insight."""

    _default_role = "driver"
    _default_buffer_stage = "train_batch"

    def __init__(
        self,
        run_dir: str | Path,
        run_id: str,
        *,
        live_head_interval_s: float = 5.0,
        enable_samplers: bool = True,
        sampler_interval_s: float = 2.0,
        metadata: dict[str, Any] | None = None,
        background: bool = True,
    ) -> None:
        super().__init__(
            run_dir,
            run_id,
            framework="verl",
            live_head_interval_s=live_head_interval_s,
            enable_samplers=enable_samplers,
            sampler_interval_s=sampler_interval_s,
            metadata=metadata,
            background=background,
        )
        self._vllm_endpoints: list[str] = []
        self._sglang_endpoints: list[str] = []

    def log_metrics(self, data: dict[str, Any], *, step: int = 0, step_key: str = "global_step") -> None:
        numeric: dict[str, float] = {}
        for k, v in (data or {}).items():
            fv = _to_float(v)
            if fv is not None:
                numeric[str(k)] = fv
        if numeric:
            self.client.emit_metrics(numeric, step=int(step), step_key=step_key)

    def log_samples(self, samples: Sequence[dict[str, Any]], *, step: int) -> None:
        """Persist pre-serialized rollout sample rows (terminal + reward + advantage facts)."""
        now = time.time()
        for row in samples:
            sid = int(row["sample_id"])
            gid = row.get("group_id")
            reward = _to_float(row.get("reward"))
            raw_reward = _to_float(row.get("raw_reward"))
            if raw_reward is None:
                raw_reward = reward
            prompt_tokens = row.get("prompt_tokens")
            resp_tokens = row.get("response_tokens")
            total_tokens = (
                int(prompt_tokens) + int(resp_tokens)
                if prompt_tokens is not None and resp_tokens is not None
                else None
            )
            truncated = bool(row.get("truncated", False))
            self.client.emit_sample_terminal(
                SampleTerminalRecord(
                    record_id=f"verl:{step}:sample:{sid}",
                    ts=now,
                    trainer_step=int(step),
                    sample_id=sid,
                    group_id=int(gid) if gid is not None else None,
                    rollout_id=int(step),
                    outcome="kept",
                    sample_status="truncated" if truncated else "completed",
                    prompt=str(row.get("prompt", "")),
                    response=str(row.get("response", "")),
                    reward=reward,
                    raw_reward=raw_reward,
                    prompt_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
                    response_tokens=int(resp_tokens) if resp_tokens is not None else None,
                    total_tokens=total_tokens,
                    truncated=truncated,
                    weight_version=str(row.get("weight_version", "")),
                )
            )
            if reward is not None:
                self.client.emit_reward_fact(
                    RewardFact(
                        record_id=f"verl:{step}:reward:{sid}",
                        ts=now,
                        sample_id=sid,
                        trainer_step=int(step),
                        rollout_id=int(step),
                        raw_reward=raw_reward if raw_reward is not None else reward,
                        reward=reward,
                        producer_stage="verl.reward",
                    )
                )
            adv_vals = row.get("advantages")
            if adv_vals:
                vals = [float(x) for x in adv_vals]
                self.client.emit_advantage_fact(
                    AdvantageFact(
                        record_id=f"verl:{step}:adv:{sid}",
                        ts=now,
                        sample_id=sid,
                        trainer_step=int(step),
                        rollout_id=int(step),
                        dp_rank=0,
                        cp_rank=0,
                        cp_size=1,
                        advantage_masked_sum=sum(vals),
                        advantage_masked_squared_sum=sum(v * v for v in vals),
                        advantage_masked_count=len(vals),
                        advantage_min=min(vals),
                        advantage_max=max(vals),
                        advantage_values=vals[:64],
                        advantage_values_truncated=len(vals) > 64,
                        producer_stage="verl.advantage",
                    )
                )

    def log_topology(self, engines: list[dict[str, Any]], actors: list[dict[str, Any]] | None = None) -> None:
        self.client.emit_topology(
            TopologySnapshot(ts=time.time(), engines=engines, actors=actors or [], nodes=[{"node": self.node}])
        )
        if not self._enable_samplers:
            return
        new_vllm = [
            str(e["addr"])
            for e in engines
            if e.get("addr")
            and str(e.get("backend", "")).lower().startswith("vllm")
            and str(e["addr"]) not in self._vllm_endpoints
        ]
        if new_vllm:
            self._vllm_endpoints.extend(new_vllm)
            self.client.start_sampler(
                "vllm",
                make_vllm_sampler(list(self._vllm_endpoints)),
                interval_s=self._sampler_interval_s,
            )
        new_sglang = [
            str(e["addr"])
            for e in engines
            if e.get("addr")
            and str(e.get("backend", "")).lower().startswith("sglang")
            and str(e["addr"]) not in self._sglang_endpoints
        ]
        if new_sglang:
            self._sglang_endpoints.extend(new_sglang)
            self.client.start_sampler(
                "sglang",
                make_sglang_sampler(list(self._sglang_endpoints)),
                interval_s=self._sampler_interval_s,
            )
