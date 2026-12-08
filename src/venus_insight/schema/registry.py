"""Extensible metric family grouping registry.

Core provides generic RL families (Rollout, Training, Evaluation, Performance, Engine, System).
Downstream frameworks (e.g. Venus OPD/TIM or vLLM) register additional families dynamically
without modifying Venus Insight core.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MetricFamilySpec:
    id: str
    label: str
    patterns: tuple[str, ...]
    priority: int = 50
    description: str = ""
    _compiled: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_compiled", tuple(re.compile(p) for p in self.patterns))

    def matches(self, metric_name: str) -> bool:
        return any(rx.search(metric_name) for rx in self._compiled)


class MetricFamilyRegistry:
    def __init__(self, families: list[MetricFamilySpec] | None = None) -> None:
        self._families: list[MetricFamilySpec] = list(families or [])
        self._families.sort(key=lambda f: f.priority)

    def register(self, spec: MetricFamilySpec) -> None:
        self._families = [f for f in self._families if f.id != spec.id]
        self._families.append(spec)
        self._families.sort(key=lambda f: f.priority)

    def families(self) -> list[MetricFamilySpec]:
        return list(self._families)

    def classify(self, metric_name: str) -> MetricFamilySpec:
        for fam in self._families:
            if fam.matches(metric_name):
                return fam
        return MetricFamilySpec(id="other", label="Other", patterns=(), priority=999)

    def to_meta(self) -> list[dict[str, object]]:
        return [
            {
                "id": f.id,
                "label": f.label,
                "patterns": list(f.patterns),
                "priority": f.priority,
                "description": f.description,
            }
            for f in self._families
        ]

    @classmethod
    def from_meta(cls, items: list[dict[str, object]]) -> MetricFamilyRegistry:
        reg = default_metric_registry()
        for item in items:
            reg.register(
                MetricFamilySpec(
                    id=str(item["id"]),
                    label=str(item["label"]),
                    patterns=tuple(str(p) for p in item.get("patterns", [])),
                    priority=int(item.get("priority", 50)),
                    description=str(item.get("description", "")),
                )
            )
        return reg


def default_metric_registry() -> MetricFamilyRegistry:
    return MetricFamilyRegistry(
        [
            MetricFamilySpec(
                id="rollout",
                label="Rollout & Rewards",
                patterns=(r"^rollout/", r"^reward/", r"^zero_std/", r"^critic/score/", r"^critic/rewards/", r"^response_length/", r"^prompt_length/", r"^rollout_corr/"),
                priority=20,
                description="Rollout rewards, lengths, truncation, zero-variance groups",
            ),
            MetricFamilySpec(
                id="train",
                label="Policy Optimization",
                patterns=(r"^train/", r"^actor/", r"^critic/", r"^lr", r"^grad"),
                priority=30,
                description="Policy loss, KL divergence, clipfrac, entropy, gradient norms",
            ),
            MetricFamilySpec(
                id="eval",
                label="Evaluation",
                patterns=(r"^eval/", r"^benchmark/", r"^val-core/", r"^val-aux/"),
                priority=40,
                description="Held-out evaluation scores and pass@k metrics",
            ),
            MetricFamilySpec(
                id="perf",
                label="Performance & Throughput",
                patterns=(r"^perf/", r"^throughput/", r"^timing/", r"^timing_s/", r"^timing_per_token_ms/"),
                priority=50,
                description="MFU, step time, wait ratio, tokens/s",
            ),
            MetricFamilySpec(
                id="engine",
                label="Inference Engine",
                patterns=(r"^vllm:", r"^sglang", r"^engine/"),
                priority=60,
                description="SGLang and vLLM serving throughput, latency, KV cache",
            ),
            MetricFamilySpec(
                id="system",
                label="System & Hardware",
                patterns=(r"^gpu/", r"^cpu/", r"^mem/", r"^system/"),
                priority=70,
                description="GPU utilization, VRAM, power, host CPU/RAM",
            ),
        ]
    )
