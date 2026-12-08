"""Venus Insight: pluggable RL training observability workbench.

Core package has zero static dependency on slime, verl, venus, torch, megatron, sglang, vllm, or ray.
"""

from __future__ import annotations

from importlib import metadata as _metadata
from typing import Any

from venus_insight.schema.records import (
    SCHEMA_VERSION,
    AdvantageFact,
    AgentStepRecord,
    BufferEventRecord,
    CpuSample,
    EngineSample,
    GpuProcessSample,
    GpuSample,
    MetricsRecord,
    ParityFact,
    PhaseEvent,
    RewardFact,
    RuntimeEvent,
    SampleTerminalRecord,
    TopologySnapshot,
    TrajectoryEvent,
)
from venus_insight.schema.registry import MetricFamilyRegistry, MetricFamilySpec

try:
    __version__ = _metadata.version("venus-insight")
except _metadata.PackageNotFoundError:
    __version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name == "InsightClient":
        from venus_insight.ingest.client import InsightClient

        return InsightClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "InsightClient",
    "MetricFamilyRegistry",
    "MetricFamilySpec",
    "MetricsRecord",
    "PhaseEvent",
    "TrajectoryEvent",
    "SampleTerminalRecord",
    "RewardFact",
    "AdvantageFact",
    "AgentStepRecord",
    "BufferEventRecord",
    "ParityFact",
    "RuntimeEvent",
    "GpuSample",
    "CpuSample",
    "EngineSample",
    "GpuProcessSample",
    "TopologySnapshot",
]
