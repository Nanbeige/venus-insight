"""First-class vLLM integration for Venus Insight.

Works with both vLLM OpenAI-compatible HTTP servers and in-process AsyncLLMEngine/LLM
without requiring vllm to be installed when importing venus_insight.
"""

from __future__ import annotations

import socket
import time
import uuid
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from venus_insight.ingest.client import InsightClient
from venus_insight.ingest.samplers import make_vllm_sampler, sample_cpu, sample_gpus
from venus_insight.schema.records import (
    RuntimeEvent,
    SampleTerminalRecord,
    TopologySnapshot,
    TrajectoryEvent,
)
from venus_insight.schema.registry import MetricFamilySpec


@dataclass(slots=True)
class CompletionPayload:
    """Typed payload for `VLLMInsightObserver.record_completion`."""

    sample_id: int
    prompt: str
    response: str
    endpoint: str
    step: int = 0
    group_id: int | None = None
    reward: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft: float | None = None
    e2e_latency: float | None = None
    truncated: bool = False
    weight_version: str = "v0"
    outcome: str = "kept"


class VLLMInsightObserver:
    """Attach Venus Insight telemetry to one or more vLLM rollout/serving endpoints."""

    def __init__(
        self,
        run_dir: str | Path,
        run_id: str,
        *,
        endpoints: Sequence[str] = (),
        endpoint_gpus: dict[str, list[tuple[str, int]]] | None = None,
        scrape_interval_s: float = 2.0,
        enable_system_samplers: bool = True,
        live_head_interval_s: float = 5.0,
        metadata: dict[str, Any] | None = None,
        background: bool = True,
    ) -> None:
        self.node = socket.gethostname()
        self.endpoints = [ep.rstrip("/") for ep in endpoints]
        meta = {"framework": "vllm", "endpoints": self.endpoints, **(metadata or {})}
        self.client = InsightClient(
            run_dir,
            run_id,
            live_head_interval_s=live_head_interval_s,
            metadata=meta,
            background=background,
        )
        self.client.register_metric_family(
            MetricFamilySpec(
                id="vllm",
                label="vLLM Serving",
                patterns=(r"^vllm:", r"^vllm/"),
                priority=15,
                description="vLLM request queues, KV cache occupancy, TTFT, TPOT, and prefix cache hit rate",
            )
        )
        if self.endpoints:
            engines = []
            for i, ep in enumerate(self.endpoints):
                gpus = (endpoint_gpus or {}).get(ep, [[self.node, i]])
                engines.append(
                    {
                        "addr": ep,
                        "worker_type": "regular",
                        "backend": "vllm",
                        "engine_rank": i,
                        "gpus": [list(g) for g in gpus],
                    }
                )
            self.client.emit_topology(TopologySnapshot(ts=time.time(), engines=engines))
            self.client.start_sampler("vllm", make_vllm_sampler(self.endpoints), interval_s=scrape_interval_s)
        if enable_system_samplers:
            self.client.start_sampler("gpu", sample_gpus, interval_s=scrape_interval_s)
            self.client.start_sampler("cpu", sample_cpu, interval_s=scrape_interval_s)

    @contextmanager
    def trace_request(
        self,
        *,
        endpoint: str,
        sample_id: int,
        group_id: int | None = None,
        weight_version: str = "v0",
        operation_id: str | None = None,
    ):
        """Context manager capturing gen_start / gen_end spans for a vLLM generation request."""
        op_id = operation_id or uuid.uuid4().hex
        addr = endpoint.rstrip("/")
        t0 = time.time()
        self.client.emit_trajectory(
            TrajectoryEvent(
                ts=t0,
                kind="gen_start",
                sample_index=sample_id,
                group_index=group_id,
                operation_id=op_id,
                server_url=addr,
                weight_version=weight_version,
            )
        )
        result_box: dict[str, Any] = {}
        try:
            yield result_box
        finally:
            t1 = time.time()
            self.client.emit_trajectory(
                TrajectoryEvent(
                    ts=t1,
                    kind="gen_end",
                    sample_index=sample_id,
                    group_index=group_id,
                    operation_id=op_id,
                    server_url=addr,
                    weight_version=str(result_box.get("weight_version", weight_version)),
                    time_to_first_token=result_box.get("ttft"),
                    e2e_latency=result_box.get("e2e_latency", t1 - t0),
                    prompt_tokens=result_box.get("prompt_tokens"),
                    completion_tokens=result_box.get("completion_tokens"),
                    cached_tokens=result_box.get("cached_tokens"),
                )
            )

    def record_completion(self, completion: CompletionPayload | None = None, **kwargs: Any) -> None:
        """Record a completed vLLM sample from a `CompletionPayload` or keyword fields."""
        c = completion if completion is not None else CompletionPayload(**kwargs)
        total = (
            c.prompt_tokens + c.completion_tokens
            if (c.prompt_tokens is not None and c.completion_tokens is not None)
            else None
        )
        self.client.emit_sample_terminal(
            SampleTerminalRecord(
                record_id=f"vllm:{c.step}:sample:{c.sample_id}",
                ts=time.time(),
                trainer_step=c.step,
                sample_id=c.sample_id,
                group_id=c.group_id,
                rollout_id=c.step,
                outcome=c.outcome,
                sample_status="truncated" if c.truncated else "completed",
                prompt=c.prompt,
                response=c.response,
                reward=c.reward,
                raw_reward=c.reward,
                prompt_tokens=c.prompt_tokens,
                response_tokens=c.completion_tokens,
                total_tokens=total,
                truncated=c.truncated,
                weight_version=c.weight_version,
                extra={
                    "engine_backend": "vllm",
                    "endpoint": c.endpoint,
                    "ttft": c.ttft,
                    "e2e_latency": c.e2e_latency,
                },
            )
        )

    def record_engine_fault(self, endpoint: str, detail: str = "") -> None:
        self.client.emit_runtime_event(
            RuntimeEvent(
                ts=time.time(),
                category="engine",
                event_type="engine_fault",
                phase="point",
                node=self.node,
                resource_id=endpoint.rstrip("/"),
                detail=detail,
            )
        )

    def flush(self) -> None:
        self.client.flush()

    def close(self) -> None:
        self.client.close()
