"""Shared base adapter and typed event payloads for RL framework integrations.

Captures framework-neutral emission logic (phases, trajectories, agent steps,
parity/R3, buffer events, runtime events, node telemetry, probes, structured logs)
so `SlimeInsightAdapter` and `VerlInsightAdapter` contain only framework-specific
sample/rollout/topology translation.
"""

from __future__ import annotations

import socket
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from venus_insight.ingest.client import InsightClient
from venus_insight.ingest.samplers import sample_cpu, sample_gpus
from venus_insight.integrations._common import local_gpus
from venus_insight.integrations._common import to_float as _to_float
from venus_insight.schema.records import (
    AgentStepRecord,
    BufferEventRecord,
    ParityFact,
    PhaseEvent,
    RuntimeEvent,
    TrajectoryEvent,
)


@dataclass(slots=True)
class TracePayload:
    """Typed payload for `BaseInsightAdapter.log_trace`."""

    kind: str
    ts: float | None = None
    sample_index: int | None = None
    group_index: int | None = None
    operation_id: str | None = None
    server_url: str | None = None
    weight_version: str = ""
    ttft: float | None = None
    e2e_latency: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    request_id: str | None = None
    detail: str = ""


@dataclass(slots=True)
class AgentStepPayload:
    """Typed payload for `BaseInsightAdapter.log_agent_step`."""

    tool_name: str
    step_kind: str = "tool"
    status: str = "ok"
    sample_id: int | None = None
    group_id: int | None = None
    trainer_step: int | None = None
    turn_index: int = 0
    t0: float | None = None
    t1: float | None = None
    duration_ms: float | None = None
    queue_ms: float | None = None
    arguments: str = ""
    output: str = ""
    error: str = ""
    step_reward: float | None = None
    request_id: str | None = None


class BaseInsightAdapter:
    """Common Venus Insight adapter base class for RL training frameworks."""

    _default_role: str = "actor"
    _default_buffer_stage: str = "rollout_filter"

    def __init__(
        self,
        run_dir: str | Path,
        run_id: str,
        *,
        framework: str,
        live_head_interval_s: float = 5.0,
        enable_samplers: bool = True,
        sampler_interval_s: float = 2.0,
        metadata: dict[str, Any] | None = None,
        background: bool = True,
    ) -> None:
        self.node = socket.gethostname()
        meta = {"framework": framework, **(metadata or {})}
        self.client = InsightClient(
            run_dir,
            run_id,
            live_head_interval_s=live_head_interval_s,
            metadata=meta,
            background=background,
        )
        self._enable_samplers = bool(enable_samplers)
        self._sampler_interval_s = float(sampler_interval_s)
        if enable_samplers:
            self.client.start_sampler("gpu", sample_gpus, interval_s=sampler_interval_s)
            self.client.start_sampler("cpu", sample_cpu, interval_s=sampler_interval_s)

    def log_phase(
        self,
        name: str,
        t0: float,
        t1: float,
        *,
        role: str | None = None,
        rank: int | None = None,
        gpus: Sequence[int] | None = None,
        node: str | None = None,
        step: int | None = None,
    ) -> None:
        gpu_list = list(gpus) if gpus is not None else self._local_gpus()
        self.client.emit_phase(
            PhaseEvent(
                name=name,
                t0=t0,
                t1=t1,
                node=node or self.node,
                gpus=gpu_list,
                rank=rank,
                role=role if role is not None else self._default_role,
                step=step,
            )
        )

    def log_trace(self, kind: str | TracePayload, **kwargs: Any) -> None:
        """Emit a `TrajectoryEvent` from a `TracePayload` or keyword fields."""
        if isinstance(kind, TracePayload):
            p = kind
        else:
            p = TracePayload(
                kind=kind,
                ts=kwargs.get("ts"),
                sample_index=kwargs.get("sample_index"),
                group_index=kwargs.get("group_index"),
                operation_id=kwargs.get("operation_id"),
                server_url=kwargs.get("server_url"),
                weight_version=str(kwargs.get("weight_version") or ""),
                ttft=_to_float(kwargs.get("ttft")),
                e2e_latency=_to_float(kwargs.get("e2e_latency")),
                prompt_tokens=int(kwargs["prompt_tokens"]) if kwargs.get("prompt_tokens") is not None else None,
                completion_tokens=(
                    int(kwargs["completion_tokens"]) if kwargs.get("completion_tokens") is not None else None
                ),
                cached_tokens=int(kwargs["cached_tokens"]) if kwargs.get("cached_tokens") is not None else None,
                request_id=kwargs.get("request_id"),
                detail=str(kwargs.get("detail") or ""),
            )
        self.client.emit_trajectory(
            TrajectoryEvent(
                ts=p.ts or time.time(),
                kind=p.kind,
                sample_index=p.sample_index,
                group_index=p.group_index,
                operation_id=p.operation_id or uuid.uuid4().hex,
                request_id=p.request_id,
                server_url=p.server_url,
                weight_version=str(p.weight_version or ""),
                time_to_first_token=_to_float(p.ttft),
                e2e_latency=_to_float(p.e2e_latency),
                prompt_tokens=int(p.prompt_tokens) if p.prompt_tokens is not None else None,
                completion_tokens=int(p.completion_tokens) if p.completion_tokens is not None else None,
                cached_tokens=int(p.cached_tokens) if p.cached_tokens is not None else None,
                detail=p.detail,
            )
        )

    def log_agent_step(self, step: AgentStepPayload | None = None, **kwargs: Any) -> None:
        """Emit an `AgentStepRecord` from an `AgentStepPayload` or keyword fields."""
        p = step if step is not None else AgentStepPayload(**kwargs)
        self.client.emit_agent_step(
            AgentStepRecord(
                ts=p.t1 or time.time(),
                step_kind=p.step_kind,
                tool_name=p.tool_name,
                status=p.status,
                sample_id=p.sample_id,
                group_id=p.group_id,
                trainer_step=p.trainer_step,
                turn_index=p.turn_index,
                t0=p.t0,
                t1=p.t1,
                duration_ms=p.duration_ms,
                queue_ms=p.queue_ms,
                arguments=p.arguments,
                output=p.output,
                error=p.error,
                step_reward=_to_float(p.step_reward),
                request_id=p.request_id,
            )
        )

    def log_parity(self, payload: dict[str, Any]) -> None:
        self.client.emit_parity(
            ParityFact(
                ts=float(payload.get("ts") or time.time()),
                trainer_step=int(payload.get("trainer_step") or 0),
                rollout_id=payload.get("rollout_id"),
                n_samples=int(payload.get("n_samples") or 0),
                n_tokens=int(payload.get("n_tokens") or 0),
                lp_mae=payload.get("lp_mae"),
                lp_max_abs_diff=payload.get("lp_max_abs_diff"),
                lp_kl_approx=payload.get("lp_kl_approx"),
                is_ratio_mean=payload.get("is_ratio_mean"),
                is_ratio_p95=payload.get("is_ratio_p95"),
                is_ratio_max=payload.get("is_ratio_max"),
                tis_clip_frac=payload.get("tis_clip_frac"),
                r3_enabled=bool(payload.get("r3_enabled", False)),
                r3_mode=payload.get("r3_mode"),
                r3_expert_layers=payload.get("r3_expert_layers"),
                r3_topk=payload.get("r3_topk"),
                r3_token_coverage=payload.get("r3_token_coverage"),
                r3_replay_match_rate=payload.get("r3_replay_match_rate"),
                r3_expert_entropy=payload.get("r3_expert_entropy"),
                status=str(payload.get("status") or "ok"),
                samples=list(payload.get("samples") or []),
                extra=dict(payload.get("extra") or {}),
            )
        )

    def log_buffer_event(self, payload: dict[str, Any]) -> None:
        self.client.emit_buffer_event(
            BufferEventRecord(
                ts=float(payload.get("ts") or time.time()),
                trainer_step=int(payload.get("trainer_step") or 0),
                rollout_id=payload.get("rollout_id"),
                stage=str(payload.get("stage") or self._default_buffer_stage),
                total_generated=int(payload.get("total_generated") or 0),
                kept=int(payload.get("kept") or 0),
                dropped=int(payload.get("dropped") or 0),
                aborted=int(payload.get("aborted") or 0),
                drop_reasons=dict(payload.get("drop_reasons") or {}),
                queue_pending=payload.get("queue_pending"),
                queue_ready=payload.get("queue_ready"),
                buffer_size=payload.get("buffer_size"),
                staleness_mean=payload.get("staleness_mean"),
                staleness_max=payload.get("staleness_max"),
                keep_rate=float(payload.get("keep_rate") if payload.get("keep_rate") is not None else 1.0),
                extra=dict(payload.get("extra") or {}),
            )
        )

    def log_engine_event(
        self,
        event_type: str,
        *,
        resource_id: str,
        phase: str = "point",
        gpus: Sequence[int] | None = None,
        detail: str = "",
    ) -> None:
        self.client.emit_runtime_event(
            RuntimeEvent(
                ts=time.time(),
                category="engine",
                event_type=event_type,
                phase=phase,
                node=self.node,
                gpus=list(gpus or ()),
                resource_id=resource_id,
                detail=detail,
            )
        )

    def ingest_node_telemetry(self, rows: list[dict[str, Any]]) -> None:
        """Ingest GPU/CPU/process rows forwarded from remote Ray nodes."""
        for r in rows:
            stream = r.get("stream")
            record_type = r.get("record_type")
            if not stream or not record_type:
                continue
            self.client.writer.append_row(
                stream=stream,
                record_type=record_type,
                ts=float(r.get("ts") or time.time()),
                node=r.get("node"),
                gpu=r.get("gpu"),
                util=r.get("util"),
                mem_mb=r.get("mem_mb"),
                power_w=r.get("power_w"),
                phase_name=r.get("phase_name"),
                payload=r.get("payload") or {},
            )

    def flush(self) -> None:
        self.client.flush()

    def probe(
        self,
        name: str,
        data: dict[str, Any] | float | int | str | list[Any],
        *,
        step: int | None = None,
        sample_id: int | None = None,
        stage: str = "probe",
    ) -> None:
        self.client.probe(name, data, step=step, sample_id=sample_id, stage=stage)

    def log_event(
        self,
        message: str,
        *,
        level: str = "INFO",
        component: str = "trainer",
        step: int | None = None,
        node: str = "",
        rank: int | None = None,
        logger_name: str = "",
        fields: dict[str, Any] | None = None,
    ) -> None:
        self.client.log(
            message,
            level=level,
            component=component,
            step=step,
            node=node,
            rank=rank,
            logger_name=logger_name,
            fields=fields,
        )

    def attach_logging_handler(self, **kwargs: Any):
        return self.client.attach_logging_handler(**kwargs)

    def close(self) -> None:
        self.client.close()

    _local_gpus = staticmethod(local_gpus)
