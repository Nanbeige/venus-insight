"""Framework-agnostic InsightClient facade for emitting RL training telemetry."""

from __future__ import annotations

import atexit
import logging
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from venus_insight.ingest.writer import ParquetRunWriter
from venus_insight.schema.records import (
    AdvantageFact,
    AgentStepRecord,
    BufferEventRecord,
    CpuSample,
    CustomFact,
    EngineSample,
    GpuProcessSample,
    GpuSample,
    LogRecord,
    MetricsRecord,
    ParityFact,
    PhaseEvent,
    RewardFact,
    RuntimeEvent,
    SampleTerminalRecord,
    TopologySnapshot,
    TrajectoryEvent,
)
from venus_insight.schema.registry import MetricFamilySpec, default_metric_registry

logger = logging.getLogger(__name__)


class InsightLogHandler(logging.Handler):
    """Non-recursive Python logging.Handler forwarding structured logs to InsightClient."""

    def __init__(
        self,
        client: "InsightClient",
        *,
        component: str = "trainer",
        node: str = "",
        rank: int | None = None,
        step_provider: Callable[[], int | None] | None = None,
        level: int = logging.INFO,
    ) -> None:
        super().__init__(level=level)
        self._client = client
        self._component = component
        self._node = node
        self._rank = rank
        self._step_provider = step_provider

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("venus_insight"):
            return
        try:
            msg = self.format(record) if self.formatter else record.getMessage()
            fields: dict[str, Any] = {}
            if record.pathname:
                fields["file"] = f"{record.filename}:{record.lineno}"
            if record.funcName and record.funcName != "<module>":
                fields["func"] = record.funcName
            if record.exc_info:
                fields["exc"] = logging.Formatter().formatException(record.exc_info)
            extra_fields = getattr(record, "insight_fields", None)
            if isinstance(extra_fields, dict):
                fields.update(extra_fields)
            step = getattr(record, "insight_step", None)
            if step is None and self._step_provider is not None:
                try:
                    step = self._step_provider()
                except Exception:
                    logger.debug("step_provider failed during log emission", exc_info=True)
                    step = None
            comp = getattr(record, "insight_component", None) or self._component
            self._client.emit_log(
                LogRecord(
                    ts=float(record.created),
                    level=record.levelname,
                    message=msg,
                    component=str(comp),
                    logger_name=record.name,
                    node=self._node,
                    rank=self._rank,
                    step=int(step) if step is not None else None,
                    fields=fields,
                )
            )
        except Exception:
            self.handleError(record)


class InsightClient:
    """Thread-safe telemetry producer writing Zstd Parquet + DuckDB runs."""

    def __init__(
        self,
        run_dir: str | Path,
        run_id: str,
        *,
        flush_interval_s: float = 10.0,
        live_head_interval_s: float = 5.0,
        metadata: dict[str, Any] | None = None,
        launch_config: dict[str, Any] | None = None,
        background: bool = True,
    ) -> None:
        self.run_id = run_id
        self.run_dir = Path(run_dir).resolve()
        self._metric_registry = default_metric_registry()
        self._samplers: dict[str, tuple[threading.Thread, threading.Event]] = {}
        meta = dict(metadata or {})
        meta.setdefault("status", "running")
        meta["metric_families"] = self._metric_registry.to_meta()
        if launch_config is not None:
            meta["launch_config"] = launch_config
        self.writer = ParquetRunWriter(
            self.run_dir,
            run_id,
            flush_interval_s=flush_interval_s,
            live_head_interval_s=live_head_interval_s,
            metadata=meta,
            background=background,
        )
        atexit.register(self.close)

    def register_metric_family(self, spec: MetricFamilySpec) -> None:
        """Register an extension metric family (persisted in run meta.json for the UI)."""
        self._metric_registry.register(spec)
        self.writer.update_metadata({"metric_families": self._metric_registry.to_meta()})

    def start_sampler(self, name: str, fn: Callable[[InsightClient], None], interval_s: float = 2.0) -> None:
        """Run a periodic sidecar sampler, cleanly replacing any existing sampler with the same name."""
        old = self._samplers.pop(name, None)
        if old is not None:
            old_t, old_stop = old
            old_stop.set()
            if old_t.is_alive():
                old_t.join(timeout=2.0)
        stop = threading.Event()

        def _loop() -> None:
            while not stop.is_set():
                try:
                    fn(self)
                except Exception:
                    logger.debug("Background sampler %s iteration failed", name, exc_info=True)
                stop.wait(interval_s)

        t = threading.Thread(target=_loop, name=f"insight-sampler-{name}", daemon=True)
        t.start()
        self._samplers[name] = (t, stop)

    def emit_metrics(
        self,
        metrics: dict[str, float],
        *,
        step: int,
        step_key: str = "train/step",
        ts: float | None = None,
    ) -> None:
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if not clean:
            return
        rec = MetricsRecord(ts=ts or time.time(), step_key=step_key, step=int(step), metrics=clean)
        self.writer.append_row(
            stream="metrics",
            record_type="MetricsRecord",
            ts=rec.ts,
            step=rec.step,
            payload=rec.to_dict(),
        )

    def emit_phase(self, event: PhaseEvent) -> None:
        gpu = event.gpus[0] if len(event.gpus) == 1 else None
        self.writer.append_row(
            stream="phases",
            record_type="PhaseEvent",
            ts=event.t1,
            step=event.step,
            node=event.node,
            gpu=gpu,
            rank=event.rank,
            phase_name=event.name,
            t0=event.t0,
            t1=event.t1,
            role=event.role,
            payload=event.to_dict(),
        )

    def emit_trajectory(self, event: TrajectoryEvent) -> None:
        self.writer.append_row(
            stream="trajectories",
            record_type="TrajectoryEvent",
            ts=event.ts,
            sample_id=event.sample_index,
            operation_id=event.operation_id,
            addr=event.server_url,
            payload=event.to_dict(),
        )

    def emit_sample_terminal(self, record: SampleTerminalRecord) -> None:
        self.writer.append_row(
            stream="sample_terminals",
            record_type="SampleTerminalRecord",
            ts=record.ts,
            step=record.trainer_step,
            sample_id=record.sample_id,
            payload=record.to_dict(),
        )

    def emit_reward_fact(self, fact: RewardFact) -> None:
        self.writer.append_row(
            stream="sample_train_facts",
            record_type="SampleTrainFact",
            ts=fact.ts,
            step=fact.trainer_step,
            sample_id=fact.sample_id,
            payload=fact.to_dict(),
        )

    def emit_advantage_fact(self, fact: AdvantageFact) -> None:
        self.writer.append_row(
            stream="sample_train_facts",
            record_type="SampleTrainFact",
            ts=fact.ts,
            step=fact.trainer_step,
            sample_id=fact.sample_id,
            payload=fact.to_dict(),
        )

    def emit_custom_fact(self, fact: CustomFact) -> None:
        self.writer.append_row(
            stream="sample_train_facts",
            record_type="SampleTrainFact",
            ts=fact.ts,
            step=fact.trainer_step,
            sample_id=fact.sample_id,
            payload=fact.to_dict(),
        )

    def emit_runtime_event(self, event: RuntimeEvent) -> None:
        gpu = event.gpus[0] if len(event.gpus) == 1 else None
        self.writer.append_row(
            stream="runtime_events",
            record_type="RuntimeEvent",
            ts=event.ts,
            step=event.step,
            node=event.node,
            gpu=gpu,
            rank=event.rank,
            operation_id=event.operation_id,
            addr=event.resource_id,
            payload=event.to_dict(),
        )

    def emit_gpu_sample(self, sample: GpuSample) -> None:
        self.writer.append_row(
            stream="gpu_util",
            record_type="GpuSample",
            ts=sample.ts,
            node=sample.node,
            gpu=sample.gpu,
            util=sample.util,
            mem_mb=sample.mem_mb,
            power_w=sample.power_w,
            payload=sample.to_dict(),
        )

    def emit_cpu_sample(self, sample: CpuSample) -> None:
        self.writer.append_row(
            stream="cpu_util",
            record_type="CpuSample",
            ts=sample.ts,
            node=sample.node,
            util=sample.cpu_util_percent,
            payload=sample.to_dict(),
        )

    def emit_engine_sample(self, sample: EngineSample) -> None:
        self.writer.append_row(
            stream="engine_series",
            record_type="EngineSample",
            ts=sample.ts,
            addr=sample.addr,
            metric_name=sample.metric,
            value_f64=sample.value,
            labels=sample.labels,
            payload=sample.to_dict(),
        )

    def emit_gpu_process(self, sample: GpuProcessSample) -> None:
        self.writer.append_row(
            stream="gpu_processes",
            record_type="GpuProcessSample",
            ts=sample.ts,
            node=sample.node,
            gpu=sample.gpu,
            mem_mb=sample.mem_mb,
            phase_name=sample.name,
            payload=sample.to_dict(),
        )

    def emit_topology(self, snapshot: TopologySnapshot) -> None:
        self.writer.append_row(
            stream="topology",
            record_type="TopologySnapshot",
            ts=snapshot.ts,
            payload=snapshot.to_dict(),
        )

    def flush(self, timeout_s: float = 30.0) -> None:
        self.writer.flush(timeout_s=timeout_s)

    def emit_agent_step(self, rec: AgentStepRecord) -> None:
        self.writer.append_row(
            stream="agent_steps",
            record_type="agent_step",
            ts=rec.ts,
            step=rec.trainer_step,
            sample_id=rec.sample_id,
            payload=rec.to_payload(),
        )

    @contextmanager
    def trace_tool_call(
        self,
        tool_name: str,
        *,
        step_kind: str = "tool",
        sample_id: int | None = None,
        group_id: int | None = None,
        trainer_step: int | None = None,
        turn_index: int = 0,
        arguments: str = "",
        request_id: str | None = None,
    ):
        """Context manager recording a multi-turn tool or sandbox execution span."""
        t0 = time.time()
        box: dict[str, Any] = {}
        err_msg = ""
        status = "ok"
        try:
            yield box
        except TimeoutError as exc:
            status = "timeout"
            err_msg = str(exc) or "timeout"
            raise
        except Exception as exc:
            status = "error"
            err_msg = str(exc)
            raise
        finally:
            t1 = time.time()
            self.emit_agent_step(
                AgentStepRecord(
                    ts=t1,
                    step_kind=str(box.get("step_kind", step_kind)),
                    tool_name=tool_name,
                    status=str(box.get("status", status)),
                    sample_id=sample_id,
                    group_id=group_id,
                    trainer_step=trainer_step,
                    turn_index=turn_index,
                    t0=t0,
                    t1=t1,
                    duration_ms=(t1 - t0) * 1000.0,
                    queue_ms=box.get("queue_ms"),
                    arguments=str(box.get("arguments", arguments)),
                    output=str(box.get("output", "")),
                    error=str(box.get("error", err_msg)),
                    step_reward=box.get("step_reward"),
                    request_id=request_id,
                )
            )

    @contextmanager
    def trace_reward_call(
        self,
        *,
        server_url: str = "rm",
        sample_id: int | None = None,
        group_id: int | None = None,
        operation_id: str | None = None,
    ):
        """Context manager emitting paired reward_start / reward_end spans for Timeline RM track."""
        op_id = operation_id or uuid.uuid4().hex[:16]
        t0 = time.time()
        self.emit_trajectory(
            TrajectoryEvent(
                ts=t0,
                kind="reward_start",
                sample_index=sample_id,
                group_index=group_id,
                operation_id=op_id,
                server_url=server_url,
            )
        )
        box: dict[str, Any] = {}
        err_detail = ""
        try:
            yield box
        except Exception as exc:
            err_detail = f"error={exc}"
            raise
        finally:
            t1 = time.time()
            self.emit_trajectory(
                TrajectoryEvent(
                    ts=t1,
                    kind="reward_end",
                    sample_index=sample_id,
                    group_index=group_id,
                    operation_id=op_id,
                    server_url=str(box.get("server_url", server_url)),
                    e2e_latency=t1 - t0,
                    detail=str(box.get("detail", err_detail)),
                )
            )

    def set_launch_config(self, launch_config: dict[str, Any]) -> None:
        """Persist full launch configuration snapshot in run meta.json."""
        self.writer.update_metadata({"launch_config": launch_config})

    def emit_parity(self, fact: ParityFact, *, also_emit_metrics: bool = True) -> None:
        """Emit rollout-vs-trainer log-prob parity & MoE R3 routing replay telemetry."""
        self.writer.append_row(
            stream="parity_facts",
            record_type="ParityFact",
            ts=fact.ts,
            step=fact.trainer_step,
            payload=fact.to_payload(),
        )
        if also_emit_metrics:
            m: dict[str, float] = {}
            if fact.lp_mae is not None:
                m["parity/lp_mae"] = float(fact.lp_mae)
            if fact.lp_max_abs_diff is not None:
                m["parity/lp_max_abs_diff"] = float(fact.lp_max_abs_diff)
            if fact.lp_kl_approx is not None:
                m["parity/kl_approx"] = float(fact.lp_kl_approx)
            if fact.is_ratio_mean is not None:
                m["parity/is_ratio_mean"] = float(fact.is_ratio_mean)
            if fact.tis_clip_frac is not None:
                m["parity/tis_clip_frac"] = float(fact.tis_clip_frac)
            if fact.r3_token_coverage is not None:
                m["r3/token_coverage"] = float(fact.r3_token_coverage)
            if fact.r3_replay_match_rate is not None:
                m["r3/replay_match_rate"] = float(fact.r3_replay_match_rate)
            if fact.r3_expert_entropy is not None:
                m["r3/expert_entropy"] = float(fact.r3_expert_entropy)
            if m:
                self.emit_metrics(m, step=fact.trainer_step, ts=fact.ts)

    def emit_buffer_event(self, record: BufferEventRecord, *, also_emit_metrics: bool = True) -> None:
        """Emit Data Buffer / dynamic sampling filter funnel & staleness telemetry."""
        self.writer.append_row(
            stream="buffer_events",
            record_type="BufferEventRecord",
            ts=record.ts,
            step=record.trainer_step,
            payload=record.to_payload(),
        )
        if also_emit_metrics:
            m: dict[str, float] = {
                "buffer/total_generated": float(record.total_generated),
                "buffer/kept": float(record.kept),
                "buffer/dropped": float(record.dropped),
                "buffer/aborted": float(record.aborted),
                "buffer/keep_rate": float(record.keep_rate),
            }
            if record.staleness_mean is not None:
                m["buffer/staleness_mean"] = float(record.staleness_mean)
            if record.staleness_max is not None:
                m["buffer/staleness_max"] = float(record.staleness_max)
            if record.buffer_size is not None:
                m["buffer/size"] = float(record.buffer_size)
            self.emit_metrics(m, step=record.trainer_step, ts=record.ts)

    def probe(
        self,
        name: str,
        data: dict[str, Any] | float | int | str | list[Any],
        *,
        step: int | None = None,
        sample_id: int | None = None,
        stage: str = "probe",
        ts: float | None = None,
    ) -> None:
        """Emit an ad-hoc experiment probe using the core CustomFact record (zero schema change)."""
        now = time.time() if ts is None else float(ts)
        payload = dict(data) if isinstance(data, dict) else {"value": data}
        self.emit_custom_fact(
            CustomFact(
                record_id=f"probe:{name}:{step if step is not None else 'na'}:{uuid.uuid4().hex[:8]}",
                ts=now,
                fact_type=f"probe:{name}",
                sample_id=sample_id,
                trainer_step=step,
                producer_stage=stage,
                payload=payload,
            )
        )

    def emit_log(self, record: LogRecord) -> None:
        """Emit a structured training, serving, or system log entry."""
        self.writer.append_row(
            stream="logs",
            record_type="LogRecord",
            ts=record.ts,
            step=record.step,
            node=record.node or None,
            rank=record.rank,
            role=record.component or "trainer",
            payload=record.to_payload(),
        )

    def log(
        self,
        message: str,
        *,
        level: str = "INFO",
        component: str = "trainer",
        logger_name: str = "",
        node: str = "",
        rank: int | None = None,
        step: int | None = None,
        fields: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> None:
        """Convenience wrapper around emit_log."""
        self.emit_log(
            LogRecord(
                ts=time.time() if ts is None else float(ts),
                level=level,
                message=message,
                component=component,
                logger_name=logger_name,
                node=node,
                rank=rank,
                step=step,
                fields=dict(fields) if fields else {},
            )
        )

    def attach_logging_handler(
        self,
        *,
        logger_name: str | None = None,
        level: int = logging.INFO,
        component: str = "trainer",
        node: str = "",
        rank: int | None = None,
        step_provider: Callable[[], int | None] | None = None,
    ) -> InsightLogHandler:
        """Attach a non-recursive logging.Handler to capture Python logs."""
        target = logging.getLogger(logger_name)
        handler = InsightLogHandler(
            self,
            component=component,
            node=node,
            rank=rank,
            step_provider=step_provider,
            level=level,
        )
        target.addHandler(handler)
        return handler

    def close(self, timeout_s: float = 30.0) -> None:
        atexit.unregister(self.close)
        for _, stop in self._samplers.values():
            stop.set()
        for t, _ in self._samplers.values():
            if t.is_alive():
                t.join(timeout=2.0)
        self._samplers.clear()
        self.writer.close(timeout_s=timeout_s)
