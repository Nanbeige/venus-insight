"""Shared zero-dependency helpers for framework integrations (Slime, verl, vLLM).

Never statically imports ray, torch, slime, verl, vllm, or sglang so core
`venus-insight` stays strictly decoupled and passes the AST architecture gate.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
import sys
import threading
from typing import Any

logger = logging.getLogger(__name__)


def active_ray() -> Any:
    """Return the active `ray` module only if already imported and initialized."""
    ray_mod = sys.modules.get("ray")
    if ray_mod is not None:
        try:
            if ray_mod.is_initialized():
                return ray_mod
        except Exception:
            logger.debug("Ray initialization check failed", exc_info=True)
    return None


def to_float(val: Any) -> float | None:
    """Safely convert scalars, numpy values, or 0-d tensors to a finite Python float."""
    if val is None or isinstance(val, bool):
        return None
    if hasattr(val, "item"):
        try:
            val = val.item()
        except (TypeError, ValueError, RuntimeError):
            pass
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def local_gpus() -> list[int]:
    """Infer local visible GPU indices from CUDA_VISIBLE_DEVICES or LOCAL_RANK."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip().isdigit()]
        if parts:
            return [int(p) for p in parts]
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank and local_rank.isdigit():
        return [int(local_rank)]
    return []


class _NodeTelemetryBuffer:
    """In-memory sampler client translating hardware samples into collector rows."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def emit_gpu_sample(self, rec: Any) -> None:
        self.rows.append(
            {
                "stream": "gpu_util",
                "record_type": "GpuSample",
                "ts": rec.ts,
                "node": rec.node,
                "gpu": rec.gpu,
                "util": rec.util,
                "mem_mb": rec.mem_mb,
                "power_w": rec.power_w,
                "payload": rec.to_dict(),
            }
        )

    def emit_gpu_process(self, rec: Any) -> None:
        self.rows.append(
            {
                "stream": "gpu_processes",
                "record_type": "GpuProcessSample",
                "ts": rec.ts,
                "node": rec.node,
                "gpu": rec.gpu,
                "mem_mb": rec.mem_mb,
                "phase_name": rec.name,
                "payload": rec.to_dict(),
            }
        )

    def emit_cpu_sample(self, rec: Any) -> None:
        self.rows.append(
            {
                "stream": "cpu_util",
                "record_type": "CpuSample",
                "ts": rec.ts,
                "node": rec.node,
                "gpu": None,
                "util": rec.cpu_util_percent,
                "payload": rec.to_dict(),
            }
        )


def spawn_remote_node_samplers(ray_mod: Any, collector_actor: Any, *, interval_s: float = 2.0) -> list[Any]:
    """Spawn one zero-CPU GPU/CPU sampler actor per remote alive Ray node."""
    handles: list[Any] = []
    try:
        collector_nid = ray_mod.get(collector_actor.get_node_id.remote(), timeout=10.0)
        alive_nids = [
            n["NodeID"]
            for n in ray_mod.nodes()
            if n.get("Alive") and n.get("NodeID") and n["NodeID"] != collector_nid
        ]
        if not alive_nids:
            return handles
        sched_mod = importlib.import_module("ray.util.scheduling_strategies")
        node_affinity = sched_mod.NodeAffinitySchedulingStrategy

        @ray_mod.remote(num_cpus=0)
        class _RemoteNodeSamplerActor:
            def __init__(self, collector_handle: Any, period_s: float = 2.0):
                self._collector = collector_handle
                self._stop = threading.Event()
                self._interval = period_s
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()

            def _loop(self) -> None:
                from venus_insight.ingest.samplers import sample_cpu, sample_gpus

                while not self._stop.wait(self._interval):
                    buf = _NodeTelemetryBuffer()
                    try:
                        sample_gpus(buf)  # type: ignore[arg-type]
                        sample_cpu(buf)  # type: ignore[arg-type]
                        if buf.rows:
                            self._collector.ingest_node_telemetry.remote(buf.rows)
                    except Exception:
                        logger.debug("Remote node telemetry sample failed", exc_info=True)

            def stop(self) -> None:
                self._stop.set()

        for nid in alive_nids:
            handles.append(
                _RemoteNodeSamplerActor.options(
                    scheduling_strategy=node_affinity(node_id=nid, soft=False)
                ).remote(collector_actor, interval_s)
            )
    except Exception:
        logger.debug("Multi-node Ray sampler setup skipped", exc_info=True)
    return handles


def stop_remote_node_samplers(handles: list[Any]) -> None:
    """Best-effort stop signal to all spawned remote-node sampler actors."""
    for h in handles:
        try:
            h.stop.remote()
        except Exception:
            logger.debug("Stopping remote sampler actor failed", exc_info=True)
    handles.clear()


def driver_node_affinity(ray_mod: Any) -> Any:
    """Return a hard NodeAffinitySchedulingStrategy pinning an actor to the driver node."""
    try:
        nid = ray_mod.get_runtime_context().get_node_id()
        if not nid:
            return None
        sched_mod = importlib.import_module("ray.util.scheduling_strategies")
        return sched_mod.NodeAffinitySchedulingStrategy(node_id=nid, soft=False)
    except Exception:
        logger.debug("Ray node affinity scheduling unavailable", exc_info=True)
        return None
