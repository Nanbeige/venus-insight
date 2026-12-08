"""Runtime bridge for Slime training processes (single-process & multi-node Ray).

Owns Ray collector actor lifecycle, remote-node GPU/CPU telemetry forwarding,
SGLang request tracing, topology extraction, and sample/advantage serialization
so upstream `slime` needs only a tiny lazy-proxy shim.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import socket
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from venus_insight.ingest.launch_config import capture_launch_snapshot
from venus_insight.integrations._common import (
    active_ray,
    driver_node_affinity,
    local_gpus,
    spawn_remote_node_samplers,
    stop_remote_node_samplers,
    to_float,
)
from venus_insight.integrations._diagnostics import (
    compute_parity_payload,
    summarize_routed_experts,
    to_float_list,
    to_int_list,
)
from venus_insight.integrations.slime.adapter import SlimeInsightAdapter

logger = logging.getLogger(__name__)

_ADAPTER: SlimeInsightAdapter | None = None
_ACTOR: Any = None
_NODE_SAMPLERS: list[Any] = []
_IS_PRIMARY: bool = False
_ENABLED: bool = False
_R3_CACHE: dict[int, dict[str, Any]] = {}




def _run_name(args: Any) -> str:
    return str(
        getattr(args, "insight_run_name", None)
        or getattr(args, "wandb_group", None)
        or getattr(args, "tb_experiment_name", None)
        or "slime-run"
    )


def _actor_name(args: Any) -> str:
    return f"venus_insight_collector:{_run_name(args)}"




def _extract_reward(val: Any, reward_key: str | None = None) -> float | None:
    if isinstance(val, dict):
        for k in (reward_key, "score", "reward", "total_reward"):
            if k and k in val:
                fv = to_float(val[k])
                if fv is not None:
                    return fv
        for v in val.values():
            fv = to_float(v)
            if fv is not None:
                return fv
        return None
    return to_float(val)


def _serialize_samples(samples: Sequence[Any], reward_key: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, s in enumerate(samples):
        if isinstance(s, dict):
            out.append(s)
            continue
        status = getattr(s, "status", "completed")
        if hasattr(status, "value"):
            status = status.value
        elif hasattr(status, "name"):
            status = status.name.lower()
        out.append(
            {
                "index": getattr(s, "index", i),
                "group_index": getattr(s, "group_index", None),
                "prompt": getattr(s, "prompt", ""),
                "response": getattr(s, "response", ""),
                "reward": _extract_reward(getattr(s, "reward", None), reward_key),
                "label": getattr(s, "label", None),
                "status": str(status),
                "response_length": getattr(s, "response_length", None),
                "total_tokens": len(getattr(s, "tokens")) if getattr(s, "tokens", None) is not None else None,
                "tokens": to_int_list(getattr(s, "tokens", None), max_len=8192),
                "loss_mask": to_int_list(getattr(s, "loss_mask", None), max_len=8192) or None,
                "rollout_log_probs": to_float_list(getattr(s, "rollout_log_probs", None)) or None,
                "weight_versions": list(getattr(s, "weight_versions", None) or []),
                "non_generation_time": float(getattr(s, "non_generation_time", 0.0) or 0.0),
                "spec_info": getattr(getattr(s, "spec_info", None), "to_dict", lambda: None)(),
                "prefix_cache_info": getattr(getattr(s, "prefix_cache_info", None), "to_dict", lambda: None)(),
                "generate_function_path": getattr(s, "generate_function_path", None),
                "custom_rm_path": getattr(s, "custom_rm_path", None),
                "session_id": getattr(s, "session_id", None),
                "metadata": getattr(s, "metadata", None) if isinstance(getattr(s, "metadata", None), dict) else None,
            }
        )
    return out


def is_enabled(args: Any = None) -> bool:
    if args is not None:
        return bool(getattr(args, "use_insight", False))
    return _ENABLED and (_ADAPTER is not None or _ACTOR is not None)


def init_insight(args: Any, *, primary: bool = True, role: str | None = None, **kwargs: Any) -> Any:
    """Initialize the Slime Insight adapter or attach to the named Ray collector actor."""
    global _ADAPTER, _ACTOR, _NODE_SAMPLERS, _IS_PRIMARY, _ENABLED
    if not getattr(args, "use_insight", False):
        return None
    if _ADAPTER is not None or _ACTOR is not None:
        return _ADAPTER or _ACTOR

    base_dir = Path(getattr(args, "insight_dir", None) or os.environ.get("VENUS_INSIGHT_DIR", "./insight_runs")).expanduser().resolve()
    run_name = _run_name(args)
    run_dir = base_dir / run_name
    live_interval = float(getattr(args, "insight_live_interval", 5.0))
    enable_samplers = bool(getattr(args, "insight_enable_samplers", True))
    metadata = {
        "framework": "slime",
        "status": "running",
        "role": role or ("primary" if primary else "worker"),
        "model": str(getattr(args, "hf_checkpoint", "") or ""),
        "num_gpus": int(getattr(args, "actor_num_nodes", 1) or 1)
        * int(getattr(args, "actor_num_gpus_per_node", 1) or 1),
        "launch_config": capture_launch_snapshot(args, framework="slime"),
    }

    ray_mod = active_ray()
    if ray_mod is not None:
        name = _actor_name(args)
        if primary:
            @ray_mod.remote(num_cpus=0, max_concurrency=1)
            class _InsightCollectorActor:
                def __init__(self, rdir: str, rname: str, interval: float, samplers: bool, meta: dict[str, Any]):
                    self.node_id = ray_mod.get_runtime_context().get_node_id()
                    self.adapter = SlimeInsightAdapter(
                        rdir,
                        rname,
                        live_head_interval_s=interval,
                        enable_samplers=samplers,
                        metadata=meta,
                        background=True,
                    )

                def get_node_id(self) -> str:
                    return self.node_id

                def log_metrics(self, metrics: dict[str, Any], step_key: str) -> None:
                    self.adapter.log_metrics(metrics, step_key=step_key)

                def log_phase(
                    self,
                    pname: str,
                    t0: float,
                    t1: float,
                    prole: str,
                    rank: int | None,
                    gpus: list[int],
                    node: str,
                    step: int | None,
                ) -> None:
                    self.adapter.log_phase(pname, t0, t1, role=prole, rank=rank, gpus=gpus, node=node, step=step)

                def log_trace(self, kind: str, kw: dict[str, Any]) -> None:
                    self.adapter.log_trace(kind, **kw)

                def log_rollout_samples(
                    self,
                    samples: list[dict[str, Any]],
                    rollout_id: int,
                    trainer_step: int | None,
                    eval_name: str | None,
                ) -> None:
                    self.adapter.log_rollout_samples(
                        samples, rollout_id=rollout_id, trainer_step=trainer_step, eval_name=eval_name
                    )

                def log_advantages(
                    self,
                    step: int,
                    sample_ids: list[int],
                    advantages: list[list[float]],
                    loss_masks: list[list[float]] | None,
                    dp_rank: int | None,
                    cp_rank: int | None,
                    cp_size: int | None,
                ) -> None:
                    self.adapter.log_advantages(
                        step=step,
                        sample_ids=sample_ids,
                        advantages=advantages,
                        loss_masks=loss_masks,
                        dp_rank=dp_rank,
                        cp_rank=cp_rank,
                        cp_size=cp_size,
                    )

                def log_topology(self, engines: list[dict[str, Any]], actors: list[dict[str, Any]] | None) -> None:
                    self.adapter.log_topology(engines, actors=actors)

                def log_engine_event(self, event_type: str, resource_id: str, phase: str, detail: str) -> None:
                    self.adapter.log_engine_event(event_type, resource_id=resource_id, phase=phase, detail=detail)

                def log_agent_step(self, kw: dict[str, Any]) -> None:
                    self.adapter.log_agent_step(**kw)
                def log_parity(self, payload: dict[str, Any]) -> None:
                    self.adapter.log_parity(payload)
                def log_buffer_event(self, payload: dict[str, Any]) -> None:
                    self.adapter.log_buffer_event(payload)

                def ingest_node_telemetry(self, rows: list[dict[str, Any]]) -> None:
                    self.adapter.ingest_node_telemetry(rows)

                def close(self) -> None:
                    self.adapter.close()

            actor_opts: dict[str, Any] = {"name": name, "get_if_exists": True}
            aff = driver_node_affinity(ray_mod)
            if aff is not None:
                actor_opts["scheduling_strategy"] = aff
            _ACTOR = _InsightCollectorActor.options(**actor_opts).remote(
                str(run_dir), run_name, live_interval, enable_samplers, metadata
            )
            atexit.register(finish_insight)
            _IS_PRIMARY = True
            _ENABLED = True

            if enable_samplers:
                _NODE_SAMPLERS.extend(spawn_remote_node_samplers(ray_mod, _ACTOR))

            logger.info("Venus Insight Ray collector started: run=%s dir=%s", run_name, run_dir)
            return _ACTOR

        try:
            _ACTOR = ray_mod.get_actor(name)
            _IS_PRIMARY = False
            _ENABLED = True
            return _ACTOR
        except Exception:
            logger.debug("Venus Insight Ray collector %s not found; skipping worker hook", name)
            return None

    _ADAPTER = SlimeInsightAdapter(
        run_dir,
        run_name,
        live_head_interval_s=live_interval,
        enable_samplers=enable_samplers and primary,
        metadata=metadata,
        background=bool(kwargs.get("background", True)),
    )
    _IS_PRIMARY = primary
    _ENABLED = True
    logger.info("Venus Insight enabled: run=%s dir=%s", run_name, run_dir)
    return _ADAPTER




def finish_insight(args: Any = None) -> None:
    global _ADAPTER, _ACTOR, _NODE_SAMPLERS, _IS_PRIMARY, _ENABLED
    stop_remote_node_samplers(_NODE_SAMPLERS)
    if _ACTOR is not None:
        if _IS_PRIMARY:
            ray_mod = active_ray()
            if ray_mod is not None:
                try:
                    ray_mod.get(_ACTOR.close.remote(), timeout=30.0)
                except Exception:
                    logger.exception("Failed to close Venus Insight Ray collector cleanly")
        _ACTOR = None
        _IS_PRIMARY = False
        _ENABLED = False
        return
    if _ADAPTER is None:
        return
    try:
        _ADAPTER.close()
    except Exception:
        logger.exception("Failed to close Venus Insight adapter cleanly")
    finally:
        _ADAPTER = None
        _IS_PRIMARY = False
        _ENABLED = False


def log_metrics(args: Any, metrics: dict[str, Any], *, step_key: str) -> None:
    if not is_enabled(args):
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_metrics.remote(dict(metrics), step_key)
        elif _ADAPTER is not None:
            _ADAPTER.log_metrics(metrics, step_key=step_key)
    except Exception:
        logger.debug("Venus Insight log_metrics failed", exc_info=True)


def log_phase(
    name: str,
    t0: float,
    t1: float,
    *,
    role: str = "actor",
    rank: int | None = None,
    step: int | None = None,
) -> None:
    if not _ENABLED or t0 <= 0 or t1 < t0:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_phase.remote(name, t0, t1, role, rank, local_gpus(), socket.gethostname(), step)
        elif _ADAPTER is not None:
            _ADAPTER.log_phase(name, t0, t1, role=role, rank=rank, gpus=local_gpus(), node=socket.gethostname(), step=step)
        if name == "update_weights" and (rank is None or rank == 0):
            log_engine_event("weight_sync", resource_id="megatron->sglang", phase="end", detail=f"elapsed={t1 - t0:.2f}s")
    except Exception:
        logger.debug("Venus Insight log_phase failed", exc_info=True)


def log_trace(kind: str, **kwargs: Any) -> None:
    if not _ENABLED:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_trace.remote(kind, kwargs)
        elif _ADAPTER is not None:
            _ADAPTER.log_trace(kind, **kwargs)
    except Exception:
        logger.debug("Venus Insight log_trace failed", exc_info=True)


def _router_fallback_url(args: Any) -> str:
    return f"http://{getattr(args, 'sglang_router_ip', '127.0.0.1')}:{getattr(args, 'sglang_router_port', 30000)}"


def _emit_slime_gen_end_safe(
    args: Any,
    sample: Any,
    op_id: str,
    t0: float,
    prompt_len: Any,
    *,
    output: Any = None,
    resp_headers: Any = None,
    detail: str | None = None,
) -> None:
    try:
        t1 = time.time()
        fallback_url = _router_fallback_url(args)
        sample_idx = getattr(sample, "index", None)
        group_idx = getattr(sample, "group_index", None)
        if detail is not None:
            log_trace(
                "gen_end",
                ts=t1,
                sample_index=sample_idx,
                group_index=group_idx,
                operation_id=op_id,
                server_url=fallback_url,
                e2e_latency=t1 - t0,
                prompt_tokens=prompt_len,
                detail=detail,
            )
            return
        raw_meta = output.get("meta_info") if isinstance(output, dict) else None
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        hdrs = (
            {str(k).lower(): str(v) for k, v in resp_headers.items()}
            if hasattr(resp_headers, "items")
            else {}
        )
        worker_url = (
            hdrs.get("x-smg-worker-url")
            or meta.get("worker_url")
            or meta.get("sglang_worker_url")
            or fallback_url
        )
        wver = meta.get("weight_version")
        log_trace(
            "gen_end",
            ts=t1,
            sample_index=sample_idx,
            group_index=group_idx,
            operation_id=op_id,
            server_url=str(worker_url),
            weight_version=str(wver) if wver not in (None, "") else "",
            ttft=meta.get("time_to_first_token"),
            e2e_latency=meta.get("e2e_latency", t1 - t0),
            prompt_tokens=meta.get("prompt_tokens", prompt_len),
            completion_tokens=meta.get("completion_tokens"),
            cached_tokens=meta.get("cached_tokens"),
            request_id=str(meta["id"]) if meta.get("id") is not None else None,
        )
    except Exception:
        logger.debug("Venus Insight traced_post gen_end failed", exc_info=True)


async def traced_post(
    args: Any,
    sample: Any,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None,
    prompt_len: int | None,
    post_fn: Callable[..., Awaitable[Any]],
) -> Any:
    """Wrap an async SGLang POST call to emit paired gen_start / gen_end trace records."""
    op_id = uuid.uuid4().hex[:16]
    t0 = time.time()
    try:
        log_trace(
            "gen_start",
            ts=t0,
            sample_index=getattr(sample, "index", None),
            group_index=getattr(sample, "group_index", None),
            operation_id=op_id,
            prompt_tokens=prompt_len,
        )
    except Exception:
        logger.debug("Venus Insight traced_post gen_start failed", exc_info=True)
    try:
        output, resp_headers = await post_fn(url, payload, headers=headers, return_headers=True)
    except BaseException as exc:
        detail = "cancelled" if isinstance(exc, asyncio.CancelledError) else f"error={exc}"
        _emit_slime_gen_end_safe(args, sample, op_id, t0, prompt_len, detail=detail)
        raise
    _emit_slime_gen_end_safe(args, sample, op_id, t0, prompt_len, output=output, resp_headers=resp_headers)
    return output


def on_rollout_manager_ready(args: Any, server: Any) -> None:
    """Extract SGLang engine topology from Slime RolloutServer and emit topology + engine_started events."""
    if not is_enabled(args) or server is None:
        return
    try:
        local_host = socket.gethostname()
        router_ip = getattr(server, "router_ip", None)
        router_port = getattr(server, "router_port", None)
        engines: list[dict[str, Any]] = []
        for group in getattr(server, "server_groups", ()) or ():
            addr_and_ports = getattr(group, "_insight_addr_and_ports", None) or {}
            ngpu = int(getattr(group, "num_gpus_per_engine", 1) or 1)
            wtype = str(getattr(group, "worker_type", "regular"))
            g_router_ip = getattr(group, "router_ip", router_ip)
            for rank, info in sorted(addr_and_ports.items()):
                host = info.get("host")
                port = info.get("port")
                if not host or not port:
                    continue
                node = local_host if host in (g_router_ip, "127.0.0.1", "localhost") else str(host)
                engines.append(
                    {
                        "addr": f"http://{host}:{port}",
                        "backend": "sglang",
                        "worker_type": wtype,
                        "engine_rank": int(rank),
                        "gpus": [[node, (int(rank) * ngpu + g) % max(1, int(getattr(args, "rollout_num_gpus_per_node", None) or getattr(args, "actor_num_gpus_per_node", 8) or 8))] for g in range(ngpu)],
                    }
                )
        if not engines and router_ip and router_port:
            engines = [
                {
                    "addr": f"http://{router_ip}:{router_port}",
                    "backend": "sglang",
                    "worker_type": "rollout_router",
                    "engine_rank": 0,
                    "gpus": [],
                }
            ]
        if engines:
            log_topology(args, engines=engines)
            for eng in engines:
                log_engine_event(
                    "engine_started",
                    resource_id=str(eng.get("addr", "")),
                    phase="point",
                    detail=f"rank={eng.get('engine_rank')} gpus={eng.get('gpus')}",
                )
    except Exception:
        logger.debug("Venus Insight on_rollout_manager_ready failed", exc_info=True)


def log_rollout_samples(
    args: Any,
    samples: Sequence[Any],
    *,
    rollout_id: int,
    trainer_step: int | None = None,
    eval_name: str | None = None,
) -> None:
    if not is_enabled(args):
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_rollout_samples.remote(_serialize_samples(samples, getattr(args, "reward_key", None)), int(rollout_id), trainer_step, eval_name)
        elif _ADAPTER is not None:
            _ADAPTER.log_rollout_samples(samples, rollout_id=rollout_id, trainer_step=trainer_step, eval_name=eval_name)
    except Exception:
        logger.debug("Venus Insight log_rollout_samples failed", exc_info=True)


def log_advantages(
    args: Any,
    *,
    step: int,
    rollout_data: dict[str, Any],
    mpu: Any = None,
    dp_rank: int | None = None,
    cp_rank: int | None = None,
    cp_size: int | None = None,
) -> None:
    if not is_enabled(args):
        return
    advs = rollout_data.get("advantages")
    if not advs:
        return
    if mpu is not None:
        if hasattr(mpu, "get_tensor_model_parallel_rank") and mpu.get_tensor_model_parallel_rank() != 0:
            return
        if hasattr(mpu, "is_pipeline_last_stage") and not mpu.is_pipeline_last_stage():
            return
        if dp_rank is None and hasattr(mpu, "get_data_parallel_rank"):
            dp_rank = mpu.get_data_parallel_rank()
        if cp_rank is None and hasattr(mpu, "get_context_parallel_rank"):
            cp_rank = mpu.get_context_parallel_rank()
        if cp_size is None and hasattr(mpu, "get_context_parallel_world_size"):
            cp_size = mpu.get_context_parallel_world_size()
    sample_ids = list(rollout_data.get("sample_indices") or range(len(advs)))
    loss_masks = rollout_data.get("loss_masks")
    try:
        def _batch_to_lists(seq: Sequence[Any]) -> list[list[float]]:
            items = list(seq)
            if not items:
                return []
            if all(hasattr(x, "detach") and hasattr(x, "numel") for x in items):
                # Single D2H copy for all samples via flat cat when torch is loaded
                torch_mod = __import__("sys").modules.get("torch")
                if torch_mod is not None:
                    lens = [int(x.numel()) for x in items]
                    flat = torch_mod.cat([x.detach().reshape(-1) for x in items]).cpu().tolist()
                    out: list[list[float]] = []
                    pos = 0
                    for n in lens:
                        out.append(flat[pos : pos + n])
                        pos += n
                    return out
            return [x.detach().cpu().tolist() if hasattr(x, "detach") else list(x) for x in items]

        adv_lists = _batch_to_lists(advs)
        mask_lists = _batch_to_lists(loss_masks) if loss_masks is not None else None
        if _ACTOR is not None:
            _ACTOR.log_advantages.remote(int(step), sample_ids, adv_lists, mask_lists, dp_rank, cp_rank, cp_size)
        elif _ADAPTER is not None:
            _ADAPTER.log_advantages(
                step=step,
                sample_ids=sample_ids,
                advantages=adv_lists,
                loss_masks=mask_lists,
                dp_rank=dp_rank,
                cp_rank=cp_rank,
                cp_size=cp_size,
            )

        # Log-prob parity + MoE R3 routing replay diagnostics
        r3_info = _R3_CACHE.pop(int(step), None)
        if r3_info is None and (getattr(args, "use_rollout_routing_replay", False) or getattr(args, "use_routing_replay", False)):
            r3_info = {
                "r3_enabled": True,
                "r3_mode": "R3" if getattr(args, "use_rollout_routing_replay", False) else "R2",
            }
        parity_payload = compute_parity_payload(
            step=int(step),
            rollout_id=int(step),
            rollout_log_probs=rollout_data.get("rollout_log_probs"),
            actor_log_probs=rollout_data.get("log_probs"),
            loss_masks=rollout_data.get("loss_masks"),
            r3_summary=r3_info,
            tis_clip_threshold=float(getattr(args, "tis_clip", 2.0) or 2.0),
        )
        if parity_payload is not None:
            if _ACTOR is not None:
                _ACTOR.log_parity.remote(parity_payload)
            elif _ADAPTER is not None:
                _ADAPTER.log_parity(parity_payload)
    except Exception:
        logger.debug("Venus Insight log_advantages failed", exc_info=True)


def log_topology(args: Any, engines: list[dict[str, Any]], actors: list[dict[str, Any]] | None = None) -> None:
    if not is_enabled(args):
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_topology.remote(engines, actors)
        elif _ADAPTER is not None:
            _ADAPTER.log_topology(engines, actors=actors)
    except Exception:
        logger.debug("Venus Insight log_topology failed", exc_info=True)


def log_engine_event(event_type: str, *, resource_id: str, phase: str = "point", detail: str = "") -> None:
    if not _ENABLED:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_engine_event.remote(event_type, resource_id, phase, detail)
        elif _ADAPTER is not None:
            _ADAPTER.log_engine_event(event_type, resource_id=resource_id, phase=phase, detail=detail)
    except Exception:
        logger.debug("Venus Insight log_engine_event failed", exc_info=True)


def log_agent_step(**kwargs: Any) -> None:
    if not _ENABLED:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_agent_step.remote(kwargs)
        elif _ADAPTER is not None:
            _ADAPTER.log_agent_step(**kwargs)
    except Exception:
        logger.debug("Venus Insight log_agent_step failed", exc_info=True)


async def traced_rm(
    args: Any,
    sample: Any,
    rm_fn: Callable[[], Awaitable[Any]],
    *,
    server_url: str | None = None,
) -> Any:
    """Wrap an async Slime RM call to emit paired reward_start / reward_end spans on Timeline."""
    if not _ENABLED:
        return await rm_fn()
    op_id = uuid.uuid4().hex[:16]
    url = "rm"
    t0 = time.time()
    try:
        url = str(server_url or getattr(args, "rm_url", None) or getattr(args, "rm_type", None) or "rm")
        log_trace(
            "reward_start",
            ts=t0,
            sample_index=getattr(sample, "index", None),
            group_index=getattr(sample, "group_index", None),
            operation_id=op_id,
            server_url=url,
        )
    except Exception:
        logger.debug("Venus Insight traced_rm reward_start failed", exc_info=True)
    err = ""
    try:
        return await rm_fn()
    except asyncio.CancelledError:
        err = "cancelled"
        raise
    except BaseException as exc:
        err = f"error={exc}"
        raise
    finally:
        try:
            t1 = time.time()
            log_trace(
                "reward_end",
                ts=t1,
                sample_index=getattr(sample, "index", None),
                group_index=getattr(sample, "group_index", None),
                operation_id=op_id,
                server_url=url,
                e2e_latency=t1 - t0,
                detail=err,
            )
        except Exception:
            logger.debug("Venus Insight traced_rm reward_end failed", exc_info=True)


async def traced_tool_call(
    tool_name: str,
    call_fn: Callable[[], Awaitable[Any]],
    *,
    step_kind: str = "tool",
    sample_id: int | None = None,
    group_id: int | None = None,
    trainer_step: int | None = None,
    turn_index: int = 0,
    arguments: str = "",
) -> Any:
    """Wrap an async tool or sandbox execution and emit a first-class AgentStepRecord."""
    if not _ENABLED:
        return await call_fn()
    t0 = time.time()
    status = "ok"
    err = ""
    out_str = ""
    try:
        res = await call_fn()
    except (TimeoutError, asyncio.TimeoutError) as exc:
        status = "timeout"
        err = str(exc) or "timeout"
        raise
    except asyncio.CancelledError:
        status = "cancelled"
        err = "cancelled"
        raise
    except BaseException as exc:
        status = "error"
        err = str(exc)
        raise
    else:
        try:
            out_str = str(res)[:4096]
        except Exception:
            logger.debug("Venus Insight traced_tool_call output stringify failed", exc_info=True)
            out_str = ""
        return res
    finally:
        try:
            t1 = time.time()
            log_agent_step(
                tool_name=str(tool_name or ""),
                step_kind=step_kind,
                status=status,
                sample_id=sample_id,
                group_id=group_id,
                trainer_step=trainer_step,
                turn_index=turn_index,
                t0=t0,
                t1=t1,
                duration_ms=(t1 - t0) * 1000.0,
                arguments=arguments,
                output=out_str,
                error=err,
            )
        except Exception:
            logger.debug("Venus Insight traced_tool_call emit failed", exc_info=True)


def log_r3_routing(
    args: Any,
    *,
    step: int,
    rollout_routed_experts: Any,
    mode: str = "R3",
) -> None:
    """Capture MoE R3 routing replay stats before actor consumes/deletes rollout_routed_experts."""
    if not is_enabled(args):
        return
    try:
        num_experts = getattr(args, "num_experts", None) or getattr(args, "n_routed_experts", None)
        _R3_CACHE[int(step)] = summarize_routed_experts(
            rollout_routed_experts,
            num_experts=int(num_experts) if num_experts else None,
            mode=mode,
        )
    except Exception:
        logger.debug("Venus Insight log_r3_routing failed", exc_info=True)


def log_buffer_filter(
    args: Any,
    *,
    rollout_id: int,
    kept: int,
    aborted: int = 0,
    metrics: dict[str, Any] | None = None,
    samples: Sequence[Any] | None = None,
    buffer_size: int | None = None,
    stage: str = "dynamic_sampling",
) -> None:
    """Emit Data Buffer / dynamic sampling filter funnel and off-policy staleness telemetry."""
    if not is_enabled(args):
        return
    try:
        drop_reasons: dict[str, int] = {}
        dropped_total = 0
        for k, v in (metrics or {}).items():
            ks = str(k)
            if "drop" in ks.lower() or "filter" in ks.lower() or "reject" in ks.lower():
                try:
                    iv = int(round(float(v)))
                except (TypeError, ValueError):
                    continue
                if iv > 0:
                    reason = ks.split("/")[-1]
                    drop_reasons[reason] = drop_reasons.get(reason, 0) + iv
                    dropped_total += iv
        if aborted > 0:
            drop_reasons.setdefault("aborted", int(aborted))

        # Compute off-policy staleness from sample weight_versions if present
        lags: list[int] = []
        if samples:
            for item in samples:
                seq = item if isinstance(item, (list, tuple)) else [item]
                for s in seq:
                    wvs = getattr(s, "weight_versions", None)
                    if isinstance(wvs, (list, tuple)) and wvs:
                        try:
                            v0 = int(str(wvs[0]).lstrip("v"))
                            lags.append(max(0, int(rollout_id) - v0))
                        except (TypeError, ValueError):
                            pass

        total_gen = int(kept) + dropped_total + int(aborted)
        payload = {
            "ts": time.time(),
            "trainer_step": int(rollout_id),
            "rollout_id": int(rollout_id),
            "stage": stage,
            "total_generated": total_gen,
            "kept": int(kept),
            "dropped": dropped_total,
            "aborted": int(aborted),
            "drop_reasons": drop_reasons,
            "buffer_size": buffer_size,
            "staleness_mean": round(sum(lags) / len(lags), 3) if lags else None,
            "staleness_max": max(lags) if lags else None,
            "keep_rate": round(int(kept) / max(1, total_gen), 4) if total_gen > 0 else 1.0,
        }
        if _ACTOR is not None:
            _ACTOR.log_buffer_event.remote(payload)
        elif _ADAPTER is not None:
            _ADAPTER.log_buffer_event(payload)
    except Exception:
        logger.debug("Venus Insight log_buffer_filter failed", exc_info=True)
