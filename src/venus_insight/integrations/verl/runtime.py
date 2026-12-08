"""Runtime bridge for verl training processes (driver + multi-node Ray workers).

Owns Ray collector actor lifecycle, remote-node GPU/CPU telemetry forwarding,
verl DataProto batch extraction, LLMServerManager topology discovery (vLLM & SGLang),
and LLMServerClient.generate per-request tracing so upstream `verl` needs zero new files.
"""

from __future__ import annotations

import asyncio
import atexit
import json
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
)
from venus_insight.integrations._diagnostics import compute_parity_payload, summarize_routed_experts, to_float_list
from venus_insight.integrations.verl.adapter import VerlInsightAdapter, _to_list

logger = logging.getLogger(__name__)

_ADAPTER: VerlInsightAdapter | None = None
_ACTOR: Any = None
_NODE_SAMPLERS: list[Any] = []
_IS_PRIMARY: bool = False
_ENABLED: bool = False
_SAMPLE_COUNTER: int = 0
_LAST_ACTOR_LOOKUP_FAIL: float = 0.0
# All verl phases (built-in and custom) are recorded without allowlist filtering.




def _cfg_get(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part, None)
        else:
            cur = getattr(cur, part, None)
    return default if cur is None else cur


def _run_name_from_config(config: Any, project_name: str | None = None, experiment_name: str | None = None) -> str:
    exp = experiment_name or _cfg_get(config, "trainer.experiment_name") or _cfg_get(config, "experiment_name")
    proj = project_name or _cfg_get(config, "trainer.project_name") or _cfg_get(config, "project_name")
    if exp:
        return str(exp)
    if proj:
        return str(proj)
    return "verl-run"


def _actor_name(run_name: str) -> str:
    return f"venus_insight_collector:{run_name}"


def _normalize_url(addr: str) -> str:
    a = str(addr).strip().rstrip("/")
    if not a:
        return a
    if a.startswith("http://") or a.startswith("https://"):
        return a
    return f"http://{a}"


def is_verl_insight_configured(config: Any) -> bool:
    loggers = _cfg_get(config, "trainer.logger")
    if isinstance(loggers, str):
        return loggers == "venus_insight"
    if isinstance(loggers, Sequence):
        return "venus_insight" in loggers
    return False


def is_enabled() -> bool:
    return _ENABLED and (_ADAPTER is not None or _ACTOR is not None)


def _ensure_worker_actor(config: Any) -> Any:
    """Lazily attach a remote Ray worker (e.g. AgentLoopWorker) with 30s negative-lookup backoff."""
    global _ACTOR, _ENABLED, _LAST_ACTOR_LOOKUP_FAIL
    if _ACTOR is not None:
        return _ACTOR
    now = time.monotonic()
    if _LAST_ACTOR_LOOKUP_FAIL > 0 and (now - _LAST_ACTOR_LOOKUP_FAIL) < 30.0:
        return None
    ray_mod = active_ray()
    if ray_mod is None or not is_verl_insight_configured(config):
        return None
    name = _actor_name(_run_name_from_config(config))
    try:
        _ACTOR = ray_mod.get_actor(name)
        _ENABLED = True
        _LAST_ACTOR_LOOKUP_FAIL = 0.0
        return _ACTOR
    except Exception:
        logger.debug("Ray Insight collector actor lookup failed", exc_info=True)
        _LAST_ACTOR_LOOKUP_FAIL = now
        return None


class VerlTrackingLogger:
    """Drop-in backend for `verl.utils.tracking.Tracking` (`trainer.logger=["venus_insight"]`)."""

    def __init__(self, run_name: str) -> None:
        self.run_name = run_name

    def log(self, data: dict[str, Any], step: int) -> None:
        log_metrics(data, step=step)

    def finish(self) -> None:
        finish_insight()


def init_insight(
    project_name: str | None = None,
    experiment_name: str | None = None,
    config: Any = None,
    *,
    run_dir: str | Path | None = None,
    live_head_interval_s: float | None = None,
    enable_samplers: bool | None = None,
    background: bool = True,
) -> VerlTrackingLogger:
    """Initialize Venus Insight for a verl run and return a Tracking-compatible logger."""
    global _ADAPTER, _ACTOR, _NODE_SAMPLERS, _IS_PRIMARY, _ENABLED, _SAMPLE_COUNTER
    run_name = _run_name_from_config(config, project_name=project_name, experiment_name=experiment_name)
    if _ADAPTER is not None or _ACTOR is not None:
        return VerlTrackingLogger(run_name)

    base_dir = Path(
        run_dir
        or _cfg_get(config, "trainer.insight_dir")
        or os.environ.get("VENUS_INSIGHT_DIR", "./insight_runs")
    ).expanduser().resolve()
    resolved_dir = base_dir if run_dir is not None else (base_dir / run_name)
    interval = float(
        live_head_interval_s
        if live_head_interval_s is not None
        else os.environ.get("VENUS_INSIGHT_LIVE_INTERVAL", "5.0")
    )
    samplers = (
        bool(enable_samplers)
        if enable_samplers is not None
        else os.environ.get("VENUS_INSIGHT_ENABLE_SAMPLERS", "1").lower() not in ("0", "false", "no")
    )
    model_path = str(_cfg_get(config, "actor_rollout_ref.model.path", "") or "")
    nnodes = int(_cfg_get(config, "trainer.nnodes", 1) or 1)
    n_gpus = int(_cfg_get(config, "trainer.n_gpus_per_node", 1) or 1)
    metadata = {
        "framework": "verl",
        "launch_config": capture_launch_snapshot(config, framework="verl"),
        "status": "running",
        "project": str(project_name or ""),
        "model": model_path,
        "num_gpus": nnodes * n_gpus,
    }
    _SAMPLE_COUNTER = 0

    ray_mod = active_ray()
    if ray_mod is not None:
        name = _actor_name(run_name)

        @ray_mod.remote(num_cpus=0, max_concurrency=1)
        class _VerlCollectorActor:
            def __init__(self, rdir: str, rname: str, iv: float, samp: bool, meta: dict[str, Any]):
                self.node_id = ray_mod.get_runtime_context().get_node_id()
                self.adapter = VerlInsightAdapter(
                    rdir, rname, live_head_interval_s=iv, enable_samplers=samp, metadata=meta, background=True
                )

            def get_node_id(self) -> str:
                return self.node_id

            def log_metrics(self, data: dict[str, Any], step: int) -> None:
                self.adapter.log_metrics(data, step=step)

            def log_phase(
                self, pname: str, t0: float, t1: float, role: str, rank: int | None, gpus: list[int], node: str, step: int | None
            ) -> None:
                self.adapter.log_phase(pname, t0, t1, role=role, rank=rank, gpus=gpus, node=node, step=step)

            def log_trace(self, kind: str, kw: dict[str, Any]) -> None:
                self.adapter.log_trace(kind, **kw)

            def log_samples(self, rows: list[dict[str, Any]], step: int) -> None:
                self.adapter.log_samples(rows, step=step)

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
        _ACTOR = _VerlCollectorActor.options(**actor_opts).remote(
            str(resolved_dir), run_name, interval, samplers, metadata
        )
        atexit.register(finish_insight)
        _IS_PRIMARY = True
        _ENABLED = True
        if samplers:
            _NODE_SAMPLERS.extend(spawn_remote_node_samplers(ray_mod, _ACTOR))
        logger.info("Venus Insight (verl) Ray collector started: run=%s dir=%s", run_name, resolved_dir)
        return VerlTrackingLogger(run_name)

    _ADAPTER = VerlInsightAdapter(
        resolved_dir,
        run_name,
        live_head_interval_s=interval,
        enable_samplers=samplers,
        metadata=metadata,
        background=background,
    )
    _IS_PRIMARY = True
    _ENABLED = True
    logger.info("Venus Insight (verl) enabled: run=%s dir=%s", run_name, resolved_dir)
    return VerlTrackingLogger(run_name)




def finish_insight() -> None:
    global _ADAPTER, _ACTOR, _NODE_SAMPLERS, _IS_PRIMARY, _ENABLED
    stop_remote_node_samplers(_NODE_SAMPLERS)
    if _ACTOR is not None:
        if _IS_PRIMARY:
            ray_mod = active_ray()
            if ray_mod is not None:
                try:
                    ray_mod.get(_ACTOR.close.remote(), timeout=30.0)
                except Exception:
                    logger.exception("Failed to close Venus Insight verl Ray collector cleanly")
        _ACTOR = None
        _IS_PRIMARY = False
        _ENABLED = False
        return
    if _ADAPTER is None:
        return
    try:
        _ADAPTER.close()
    except Exception:
        logger.exception("Failed to close Venus Insight verl adapter cleanly")
    finally:
        _ADAPTER = None
        _IS_PRIMARY = False
        _ENABLED = False


def log_metrics(data: dict[str, Any], *, step: int = 0) -> None:
    if not _ENABLED:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_metrics.remote(dict(data), int(step))
        elif _ADAPTER is not None:
            _ADAPTER.log_metrics(data, step=int(step))
    except Exception:
        logger.debug("Venus Insight (verl) log_metrics failed", exc_info=True)


def log_phase(
    name: str,
    t0: float,
    t1: float,
    *,
    role: str = "driver",
    rank: int | None = None,
    step: int | None = None,
) -> None:
    if not _ENABLED or not _IS_PRIMARY or t0 <= 0 or t1 < t0:
        return
    if not name:
        return
    try:
        gpus = local_gpus()
        host = socket.gethostname()
        if _ACTOR is not None:
            _ACTOR.log_phase.remote(name, t0, t1, role, rank, gpus, host, step)
        elif _ADAPTER is not None:
            _ADAPTER.log_phase(name, t0, t1, role=role, rank=rank, gpus=gpus, node=host, step=step)
        if name == "update_weights" and (rank is None or rank == 0):
            log_engine_event("weight_sync", resource_id="trainer->rollout", phase="end", detail=f"elapsed={t1 - t0:.2f}s")
    except Exception:
        logger.debug("Venus Insight (verl) log_phase failed", exc_info=True)


def log_trace(kind: str, **kwargs: Any) -> None:
    if not _ENABLED:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_trace.remote(kind, kwargs)
        elif _ADAPTER is not None:
            _ADAPTER.log_trace(kind, **kwargs)
    except Exception:
        logger.debug("Venus Insight (verl) log_trace failed", exc_info=True)


def log_engine_event(event_type: str, *, resource_id: str, phase: str = "point", detail: str = "") -> None:
    if not _ENABLED:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_engine_event.remote(event_type, resource_id, phase, detail)
        elif _ADAPTER is not None:
            _ADAPTER.log_engine_event(event_type, resource_id=resource_id, phase=phase, detail=detail)
    except Exception:
        logger.debug("Venus Insight (verl) log_engine_event failed", exc_info=True)


def on_llm_server_manager_ready(config: Any, llm_server_manager: Any) -> None:
    """Extract vLLM / SGLang server replica topology from verl LLMServerManager."""
    if not _ENABLED or llm_server_manager is None:
        return
    try:
        addrs = list(getattr(llm_server_manager, "server_addresses", ()) or ())
        if not addrs and hasattr(llm_server_manager, "get_addresses"):
            addrs = list(llm_server_manager.get_addresses() or ())
        if not addrs:
            return
        rollout_cfg = getattr(llm_server_manager, "rollout_config", None) or _cfg_get(config, "actor_rollout_ref.rollout")
        backend_raw = str(getattr(rollout_cfg, "name", None) or _cfg_get(rollout_cfg, "name", "vllm") or "vllm").lower()
        backend = "sglang" if "sglang" in backend_raw else ("trtllm" if "trt" in backend_raw else "vllm")
        tp = int(getattr(rollout_cfg, "tensor_model_parallel_size", 1) or 1)
        gpus_per_node = int(getattr(rollout_cfg, "n_gpus_per_node", 8) or 8)
        local_host = socket.gethostname()
        engines: list[dict[str, Any]] = []
        for idx, raw_addr in enumerate(addrs):
            url = _normalize_url(raw_addr)
            host_part = url.split("://", 1)[-1].split(":", 1)[0]
            node = local_host if host_part in ("127.0.0.1", "localhost", "0.0.0.0") else host_part
            base_gpu = (idx * tp) % max(1, gpus_per_node)
            engines.append(
                {
                    "addr": url,
                    "backend": backend,
                    "worker_type": "regular",
                    "engine_rank": idx,
                    "gpus": [[node, base_gpu + g] for g in range(tp)],
                }
            )
        if _ACTOR is not None:
            _ACTOR.log_topology.remote(engines, None)
        elif _ADAPTER is not None:
            _ADAPTER.log_topology(engines, actors=None)
        for eng in engines:
            log_engine_event(
                "engine_started",
                resource_id=str(eng["addr"]),
                phase="point",
                detail="backend={} rank={} gpus={}".format(backend, eng.get("engine_rank"), eng.get("gpus")),
            )
    except Exception:
        logger.debug("Venus Insight (verl) on_llm_server_manager_ready failed", exc_info=True)


def _safe_len(obj: Any) -> int | None:
    if obj is None:
        return None
    try:
        return len(obj)
    except TypeError:
        return None


def _try_enable_worker(config: Any) -> bool:
    try:
        if not is_enabled():
            _ensure_worker_actor(config)
        return is_enabled()
    except Exception:
        logger.debug("Venus Insight (verl) worker lookup failed", exc_info=True)
        return False


def _emit_gen_end_safe(
    *,
    op_id: str,
    url: str,
    t0: float,
    prompt_tokens: int | None,
    request_id: str | None,
    output: Any = None,
    detail: str | None = None,
) -> None:
    try:
        t1 = time.time()
        if detail is not None:
            log_trace(
                "gen_end",
                ts=t1,
                operation_id=op_id,
                server_url=url,
                e2e_latency=t1 - t0,
                prompt_tokens=prompt_tokens,
                request_id=request_id,
                detail=detail,
            )
            return
        tok_ids = getattr(output, "token_ids", None)
        stop_reason = getattr(output, "stop_reason", None)
        raw_extra = getattr(output, "extra_fields", None)
        extra = raw_extra if isinstance(raw_extra, dict) else {}
        log_trace(
            "gen_end",
            ts=t1,
            operation_id=op_id,
            server_url=url,
            e2e_latency=t1 - t0,
            ttft=extra.get("ttft") or extra.get("time_to_first_token"),
            prompt_tokens=prompt_tokens,
            completion_tokens=_safe_len(tok_ids),
            cached_tokens=extra.get("cached_tokens"),
            request_id=request_id,
            detail=str(stop_reason or ""),
        )
    except Exception:
        logger.debug("Venus Insight (verl) gen_end trace failed", exc_info=True)


async def traced_generate(
    config: Any,
    server_id: str,
    request_id: str,
    prompt_ids: Sequence[int] | None,
    call_fn: Callable[[], Awaitable[Any]],
) -> Any:
    """Wrap verl LLMServerClient.generate to emit paired gen_start / gen_end spans."""
    if not _try_enable_worker(config):
        return await call_fn()
    op_id = uuid.uuid4().hex[:16]
    url = ""
    prompt_tokens: int | None = None
    req_id_str: str | None = None
    t0 = time.time()
    try:
        url = _normalize_url(server_id) if server_id is not None else ""
        prompt_tokens = _safe_len(prompt_ids)
        req_id_str = str(request_id) if request_id is not None else None
        log_trace(
            "gen_start",
            ts=t0,
            operation_id=op_id,
            server_url=url,
            prompt_tokens=prompt_tokens,
            request_id=req_id_str,
        )
    except Exception:
        logger.debug("Venus Insight (verl) traced_generate pre-call failed", exc_info=True)
    try:
        output = await call_fn()
    except BaseException as exc:
        detail = "cancelled" if isinstance(exc, asyncio.CancelledError) else f"error={exc}"
        _emit_gen_end_safe(
            op_id=op_id,
            url=url,
            t0=t0,
            prompt_tokens=prompt_tokens,
            request_id=req_id_str,
            detail=detail,
        )
        raise
    _emit_gen_end_safe(
        op_id=op_id,
        url=url,
        t0=t0,
        prompt_tokens=prompt_tokens,
        request_id=req_id_str,
        output=output,
    )
    return output


def log_batch(
    config: Any,
    batch: Any,
    *,
    step: int,
    tokenizer: Any = None,
    max_samples: int | None = None,
) -> None:
    """Extract rollout prompts, responses, GRPO group IDs, rewards, and advantages from a verl DataProto."""
    global _SAMPLE_COUNTER
    if not _ENABLED or batch is None:
        return
    try:
        tbatch = getattr(batch, "batch", None)
        if tbatch is None:
            return
        ntb = getattr(batch, "non_tensor_batch", None) or {}
        prompts_t = tbatch.get("prompts") if hasattr(tbatch, "get") else None
        responses_t = tbatch.get("responses") if hasattr(tbatch, "get") else None
        scores_t = (
            tbatch.get("token_level_rewards")
            if hasattr(tbatch, "get") and tbatch.get("token_level_rewards") is not None
            else (tbatch.get("token_level_scores") if hasattr(tbatch, "get") else None)
        )
        raw_scores_t = tbatch.get("token_level_scores") if hasattr(tbatch, "get") else None
        adv_t = tbatch.get("advantages") if hasattr(tbatch, "get") else None
        resp_mask_t = tbatch.get("response_mask") if hasattr(tbatch, "get") else None
        attn_mask_t = tbatch.get("attention_mask") if hasattr(tbatch, "get") else None
        rollout_lp_t = tbatch.get("rollout_log_probs") if hasattr(tbatch, "get") else None
        old_lp_t = tbatch.get("old_log_probs") if hasattr(tbatch, "get") else None
        routed_experts_t = tbatch.get("routed_experts") if hasattr(tbatch, "get") else None

        n_total = len(responses_t) if responses_t is not None else (len(scores_t) if scores_t is not None else 0)
        if n_total <= 0:
            return

        uids = list(ntb.get("uid")) if ntb.get("uid") is not None else None
        uid_to_gid: dict[Any, int] = {}
        rows: list[dict[str, Any]] = []
        cap = max_samples if max_samples is not None else int(os.environ.get("VENUS_INSIGHT_MAX_SAMPLES", "256"))
        n_emit = n_total if cap <= 0 else min(n_total, cap)
        for i in range(n_emit):
            sid = int(step) * 100_000 + i
            gid: int | None = None
            if uids is not None and i < len(uids):
                u = uids[i]
                if u not in uid_to_gid:
                    uid_to_gid[u] = len(uid_to_gid)
                gid = uid_to_gid[u]

            p_ids = _to_list(prompts_t[i]) if prompts_t is not None else []
            r_ids = _to_list(responses_t[i]) if responses_t is not None else []
            p_len = len(p_ids)
            r_len = len(r_ids)

            am: list[float] | None = [float(x) for x in _to_list(attn_mask_t[i])] if attn_mask_t is not None else None
            if am is not None and p_len > 0 and len(am) >= p_len:
                p_len = int(sum(1 for x in am[:p_len] if x > 0))
            mask_row: list[float] | None = None
            if resp_mask_t is not None:
                mask_row = [float(x) for x in _to_list(resp_mask_t[i])]
            elif am is not None and r_len > 0 and len(am) >= r_len:
                mask_row = am[-r_len:]
            if mask_row is not None:
                valid_r_len = int(sum(1 for x in mask_row if x > 0))
            else:
                valid_r_len = r_len

            prompt_str = ""
            resp_str = ""
            if tokenizer is not None:
                try:
                    if p_ids:
                        prompt_str = str(tokenizer.decode(p_ids, skip_special_tokens=True))
                    if r_ids:
                        resp_str = str(tokenizer.decode(r_ids[:valid_r_len] if valid_r_len > 0 else r_ids, skip_special_tokens=True))
                except Exception:
                    logger.debug("Tokenizer decode skipped during verl sample logging", exc_info=True)

            reward_val: float | None = None
            raw_reward_val: float | None = None
            if scores_t is not None:
                sr = _to_list(scores_t[i])
                reward_val = float(sum(sr)) if isinstance(sr, list) else float(sr)
            if raw_scores_t is not None:
                rr = _to_list(raw_scores_t[i])
                raw_reward_val = float(sum(rr)) if isinstance(rr, list) else float(rr)

            adv_vals: list[float] | None = None
            if adv_t is not None:
                ar = [float(x) for x in _to_list(adv_t[i])]
                if mask_row is not None and len(mask_row) == len(ar):
                    adv_vals = [a for a, m in zip(ar, mask_row) if m > 0]
                else:
                    adv_vals = ar

            max_resp = int(_cfg_get(config, "actor_rollout_ref.rollout.response_length", 0) or 0)
            truncated = bool(max_resp > 0 and valid_r_len >= max_resp)

            rows.append(
                {
                    "sample_id": sid,
                    "group_id": gid,
                    "prompt": prompt_str,
                    "response": resp_str,
                    "prompt_tokens": p_len,
                    "response_tokens": valid_r_len,
                    "reward": reward_val,
                    "raw_reward": raw_reward_val,
                    "advantages": adv_vals,
                    "truncated": truncated,
                    "tokens": [int(x) for x in p_ids] + [int(x) for x in r_ids[:valid_r_len]],
                    "loss_mask": [int(1 if x > 0 else 0) for x in mask_row] if mask_row is not None else None,
                    "rollout_log_probs": to_float_list(rollout_lp_t[i]) if rollout_lp_t is not None and i < len(rollout_lp_t) else None,
                }
            )

        if not rows:
            return
        if _ACTOR is not None:
            _ACTOR.log_samples.remote(rows, int(step))
        elif _ADAPTER is not None:
            _ADAPTER.log_samples(rows, step=int(step))

        # Automatic Log-Prob Parity & MoE R3 Routing Replay extraction from verl batch
        r3_enabled = bool(_cfg_get(config, "actor_rollout_ref.rollout.enable_rollout_routing_replay", False)) or routed_experts_t is not None
        r3_mode = str(_cfg_get(config, "actor_rollout_ref.model.router_replay.mode", "") or ("R3" if r3_enabled else "none"))
        r3_info = (
            summarize_routed_experts(routed_experts_t, mode=r3_mode)
            if routed_experts_t is not None
            else ({"r3_enabled": True, "r3_mode": r3_mode} if r3_enabled else None)
        )
        parity_payload = compute_parity_payload(
            step=int(step),
            rollout_id=int(step),
            rollout_log_probs=rollout_lp_t,
            actor_log_probs=old_lp_t,
            loss_masks=resp_mask_t,
            sample_ids=[r["sample_id"] for r in rows],
            group_ids=[r["group_id"] for r in rows],
            r3_summary=r3_info,
        )
        if parity_payload is not None:
            if _ACTOR is not None:
                _ACTOR.log_parity.remote(parity_payload)
            elif _ADAPTER is not None:
                _ADAPTER.log_parity(parity_payload)

        # Automatic Data Buffer / batch filter & truncation summary
        n_trunc = sum(1 for r in rows if r.get("truncated"))
        reject_mask = tbatch.get("rollout_is_mask") if hasattr(tbatch, "get") else None
        n_rejected = 0
        if reject_mask is not None:
            try:
                flat_m = to_float_list(reject_mask)
                n_rejected = sum(1 for x in flat_m if x <= 0)
            except (TypeError, ValueError):
                pass
        drop_reasons: dict[str, int] = {}
        if n_trunc > 0:
            drop_reasons["truncated"] = n_trunc
        if n_rejected > 0:
            drop_reasons["rollout_is_rejected"] = n_rejected
        kept_n = max(0, n_total - n_rejected)
        buf_payload = {
            "ts": time.time(),
            "trainer_step": int(step),
            "rollout_id": int(step),
            "stage": "train_batch",
            "total_generated": int(n_total),
            "kept": kept_n,
            "dropped": n_rejected,
            "aborted": 0,
            "drop_reasons": drop_reasons,
            "keep_rate": round(kept_n / max(1, n_total), 4),
        }
        if _ACTOR is not None:
            _ACTOR.log_buffer_event.remote(buf_payload)
        elif _ADAPTER is not None:
            _ADAPTER.log_buffer_event(buf_payload)
    except Exception:
        logger.debug("Venus Insight (verl) log_batch failed", exc_info=True)


def log_agent_step(**kwargs: Any) -> None:
    if not _ENABLED:
        return
    try:
        if _ACTOR is not None:
            _ACTOR.log_agent_step.remote(kwargs)
        elif _ADAPTER is not None:
            _ADAPTER.log_agent_step(**kwargs)
    except Exception:
        logger.debug("Venus Insight (verl) log_agent_step failed", exc_info=True)


def _extract_tool_pre_fields(tool_name: Any, tool_args: Any, agent_data: Any) -> dict[str, Any]:
    name_str = str(tool_name or "")
    turn_idx = 0
    req_id = None
    sample_id: int | None = None
    step_kind = "tool"
    args_str = ""
    try:
        raw_turns = getattr(agent_data, "assistant_turns", None)
        if raw_turns is not None and not isinstance(raw_turns, bool):
            turn_idx = int(raw_turns)
        else:
            rewards = getattr(agent_data, "tool_rewards", None)
            turn_idx = _safe_len(rewards) or 0
        req_id = getattr(agent_data, "request_id", None)
        extra_f = getattr(agent_data, "extra_fields", None)
        sid_raw = extra_f.get("sample_index") if isinstance(extra_f, dict) else None
        if isinstance(sid_raw, int) and not isinstance(sid_raw, bool):
            sample_id = int(sid_raw)
        lowered = name_str.lower()
        if any(k in lowered for k in ("sandbox", "code", "python", "bash", "exec", "shell")):
            step_kind = "sandbox"
        try:
            args_str = json.dumps(tool_args, ensure_ascii=False) if not isinstance(tool_args, str) else tool_args
        except (TypeError, ValueError):
            args_str = str(tool_args)
    except Exception:
        logger.debug("Venus Insight (verl) tool pre-call extraction failed", exc_info=True)
    return {
        "tool_name": name_str,
        "step_kind": step_kind,
        "sample_id": sample_id,
        "turn_index": turn_idx,
        "arguments": args_str[:4096],
        "request_id": str(req_id) if req_id is not None else None,
    }


def _extract_tool_post_fields(result: Any) -> tuple[str, str, str, float | None]:
    status = "ok"
    err = ""
    out_str = ""
    step_reward: float | None = None
    try:
        if isinstance(result, tuple) and len(result) >= 2:
            resp_obj, rew = result[0], result[1]
            out_str = str(getattr(resp_obj, "text", resp_obj) or "")
            if isinstance(rew, (int, float)) and not isinstance(rew, bool):
                step_reward = float(rew)
            if out_str.startswith("Error executing tool"):
                status = "timeout" if "timeout" in out_str.lower() else "error"
                err = out_str[:512]
    except Exception:
        logger.debug("Venus Insight (verl) tool post-call extraction failed", exc_info=True)
    return status, err, out_str, step_reward


async def traced_tool_call(
    config: Any,
    tool_name: Any,
    tool_args: Any,
    agent_data: Any,
    call_fn: Callable[[], Awaitable[Any]],
) -> Any:
    """Wrap verl ToolAgentLoop._call_tool to record turn/tool/sandbox latency, args, output, reward, and errors."""
    if not _try_enable_worker(config):
        return await call_fn()
    t0 = time.time()
    pre = _extract_tool_pre_fields(tool_name, tool_args, agent_data)
    status = "ok"
    err = ""
    out_str = ""
    step_reward: float | None = None
    try:
        result = await call_fn()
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
        status, err, out_str, step_reward = _extract_tool_post_fields(result)
        return result
    finally:
        try:
            t1 = time.time()
            log_agent_step(
                tool_name=pre["tool_name"],
                step_kind=pre["step_kind"],
                status=status,
                sample_id=pre["sample_id"],
                turn_index=pre["turn_index"],
                t0=t0,
                t1=t1,
                duration_ms=(t1 - t0) * 1000.0,
                arguments=pre["arguments"],
                output=out_str[:4096],
                error=err[:1024],
                step_reward=step_reward,
                request_id=pre["request_id"],
            )
        except Exception:
            logger.debug("Venus Insight (verl) tool step emit failed", exc_info=True)


async def traced_reward_call(
    config: Any,
    reward_router_address: str | None,
    data: Any,
    call_fn: Callable[[], Awaitable[Any]],
) -> Any:
    """Wrap verl RewardLoopWorker.compute_score to emit paired reward_start / reward_end spans on Timeline."""
    if not _try_enable_worker(config):
        return await call_fn()
    op_id = uuid.uuid4().hex[:16]
    url = "verl://reward_loop"
    t0 = time.time()
    try:
        url = _normalize_url(reward_router_address) if reward_router_address else "verl://reward_loop"
        log_trace("reward_start", ts=t0, operation_id=op_id, server_url=url)
    except Exception:
        logger.debug("Venus Insight (verl) reward_start trace failed", exc_info=True)
    err = ""
    try:
        return await call_fn()
    except asyncio.CancelledError:
        err = "cancelled"
        raise
    except BaseException as exc:
        err = f"error={exc}"
        raise
    finally:
        try:
            t1 = time.time()
            log_trace("reward_end", ts=t1, operation_id=op_id, server_url=url, e2e_latency=t1 - t0, detail=err)
        except Exception:
            logger.debug("Venus Insight (verl) reward_end trace failed", exc_info=True)
