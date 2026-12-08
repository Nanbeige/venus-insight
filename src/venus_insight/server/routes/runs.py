"""Health, run inventory, metadata patching, launch config, and SSE live-status endpoints."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from venus_insight.query.diagnostics import query_launch_config
from venus_insight.query.runs import summarize_run, summarize_runs
from venus_insight.query.timeline import cache_stats
from venus_insight.server.routes.common import (
    RunMetaPatch,
    get_registry,
    get_ui_state,
    guarded,
    json_response,
    resolve_run,
)
from venus_insight.server.ui_state import UIStateStore
from venus_insight.storage.catalog import RunHandle, RunRegistry

router = APIRouter()


@router.get("/health")
def health(registry: RunRegistry = Depends(get_registry)):
    return json_response({"ok": True, "runs": len(registry.runs), "timeline_cache": cache_stats()}, no_store=True)


@router.get("/runs")
def list_runs(
    registry: RunRegistry = Depends(get_registry),
    state_store: UIStateStore | None = Depends(get_ui_state),
):
    meta_map = state_store.get_all() if state_store else {}
    return json_response({"runs": summarize_runs(registry.runs, meta_map)}, no_store=True)


@router.get("/runs/{run_id}")
def get_run(
    run: RunHandle = Depends(resolve_run),
    state_store: UIStateStore | None = Depends(get_ui_state),
):
    ui = state_store.get(run.run_id) if state_store else {}
    return json_response(summarize_run(run, ui), no_store=True)


@router.patch("/runs/{run_id}/meta")
def patch_run_meta(
    patch: RunMetaPatch,
    run: RunHandle = Depends(resolve_run),
    state_store: UIStateStore | None = Depends(get_ui_state),
):
    if state_store is None:
        raise HTTPException(status_code=400, detail="UI state store not configured")
    updated = state_store.upsert(run.run_id, patch.model_dump(exclude_unset=True))
    return json_response({"run_id": run.run_id, "meta": updated}, no_store=True)


@router.get("/runs/{run_id}/config")
def get_run_config(run: RunHandle = Depends(resolve_run)):
    return json_response(guarded(lambda: query_launch_config(run)), no_store=True)


def _live_snapshot(run: RunHandle, fp: tuple[int, int, int, int, int]) -> dict[str, Any]:
    _, max_ts, total_rows = run.catalog.time_bounds()
    head = run.catalog.live_head()
    meta = run.catalog.read_meta()
    now = time.time()
    raw_status = str(meta.get("status") or "").lower()
    terminal = {"finished", "completed", "failed", "cancelled"}
    live_age_s: float | None = None
    is_live = False
    if head is not None:
        live_age_s = max(0.0, now - head[1] / 1e9)
        is_live = live_age_s < 120.0
    elif max_ts is not None and raw_status not in terminal:
        live_age_s = max(0.0, now - max_ts)
        is_live = live_age_s < (180.0 if raw_status == "running" else 90.0)
    rev = f"{fp[0]}:{fp[1]}:{fp[2]}:{fp[3]}:{fp[4]}:{total_rows}"
    return {
        "run_id": run.run_id,
        "revision": rev,
        "max_ts": max_ts,
        "total_rows": total_rows,
        "has_live_head": head is not None,
        "live_head_ns": head[1] if head else None,
        "is_live": is_live,
        "live_age_s": round(live_age_s, 2) if live_age_s is not None else None,
        "server_ts": round(now, 3),
    }


@router.get("/runs/{run_id}/events/stream")
async def run_live_stream(
    request: Request,
    run: RunHandle = Depends(resolve_run),
    poll_s: float = Query(1.5, ge=0.25, le=10.0, allow_inf_nan=False),
    max_events: int | None = Query(None, ge=1, le=10000),
):
    async def _gen():
        last_fp: tuple[int, int, int, int, int] | None = None
        last_emit = 0.0
        emitted = 0
        try:
            while not await request.is_disconnected():
                fp = run.catalog.live_fingerprint()
                now_mono = time.monotonic()
                if last_fp is None or fp != last_fp:
                    payload = await asyncio.to_thread(_live_snapshot, run, fp)
                    last_fp = fp
                    last_emit = now_mono
                    emitted += 1
                    yield f"event: update\ndata: {json.dumps(payload)}\n\n"
                    if max_events is not None and emitted >= max_events:
                        return
                elif now_mono - last_emit >= 15.0:
                    last_emit = now_mono
                    yield ": keepalive\n\n"
                await asyncio.sleep(poll_s)
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
