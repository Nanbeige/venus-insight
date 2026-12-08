"""Rollout sample inspection, GRPO group views, agent steps, and Slime debug export endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi import Path as FastAPIPath
from fastapi.responses import Response

from venus_insight.query.rollouts import (
    query_rollout_detail,
    query_rollout_groups,
    query_rollouts,
)
from venus_insight.server.routes.common import (
    INT64_MAX,
    INT64_MIN,
    guarded,
    json_response,
    resolve_run,
)
from venus_insight.storage.catalog import RunHandle
from venus_insight.storage.reader import RunReader

router = APIRouter()


@router.get("/runs/{run_id}/rollouts")
def get_rollouts(
    run: RunHandle = Depends(resolve_run),
    step: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    outcome: str | None = None,
    group_id: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    prompt_hash: str | None = None,
    min_reward: float | None = Query(None, allow_inf_nan=False),
    max_reward: float | None = Query(None, allow_inf_nan=False),
    search: str | None = None,
    truncated: bool | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0, le=INT64_MAX),
):
    return json_response(
        query_rollouts(
            run,
            step=step,
            outcome=outcome,
            group_id=group_id,
            prompt_hash=prompt_hash,
            min_reward=min_reward,
            max_reward=max_reward,
            search=search,
            truncated=truncated,
            limit=limit,
            offset=offset,
        ),
        no_store=True,
    )


@router.get("/runs/{run_id}/rollouts/groups")
def get_rollout_groups(
    run: RunHandle = Depends(resolve_run),
    step: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    only_zero_std: bool = False,
    limit: int = Query(50, ge=1, le=200),
):
    return json_response(
        query_rollout_groups(run, step=step, only_zero_std=only_zero_std, limit=limit),
        no_store=True,
    )


@router.get("/runs/{run_id}/rollouts/{sample_id}")
def get_rollout_detail(
    sample_id: int = FastAPIPath(..., ge=INT64_MIN, le=INT64_MAX),
    run: RunHandle = Depends(resolve_run),
):
    detail = query_rollout_detail(run, sample_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    return json_response(detail, no_store=True)


@router.get("/runs/{run_id}/agent-steps")
def get_agent_steps(
    run: RunHandle = Depends(resolve_run),
    sample_id: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    tool_name: str | None = None,
    status: str | None = None,
    limit: int = Query(200, ge=1, le=2000),
):
    steps = RunReader(run.catalog).read_agent_steps(
        sample_id=sample_id, tool_name=tool_name, status=status, limit=limit
    )
    return json_response({"run_id": run.run_id, "count": len(steps), "steps": steps}, no_store=True)


@router.get("/runs/{run_id}/export/slime-debug")
def export_run_slime_debug(
    run: RunHandle = Depends(resolve_run),
    step: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    rollout_id: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    include_discarded: bool = False,
    format: str = Query("pt", pattern="^(pt|json)$"),
):
    from venus_insight.exporters.slime_debug import (
        build_slime_debug_rollout_payload,
        serialize_slime_debug_payload,
    )

    payload = guarded(
        lambda: build_slime_debug_rollout_payload(
            handle=run,
            step=step,
            rollout_id=rollout_id,
            include_discarded=include_discarded,
        )
    )
    try:
        raw_bytes, media_type = serialize_slime_debug_payload(payload, fmt=format)
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    rid = payload.get("rollout_id", 0)
    ext = "json" if format == "json" else "pt"
    filename = f"{run.run_id}_rollout_{rid}.{ext}"
    return Response(
        content=raw_bytes,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
