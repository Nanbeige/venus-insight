"""Fleet, diagnostics, compute analytics, custom probes, and structured log endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from venus_insight.query.compute import query_compute_analytics
from venus_insight.query.diagnostics import query_diagnostics
from venus_insight.query.fleet import query_fleet
from venus_insight.query.logs import query_log_facets, query_logs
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


@router.get("/runs/{run_id}/probes")
def get_run_probes(
    run: RunHandle = Depends(resolve_run),
    name: str | None = None,
    step: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    sample_id: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    limit: int = Query(1000, ge=1, le=5000),
):
    items = guarded(
        lambda: RunReader(run.catalog).read_probes(
            name=name,
            step=step,
            sample_id=sample_id,
            limit=limit,
        )
    )
    return json_response({"run_id": run.run_id, "count": len(items), "items": items}, no_store=True)


@router.get("/runs/{run_id}/diagnostics")
def get_run_diagnostics(
    run: RunHandle = Depends(resolve_run),
    limit: int = Query(1000, ge=1, le=5000),
):
    return json_response(guarded(lambda: query_diagnostics(run, limit=limit)), no_store=True)


@router.get("/runs/{run_id}/compute")
def get_run_compute(
    run: RunHandle = Depends(resolve_run),
    z_threshold: float = Query(3.5, ge=1.5, le=10.0, allow_inf_nan=False),
):
    return json_response(
        guarded(lambda: query_compute_analytics(run, z_threshold=z_threshold)),
        no_store=True,
    )


@router.get("/runs/{run_id}/fleet")
def get_fleet(run: RunHandle = Depends(resolve_run)):
    return json_response(query_fleet(run), no_store=True)


@router.get("/runs/{run_id}/logs")
def get_run_logs(
    run: RunHandle = Depends(resolve_run),
    level: str | None = None,
    component: str | None = None,
    node: str | None = None,
    rank: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    step: int | None = Query(None, ge=INT64_MIN, le=INT64_MAX),
    q: str | None = None,
    since_ts: float | None = Query(None, allow_inf_nan=False),
    until_ts: float | None = Query(None, allow_inf_nan=False),
    order: str = Query("desc", pattern="^(asc|desc)$"),
    limit: int = Query(200, ge=1, le=2000),
    offset: int = Query(0, ge=0, le=INT64_MAX),
):
    return json_response(
        guarded(
            lambda: query_logs(
                run,
                level=level,
                component=component,
                node=node,
                rank=rank,
                step=step,
                search=q,
                since_ts=since_ts,
                until_ts=until_ts,
                order=order,
                limit=limit,
                offset=offset,
            )
        ),
        no_store=True,
    )


@router.get("/runs/{run_id}/logs/facets")
def get_run_log_facets(run: RunHandle = Depends(resolve_run)):
    return json_response(guarded(lambda: query_log_facets(run)), no_store=True)
