"""Single-run and cross-run scalar metric catalog and series endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from venus_insight.query.metrics import (
    compare_metrics,
    metric_catalog,
    metric_catalog_multi,
    metric_series,
    metric_step_series,
)
from venus_insight.server.routes.common import (
    CompareMetricsRequest,
    MultiCatalogRequest,
    get_registry,
    guarded,
    json_response,
    resolve_run,
    resolve_run_handle,
)
from venus_insight.storage.catalog import RunHandle, RunRegistry

router = APIRouter()


@router.get("/runs/{run_id}/metrics/catalog")
def get_metric_catalog(run: RunHandle = Depends(resolve_run)):
    return json_response(metric_catalog(run), no_store=True)


@router.get("/runs/{run_id}/metrics/series")
def get_metric_series(
    run: RunHandle = Depends(resolve_run),
    names: str = Query(..., description="Comma-separated metric names"),
    max_points: int = Query(800, ge=10, le=5000),
    smooth: float = Query(0.0, ge=0.0, le=0.99, allow_inf_nan=False),
):
    metric_names = [n.strip() for n in names.split(",") if n.strip()]
    return json_response(metric_series(run, metric_names, max_points=max_points, smooth=smooth), no_store=True)


@router.get("/runs/{run_id}/metrics/step")
def get_metric_step(
    run: RunHandle = Depends(resolve_run),
    metric_names: list[str] = Query(default=[]),
    metric: str | None = Query(default=None),
    max_points: int = Query(2000, ge=10, le=10000),
):
    names = list(metric_names)
    if metric:
        names.append(metric)
    return json_response(metric_step_series(run, names, max_points=max_points), no_store=True)


@router.post("/metrics/catalog")
def multi_metric_catalog(body: MultiCatalogRequest, registry: RunRegistry = Depends(get_registry)):
    handles = [resolve_run_handle(registry, rid) for rid in body.run_ids]
    return json_response(guarded(lambda: metric_catalog_multi(handles)))


@router.post("/metrics/compare")
def post_compare_metrics(body: CompareMetricsRequest, registry: RunRegistry = Depends(get_registry)):
    handles = [resolve_run_handle(registry, rid) for rid in body.run_ids]
    return json_response(
        compare_metrics(handles, body.metrics, max_points=body.max_points, smooth=body.smooth),
        no_store=True,
    )
