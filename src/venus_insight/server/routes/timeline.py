"""Binary and JSON endpoints powering the GPU/engine Canvas2D timeline."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from venus_insight.query.timeline import (
    MAX_BUCKETS,
    MAX_REQUEST_ROWS,
    TimelineView,
    _parse_ids,
)
from venus_insight.server.routes.common import (
    INT64_MAX,
    INT64_MIN,
    binary_response,
    guarded,
    json_response,
    resolve_timeline,
)

router = APIRouter()


@router.get("/runs/{run_id}/timeline/manifest")
def tl_manifest(tl: TimelineView = Depends(resolve_timeline)):
    return json_response(tl.manifest(), no_store=True)


@router.get("/runs/{run_id}/timeline/lanes")
def tl_lanes(
    tl: TimelineView = Depends(resolve_timeline),
    start_ms: float | None = Query(None, allow_inf_nan=False),
    end_ms: float | None = Query(None, allow_inf_nan=False),
    buckets: int | None = Query(None, ge=1, le=MAX_BUCKETS),
    res_ms: float | None = Query(None, gt=0, allow_inf_nan=False),
    ids: str | None = None,
):
    return binary_response(
        guarded(lambda: tl.lanes(start_ms=start_ms, end_ms=end_ms, buckets=buckets, res_ms=res_ms, lanes=_parse_ids(ids)))
    )


@router.get("/runs/{run_id}/timeline/fleet")
def tl_fleet(
    tl: TimelineView = Depends(resolve_timeline),
    start_ms: float | None = Query(None, allow_inf_nan=False),
    end_ms: float | None = Query(None, allow_inf_nan=False),
    buckets: int = Query(1600, ge=1, le=4000),
):
    return binary_response(guarded(lambda: tl.fleet(start_ms=start_ms, end_ms=end_ms, buckets=buckets)))


@router.get("/runs/{run_id}/timeline/fleet-series")
def tl_fleet_series(
    tl: TimelineView = Depends(resolve_timeline),
    start_ms: float | None = Query(None, allow_inf_nan=False),
    end_ms: float | None = Query(None, allow_inf_nan=False),
    buckets: int = Query(1200, ge=1, le=MAX_BUCKETS),
):
    return binary_response(guarded(lambda: tl.fleet_series(start_ms=start_ms, end_ms=end_ms, buckets=buckets)))


@router.get("/runs/{run_id}/timeline/phases")
def tl_phases(
    lane: int = Query(..., ge=INT64_MIN, le=INT64_MAX),
    tl: TimelineView = Depends(resolve_timeline),
    start_ms: float | None = Query(None, allow_inf_nan=False),
    end_ms: float | None = Query(None, allow_inf_nan=False),
    min_ms: float = Query(0.0, allow_inf_nan=False),
):
    return binary_response(guarded(lambda: tl.phases(lane, start_ms=start_ms, end_ms=end_ms, min_ms=min_ms)))


@router.get("/runs/{run_id}/timeline/telemetry")
def tl_telemetry(
    ids: str,
    tl: TimelineView = Depends(resolve_timeline),
    start_ms: float | None = Query(None, allow_inf_nan=False),
    end_ms: float | None = Query(None, allow_inf_nan=False),
    bin_ms: float | None = Query(None, gt=0, allow_inf_nan=False),
    buckets: int | None = Query(None, ge=1, le=MAX_BUCKETS),
):
    return binary_response(
        guarded(lambda: tl.telemetry(_parse_ids(ids), start_ms=start_ms, end_ms=end_ms, bin_ms=bin_ms, buckets=buckets))
    )


@router.get("/runs/{run_id}/timeline/requests")
def tl_requests(
    engine: int = Query(..., ge=INT64_MIN, le=INT64_MAX),
    tl: TimelineView = Depends(resolve_timeline),
    start_ms: float | None = Query(None, allow_inf_nan=False),
    end_ms: float | None = Query(None, allow_inf_nan=False),
    limit: int = Query(MAX_REQUEST_ROWS, ge=1, le=200_000),
):
    return binary_response(guarded(lambda: tl.requests(engine, start_ms=start_ms, end_ms=end_ms, limit=limit)))


@router.get("/runs/{run_id}/timeline/inflight")
def tl_inflight(
    tl: TimelineView = Depends(resolve_timeline),
    start_ms: float | None = Query(None, allow_inf_nan=False),
    end_ms: float | None = Query(None, allow_inf_nan=False),
    bin_ms: float | None = Query(None, gt=0, allow_inf_nan=False),
    buckets: int | None = Query(None, ge=1, le=MAX_BUCKETS),
):
    return binary_response(guarded(lambda: tl.inflight(start_ms=start_ms, end_ms=end_ms, bin_ms=bin_ms, buckets=buckets)))


@router.get("/runs/{run_id}/timeline/request")
def tl_request_detail(
    id: int = Query(..., ge=INT64_MIN, le=INT64_MAX),
    tl: TimelineView = Depends(resolve_timeline),
):
    return json_response(guarded(lambda: tl.request_detail(id)), no_store=True)
