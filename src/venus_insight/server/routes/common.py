"""Shared FastAPI dependencies, Pydantic request schemas, and JSON/binary response helpers."""

from __future__ import annotations

import math
from typing import Any

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

from venus_insight.query.timeline import TimelineView, timeline_for
from venus_insight.schema.errors import InvalidRunIdError, UnknownRunIdError
from venus_insight.server.ui_state import UIStateStore
from venus_insight.storage.catalog import RunHandle, RunRegistry

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


def json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def json_response(payload: Any, *, no_store: bool = False) -> JSONResponse:
    headers = {"Cache-Control": "no-store"} if no_store else {}
    return JSONResponse(json_safe(payload), headers=headers)


def binary_response(payload: bytes) -> Response:
    return Response(payload, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


def guarded(fn):
    """Translate domain lookup/validation errors into clean HTTP 404/400 responses."""
    try:
        return fn()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def get_registry(request: Request) -> RunRegistry:
    return request.app.state.registry


def get_ui_state(request: Request) -> UIStateStore | None:
    return request.app.state.ui_state


def resolve_run_handle(registry: RunRegistry, run_id: str) -> RunHandle:
    try:
        return registry.resolve(run_id)
    except InvalidRunIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnknownRunIdError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def resolve_run(run_id: str, registry: RunRegistry = Depends(get_registry)) -> RunHandle:
    return resolve_run_handle(registry, run_id)


def resolve_timeline(run: RunHandle = Depends(resolve_run)) -> TimelineView:
    return timeline_for(run)


def _reject_bool_numeric(v: Any) -> Any:
    if isinstance(v, bool):
        raise ValueError("boolean values are not allowed for numeric fields")
    return v


class SqlQueryRequest(BaseModel):
    sql: str
    run_ids: list[str] | None = None
    limit: int | None = Field(default=1000, ge=1, le=INT64_MAX - 1)
    timeout_s: float | None = Field(default=30.0, gt=0.0, le=300.0, allow_inf_nan=False)

    @field_validator("limit", "timeout_s", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool_numeric(v)


class RunMetaPatch(BaseModel):
    display_name: str | None = None
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{3,8}$")
    pinned: bool | None = None
    notes: str | None = None
    tags: list[str] | None = None


class MultiCatalogRequest(BaseModel):
    run_ids: list[str] = Field(..., min_length=1, max_length=24)


class CompareMetricsRequest(BaseModel):
    run_ids: list[str] = Field(..., min_length=1, max_length=24)
    metrics: list[str] = Field(..., min_length=1, max_length=64)
    max_points: int = Field(600, ge=10, le=5000)
    smooth: float = Field(0.0, ge=0.0, le=0.99, allow_inf_nan=False)

    @field_validator("max_points", "smooth", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        return _reject_bool_numeric(v)
