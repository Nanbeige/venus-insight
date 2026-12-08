"""Structured training & system log queries with facet counts."""

from __future__ import annotations

from typing import Any

from venus_insight.storage.catalog import RunHandle
from venus_insight.storage.reader import RunReader


def query_logs(
    run: RunHandle,
    *,
    level: str | None = None,
    component: str | None = None,
    node: str | None = None,
    rank: int | None = None,
    step: int | None = None,
    search: str | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
    order: str = "desc",
    limit: int = 200,
    offset: int = 0,
) -> dict[str, Any]:
    reader = RunReader(run.catalog)
    total, items = reader.read_logs(
        level=level,
        component=component,
        node=node,
        rank=rank,
        step=step,
        search=search,
        since_ts=since_ts,
        until_ts=until_ts,
        order=order,
        limit=limit,
        offset=offset,
    )
    return {
        "run_id": run.run_id,
        "total": total,
        "limit": int(limit),
        "offset": int(offset),
        "order": "asc" if str(order).lower() == "asc" else "desc",
        "items": items,
    }


def query_log_facets(run: RunHandle) -> dict[str, Any]:
    reader = RunReader(run.catalog)
    facets = reader.read_log_facets()
    return {
        "run_id": run.run_id,
        **facets,
    }
