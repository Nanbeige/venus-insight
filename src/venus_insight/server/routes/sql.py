"""Self-describing run schema and direct multi-run DuckDB SQL endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from venus_insight.query.sql import execute_readonly_sql, query_run_schema
from venus_insight.server.routes.common import (
    SqlQueryRequest,
    get_registry,
    guarded,
    json_response,
    resolve_run,
)
from venus_insight.storage.catalog import RunHandle, RunRegistry

router = APIRouter()


@router.get("/runs/{run_id}/schema")
def get_run_schema(run: RunHandle = Depends(resolve_run)):
    return json_response(guarded(lambda: query_run_schema(run)), no_store=True)


@router.post("/sql")
def post_sql(req: SqlQueryRequest, registry: RunRegistry = Depends(get_registry)):
    def _run():
        try:
            return execute_readonly_sql(
                registry,
                sql=req.sql,
                run_ids=req.run_ids,
                limit=req.limit,
                timeout_s=req.timeout_s,
            )
        except TimeoutError as exc:
            raise HTTPException(status_code=408, detail=str(exc)) from exc

    return json_response(guarded(_run), no_store=True)
