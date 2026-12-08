"""Domain FastAPI routers mounted under `/api` by `venus_insight.server.app`."""

from __future__ import annotations

from fastapi import APIRouter

from venus_insight.server.routes import analytics, metrics, rollouts, runs, sql, timeline


def build_api_router() -> APIRouter:
    api = APIRouter(prefix="/api")
    for mod in (runs, metrics, rollouts, analytics, sql, timeline):
        api.include_router(mod.router)
    return api


__all__ = ["build_api_router"]
