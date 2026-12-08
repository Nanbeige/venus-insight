"""FastAPI application assembly for Venus Insight.

Wires RFC 3986 Host-header protection, GZip compression, `/api` domain routers
(`venus_insight.server.routes`), and prebuilt static SPA fallback serving.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from venus_insight.query.timeline import prewarm
from venus_insight.server.routes import build_api_router
from venus_insight.server.routes.common import (
    CompareMetricsRequest,
    MultiCatalogRequest,
    RunMetaPatch,
    SqlQueryRequest,
    json_safe,
)
from venus_insight.server.ui_state import UIStateStore
from venus_insight.storage.catalog import RunRegistry

DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]")

_IPV6_HOST_RE = re.compile(r"^\[([0-9a-fA-F:.]+)\](?::([0-9]{1,5}))?$")
_HOST_PORT_RE = re.compile(r"^([a-zA-Z0-9._-]+)(?::([0-9]{1,5}))?$")


def _normalize_allowed_host(pattern: str) -> str:
    p = pattern.strip().lower()
    if p == "*":
        return "*"
    if p.startswith("[") and p.endswith("]"):
        try:
            return f"[{ipaddress.IPv6Address(p[1:-1])}]"
        except ValueError:
            return p
    if ":" in p:
        try:
            return f"[{ipaddress.IPv6Address(p)}]"
        except ValueError:
            return p
    return p


def _parse_host_header(raw_host: str) -> str | None:
    """Parse RFC 3986 Host header into normalized lowercase host (without port), or None if invalid."""
    if not raw_host or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in raw_host):
        return None
    if raw_host.startswith("["):
        m = _IPV6_HOST_RE.match(raw_host)
        if not m:
            return None
        addr, port = m.group(1), m.group(2)
        if port is not None and not (1 <= int(port) <= 65535):
            return None
        try:
            return f"[{ipaddress.IPv6Address(addr)}]"
        except ValueError:
            return None
    m = _HOST_PORT_RE.match(raw_host)
    if not m:
        return None
    host, port = m.group(1), m.group(2)
    if ".." in host or host.startswith(".") or host.endswith("."):
        return None
    if port is not None and not (1 <= int(port) <= 65535):
        return None
    return host.lower()


class _AllowedHostsMiddleware:
    """RFC 3986 Host-header allowlist middleware with full IPv6 bracketed-literal support."""

    def __init__(self, app: Any, allowed_hosts: list[str] | tuple[str, ...]) -> None:
        self.app = app
        self.exact_hosts: set[str] = set()
        wildcards: list[str] = []
        for entry in allowed_hosts:
            norm = _normalize_allowed_host(entry)
            if norm.startswith("*.") and len(norm) > 2:
                wildcards.append(norm[1:])
            elif norm:
                self.exact_hosts.add(norm)
        self.wildcard_suffixes: tuple[str, ...] = tuple(wildcards)

    def _is_allowed(self, host: str) -> bool:
        if host in self.exact_hosts:
            return True
        return any(host.endswith(suffix) and len(host) > len(suffix) for suffix in self.wildcard_suffixes)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        host_vals = [v.decode("latin1") for k, v in scope.get("headers", ()) if k == b"host"]
        parsed = _parse_host_header(host_vals[0]) if len(host_vals) == 1 else None
        if parsed is None or not self._is_allowed(parsed):
            if scope.get("type") == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                resp = PlainTextResponse("Invalid host header", status_code=400)
                await resp(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _mount_static_spa(app: FastAPI, assets_dir: Path) -> None:
    if not (assets_dir.exists() and (assets_dir / "index.html").exists()):
        return
    assets_sub = assets_dir / "assets"
    if assets_sub.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_sub)), name="assets")
    static_root = assets_dir.resolve()

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if (
            full_path.startswith("api/")
            or full_path.startswith("/")
            or "//" in full_path
            or "\\" in full_path
            or "\x00" in full_path
        ):
            raise HTTPException(status_code=404, detail="Not found")
        if any(len(seg.encode("utf-8")) > 255 for seg in full_path.split("/")):
            raise HTTPException(status_code=404, detail="Not found")
        try:
            candidate = (static_root / full_path).resolve()
            is_static_file = bool(full_path) and candidate.is_relative_to(static_root) and candidate.is_file()
        except OSError:
            raise HTTPException(status_code=404, detail="Not found") from None
        if is_static_file:
            return FileResponse(str(candidate))
        last_seg = full_path.rstrip("/").rsplit("/", 1)[-1] if full_path else ""
        if "." in last_seg:
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(str(static_root / "index.html"), headers={"Cache-Control": "no-cache"})


def create_app(
    registry: RunRegistry,
    *,
    ui_state: UIStateStore | None = None,
    static_dir: Path | None = None,
    prewarm_timeline: bool = True,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Venus Insight",
        version=__import__("venus_insight").__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.state.registry = registry
    app.state.ui_state = ui_state

    raw_hosts = [h.strip() for h in (DEFAULT_ALLOWED_HOSTS if allowed_hosts is None else allowed_hosts) if h and h.strip()]
    hosts = raw_hosts or list(DEFAULT_ALLOWED_HOSTS)
    if "*" not in hosts:
        app.add_middleware(_AllowedHostsMiddleware, allowed_hosts=hosts)
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": json_safe(jsonable_encoder(exc.errors()))})

    @app.middleware("http")
    async def api_no_store(request: Request, call_next):
        raw_path = (request.scope.get("raw_path") or b"").decode("latin1").lower()
        if "\x00" in request.url.path or "%00" in raw_path:
            return JSONResponse(status_code=400, content={"detail": "Invalid null byte in request path"})
        response = await call_next(request)
        if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(build_api_router())
    assets_dir = static_dir or (Path(__file__).resolve().parent / "static")
    _mount_static_spa(app, assets_dir)

    if prewarm_timeline:
        prewarm(registry)
    return app


__all__ = [
    "CompareMetricsRequest",
    "DEFAULT_ALLOWED_HOSTS",
    "MultiCatalogRequest",
    "RunMetaPatch",
    "SqlQueryRequest",
    "create_app",
]
