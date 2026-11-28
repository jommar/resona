"""Starlette HTTP and SSE MCP application backed by ResonaEngine and JobStore."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from mcp.server import Server
from mcp.server.sse import SseServerTransport
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from resona import __version__
from resona.config import ResonaConfig
from resona.engine import JobStore, ResonaEngine
from resona.model_manager import ModelManager
from resona.server import create_mcp_server


class _UnsupportedMediaTypeError(Exception):
    pass


class _RejectApiOriginMiddleware:
    """Reject cross-origin browser requests to /api/* to prevent CSRF."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path", "").startswith("/api/"):
            headers = dict(scope.get("headers") or ())
            if b"origin" in headers:
                response = JSONResponse(
                    {"error": "Cross-origin requests are not allowed"},
                    status_code=403,
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def _read_json_object(request: Request, allow_empty: bool = False) -> dict[str, Any]:
    raw = await request.body()
    if not raw.strip():
        if allow_empty:
            return {}
        raise ValueError("Request body must be a JSON object")
    content_type = request.headers.get("content-type", "")
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise _UnsupportedMediaTypeError("Content-Type must be application/json")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON body: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object")
    return data


def _validate_output_paths_within_root(body: dict[str, Any], allowed_root: Path) -> None:
    root = allowed_root.resolve()
    for field in ("out_path", "output_path", "output_dir"):
        val = body.get(field)
        if val is None:
            continue
        if not isinstance(val, str):
            raise ValueError(f"'{field}' must be a string")
        if val and not Path(val).resolve().is_relative_to(root):
            raise ValueError(f"'{field}' must be within the configured output directory")


def create_http_app(
    engine: Optional[ResonaEngine] = None,
    job_store: Optional[JobStore] = None,
    mcp_server: Optional[Server] = None,
) -> Starlette:
    """Create the Starlette app serving MCP SSE plus additive /health and /api/* routes."""
    if engine is None:
        cfg = ResonaConfig.from_env()
        manager = ModelManager(config=cfg)
        engine = ResonaEngine(manager, config=cfg)
    if job_store is None:
        job_store = JobStore(engine, start_cleanup=True)
    if mcp_server is None:
        mcp_server = create_mcp_server(engine=engine, job_store=job_store)

    sse = SseServerTransport("/messages/")

    async def handle_sse(request: Request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await mcp_server.run(
                streams[0],
                streams[1],
                mcp_server.create_initialization_options(),
            )
        return Response()

    async def handle_health(_request: Request):
        return JSONResponse({"status": "ok", "version": __version__})

    async def handle_status(_request: Request):
        return JSONResponse(engine.model_status())

    async def handle_speakers(_request: Request):
        return JSONResponse(engine.get_speakers())

    async def handle_languages(_request: Request):
        return JSONResponse(engine.get_languages())

    async def handle_profiles(request: Request):
        tag = request.query_params.get("tag")
        language = request.query_params.get("language")
        return JSONResponse(engine.get_profiles(tag=tag, language=language))

    async def handle_preload(request: Request):
        try:
            body = await _read_json_object(request, allow_empty=True)
            result = job_store.submit_preload(body.get("mode", "custom_voice"))
            return JSONResponse(result)
        except _UnsupportedMediaTypeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=415)
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_generate(request: Request):
        mode = request.path_params["mode"]
        try:
            body = await _read_json_object(request)
            _validate_output_paths_within_root(body, engine.manager.output_dir)
            result = job_store.submit_generation(mode, body)
            return JSONResponse(result)
        except _UnsupportedMediaTypeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=415)
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_check_jobs(request: Request):
        try:
            body = await _read_json_object(request)
            paths = body.get("paths")
            result = job_store.check_job(
                paths,
                allowed_fallback_dir=engine.manager.output_dir,
            )
            return JSONResponse(result)
        except _UnsupportedMediaTypeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=415)
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    return Starlette(
        routes=[
            Route("/sse", endpoint=handle_sse, methods=["GET"]),
            Mount("/messages/", app=sse.handle_post_message),
            Route("/health", endpoint=handle_health, methods=["GET"]),
            Route("/api/status", endpoint=handle_status, methods=["GET"]),
            Route("/api/speakers", endpoint=handle_speakers, methods=["GET"]),
            Route("/api/languages", endpoint=handle_languages, methods=["GET"]),
            Route("/api/profiles", endpoint=handle_profiles, methods=["GET"]),
            Route("/api/preload", endpoint=handle_preload, methods=["POST"]),
            Route("/api/generate/{mode}", endpoint=handle_generate, methods=["POST"]),
            Route("/api/jobs/check", endpoint=handle_check_jobs, methods=["POST"]),
        ],
        middleware=[Middleware(_RejectApiOriginMiddleware)],
    )
