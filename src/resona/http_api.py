"""Starlette HTTP and SSE MCP application backed by ResonaEngine and JobStore."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from pathlib import Path
from typing import Any, Optional

from mcp.server import Server
from mcp.server.sse import SseServerTransport
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route

from resona import __version__
from resona.audio import AUDIO_CONTENT_TYPES
from resona.config import ResonaConfig
from resona.engine import JobStore, ResonaEngine
from resona.model_manager import ModelManager
from resona.server import create_mcp_server
from resona.voices import VOICE_NAME_RE


class _UnsupportedMediaTypeError(Exception):
    pass


class _PathEscapeError(Exception):
    pass


class _RejectApiOriginMiddleware:
    """Reject cross-origin browser requests to /api/* and /v1/* to prevent CSRF."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] == "http" and (path.startswith("/api/") or path.startswith("/v1/")):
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


def _resolve_scoped_output_file(raw_path: str, output_dir: Path) -> Path:
    if not raw_path or not raw_path.strip() or "\x00" in raw_path:
        raise ValueError("Invalid file path")
    rel = Path(raw_path)
    if raw_path.startswith("/") or rel.is_absolute():
        raise ValueError("Absolute file paths are not allowed")
    if ".." in rel.parts:
        raise _PathEscapeError("Path traversal is not allowed")

    root = output_dir.resolve()
    resolved = (root / rel).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise _PathEscapeError("Requested path is outside the output directory")
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError("File not found")
    return resolved


def _as_single_list(value: Any) -> Any:
    if isinstance(value, str):
        return [value]
    return value


def _resolve_speech_request(
    engine: ResonaEngine,
    body: dict[str, Any],
) -> tuple[str, dict[str, Any], str]:
    text_input = body.get("input")
    if not isinstance(text_input, str) or not text_input.strip():
        raise ValueError("'input' must be a non-empty string")

    response_format = body.get("response_format")
    if response_format is None:
        response_format = "mp3"
    elif not isinstance(response_format, str):
        raise ValueError("'response_format' must be a string")

    voice = body.get("voice")
    if voice is None:
        voice = "Ryan"
    elif not isinstance(voice, str) or not voice.strip():
        raise ValueError("'voice' must be a non-empty string")

    raw_language = body.get("language")
    raw_instruct = body.get("instruct")
    gen_args: dict[str, Any] = {"text": [text_input]}

    if VOICE_NAME_RE.fullmatch(voice) and engine.voice_store.exists(voice):
        mode = "voice_clone"
        gen_args["voice"] = voice
        gen_args["language"] = (
            _as_single_list(raw_language) if raw_language is not None else ["English"]
        )
    elif voice in engine.get_profiles():
        mode = "custom_voice"
        gen_args["profile"] = voice
        if raw_language is not None:
            gen_args["language"] = _as_single_list(raw_language)
        if raw_instruct is not None:
            gen_args["instruct"] = _as_single_list(raw_instruct)
    elif voice in engine.get_speakers():
        mode = "custom_voice"
        gen_args["speaker"] = [voice]
        gen_args["language"] = (
            _as_single_list(raw_language) if raw_language is not None else ["English"]
        )
        if raw_instruct is not None:
            gen_args["instruct"] = _as_single_list(raw_instruct)
    else:
        raise ValueError(
            f"Unknown voice '{voice}'. Expected a saved voice, profile, or built-in speaker."
        )

    for key in (
        "seed",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "max_new_tokens",
        "normalize",
        "trim_silence",
        "chunk",
        "max_chars",
        "pause_ms",
    ):
        if key in body and body[key] is not None:
            gen_args[key] = body[key]

    return mode, gen_args, response_format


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

    async def handle_unload(_request: Request):
        result = engine.unload()
        status_code = 409 if result.get("status") == "busy" else 200
        return JSONResponse(result, status_code=status_code)

    async def handle_list_voices(_request: Request):
        return JSONResponse(engine.list_voices())

    async def handle_save_voice(request: Request):
        try:
            body = await _read_json_object(request)
            result = await asyncio.to_thread(
                engine.save_voice,
                body.get("name"),
                ref_audio=body.get("ref_audio"),
                ref_text=body.get("ref_text"),
                x_vector_only_mode=(
                    False
                    if body.get("x_vector_only_mode") is None
                    else body.get("x_vector_only_mode")
                ),
                instruct=body.get("instruct"),
                sample_text=body.get("sample_text"),
                language="English" if body.get("language") is None else body.get("language"),
            )
            return JSONResponse(result, status_code=201)
        except _UnsupportedMediaTypeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=415)
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_delete_voice(request: Request):
        name = request.path_params["name"]
        try:
            result = engine.delete_voice(name)
            return JSONResponse(result)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def handle_get_file(request: Request):
        raw_path = request.path_params.get("file_path", "")
        try:
            resolved = _resolve_scoped_output_file(raw_path, engine.manager.output_dir)
        except _PathEscapeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

        ext = resolved.suffix.lstrip(".").lower()
        media_type = (
            AUDIO_CONTENT_TYPES.get(ext)
            or mimetypes.guess_type(str(resolved))[0]
            or "application/octet-stream"
        )
        return FileResponse(resolved, media_type=media_type)

    async def handle_openai_speech(request: Request):
        try:
            body = await _read_json_object(request)
            mode, gen_args, response_format = _resolve_speech_request(engine, body)
            result = await asyncio.to_thread(
                engine.synthesize_in_memory,
                mode,
                gen_args,
                response_format=response_format,
            )
            return Response(
                content=result["audio"],
                media_type=result["content_type"],
                headers={
                    "X-Resona-Sample-Rate": str(result["sample_rate"]),
                    "X-Resona-Duration-Seconds": str(result["duration_seconds"]),
                    "X-Resona-Format": str(result["format"]),
                },
            )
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
            Route("/api/unload", endpoint=handle_unload, methods=["POST"]),
            Route("/api/voices", endpoint=handle_list_voices, methods=["GET"]),
            Route("/api/voices", endpoint=handle_save_voice, methods=["POST"]),
            Route("/api/voices/{name}", endpoint=handle_delete_voice, methods=["DELETE"]),
            Route("/api/files/{file_path:path}", endpoint=handle_get_file, methods=["GET"]),
            Route("/api/generate/{mode}", endpoint=handle_generate, methods=["POST"]),
            Route("/api/jobs/check", endpoint=handle_check_jobs, methods=["POST"]),
            Route("/v1/audio/speech", endpoint=handle_openai_speech, methods=["POST"]),
        ],
        middleware=[Middleware(_RejectApiOriginMiddleware)],
    )
