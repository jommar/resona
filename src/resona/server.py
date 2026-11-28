"""Thin MCP server adapter over ResonaEngine and JobStore."""

from __future__ import annotations

import json
import logging
from typing import Optional

from mcp.server import Server
from mcp.types import TextContent, Tool

from resona.config import ResonaConfig
from resona.engine import JobStore, ResonaEngine
from resona.model_manager import ModelManager

logger = logging.getLogger("resona")

_default_app: Optional[Server] = None


def _generation_schema(
    extra_props: dict,
    required_fields: list[str],
) -> dict:
    base = {
        "text": {
            "type": "array",
            "items": {"type": "string"},
            "description": "One or more text strings to synthesize",
        },
        "language": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Language per text string. Use 'Auto' for auto-detection.",
        },
        "output_dir": {
            "type": "string",
            "description": "Optional directory to write audio files to. Defaults to RESONA_OUTPUT_DIR or ./output.",
        },
        "output_path": {
            "type": "string",
            "description": "Optional exact WAV output file path (single utterance only).",
        },
    }
    return {
        "type": "object",
        "properties": {**base, **extra_props},
        "required": required_fields,
    }


def create_mcp_server(
    engine: Optional[ResonaEngine] = None,
    job_store: Optional[JobStore] = None,
) -> Server:
    """Create a Resona MCP Server backed by the provided or default engine and job store."""
    if engine is None:
        cfg = ResonaConfig.from_env()
        manager = ModelManager(config=cfg)
        engine = ResonaEngine(manager, config=cfg)
    if job_store is None:
        job_store = JobStore(engine, start_cleanup=True)

    server = Server("resona")

    @server.list_tools()
    async def list_tools():
        return [
            Tool(
                name="custom_voice",
                description=(
                    "Generate speech using a preset voice. Supports 9 speakers across 10 languages "
                    "or a named voice profile. Use list_speakers or list_profiles to see options."
                ),
                inputSchema=_generation_schema(
                    {
                        "speaker": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Speaker name per text. Optional when 'profile' is set.",
                        },
                        "instruct": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional voice instruction per text (e.g. 'Very happy tone', 'Angry and fast')",
                        },
                        "profile": {
                            "type": "string",
                            "description": "Optional named voice profile supplying default speaker, language, and instruct.",
                        },
                    },
                    ["text"],
                ),
            ),
            Tool(
                name="voice_design",
                description="Design a voice from a natural language description. The model creates a synthetic voice matching your description.",
                inputSchema=_generation_schema(
                    {
                        "instruct": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Voice description per text (e.g. 'Deep male narrator, slow and solemn')",
                        },
                    },
                    ["text", "language", "instruct"],
                ),
            ),
            Tool(
                name="voice_clone",
                description="Clone any voice from a 3-second reference audio and synthesize new speech in that voice.",
                inputSchema=_generation_schema(
                    {
                        "ref_audio": {
                            "type": "string",
                            "description": "Path or URL to reference audio file (WAV, MP3, etc.)",
                        },
                        "ref_text": {
                            "type": "string",
                            "description": "Exact transcription of what is spoken in the reference audio",
                        },
                    },
                    ["text", "language", "ref_audio", "ref_text"],
                ),
            ),
            Tool(
                name="list_speakers",
                description="List all available preset speakers with their descriptions, gender, and native language.",
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="list_languages",
                description="List all supported languages for speech generation (including 'Auto' for auto-detection).",
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="list_profiles",
                description="List pre-configured voice profiles for common use cases (narrator, assistant, storyteller, etc.). Each profile bundles a speaker, language, and instruction.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "tag": {
                            "type": "string",
                            "description": "Optional tag filter.",
                        },
                        "language": {
                            "type": "string",
                            "description": "Optional language filter.",
                        },
                    },
                },
            ),
            Tool(
                name="check_job",
                description="Check generation status of one or more audio file paths. Returns which files are ready, pending, or errored.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "File paths returned by custom_voice, voice_design, or voice_clone.",
                        }
                    },
                    "required": ["paths"],
                },
            ),
            Tool(
                name="model_status",
                description="Check whether the model is loaded and ready for generation.",
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="preload",
                description="Preload a voice model into memory. Call this first to avoid timeouts on first generation. Use model_status to check when ready.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "description": "Model mode: custom_voice, voice_design, or voice_clone. Default: custom_voice.",
                        }
                    },
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        args = arguments or {}
        try:
            if name == "list_speakers":
                return [TextContent(type="text", text=json.dumps(engine.get_speakers(), indent=2))]

            if name == "list_languages":
                return [TextContent(type="text", text=json.dumps(engine.get_languages(), indent=2))]

            if name == "list_profiles":
                profiles = engine.get_profiles(
                    tag=args.get("tag"),
                    language=args.get("language"),
                )
                return [TextContent(type="text", text=json.dumps(profiles, indent=2))]

            if name == "check_job":
                results = job_store.check_job(args["paths"])
                return [TextContent(type="text", text=json.dumps(results, indent=2))]

            if name == "model_status":
                return [TextContent(type="text", text=json.dumps(engine.model_status(), indent=2))]

            if name == "preload":
                result = job_store.submit_preload(args.get("mode", "custom_voice"))
                return [TextContent(type="text", text=json.dumps(result, indent=2))]

            if name in ("custom_voice", "voice_design", "voice_clone"):
                result = job_store.submit_generation(name, args)
                return [TextContent(type="text", text=json.dumps(result, indent=2))]

            return [TextContent(type="text", text=f"Unknown tool: {name}")]

        except Exception as exc:
            logger.exception("Error in tool %s", name)
            return [TextContent(type="text", text=f"Error: {exc}")]

    return server


def __getattr__(name: str):
    """Lazily expose module-level `app` for legacy callers without import-time side effects."""
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_mcp_server()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
