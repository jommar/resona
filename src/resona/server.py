"""Thin MCP server adapter over ResonaEngine and JobStore."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool

from resona.config import ResonaConfig
from resona.engine import JobStore, ResonaEngine
from resona.model_manager import ModelManager

logger = logging.getLogger("resona")

_default_app: Optional[Server] = None


def _json_result(payload: Any) -> list[TextContent]:
    return [TextContent(type="text", text=json.dumps(payload, indent=2))]


def _error_result(message: str) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps({"error": message}))],
        isError=True,
    )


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
            "description": "Optional exact output file path (single utterance or concatenated output).",
        },
        "format": {
            "type": "string",
            "description": "Output audio format: wav, flac, ogg, mp3, or opus (default: inferred from output_path or wav).",
        },
        "normalize": {
            "type": "boolean",
            "description": "Whether to peak-normalize output audio (defaults to server config).",
        },
        "trim_silence": {
            "type": "boolean",
            "description": "Whether to trim leading and trailing silence (defaults to server config).",
        },
        "seed": {
            "type": "integer",
            "description": "Optional RNG seed for reproducible synthesis.",
        },
        "temperature": {
            "type": "number",
            "description": "Sampling temperature >= 0 (0 enables deterministic greedy decoding).",
        },
        "top_p": {
            "type": "number",
            "description": "Nucleus sampling probability in (0, 1].",
        },
        "top_k": {
            "type": "integer",
            "description": "Top-k sampling cutoff >= 0.",
        },
        "repetition_penalty": {
            "type": "number",
            "description": "Repetition penalty > 0.",
        },
        "max_new_tokens": {
            "type": "integer",
            "description": "Maximum number of new tokens to generate (>= 1).",
        },
        "chunk": {
            "type": "boolean",
            "description": "Split long text on paragraph/sentence boundaries before synthesis.",
        },
        "max_chars": {
            "type": "integer",
            "description": "Maximum characters per chunk when chunk=true (>= 20, default: 400).",
        },
        "concatenate": {
            "type": "boolean",
            "description": "Join generated clips into a single file (defaults to true when chunk=true).",
        },
        "pause_ms": {
            "type": "integer",
            "description": "Silence gap in milliseconds between concatenated clips (>= 0, default: 250).",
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
                description="Clone a voice from a reference audio file or reuse a saved voice prompt.",
                inputSchema=_generation_schema(
                    {
                        "voice": {
                            "type": "string",
                            "description": "Saved voice name to reuse (mutually exclusive with ref_audio).",
                        },
                        "ref_audio": {
                            "type": "string",
                            "description": "Path or URL to reference audio file (WAV, MP3, etc.). Mutually exclusive with voice.",
                        },
                        "ref_text": {
                            "type": "string",
                            "description": "Exact transcription of what is spoken in the reference audio (required unless x_vector_only_mode=true or voice is set).",
                        },
                        "x_vector_only_mode": {
                            "type": "boolean",
                            "description": "Use speaker embedding only without requiring ref_text (default: false).",
                        },
                    },
                    ["text", "language"],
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
            Tool(
                name="unload",
                description="Unload the currently loaded model from GPU/CPU memory when idle.",
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="save_voice",
                description="Save a reusable voice clone prompt from reference audio or from a natural-language voice description (design-then-clone).",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Unique voice name matching [a-zA-Z0-9][a-zA-Z0-9._-]{0,63}.",
                        },
                        "ref_audio": {
                            "type": "string",
                            "description": "Path or URL to reference audio (mutually exclusive with instruct).",
                        },
                        "ref_text": {
                            "type": "string",
                            "description": "Transcript of reference audio (required with ref_audio unless x_vector_only_mode=true).",
                        },
                        "x_vector_only_mode": {
                            "type": "boolean",
                            "description": "Extract speaker embedding only without requiring ref_text (default: false).",
                        },
                        "instruct": {
                            "type": "string",
                            "description": "Natural-language voice description for design-then-clone (mutually exclusive with ref_audio).",
                        },
                        "sample_text": {
                            "type": "string",
                            "description": "Optional sample text spoken when creating a design-then-clone reference clip.",
                        },
                        "language": {
                            "type": "string",
                            "description": "Language for design-then-clone or metadata (default: English).",
                        },
                    },
                    "required": ["name"],
                },
            ),
            Tool(
                name="list_voices",
                description="List all saved reusable voice clone prompts and their metadata.",
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="delete_voice",
                description="Delete a saved voice clone prompt by name.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Saved voice name to delete.",
                        }
                    },
                    "required": ["name"],
                },
            ),
            Tool(
                name="inspect_audio",
                description="Inspect an audio file's properties and any embedded Resona recreation metadata.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the audio file to inspect.",
                        }
                    },
                    "required": ["path"],
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        args = arguments or {}
        try:
            if name == "list_speakers":
                return _json_result(engine.get_speakers())

            if name == "list_languages":
                return _json_result(engine.get_languages())

            if name == "list_profiles":
                profiles = engine.get_profiles(
                    tag=args.get("tag"),
                    language=args.get("language"),
                )
                return _json_result(profiles)

            if name == "check_job":
                results = job_store.check_job(args["paths"])
                return _json_result(results)

            if name == "model_status":
                return _json_result(engine.model_status())

            if name == "preload":
                result = job_store.submit_preload(args.get("mode", "custom_voice"))
                return _json_result(result)

            if name == "unload":
                return _json_result(job_store.unload())

            if name == "save_voice":
                result = await asyncio.to_thread(
                    engine.save_voice,
                    args["name"],
                    ref_audio=args.get("ref_audio"),
                    ref_text=args.get("ref_text"),
                    x_vector_only_mode=args.get("x_vector_only_mode", False),
                    instruct=args.get("instruct"),
                    sample_text=args.get("sample_text"),
                    language=args.get("language", "English"),
                )
                return _json_result(result)

            if name == "list_voices":
                return _json_result(engine.list_voices())

            if name == "delete_voice":
                return _json_result(engine.delete_voice(args["name"]))

            if name == "inspect_audio":
                return _json_result(engine.inspect_audio(args["path"]))

            if name in ("custom_voice", "voice_design", "voice_clone"):
                result = job_store.submit_generation(name, args)
                return _json_result(result)

            return _error_result(f"Unknown tool: {name}")

        except Exception as exc:
            logger.exception("Error in tool %s", name)
            return _error_result(str(exc))

    return server


def __getattr__(name: str):
    """Lazily expose module-level `app` for legacy callers without import-time side effects."""
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_mcp_server()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
