"""MCP server for Resona — Qwen3-TTS over Model Context Protocol."""

import time
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from mcp.server import Server
from mcp.types import Tool, TextContent
from resona.model_manager import ModelManager, suppress_noise

logger = logging.getLogger("resona")
manager = ModelManager()

app = Server("resona")
_executor = ThreadPoolExecutor(max_workers=2)
_jobs: dict[str, dict] = {}


@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="custom_voice",
            description="Generate speech using a preset voice. Supports 9 speakers across 10 languages. Use list_speakers to see available voices.",
            inputSchema={
                "type": "object",
                "properties": {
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
                    "speaker": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Speaker name per text. Use list_speakers for available options.",
                    },
                    "instruct": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional voice instruction per text (e.g. 'Very happy tone', 'Angry and fast')",
                    },
                },
                "required": ["text", "language", "speaker"],
            },
        ),
        Tool(
            name="voice_design",
            description="Design a voice from a natural language description. The model creates a synthetic voice matching your description.",
            inputSchema={
                "type": "object",
                "properties": {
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
                    "instruct": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Voice description per text (e.g. 'Deep male narrator, slow and solemn')",
                    },
                },
                "required": ["text", "language", "instruct"],
            },
        ),
        Tool(
            name="voice_clone",
            description="Clone any voice from a 3-second reference audio and synthesize new speech in that voice.",
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "One or more text strings to synthesize in the cloned voice",
                    },
                    "language": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Language per text string. Use 'Auto' for auto-detection.",
                    },
                    "ref_audio": {
                        "type": "string",
                        "description": "Path or URL to reference audio file (WAV, MP3, etc.)",
                    },
                    "ref_text": {
                        "type": "string",
                        "description": "Exact transcription of what is spoken in the reference audio",
                    },
                },
                "required": ["text", "language", "ref_audio", "ref_text"],
            },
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
            inputSchema={"type": "object", "properties": {}},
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


def _write_audio_to_paths(wavs, sr, paths):
    import soundfile as sf

    for wav, path in zip(wavs, paths):
        sf.write(path, wav, sr)


@app.call_tool()
async def call_tool(name: str, arguments: dict):
    try:
        if name == "list_speakers":
            return [TextContent(type="text", text=json.dumps(manager.get_speakers(), indent=2))]

        if name == "list_languages":
            return [TextContent(type="text", text=json.dumps(manager.get_languages(), indent=2))]

        if name == "list_profiles":
            return [TextContent(type="text", text=json.dumps(manager.get_profiles(), indent=2))]

        if name == "check_job":
            paths = arguments["paths"]
            results = {}
            for p in paths:
                if p in _jobs:
                    results[p] = _jobs[p]
                elif Path(p).exists():
                    results[p] = {"status": "done"}
                else:
                    results[p] = {"status": "pending"}
            # Clean up done/error from memory
            for p in paths:
                if p in _jobs and _jobs[p]["status"] in ("done", "error"):
                    del _jobs[p]
            return [TextContent(type="text", text=json.dumps(results, indent=2))]

        if name == "model_status":
            return [TextContent(type="text", text=json.dumps({
                "loaded": manager.is_loaded,
                "loading": manager.is_loading,
                "mode": manager.current_mode,
                "size": manager.model_size,
            }, indent=2))]

        if name == "preload":
            mode = arguments.get("mode", "custom_voice")
            if manager.is_loading:
                return [TextContent(type="text", text=json.dumps({
                    "status": "already_loading",
                    "mode": manager.current_mode or mode,
                }))]
            if manager.is_loaded and manager.current_mode == mode:
                return [TextContent(type="text", text=json.dumps({
                    "status": "already_loaded",
                    "mode": mode,
                }))]
            _executor.submit(_preload_bg, mode)
            return [TextContent(type="text", text=json.dumps({
                "status": "loading_started",
                "mode": mode,
            }, indent=2))]

        if name not in ("custom_voice", "voice_design", "voice_clone"):
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

        text = arguments["text"]
        language = arguments["language"]

        output_dir = manager.output_dir
        files = []
        ts = int(time.time() * 1000)
        for i in range(len(text)):
            path = output_dir / f"{name}_{i}_{ts}.wav"
            files.append(str(path.absolute()))

        kwargs = {"text": text, "language": language, "files": files}
        if name == "custom_voice":
            kwargs["speaker"] = arguments["speaker"]
            kwargs["instruct"] = arguments.get("instruct", [""] * len(text))
        elif name == "voice_design":
            kwargs["instruct"] = arguments["instruct"]
        elif name == "voice_clone":
            kwargs["ref_audio"] = arguments["ref_audio"]
            kwargs["ref_text"] = arguments["ref_text"]

        for f in files:
            _jobs[f] = {"status": "pending"}

        _executor.submit(_generate_bg, name, kwargs)

        return [TextContent(
            type="text",
            text=json.dumps({"files": files, "total": len(files)}, indent=2),
        )]

    except Exception as e:
        logger.exception("Error in tool %s", name)
        return [TextContent(type="text", text=f"Error: {str(e)}")]


def _generate_bg(mode: str, kwargs: dict):
    text = kwargs["text"]
    language = kwargs["language"]
    files = kwargs["files"]
    try:
        with suppress_noise():
            if mode == "custom_voice":
                model = manager.get_model("custom_voice")
                wavs, sr = model.generate_custom_voice(
                    text=text, language=language,
                    speaker=kwargs["speaker"], instruct=kwargs["instruct"],
                )
            elif mode == "voice_design":
                model = manager.get_model("voice_design")
                wavs, sr = model.generate_voice_design(
                    text=text, language=language, instruct=kwargs["instruct"],
                )
            elif mode == "voice_clone":
                model = manager.get_model("voice_clone")
                wavs, sr = model.generate_voice_clone(
                    text=text, language=language,
                    ref_audio=kwargs["ref_audio"], ref_text=kwargs["ref_text"],
                )

        _write_audio_to_paths(wavs, sr, files)
        for f in files:
            _jobs[f] = {"status": "done"}

    except Exception as e:
        logger.exception("Background generation failed for %s", mode)
        for f in files:
            _jobs[f] = {"status": "error", "error": str(e)}


def _preload_bg(mode: str):
    try:
        with suppress_noise():
            manager.preload(mode)
    except Exception as e:
        logger.exception("Preload failed for %s", mode)



