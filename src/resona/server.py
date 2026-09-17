"""MCP server for Resona — Qwen3-TTS over Model Context Protocol."""

import time
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from mcp.server import Server
from mcp.types import Tool, TextContent
from resona.model_manager import (
    ModelManager, suppress_noise, post_process_audio,
    SPEAKERS, LANGUAGES,
)

logger = logging.getLogger("resona")
manager = ModelManager()

app = Server("resona")
_executor = ThreadPoolExecutor(max_workers=2)
_jobs: dict[str, dict] = {}

# ---------------------------------------------------------------------------
# Stale job cleanup daemon — prevents unbounded _jobs growth
# ---------------------------------------------------------------------------

_JOB_TTL_SECONDS = 1800  # 30 minutes

def _cleanup_stale_jobs():
    while True:
        time.sleep(300)
        now = time.time()
        stale = [
            p for p, j in list(_jobs.items())
            if now - j.get("_created", 0) > _JOB_TTL_SECONDS
        ]
        for p in stale:
            del _jobs[p]
        if stale:
            logger.debug("Cleaned up %d stale job(s)", len(stale))

_cleanup_thread = threading.Thread(target=_cleanup_stale_jobs, daemon=True)
_cleanup_thread.start()

# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validate_generation_args(name: str, arguments: dict):
    text = arguments.get("text", [])
    language = arguments.get("language", [])

    if not text or not isinstance(text, list):
        raise ValueError("'text' must be a non-empty array of strings")
    if not language or not isinstance(language, list):
        raise ValueError("'language' must be a non-empty array of strings")
    if len(text) != len(language):
        raise ValueError(
            f"'text' length ({len(text)}) must match 'language' length ({len(language)})"
        )

    for i, lang in enumerate(language):
        if lang not in LANGUAGES:
            raise ValueError(
                f"Invalid language '{lang}' at index {i}. "
                f"Use list_languages to see valid options."
            )

    if name == "custom_voice":
        speaker = arguments.get("speaker", [])
        if not speaker or not isinstance(speaker, list):
            raise ValueError("'speaker' must be a non-empty array of strings")
        if len(speaker) != len(text):
            raise ValueError(
                f"'speaker' length ({len(speaker)}) must match 'text' length ({len(text)})"
            )
        for i, spk in enumerate(speaker):
            if spk not in SPEAKERS:
                raise ValueError(
                    f"Invalid speaker '{spk}' at index {i}. "
                    f"Use list_speakers to see valid options."
                )
        instruct = arguments.get("instruct", [])
        if instruct and len(instruct) != len(text):
            raise ValueError(
                f"'instruct' length ({len(instruct)}) must match 'text' length ({len(text)})"
            )

    elif name == "voice_design":
        instruct = arguments.get("instruct", [])
        if not instruct or not isinstance(instruct, list):
            raise ValueError("'instruct' must be a non-empty array of strings")
        if len(instruct) != len(text):
            raise ValueError(
                f"'instruct' length ({len(instruct)}) must match 'text' length ({len(text)})"
            )

    elif name == "voice_clone":
        if not arguments.get("ref_audio"):
            raise ValueError("'ref_audio' is required for voice_clone")
        if not arguments.get("ref_text"):
            raise ValueError("'ref_text' is required for voice_clone")


def _generation_schema(extra_props: dict, required_extra: list[str]):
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
    }
    return {
        "type": "object",
        "properties": {**base, **extra_props},
        "required": ["text", "language"] + required_extra,
    }


@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="custom_voice",
            description="Generate speech using a preset voice. Supports 9 speakers across 10 languages. Use list_speakers to see available voices.",
            inputSchema=_generation_schema(
                {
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
                ["speaker"],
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
                ["instruct"],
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
                ["ref_audio", "ref_text"],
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

    with ThreadPoolExecutor(max_workers=min(len(wavs), 8)) as pool:
        futures = [pool.submit(sf.write, path, wav, sr) for wav, path in zip(wavs, paths)]
        for f in as_completed(futures):
            f.result()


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
                "idle_after_seconds": manager.idle_seconds,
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

        _validate_generation_args(name, arguments)

        text = arguments["text"]
        language = arguments["language"]

        output_dir = Path(arguments["output_dir"]) if arguments.get("output_dir") else manager.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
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

        now = time.time()
        for f in files:
            _jobs[f] = {"status": "pending", "_created": now}

        _executor.submit(_generate_bg, name, kwargs)

        return [TextContent(
            type="text",
            text=json.dumps({
                "files": files,
                "total": len(files),
                "message": (
                    "Generation started in the background. "
                    "Files are NOT ready yet — use check_job with the file paths "
                    "to wait until status is 'done' before playing or using them."
                ),
            }, indent=2),
        )]

    except Exception as e:
        logger.exception("Error in tool %s", name)
        return [TextContent(type="text", text=f"Error: {str(e)}")]


def _generate_bg(mode: str, kwargs: dict):
    text = kwargs["text"]
    language = kwargs["language"]
    files = kwargs["files"]

    status = {"status": "loading_model", "_created": time.time()}
    for f in files:
        _jobs[f] = status

    try:
        with suppress_noise():
            if mode == "custom_voice":
                model = manager.get_model("custom_voice")
                status["status"] = "generating"
                wavs, sr = model.generate_custom_voice(
                    text=text, language=language,
                    speaker=kwargs["speaker"], instruct=kwargs["instruct"],
                )
            elif mode == "voice_design":
                model = manager.get_model("voice_design")
                status["status"] = "generating"
                wavs, sr = model.generate_voice_design(
                    text=text, language=language, instruct=kwargs["instruct"],
                )
            elif mode == "voice_clone":
                model = manager.get_model("voice_clone")
                status["status"] = "generating"
                wavs, sr = model.generate_voice_clone(
                    text=text, language=language,
                    ref_audio=kwargs["ref_audio"], ref_text=kwargs["ref_text"],
                )

        wavs = [post_process_audio(w, sr) for w in wavs]

        status["status"] = "writing_files"
        _write_audio_to_paths(wavs, sr, files)

        status["status"] = "done"

    except Exception as e:
        logger.exception("Background generation failed for %s", mode)
        status["status"] = "error"
        status["error"] = str(e)


def _preload_bg(mode: str):
    try:
        with suppress_noise():
            manager.preload(mode)
    except Exception as e:
        logger.exception("Preload failed for %s", mode)



