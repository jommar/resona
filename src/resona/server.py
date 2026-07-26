"""MCP server for Resona — Qwen3-TTS over Model Context Protocol."""

import time
import json
import logging
from mcp.server import Server
from mcp.types import Tool, TextContent
from resona.model_manager import ModelManager, suppress_noise

logger = logging.getLogger("resona")
manager = ModelManager()

app = Server("resona")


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
    ]


def _write_audio(wavs, sr, prefix):
    import soundfile as sf

    output_dir = manager.output_dir
    files = []
    for i, wav in enumerate(wavs):
        ts = int(time.time() * 1000)
        path = output_dir / f"{prefix}_{i}_{ts}.wav"
        sf.write(str(path), wav, sr)
        files.append(str(path.absolute()))
    return files


@app.call_tool()
async def call_tool(name: str, arguments: dict):
    try:
        if name == "list_speakers":
            return [TextContent(type="text", text=json.dumps(manager.get_speakers(), indent=2))]

        if name == "list_languages":
            return [TextContent(type="text", text=json.dumps(manager.get_languages(), indent=2))]

        if name == "list_profiles":
            return [TextContent(type="text", text=json.dumps(manager.get_profiles(), indent=2))]

        text = arguments["text"]
        language = arguments["language"]

        if name not in ("custom_voice", "voice_design", "voice_clone"):
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

        with suppress_noise():
            if name == "custom_voice":
                speaker = arguments["speaker"]
                instruct = arguments.get("instruct", [""] * len(text))
                model = manager.get_model("custom_voice")
                wavs, sr = model.generate_custom_voice(
                    text=text, language=language, speaker=speaker, instruct=instruct,
                )

            elif name == "voice_design":
                instruct = arguments["instruct"]
                model = manager.get_model("voice_design")
                wavs, sr = model.generate_voice_design(
                    text=text, language=language, instruct=instruct,
                )

            elif name == "voice_clone":
                ref_audio = arguments["ref_audio"]
                ref_text = arguments["ref_text"]
                model = manager.get_model("voice_clone")
                wavs, sr = model.generate_voice_clone(
                    text=text, language=language, ref_audio=ref_audio, ref_text=ref_text,
                )

        files = _write_audio(wavs, sr, name)
        return [TextContent(
            type="text",
            text=json.dumps({"files": files, "total": len(files)}, indent=2),
        )]

    except Exception as e:
        logger.exception("Error in tool %s", name)
        return [TextContent(type="text", text=f"Error: {str(e)}")]



