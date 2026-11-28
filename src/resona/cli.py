"""Typer-based command-line interface for Resona."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import typer

from resona.catalog import LANGUAGES, SPEAKERS, VALID_MODES, filter_profiles, resolve_profile
from resona.config import ResonaConfig

app = typer.Typer(
    name="resona",
    help="Resona — Qwen3-TTS command-line interface and MCP server.",
    no_args_is_help=True,
)
voices_app = typer.Typer(
    name="voices",
    help="Manage saved voice clone prompts.",
    no_args_is_help=True,
)
app.add_typer(voices_app, name="voices")

_AUDIO_PLAYERS = ("pw-play", "paplay", "aplay", "ffplay", "afplay")


class ModelSize(str, Enum):
    """Supported Qwen3-TTS model sizes."""

    SMALL = "0.6B"
    LARGE = "1.7B"


class _SoxWarningFilter(logging.Filter):
    """Suppress noisy upstream `sox` missing-binary warnings in non-verbose CLI runs."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.ERROR


def _configure_cli_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stderr,
        force=True,
    )
    sox_logger = logging.getLogger("sox")
    sox_logger.filters[:] = [f for f in sox_logger.filters if not isinstance(f, _SoxWarningFilter)]
    if not verbose:
        sox_logger.addFilter(_SoxWarningFilter())


def _err(message: str) -> None:
    print(message, file=sys.stderr)


def _fail(message: str, code: int = 1) -> None:
    _err(message)
    raise typer.Exit(code)


def _default_lifecycle_server(server: Optional[str]) -> str:
    if server:
        return server.rstrip("/")
    env_server = os.environ.get("RESONA_SERVER", "").strip()
    if env_server:
        return env_server.rstrip("/")
    host = os.environ.get("RESONA_HOST", "127.0.0.1")
    port = os.environ.get("RESONA_PORT", "9090")
    return f"http://{host}:{port}"


def _resolve_generation_server(server: Optional[str], local: bool) -> Optional[str]:
    if local:
        return None
    if server:
        return server.rstrip("/")
    env_server = os.environ.get("RESONA_SERVER", "").strip()
    if env_server:
        return env_server.rstrip("/")
    return None


def _read_lines_from_stream(raw: str) -> list[str]:
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _load_texts(
    text: Optional[list[str]],
    file_path: Optional[Path],
) -> list[str]:
    if file_path is not None:
        if str(file_path) == "-":
            content = sys.stdin.read()
        else:
            if not file_path.exists():
                _fail(f"Input file not found: {file_path}")
            content = file_path.read_text(encoding="utf-8")
        lines = _read_lines_from_stream(content)
        if not lines:
            _fail("No non-empty lines found in input file.")
        return lines

    if text:
        if text == ["-"]:
            lines = _read_lines_from_stream(sys.stdin.read())
            if not lines:
                _fail("No input received from stdin.")
            return lines
        return list(text)

    if not sys.stdin.isatty():
        lines = _read_lines_from_stream(sys.stdin.read())
        if lines:
            return lines

    _fail("No input text provided. Pass TEXT, -f/--file, --batch-json, or pipe via stdin.")
    return []


def _load_batch_json(batch_path: Path) -> list[dict[str, Any]]:
    try:
        if str(batch_path) == "-":
            raw = sys.stdin.read()
        else:
            if not batch_path.exists():
                _fail(f"Batch JSON file not found: {batch_path}")
            raw = batch_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        _fail(f"Invalid JSON in {batch_path}: {exc}")

    if not isinstance(data, list) or not data or not all(isinstance(item, dict) for item in data):
        _fail("Batch JSON must be a non-empty array of objects.")
    return data


def _extract_error_detail(response: Any) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return str(payload.get("error") or payload.get("detail") or payload)
    except Exception:
        pass
    return response.text or f"HTTP {response.status_code}"


def _poll_jobs(
    client: Any,
    base_url: str,
    paths: list[str],
    poll_interval: float,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    pending = list(paths)

    while pending:
        resp = client.post(f"{base_url}/api/jobs/check", json={"paths": pending})
        if resp.status_code >= 400:
            _fail(f"Server error checking job status: {_extract_error_detail(resp)}")
        batch = resp.json()
        still_pending: list[str] = []
        for path in pending:
            entry = batch.get(path, {"status": "unknown"})
            results[path] = entry
            if entry.get("status") in (
                "pending",
                "loading_model",
                "generating",
                "writing_files",
                "running",
            ):
                still_pending.append(path)
        pending = still_pending
        if pending:
            time.sleep(max(poll_interval, 0.005))

    return results


def _play_files(files: list[str]) -> None:
    player = None
    for candidate in _AUDIO_PLAYERS:
        if shutil.which(candidate):
            player = candidate
            break

    if player is None:
        _err(
            "Warning: no audio player found on PATH "
            f"(tried {', '.join(_AUDIO_PLAYERS)}); skipping playback."
        )
        return

    for path in files:
        if not isinstance(path, str) or not path:
            _err(f"Warning: skipping invalid playback path: {path!r}")
            continue
        resolved_path = str(Path(path).resolve())
        cmd = (
            [player, "-nodisp", "-autoexit", "-loglevel", "quiet", resolved_path]
            if player == "ffplay"
            else [player, resolved_path]
        )
        try:
            subprocess.run(cmd, check=False)
        except OSError as exc:
            _err(f"Warning: failed to play {resolved_path} with {player}: {exc}")


def _run_generation(
    mode: str,
    args: dict[str, Any],
    *,
    server: Optional[str],
    local: bool,
    async_mode: bool,
    poll_interval: float,
    device: Optional[str],
    model_size: Optional[ModelSize | str],
    output_dir: Optional[Path],
    no_normalize: bool,
    no_trim: bool,
    play: bool,
    json_output: bool,
) -> None:
    target_server = _resolve_generation_server(server, local)

    if target_server is None:
        if async_mode:
            _fail("--async requires --server or RESONA_SERVER (not supported in local mode).")

        overrides: dict[str, Any] = {"warmup": False}
        if device is not None:
            overrides["device"] = device
        if model_size is not None:
            overrides["model_size"] = (
                model_size.value if isinstance(model_size, ModelSize) else model_size
            )
        if output_dir is not None:
            overrides["output_dir"] = output_dir
        if no_normalize:
            overrides["normalize"] = False
        if no_trim:
            overrides["trim_silence"] = False

        cfg = ResonaConfig.from_env(**overrides)
        from resona.engine import ResonaEngine
        from resona.model_manager import ModelManager

        manager = ModelManager(config=cfg, enable_idle_unload=False)
        engine = ResonaEngine(manager, config=cfg)

        try:
            result = engine.synthesize(mode, args)
        except ValueError as exc:
            _fail(str(exc))
        except Exception as exc:
            _fail(f"Synthesis failed: {exc}")

        files = result["files"]
        if json_output:
            print(json.dumps(result, indent=2))
        else:
            for path in files:
                print(path)

        if play:
            _play_files(files)
        return

    if device is not None:
        _fail("--device cannot be used with --server (server-process setting; use --local to override locally).")
    if model_size is not None:
        _fail("--model-size cannot be used with --server (server-process setting; use --local to override locally).")

    payload = dict(args)
    if no_normalize:
        payload["normalize"] = False
    if no_trim:
        payload["trim_silence"] = False

    import httpx

    try:
        with httpx.Client(timeout=300.0) as client:
            resp = client.post(f"{target_server}/api/generate/{mode}", json=payload)
            if resp.status_code >= 400:
                _fail(f"Server rejected generation: {_extract_error_detail(resp)}")
            submitted = resp.json()
            files = submitted["files"]

            if async_mode:
                if json_output:
                    print(json.dumps(submitted, indent=2))
                else:
                    for path in files:
                        print(path)
                return

            statuses = _poll_jobs(client, target_server, files, poll_interval)
    except httpx.RequestError as exc:
        _fail(f"Could not connect to Resona server at {target_server}: {exc}")

    errors = [
        f"{path}: {info.get('error', 'unknown error')}"
        for path, info in statuses.items()
        if info.get("status") == "error"
    ]
    if errors:
        _fail("Generation failed:\n" + "\n".join(errors))

    if json_output:
        print(json.dumps({"status": "done", "files": files, "jobs": statuses}, indent=2))
    else:
        for path in files:
            print(path)

    if play:
        _play_files(files)


def _apply_generation_options(
    args: dict[str, Any],
    *,
    seed: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    repetition_penalty: Optional[float],
    max_new_tokens: Optional[int],
    chunk: bool,
    max_chars: Optional[int],
    concat: Optional[bool],
    pause_ms: Optional[int],
    audio_format: Optional[str],
) -> dict[str, Any]:
    if seed is not None:
        args["seed"] = seed
    if temperature is not None:
        args["temperature"] = temperature
    if top_p is not None:
        args["top_p"] = top_p
    if top_k is not None:
        args["top_k"] = top_k
    if repetition_penalty is not None:
        args["repetition_penalty"] = repetition_penalty
    if max_new_tokens is not None:
        args["max_new_tokens"] = max_new_tokens
    if chunk:
        args["chunk"] = True
    if max_chars is not None:
        args["max_chars"] = max_chars
    if concat is not None:
        args["concatenate"] = concat
    if pause_ms is not None:
        args["pause_ms"] = pause_ms
    if audio_format is not None:
        args["format"] = audio_format
    return args


def _build_speak_args(
    *,
    text: Optional[list[str]],
    profile: Optional[str],
    speaker: Optional[str],
    language: Optional[str],
    instruct: Optional[str],
    file_path: Optional[Path],
    batch_json: Optional[Path],
    out: Optional[Path],
    output_dir: Optional[Path],
    allow_multi_out: bool = False,
) -> dict[str, Any]:
    if batch_json is not None:
        items = _load_batch_json(batch_json)
        if out is not None and len(items) > 1 and not allow_multi_out:
            _fail("-o/--out cannot be used with multiple utterances; use -d/--output-dir instead.")

        texts: list[str] = []
        speakers: list[str] = []
        languages: list[str] = []
        instructs: list[str] = []
        has_instruct = instruct is not None

        for idx, item in enumerate(items):
            if "text" not in item or not str(item["text"]).strip():
                _fail(f"Batch item {idx} is missing required 'text' field.")
            item_profile_name = item.get("profile") or profile
            prof: dict[str, Any] = {}
            if item_profile_name:
                try:
                    prof = resolve_profile(item_profile_name)
                except ValueError as exc:
                    _fail(str(exc))

            texts.append(str(item["text"]))
            speakers.append(item.get("speaker") or speaker or prof.get("speaker") or "Ryan")
            languages.append(item.get("language") or language or prof.get("language") or "English")
            item_instruct = item.get("instruct")
            if item_instruct is None:
                item_instruct = instruct if instruct is not None else prof.get("instruct")
            if item_instruct is not None:
                has_instruct = True
            instructs.append(item_instruct or "")

        args: dict[str, Any] = {
            "text": texts,
            "speaker": speakers,
            "language": languages,
        }
        if has_instruct:
            args["instruct"] = instructs
    else:
        texts = _load_texts(text, file_path)
        if out is not None and len(texts) > 1 and not allow_multi_out:
            _fail("-o/--out cannot be used with multiple utterances; use -d/--output-dir instead.")

        args = {"text": texts}
        if profile is not None:
            args["profile"] = profile
        if speaker is not None:
            args["speaker"] = [speaker] * len(texts)
        elif profile is None:
            args["speaker"] = ["Ryan"] * len(texts)
        if language is not None:
            args["language"] = [language] * len(texts)
        elif profile is None:
            args["language"] = ["English"] * len(texts)
        if instruct is not None:
            args["instruct"] = [instruct] * len(texts)

    if out is not None:
        args["out_path"] = str(out)
    if output_dir is not None:
        args["output_dir"] = str(output_dir)
    return args


def _build_design_args(
    *,
    text: Optional[list[str]],
    instruct: Optional[str],
    language: str,
    file_path: Optional[Path],
    batch_json: Optional[Path],
    out: Optional[Path],
    output_dir: Optional[Path],
    allow_multi_out: bool = False,
) -> dict[str, Any]:
    if batch_json is not None:
        items = _load_batch_json(batch_json)
        if out is not None and len(items) > 1 and not allow_multi_out:
            _fail("-o/--out cannot be used with multiple utterances; use -d/--output-dir instead.")

        texts: list[str] = []
        languages: list[str] = []
        instructs: list[str] = []
        for idx, item in enumerate(items):
            if "text" not in item or not str(item["text"]).strip():
                _fail(f"Batch item {idx} is missing required 'text' field.")
            item_instruct = item.get("instruct") or instruct
            if not item_instruct:
                _fail(f"Batch item {idx} is missing required 'instruct' field.")
            texts.append(str(item["text"]))
            languages.append(item.get("language") or language)
            instructs.append(str(item_instruct))

        args: dict[str, Any] = {
            "text": texts,
            "language": languages,
            "instruct": instructs,
        }
    else:
        if not instruct:
            _fail("-i/--instruct is required for voice design unless --batch-json is used.")
        texts = _load_texts(text, file_path)
        if out is not None and len(texts) > 1 and not allow_multi_out:
            _fail("-o/--out cannot be used with multiple utterances; use -d/--output-dir instead.")
        args = {
            "text": texts,
            "language": [language] * len(texts),
            "instruct": [instruct] * len(texts),
        }

    if out is not None:
        args["out_path"] = str(out)
    if output_dir is not None:
        args["output_dir"] = str(output_dir)
    return args


def _build_clone_args(
    *,
    text: Optional[list[str]],
    voice: Optional[str],
    ref_audio: Optional[Path],
    ref_text: Optional[str],
    ref_text_file: Optional[Path],
    x_vector_only: bool,
    language: str,
    file_path: Optional[Path],
    batch_json: Optional[Path],
    out: Optional[Path],
    output_dir: Optional[Path],
    allow_multi_out: bool = False,
) -> dict[str, Any]:
    if voice and ref_audio is not None:
        _fail("Cannot specify both --voice and --ref-audio.")

    resolved_ref_text = ref_text
    if ref_text_file is not None:
        if not ref_text_file.exists():
            _fail(f"Reference text file not found: {ref_text_file}")
        resolved_ref_text = ref_text_file.read_text(encoding="utf-8").strip()

    if batch_json is not None:
        items = _load_batch_json(batch_json)
        if out is not None and len(items) > 1 and not allow_multi_out:
            _fail("-o/--out cannot be used with multiple utterances; use -d/--output-dir instead.")

        texts: list[str] = []
        languages: list[str] = []
        chosen_voice = voice
        chosen_ref_audio = str(ref_audio) if ref_audio is not None else None
        chosen_ref_text = resolved_ref_text
        chosen_x_vector_only = x_vector_only

        for idx, item in enumerate(items):
            if "text" not in item or not str(item["text"]).strip():
                _fail(f"Batch item {idx} is missing required 'text' field.")
            texts.append(str(item["text"]))
            languages.append(item.get("language") or language)
            if chosen_voice is None and item.get("voice"):
                chosen_voice = str(item["voice"])
            if chosen_ref_audio is None and item.get("ref_audio"):
                chosen_ref_audio = str(item["ref_audio"])
            if chosen_ref_text is None and item.get("ref_text"):
                chosen_ref_text = str(item["ref_text"])
            if not chosen_x_vector_only and item.get("x_vector_only_mode") is True:
                chosen_x_vector_only = True

        if chosen_voice and chosen_ref_audio:
            _fail("Cannot specify both --voice and --ref-audio.")

        args: dict[str, Any] = {
            "text": texts,
            "language": languages,
        }
        if chosen_voice:
            args["voice"] = chosen_voice
        else:
            if not chosen_ref_audio:
                _fail("--ref-audio (or --voice) is required for voice cloning.")
            args["ref_audio"] = chosen_ref_audio
            if chosen_x_vector_only:
                args["x_vector_only_mode"] = True
                if chosen_ref_text:
                    args["ref_text"] = chosen_ref_text
            else:
                if not chosen_ref_text:
                    _fail(
                        "--ref-text or --ref-text-file is required for voice cloning "
                        "(unless --x-vector-only is set)."
                    )
                args["ref_text"] = chosen_ref_text
    else:
        texts = _load_texts(text, file_path)
        if out is not None and len(texts) > 1 and not allow_multi_out:
            _fail("-o/--out cannot be used with multiple utterances; use -d/--output-dir instead.")

        args = {
            "text": texts,
            "language": [language] * len(texts),
        }
        if voice:
            args["voice"] = voice
        else:
            if ref_audio is None:
                _fail("--ref-audio (or --voice) is required for voice cloning.")
            args["ref_audio"] = str(ref_audio)
            if x_vector_only:
                args["x_vector_only_mode"] = True
                if resolved_ref_text:
                    args["ref_text"] = resolved_ref_text
            else:
                if not resolved_ref_text:
                    _fail(
                        "--ref-text or --ref-text-file is required for voice cloning "
                        "(unless --x-vector-only is set)."
                    )
                args["ref_text"] = resolved_ref_text

    if out is not None:
        args["out_path"] = str(out)
    if output_dir is not None:
        args["output_dir"] = str(output_dir)
    return args


@app.callback()
def _root_callback(
    verbose: bool = typer.Option(
        False, "-v", "--verbose", help="Enable verbose INFO logging to stderr."
    ),
) -> None:
    _configure_cli_logging(verbose)


@app.command("speak")
@app.command("custom-voice", hidden=True)
def speak(
    text: Optional[list[str]] = typer.Argument(None, help="Text(s) to synthesize, or '-' for stdin."),
    profile: Optional[str] = typer.Option(None, "-p", "--profile", help="Named voice profile."),
    speaker: Optional[str] = typer.Option(None, "-s", "--speaker", help="Speaker name (default: Ryan)."),
    language: Optional[str] = typer.Option(None, "-l", "--language", help="Language (default: English)."),
    instruct: Optional[str] = typer.Option(None, "-i", "--instruct", help="Style/emotion instruction."),
    file: Optional[Path] = typer.Option(None, "-f", "--file", help="Read utterances from file (one per line)."),
    batch_json: Optional[Path] = typer.Option(None, "--batch-json", help="JSON array of utterance dicts."),
    out: Optional[Path] = typer.Option(None, "-o", "--out", help="Exact output audio path (single utterance or concatenated)."),
    output_dir: Optional[Path] = typer.Option(None, "-d", "--output-dir", help="Output directory."),
    audio_format: Optional[str] = typer.Option(None, "--format", help="Output audio format: wav, flac, ogg, mp3, opus."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed for reproducible generation."),
    temperature: Optional[float] = typer.Option(None, "--temperature", help="Sampling temperature (0 for greedy decoding)."),
    top_p: Optional[float] = typer.Option(None, "--top-p", help="Nucleus sampling top-p in (0, 1]."),
    top_k: Optional[int] = typer.Option(None, "--top-k", help="Top-k sampling cutoff (>= 0)."),
    repetition_penalty: Optional[float] = typer.Option(None, "--repetition-penalty", help="Repetition penalty (> 0)."),
    max_new_tokens: Optional[int] = typer.Option(None, "--max-new-tokens", help="Maximum generated audio tokens (>= 1)."),
    chunk: bool = typer.Option(False, "--chunk", help="Split long text into smaller chunks before synthesis."),
    max_chars: Optional[int] = typer.Option(None, "--max-chars", help="Maximum characters per chunk when --chunk is enabled."),
    concat: Optional[bool] = typer.Option(
        None,
        "--concat/--no-concat",
        "--concatenate/--no-concatenate",
        help="Concatenate utterances/chunks into a single audio file.",
    ),
    pause_ms: Optional[int] = typer.Option(None, "--pause-ms", help="Silence pause in ms between concatenated clips."),
    server: Optional[str] = typer.Option(None, "--server", help="Delegate synthesis to a running Resona HTTP server."),
    local: bool = typer.Option(False, "--local", help="Force local in-process execution, ignoring RESONA_SERVER."),
    async_mode: bool = typer.Option(False, "--async", help="Return immediately after submitting to --server."),
    poll_interval: float = typer.Option(0.25, "--poll-interval", help="Polling interval in seconds for --server."),
    device: Optional[str] = typer.Option(None, "--device", help="Torch device override (e.g. cuda:0, cpu)."),
    model_size: Optional[ModelSize] = typer.Option(None, "--model-size", help="Model size override."),
    no_normalize: bool = typer.Option(False, "--no-normalize", help="Disable RMS audio normalization."),
    no_trim: bool = typer.Option(False, "--no-trim", help="Disable leading/trailing silence trimming."),
    play: bool = typer.Option(False, "--play", help="Play generated audio file(s) after synthesis."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON on stdout."),
) -> None:
    """Synthesize speech using a built-in speaker or named voice profile."""
    allow_multi_out = bool(chunk) if concat is None else concat
    args = _build_speak_args(
        text=text,
        profile=profile,
        speaker=speaker,
        language=language,
        instruct=instruct,
        file_path=file,
        batch_json=batch_json,
        out=out,
        output_dir=output_dir,
        allow_multi_out=allow_multi_out,
    )
    _apply_generation_options(
        args,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
        chunk=chunk,
        max_chars=max_chars,
        concat=concat,
        pause_ms=pause_ms,
        audio_format=audio_format,
    )
    _run_generation(
        "custom_voice",
        args,
        server=server,
        local=local,
        async_mode=async_mode,
        poll_interval=poll_interval,
        device=device,
        model_size=model_size,
        output_dir=output_dir,
        no_normalize=no_normalize,
        no_trim=no_trim,
        play=play,
        json_output=json_output,
    )


@app.command("design")
@app.command("voice-design", hidden=True)
def design(
    text: Optional[list[str]] = typer.Argument(None, help="Text(s) to synthesize, or '-' for stdin."),
    instruct: Optional[str] = typer.Option(None, "-i", "--instruct", help="Natural-language voice description."),
    language: str = typer.Option("English", "-l", "--language", help="Language (default: English)."),
    file: Optional[Path] = typer.Option(None, "-f", "--file", help="Read utterances from file (one per line)."),
    batch_json: Optional[Path] = typer.Option(None, "--batch-json", help="JSON array of utterance dicts."),
    out: Optional[Path] = typer.Option(None, "-o", "--out", help="Exact output audio path (single utterance or concatenated)."),
    output_dir: Optional[Path] = typer.Option(None, "-d", "--output-dir", help="Output directory."),
    audio_format: Optional[str] = typer.Option(None, "--format", help="Output audio format: wav, flac, ogg, mp3, opus."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed for reproducible generation."),
    temperature: Optional[float] = typer.Option(None, "--temperature", help="Sampling temperature (0 for greedy decoding)."),
    top_p: Optional[float] = typer.Option(None, "--top-p", help="Nucleus sampling top-p in (0, 1]."),
    top_k: Optional[int] = typer.Option(None, "--top-k", help="Top-k sampling cutoff (>= 0)."),
    repetition_penalty: Optional[float] = typer.Option(None, "--repetition-penalty", help="Repetition penalty (> 0)."),
    max_new_tokens: Optional[int] = typer.Option(None, "--max-new-tokens", help="Maximum generated audio tokens (>= 1)."),
    chunk: bool = typer.Option(False, "--chunk", help="Split long text into smaller chunks before synthesis."),
    max_chars: Optional[int] = typer.Option(None, "--max-chars", help="Maximum characters per chunk when --chunk is enabled."),
    concat: Optional[bool] = typer.Option(
        None,
        "--concat/--no-concat",
        "--concatenate/--no-concatenate",
        help="Concatenate utterances/chunks into a single audio file.",
    ),
    pause_ms: Optional[int] = typer.Option(None, "--pause-ms", help="Silence pause in ms between concatenated clips."),
    server: Optional[str] = typer.Option(None, "--server", help="Delegate synthesis to a running Resona HTTP server."),
    local: bool = typer.Option(False, "--local", help="Force local in-process execution, ignoring RESONA_SERVER."),
    async_mode: bool = typer.Option(False, "--async", help="Return immediately after submitting to --server."),
    poll_interval: float = typer.Option(0.25, "--poll-interval", help="Polling interval in seconds for --server."),
    device: Optional[str] = typer.Option(None, "--device", help="Torch device override (e.g. cuda:0, cpu)."),
    model_size: Optional[ModelSize] = typer.Option(None, "--model-size", help="Model size override."),
    no_normalize: bool = typer.Option(False, "--no-normalize", help="Disable RMS audio normalization."),
    no_trim: bool = typer.Option(False, "--no-trim", help="Disable leading/trailing silence trimming."),
    play: bool = typer.Option(False, "--play", help="Play generated audio file(s) after synthesis."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON on stdout."),
) -> None:
    """Synthesize speech using a natural-language voice description."""
    allow_multi_out = bool(chunk) if concat is None else concat
    args = _build_design_args(
        text=text,
        instruct=instruct,
        language=language,
        file_path=file,
        batch_json=batch_json,
        out=out,
        output_dir=output_dir,
        allow_multi_out=allow_multi_out,
    )
    _apply_generation_options(
        args,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
        chunk=chunk,
        max_chars=max_chars,
        concat=concat,
        pause_ms=pause_ms,
        audio_format=audio_format,
    )
    _run_generation(
        "voice_design",
        args,
        server=server,
        local=local,
        async_mode=async_mode,
        poll_interval=poll_interval,
        device=device,
        model_size=model_size,
        output_dir=output_dir,
        no_normalize=no_normalize,
        no_trim=no_trim,
        play=play,
        json_output=json_output,
    )


@app.command("clone")
@app.command("voice-clone", hidden=True)
def clone(
    text: Optional[list[str]] = typer.Argument(None, help="Text(s) to synthesize, or '-' for stdin."),
    voice: Optional[str] = typer.Option(None, "--voice", help="Saved voice name to use instead of --ref-audio."),
    ref_audio: Optional[Path] = typer.Option(None, "--ref-audio", help="Reference audio file path."),
    ref_text: Optional[str] = typer.Option(None, "--ref-text", help="Transcript of the reference audio."),
    ref_text_file: Optional[Path] = typer.Option(None, "--ref-text-file", help="File containing the reference transcript."),
    x_vector_only: bool = typer.Option(False, "--x-vector-only", help="Clone using speaker embedding only (no --ref-text required)."),
    language: str = typer.Option("English", "-l", "--language", help="Language (default: English)."),
    file: Optional[Path] = typer.Option(None, "-f", "--file", help="Read utterances from file (one per line)."),
    batch_json: Optional[Path] = typer.Option(None, "--batch-json", help="JSON array of utterance dicts."),
    out: Optional[Path] = typer.Option(None, "-o", "--out", help="Exact output audio path (single utterance or concatenated)."),
    output_dir: Optional[Path] = typer.Option(None, "-d", "--output-dir", help="Output directory."),
    audio_format: Optional[str] = typer.Option(None, "--format", help="Output audio format: wav, flac, ogg, mp3, opus."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed for reproducible generation."),
    temperature: Optional[float] = typer.Option(None, "--temperature", help="Sampling temperature (0 for greedy decoding)."),
    top_p: Optional[float] = typer.Option(None, "--top-p", help="Nucleus sampling top-p in (0, 1]."),
    top_k: Optional[int] = typer.Option(None, "--top-k", help="Top-k sampling cutoff (>= 0)."),
    repetition_penalty: Optional[float] = typer.Option(None, "--repetition-penalty", help="Repetition penalty (> 0)."),
    max_new_tokens: Optional[int] = typer.Option(None, "--max-new-tokens", help="Maximum generated audio tokens (>= 1)."),
    chunk: bool = typer.Option(False, "--chunk", help="Split long text into smaller chunks before synthesis."),
    max_chars: Optional[int] = typer.Option(None, "--max-chars", help="Maximum characters per chunk when --chunk is enabled."),
    concat: Optional[bool] = typer.Option(
        None,
        "--concat/--no-concat",
        "--concatenate/--no-concatenate",
        help="Concatenate utterances/chunks into a single audio file.",
    ),
    pause_ms: Optional[int] = typer.Option(None, "--pause-ms", help="Silence pause in ms between concatenated clips."),
    server: Optional[str] = typer.Option(None, "--server", help="Delegate synthesis to a running Resona HTTP server."),
    local: bool = typer.Option(False, "--local", help="Force local in-process execution, ignoring RESONA_SERVER."),
    async_mode: bool = typer.Option(False, "--async", help="Return immediately after submitting to --server."),
    poll_interval: float = typer.Option(0.25, "--poll-interval", help="Polling interval in seconds for --server."),
    device: Optional[str] = typer.Option(None, "--device", help="Torch device override (e.g. cuda:0, cpu)."),
    model_size: Optional[ModelSize] = typer.Option(None, "--model-size", help="Model size override."),
    no_normalize: bool = typer.Option(False, "--no-normalize", help="Disable RMS audio normalization."),
    no_trim: bool = typer.Option(False, "--no-trim", help="Disable leading/trailing silence trimming."),
    play: bool = typer.Option(False, "--play", help="Play generated audio file(s) after synthesis."),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON on stdout."),
) -> None:
    """Clone a voice from a saved voice or a reference audio sample."""
    allow_multi_out = bool(chunk) if concat is None else concat
    args = _build_clone_args(
        text=text,
        voice=voice,
        ref_audio=ref_audio,
        ref_text=ref_text,
        ref_text_file=ref_text_file,
        x_vector_only=x_vector_only,
        language=language,
        file_path=file,
        batch_json=batch_json,
        out=out,
        output_dir=output_dir,
        allow_multi_out=allow_multi_out,
    )
    _apply_generation_options(
        args,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
        chunk=chunk,
        max_chars=max_chars,
        concat=concat,
        pause_ms=pause_ms,
        audio_format=audio_format,
    )
    _run_generation(
        "voice_clone",
        args,
        server=server,
        local=local,
        async_mode=async_mode,
        poll_interval=poll_interval,
        device=device,
        model_size=model_size,
        output_dir=output_dir,
        no_normalize=no_normalize,
        no_trim=no_trim,
        play=play,
        json_output=json_output,
    )


@app.command("speakers")
def speakers_cmd(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List available built-in speakers."""
    if json_output:
        print(json.dumps(SPEAKERS, indent=2))
        return
    for name, info in SPEAKERS.items():
        print(f"{name:12s}  {info['gender']:6s}  {info['native']:26s}  {info['description']}")


@app.command("languages")
def languages_cmd(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List supported languages."""
    if json_output:
        print(json.dumps(LANGUAGES, indent=2))
        return
    for lang in LANGUAGES:
        print(lang)


@app.command("profiles")
def profiles_cmd(
    tag: Optional[str] = typer.Option(None, "--tag", help="Filter profiles by tag."),
    language: Optional[str] = typer.Option(None, "--language", help="Filter profiles by language."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List curated voice profiles, optionally filtered by tag or language."""
    matched = filter_profiles(tag=tag, language=language)
    if json_output:
        print(json.dumps(matched, indent=2))
        return
    for name, prof in matched.items():
        tags_str = ", ".join(prof.get("tags", ()))
        print(
            f"{name:22s}  {prof['speaker']:10s}  {prof['language']:10s}  [{tags_str}]  {prof.get('description', '')}"
        )


@voices_app.command("list")
def voices_list_cmd(
    server: Optional[str] = typer.Option(None, "--server", help="Query saved voices from a running Resona server."),
    local: bool = typer.Option(False, "--local", help="Read local voice store directly, ignoring RESONA_SERVER."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """List saved voice clone prompts."""
    target_server = _resolve_generation_server(server, local)
    if target_server is not None:
        import httpx

        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(f"{target_server}/api/voices")
                if resp.status_code >= 400:
                    _fail(f"Server error listing voices: {_extract_error_detail(resp)}")
                voices = resp.json()
        except httpx.RequestError as exc:
            _fail(f"Resona server at {target_server} is offline or unreachable: {exc}")
    else:
        from resona.voices import VoiceStore

        cfg = ResonaConfig.from_env()
        voices = VoiceStore(cfg.voices_dir).list_voices()

    if json_output:
        print(json.dumps(voices, indent=2))
        return
    if not voices:
        print("No saved voices.")
        return
    for item in voices:
        print(
            f"{item.get('name', ''):22s}  {item.get('source_mode', ''):12s}  "
            f"{item.get('model_size', ''):5s}  {item.get('language') or ''}"
        )


@voices_app.command("save")
def voices_save_cmd(
    name: str = typer.Argument(..., help="Name for the saved voice."),
    ref_audio: Optional[Path] = typer.Option(None, "--ref-audio", help="Reference audio file path."),
    ref_text: Optional[str] = typer.Option(None, "--ref-text", help="Transcript of the reference audio."),
    ref_text_file: Optional[Path] = typer.Option(None, "--ref-text-file", help="File containing the reference transcript."),
    x_vector_only: bool = typer.Option(False, "--x-vector-only", help="Extract speaker embedding only (no --ref-text required)."),
    instruct: Optional[str] = typer.Option(None, "-i", "--instruct", help="Natural-language voice description for design-then-clone."),
    sample_text: Optional[str] = typer.Option(None, "--sample-text", help="Reference sentence to synthesize for design-then-clone."),
    language: str = typer.Option("English", "-l", "--language", help="Language (default: English)."),
    server: Optional[str] = typer.Option(None, "--server", help="Save voice on a running Resona server."),
    local: bool = typer.Option(False, "--local", help="Force local in-process execution, ignoring RESONA_SERVER."),
    device: Optional[str] = typer.Option(None, "--device", help="Torch device override (e.g. cuda:0, cpu)."),
    model_size: Optional[ModelSize] = typer.Option(None, "--model-size", help="Model size override."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Save a reusable voice clone prompt from reference audio or a voice description."""
    resolved_ref_text = ref_text
    if ref_text_file is not None:
        if not ref_text_file.exists():
            _fail(f"Reference text file not found: {ref_text_file}")
        resolved_ref_text = ref_text_file.read_text(encoding="utf-8").strip()

    target_server = _resolve_generation_server(server, local)
    if target_server is not None:
        if device is not None:
            _fail("--device cannot be used with --server (server-process setting; use --local to override locally).")
        if model_size is not None:
            _fail("--model-size cannot be used with --server (server-process setting; use --local to override locally).")

        payload: dict[str, Any] = {
            "name": name,
            "language": language,
            "x_vector_only_mode": x_vector_only,
        }
        if ref_audio is not None:
            payload["ref_audio"] = str(ref_audio)
        if resolved_ref_text is not None:
            payload["ref_text"] = resolved_ref_text
        if instruct is not None:
            payload["instruct"] = instruct
        if sample_text is not None:
            payload["sample_text"] = sample_text

        import httpx

        try:
            with httpx.Client(timeout=300.0) as client:
                resp = client.post(f"{target_server}/api/voices", json=payload)
                if resp.status_code >= 400:
                    _fail(f"Server rejected voice save: {_extract_error_detail(resp)}")
                meta = resp.json()
        except httpx.RequestError as exc:
            _fail(f"Resona server at {target_server} is offline or unreachable: {exc}")
    else:
        overrides: dict[str, Any] = {"warmup": False}
        if device is not None:
            overrides["device"] = device
        if model_size is not None:
            overrides["model_size"] = (
                model_size.value if isinstance(model_size, ModelSize) else model_size
            )
        cfg = ResonaConfig.from_env(**overrides)
        from resona.engine import ResonaEngine
        from resona.model_manager import ModelManager

        manager = ModelManager(config=cfg, enable_idle_unload=False)
        engine = ResonaEngine(manager, config=cfg)
        try:
            meta = engine.save_voice(
                name,
                ref_audio=str(ref_audio) if ref_audio is not None else None,
                ref_text=resolved_ref_text,
                x_vector_only_mode=x_vector_only,
                instruct=instruct,
                sample_text=sample_text,
                language=language,
            )
        except (ValueError, FileNotFoundError) as exc:
            _fail(str(exc))
        except Exception as exc:
            _fail(f"Saving voice failed: {exc}")

    if json_output:
        print(json.dumps(meta, indent=2))
        return
    print(
        f"Saved voice '{meta.get('name')}' "
        f"(source={meta.get('source_mode')}, size={meta.get('model_size')})"
    )


@voices_app.command("delete")
def voices_delete_cmd(
    name: str = typer.Argument(..., help="Saved voice name to delete."),
    server: Optional[str] = typer.Option(None, "--server", help="Delete voice on a running Resona server."),
    local: bool = typer.Option(False, "--local", help="Delete from local voice store directly, ignoring RESONA_SERVER."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Delete a saved voice clone prompt."""
    from resona.voices import VoiceStore, validate_voice_name

    try:
        validated = validate_voice_name(name)
    except ValueError as exc:
        _fail(str(exc))

    target_server = _resolve_generation_server(server, local)
    if target_server is not None:
        import httpx

        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.delete(f"{target_server}/api/voices/{validated}")
                if resp.status_code >= 400:
                    _fail(f"Server rejected voice deletion: {_extract_error_detail(resp)}")
                result = resp.json()
        except httpx.RequestError as exc:
            _fail(f"Resona server at {target_server} is offline or unreachable: {exc}")
    else:
        cfg = ResonaConfig.from_env()
        try:
            VoiceStore(cfg.voices_dir).delete_voice(validated)
            result = {"status": "deleted", "name": validated}
        except (ValueError, FileNotFoundError) as exc:
            _fail(str(exc))

    if json_output:
        print(json.dumps(result, indent=2))
        return
    print(f"Deleted voice '{result.get('name', name)}'")


@app.command("inspect")
def inspect_cmd(
    paths: list[Path] = typer.Argument(..., help="Audio file path(s) to inspect."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Inspect audio properties and embedded Resona recreation metadata."""
    from resona.audio import inspect_audio_file

    results: list[dict[str, Any]] = []
    for path in paths:
        try:
            results.append(inspect_audio_file(path))
        except (FileNotFoundError, ValueError, OSError) as exc:
            _fail(str(exc))

    if json_output:
        payload: Any = results[0] if len(results) == 1 else results
        print(json.dumps(payload, indent=2))
        return

    for item in results:
        print(
            f"{item['path']}  format={item['format']}  "
            f"sample_rate={item['sample_rate']}Hz  "
            f"duration={item['duration_seconds']}s  "
            f"size={item['size_bytes']}B"
        )
        meta = item.get("metadata")
        if meta is None:
            print("  metadata: none")
        else:
            print(f"  mode: {meta.get('mode')}  model_size: {meta.get('model_size')}")
            if meta.get("text") is not None:
                print(f"  text: {meta['text']}")
            if meta.get("recreate_cli"):
                print(f"  recreate: {meta['recreate_cli']}")


@app.command("status")
def status_cmd(
    server: Optional[str] = typer.Option(None, "--server", help="Resona HTTP server URL."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Query the status of a running Resona server."""
    import httpx

    base_url = _default_lifecycle_server(server)
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{base_url}/api/status")
            if resp.status_code >= 400:
                _fail(f"Server error: {_extract_error_detail(resp)}")
            payload = resp.json()
    except httpx.RequestError as exc:
        _fail(f"Resona server at {base_url} is offline or unreachable: {exc}")

    if json_output:
        print(json.dumps(payload, indent=2))
        return
    print(
        f"Server: {base_url} | loaded={payload.get('loaded')} "
        f"loading={payload.get('loading')} mode={payload.get('mode')} size={payload.get('size')}"
    )


@app.command("preload")
def preload_cmd(
    mode: str = typer.Argument("custom_voice", help="Model mode to preload."),
    wait: bool = typer.Option(False, "--wait", help="Poll until the model finishes loading."),
    poll_interval: float = typer.Option(0.25, "--poll-interval", help="Polling interval in seconds."),
    server: Optional[str] = typer.Option(None, "--server", help="Resona HTTP server URL."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Preload a model into memory on a running Resona server."""
    if mode not in VALID_MODES:
        _fail(f"Invalid mode '{mode}'. Valid modes: {', '.join(VALID_MODES)}")

    import httpx

    base_url = _default_lifecycle_server(server)
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{base_url}/api/preload", json={"mode": mode})
            if resp.status_code >= 400:
                _fail(f"Server rejected preload: {_extract_error_detail(resp)}")
            payload = resp.json()

            if wait:
                while True:
                    status_resp = client.get(f"{base_url}/api/status")
                    if status_resp.status_code >= 400:
                        _fail(f"Server error polling status: {_extract_error_detail(status_resp)}")
                    status_data = status_resp.json()
                    if status_data.get("error") and not status_data.get("loading"):
                        _fail(f"Preload failed: {status_data['error']}")
                    if status_data.get("loaded") and status_data.get("mode") == mode and not status_data.get("loading"):
                        payload = status_data
                        break
                    time.sleep(max(poll_interval, 0.005))
    except httpx.RequestError as exc:
        _fail(f"Resona server at {base_url} is offline or unreachable: {exc}")

    if json_output:
        print(json.dumps(payload, indent=2))
        return
    if "status" in payload:
        print(f"Server: {base_url} | status={payload.get('status')} mode={payload.get('mode')}")
    else:
        print(
            f"Server: {base_url} | loaded={payload.get('loaded')} "
            f"loading={payload.get('loading')} mode={payload.get('mode')} size={payload.get('size')}"
        )


@app.command("unload")
def unload_cmd(
    server: Optional[str] = typer.Option(None, "--server", help="Resona HTTP server URL."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Unload the active model from memory on a running Resona server."""
    import httpx

    base_url = _default_lifecycle_server(server)
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{base_url}/api/unload")
            if resp.status_code >= 400:
                _fail(f"Server rejected unload: {_extract_error_detail(resp)}")
            payload = resp.json()
    except httpx.RequestError as exc:
        _fail(f"Resona server at {base_url} is offline or unreachable: {exc}")

    if json_output:
        print(json.dumps(payload, indent=2))
        return
    status = payload.get("status", "unknown")
    prev = payload.get("previous_mode")
    extra = f" previous_mode={prev}" if prev else ""
    print(f"Server: {base_url} | status={status}{extra}")


@app.command("job")
def job_cmd(
    paths: list[str] = typer.Argument(..., help="Output WAV path(s) to check."),
    wait: bool = typer.Option(False, "--wait", help="Poll until all jobs finish."),
    poll_interval: float = typer.Option(0.25, "--poll-interval", help="Polling interval in seconds."),
    server: Optional[str] = typer.Option(None, "--server", help="Resona HTTP server URL."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Check the status of asynchronous generation jobs on a Resona server."""
    import httpx

    base_url = _default_lifecycle_server(server)
    try:
        with httpx.Client(timeout=30.0) as client:
            if wait:
                payload = _poll_jobs(client, base_url, paths, poll_interval)
            else:
                resp = client.post(f"{base_url}/api/jobs/check", json={"paths": paths})
                if resp.status_code >= 400:
                    _fail(f"Server error checking jobs: {_extract_error_detail(resp)}")
                payload = resp.json()
    except httpx.RequestError as exc:
        _fail(f"Resona server at {base_url} is offline or unreachable: {exc}")

    if json_output:
        print(json.dumps(payload, indent=2))
    else:
        for path, info in payload.items():
            status = info.get("status", "unknown")
            err = f" ({info['error']})" if info.get("error") else ""
            print(f"{status:12s}  {path}{err}")

    if any(info.get("status") == "error" for info in payload.values()):
        raise typer.Exit(1)


@app.command("serve")
@app.command("mcp", hidden=True)
def serve_cmd(
    sse: bool = typer.Option(False, "--sse", help="Run as SSE HTTP server instead of stdio."),
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        envvar="RESONA_HOST",
        help="Host to bind for SSE mode.",
    ),
    port: int = typer.Option(
        9090,
        "--port",
        envvar="RESONA_PORT",
        help="Port to bind for SSE mode.",
    ),
) -> None:
    """Run the Resona MCP server (stdio by default, or HTTP/SSE with --sse)."""
    import resona.__main__ as entry

    entry._configure_server_logging()
    if sse:
        asyncio.run(entry.serve_sse(host, port))
    else:
        asyncio.run(entry.serve())


def main(argv: Optional[list[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        app(args=args, prog_name="resona", standalone_mode=True)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
