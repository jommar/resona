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
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Iterator, Optional

import typer

from resona.catalog import (
    LANGUAGES,
    SPEAKERS,
    filter_profiles,
    resolve_profile,
    validate_mode,
)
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


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2))


def _resolve_server_url(
    server: Optional[str],
    *,
    local: bool = False,
    default_local_http: bool = False,
) -> Optional[str]:
    if local:
        return None
    if server:
        return server.rstrip("/")
    env_server = os.environ.get("RESONA_SERVER", "").strip()
    if env_server:
        return env_server.rstrip("/")
    if default_local_http:
        host = os.environ.get("RESONA_HOST", "127.0.0.1")
        port = os.environ.get("RESONA_PORT", "9090")
        return f"http://{host}:{port}"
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


@contextmanager
def _open_client(
    base_url: str,
    *,
    timeout: float,
    connect_error_prefix: Optional[str] = None,
) -> Iterator[Any]:
    # Defer httpx import so catalog/inspect fast paths avoid loading it.
    import httpx

    try:
        with httpx.Client(timeout=timeout) as client:
            yield client
    except httpx.RequestError as exc:
        prefix = connect_error_prefix or f"Resona server at {base_url} is offline or unreachable"
        _fail(f"{prefix}: {exc}")


def _client_request(
    client: Any,
    method: str,
    url: str,
    *,
    error_prefix: str,
    json_body: Any = None,
) -> Any:
    kwargs: dict[str, Any] = {"json": json_body} if json_body is not None else {}
    resp = client.request(method, url, **kwargs)
    if resp.status_code >= 400:
        _fail(f"{error_prefix}: {_extract_error_detail(resp)}")
    return resp.json()


def _server_request(
    method: str,
    base_url: str,
    path: str,
    *,
    timeout: float,
    error_prefix: str,
    json_body: Any = None,
    connect_error_prefix: Optional[str] = None,
) -> Any:
    with _open_client(
        base_url,
        timeout=timeout,
        connect_error_prefix=connect_error_prefix,
    ) as client:
        return _client_request(
            client,
            method,
            f"{base_url}{path}",
            error_prefix=error_prefix,
            json_body=json_body,
        )


def _poll_jobs(
    client: Any,
    base_url: str,
    paths: list[str],
    poll_interval: float,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    pending = list(paths)

    while pending:
        batch = _client_request(
            client,
            "POST",
            f"{base_url}/api/jobs/check",
            error_prefix="Server error checking job status",
            json_body={"paths": pending},
        )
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


def _build_local_engine(
    *,
    device: Optional[str] = None,
    model_size: Optional[ModelSize | str] = None,
    output_dir: Optional[Path] = None,
    no_normalize: bool = False,
    no_trim: bool = False,
) -> Any:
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
    return ResonaEngine(manager, config=cfg)


def _reject_server_local_flags(
    device: Optional[str],
    model_size: Optional[ModelSize | str],
) -> None:
    if device is not None:
        _fail("--device cannot be used with --server (server-process setting; use --local to override locally).")
    if model_size is not None:
        _fail("--model-size cannot be used with --server (server-process setting; use --local to override locally).")


def _emit_generation_output(
    files: list[str],
    json_payload: dict[str, Any],
    *,
    json_output: bool,
    play: bool,
) -> None:
    if json_output:
        _print_json(json_payload)
    else:
        for path in files:
            print(path)

    if play:
        _play_files(files)


def _finalize_and_run_generation(
    mode: str,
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
    for key, value in (
        ("seed", seed),
        ("temperature", temperature),
        ("top_p", top_p),
        ("top_k", top_k),
        ("repetition_penalty", repetition_penalty),
        ("max_new_tokens", max_new_tokens),
        ("max_chars", max_chars),
        ("concatenate", concat),
        ("pause_ms", pause_ms),
        ("format", audio_format),
    ):
        if value is not None:
            args[key] = value
    if chunk:
        args["chunk"] = True

    target_server = _resolve_server_url(server, local=local)

    if target_server is None:
        if async_mode:
            _fail("--async requires --server or RESONA_SERVER (not supported in local mode).")

        engine = _build_local_engine(
            device=device,
            model_size=model_size,
            output_dir=output_dir,
            no_normalize=no_normalize,
            no_trim=no_trim,
        )

        try:
            result = engine.synthesize(mode, args)
        except ValueError as exc:
            _fail(str(exc))
        except Exception as exc:
            _fail(f"Synthesis failed: {exc}")

        _emit_generation_output(result["files"], result, json_output=json_output, play=play)
        return

    _reject_server_local_flags(device, model_size)

    payload = dict(args)
    if no_normalize:
        payload["normalize"] = False
    if no_trim:
        payload["trim_silence"] = False

    with _open_client(
        target_server,
        timeout=300.0,
        connect_error_prefix=f"Could not connect to Resona server at {target_server}",
    ) as client:
        submitted = _client_request(
            client,
            "POST",
            f"{target_server}/api/generate/{mode}",
            error_prefix="Server rejected generation",
            json_body=payload,
        )
        files = submitted["files"]

        if async_mode:
            _emit_generation_output(files, submitted, json_output=json_output, play=False)
            return

        statuses = _poll_jobs(client, target_server, files, poll_interval)

    errors = [
        f"{path}: {info.get('error', 'unknown error')}"
        for path, info in statuses.items()
        if info.get("status") == "error"
    ]
    if errors:
        _fail("Generation failed:\n" + "\n".join(errors))

    _emit_generation_output(
        files,
        {"status": "done", "files": files, "jobs": statuses},
        json_output=json_output,
        play=play,
    )


def _read_ref_text_file(
    ref_text: Optional[str],
    ref_text_file: Optional[Path],
) -> Optional[str]:
    if ref_text_file is not None:
        if not ref_text_file.exists():
            _fail(f"Reference text file not found: {ref_text_file}")
        return ref_text_file.read_text(encoding="utf-8").strip()
    return ref_text


def _check_multi_out(
    out: Optional[Path],
    count: int,
    allow_multi_out: bool,
) -> None:
    if out is not None and count > 1 and not allow_multi_out:
        _fail("-o/--out cannot be used with multiple utterances; use -d/--output-dir instead.")


def _require_batch_text(idx: int, item: dict[str, Any]) -> str:
    if "text" not in item or not str(item["text"]).strip():
        _fail(f"Batch item {idx} is missing required 'text' field.")
    return str(item["text"])


def _finalize_args(
    args: dict[str, Any],
    out: Optional[Path],
    output_dir: Optional[Path],
) -> dict[str, Any]:
    if out is not None:
        args["out_path"] = str(out)
    if output_dir is not None:
        args["output_dir"] = str(output_dir)
    return args


def _validate_clone_inputs(
    args: dict[str, Any],
    *,
    voice: Optional[str],
    ref_audio: Optional[str],
    ref_text: Optional[str],
    x_vector_only: bool,
) -> dict[str, Any]:
    if voice and ref_audio:
        _fail("Cannot specify both --voice and --ref-audio.")
    if voice:
        args["voice"] = voice
        return args
    if not ref_audio:
        _fail("--ref-audio (or --voice) is required for voice cloning.")
    args["ref_audio"] = ref_audio
    if x_vector_only:
        args["x_vector_only_mode"] = True
        if ref_text:
            args["ref_text"] = ref_text
    else:
        if not ref_text:
            _fail(
                "--ref-text or --ref-text-file is required for voice cloning "
                "(unless --x-vector-only is set)."
            )
        args["ref_text"] = ref_text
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
        _check_multi_out(out, len(items), allow_multi_out)

        texts: list[str] = []
        speakers: list[str] = []
        languages: list[str] = []
        instructs: list[str] = []
        has_instruct = instruct is not None

        for idx, item in enumerate(items):
            texts.append(_require_batch_text(idx, item))
            item_profile_name = item.get("profile") or profile
            prof: dict[str, Any] = {}
            if item_profile_name:
                try:
                    prof = resolve_profile(item_profile_name)
                except ValueError as exc:
                    _fail(str(exc))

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
        _check_multi_out(out, len(texts), allow_multi_out)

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

    return _finalize_args(args, out, output_dir)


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
        _check_multi_out(out, len(items), allow_multi_out)

        texts: list[str] = []
        languages: list[str] = []
        instructs: list[str] = []
        for idx, item in enumerate(items):
            texts.append(_require_batch_text(idx, item))
            item_instruct = item.get("instruct") or instruct
            if not item_instruct:
                _fail(f"Batch item {idx} is missing required 'instruct' field.")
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
        _check_multi_out(out, len(texts), allow_multi_out)
        args = {
            "text": texts,
            "language": [language] * len(texts),
            "instruct": [instruct] * len(texts),
        }

    return _finalize_args(args, out, output_dir)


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

    resolved_ref_text = _read_ref_text_file(ref_text, ref_text_file)

    if batch_json is not None:
        items = _load_batch_json(batch_json)
        _check_multi_out(out, len(items), allow_multi_out)

        texts: list[str] = []
        languages: list[str] = []
        chosen_voice = voice
        chosen_ref_audio = str(ref_audio) if ref_audio is not None else None
        chosen_ref_text = resolved_ref_text
        chosen_x_vector_only = x_vector_only

        for idx, item in enumerate(items):
            texts.append(_require_batch_text(idx, item))
            languages.append(item.get("language") or language)
            if chosen_voice is None and item.get("voice"):
                chosen_voice = str(item["voice"])
            if chosen_ref_audio is None and item.get("ref_audio"):
                chosen_ref_audio = str(item["ref_audio"])
            if chosen_ref_text is None and item.get("ref_text"):
                chosen_ref_text = str(item["ref_text"])
            if not chosen_x_vector_only and item.get("x_vector_only_mode") is True:
                chosen_x_vector_only = True

        args: dict[str, Any] = {
            "text": texts,
            "language": languages,
        }
        _validate_clone_inputs(
            args,
            voice=chosen_voice,
            ref_audio=chosen_ref_audio,
            ref_text=chosen_ref_text,
            x_vector_only=chosen_x_vector_only,
        )
    else:
        texts = _load_texts(text, file_path)
        _check_multi_out(out, len(texts), allow_multi_out)

        args = {
            "text": texts,
            "language": [language] * len(texts),
        }
        _validate_clone_inputs(
            args,
            voice=voice,
            ref_audio=str(ref_audio) if ref_audio is not None else None,
            ref_text=resolved_ref_text,
            x_vector_only=x_vector_only,
        )

    return _finalize_args(args, out, output_dir)


_TextArg = Annotated[Optional[list[str]], typer.Argument(help="Text(s) to synthesize, or '-' for stdin.")]
_SpeakLanguageOpt = Annotated[Optional[str], typer.Option("-l", "--language", help="Language (default: English).")]
_LanguageOpt = Annotated[str, typer.Option("-l", "--language", help="Language (default: English).")]
_RefAudioOpt = Annotated[Optional[Path], typer.Option("--ref-audio", help="Reference audio file path.")]
_RefTextOpt = Annotated[Optional[str], typer.Option("--ref-text", help="Transcript of the reference audio.")]
_RefTextFileOpt = Annotated[Optional[Path], typer.Option("--ref-text-file", help="File containing the reference transcript.")]
_FileOpt = Annotated[Optional[Path], typer.Option("-f", "--file", help="Read utterances from file (one per line).")]
_BatchJsonOpt = Annotated[Optional[Path], typer.Option("--batch-json", help="JSON array of utterance dicts.")]
_OutOpt = Annotated[Optional[Path], typer.Option("-o", "--out", help="Exact output audio path (single utterance or concatenated).")]
_OutputDirOpt = Annotated[Optional[Path], typer.Option("-d", "--output-dir", help="Output directory.")]
_AudioFormatOpt = Annotated[Optional[str], typer.Option("--format", help="Output audio format: wav, flac, ogg, mp3, opus.")]
_SeedOpt = Annotated[Optional[int], typer.Option("--seed", help="Random seed for reproducible generation.")]
_TemperatureOpt = Annotated[Optional[float], typer.Option("--temperature", help="Sampling temperature (0 for greedy decoding).")]
_TopPOpt = Annotated[Optional[float], typer.Option("--top-p", help="Nucleus sampling top-p in (0, 1].")]
_TopKOpt = Annotated[Optional[int], typer.Option("--top-k", help="Top-k sampling cutoff (>= 0).")]
_RepetitionPenaltyOpt = Annotated[Optional[float], typer.Option("--repetition-penalty", help="Repetition penalty (> 0).")]
_MaxNewTokensOpt = Annotated[Optional[int], typer.Option("--max-new-tokens", help="Maximum generated audio tokens (>= 1).")]
_ChunkOpt = Annotated[bool, typer.Option("--chunk", help="Split long text into smaller chunks before synthesis.")]
_MaxCharsOpt = Annotated[Optional[int], typer.Option("--max-chars", help="Maximum characters per chunk when --chunk is enabled.")]
_ConcatOpt = Annotated[
    Optional[bool],
    typer.Option(
        "--concat/--no-concat",
        "--concatenate/--no-concatenate",
        help="Concatenate utterances/chunks into a single audio file.",
    ),
]
_PauseMsOpt = Annotated[Optional[int], typer.Option("--pause-ms", help="Silence pause in ms between concatenated clips.")]
_ServerOpt = Annotated[Optional[str], typer.Option("--server", help="Delegate synthesis to a running Resona HTTP server.")]
_LocalOpt = Annotated[bool, typer.Option("--local", help="Force local in-process execution, ignoring RESONA_SERVER.")]
_AsyncOpt = Annotated[bool, typer.Option("--async", help="Return immediately after submitting to --server.")]
_PollIntervalOpt = Annotated[float, typer.Option("--poll-interval", help="Polling interval in seconds for --server.")]
_DeviceOpt = Annotated[Optional[str], typer.Option("--device", help="Torch device override (e.g. cuda:0, cpu).")]
_ModelSizeOpt = Annotated[Optional[ModelSize], typer.Option("--model-size", help="Model size override.")]
_NoNormalizeOpt = Annotated[bool, typer.Option("--no-normalize", help="Disable RMS audio normalization.")]
_NoTrimOpt = Annotated[bool, typer.Option("--no-trim", help="Disable leading/trailing silence trimming.")]
_PlayOpt = Annotated[bool, typer.Option("--play", help="Play generated audio file(s) after synthesis.")]
_GenJsonOpt = Annotated[bool, typer.Option("--json", help="Emit structured JSON on stdout.")]
_JsonOpt = Annotated[bool, typer.Option("--json", help="Emit JSON output.")]
_LifecycleServerOpt = Annotated[Optional[str], typer.Option("--server", help="Resona HTTP server URL.")]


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
    text: _TextArg = None,
    profile: Optional[str] = typer.Option(None, "-p", "--profile", help="Named voice profile."),
    speaker: Optional[str] = typer.Option(None, "-s", "--speaker", help="Speaker name (default: Ryan)."),
    language: _SpeakLanguageOpt = None,
    instruct: Optional[str] = typer.Option(None, "-i", "--instruct", help="Style/emotion instruction."),
    file: _FileOpt = None,
    batch_json: _BatchJsonOpt = None,
    out: _OutOpt = None,
    output_dir: _OutputDirOpt = None,
    audio_format: _AudioFormatOpt = None,
    seed: _SeedOpt = None,
    temperature: _TemperatureOpt = None,
    top_p: _TopPOpt = None,
    top_k: _TopKOpt = None,
    repetition_penalty: _RepetitionPenaltyOpt = None,
    max_new_tokens: _MaxNewTokensOpt = None,
    chunk: _ChunkOpt = False,
    max_chars: _MaxCharsOpt = None,
    concat: _ConcatOpt = None,
    pause_ms: _PauseMsOpt = None,
    server: _ServerOpt = None,
    local: _LocalOpt = False,
    async_mode: _AsyncOpt = False,
    poll_interval: _PollIntervalOpt = 0.25,
    device: _DeviceOpt = None,
    model_size: _ModelSizeOpt = None,
    no_normalize: _NoNormalizeOpt = False,
    no_trim: _NoTrimOpt = False,
    play: _PlayOpt = False,
    json_output: _GenJsonOpt = False,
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
    _finalize_and_run_generation(
        "custom_voice",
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
    text: _TextArg = None,
    instruct: Optional[str] = typer.Option(None, "-i", "--instruct", help="Natural-language voice description."),
    language: _LanguageOpt = "English",
    file: _FileOpt = None,
    batch_json: _BatchJsonOpt = None,
    out: _OutOpt = None,
    output_dir: _OutputDirOpt = None,
    audio_format: _AudioFormatOpt = None,
    seed: _SeedOpt = None,
    temperature: _TemperatureOpt = None,
    top_p: _TopPOpt = None,
    top_k: _TopKOpt = None,
    repetition_penalty: _RepetitionPenaltyOpt = None,
    max_new_tokens: _MaxNewTokensOpt = None,
    chunk: _ChunkOpt = False,
    max_chars: _MaxCharsOpt = None,
    concat: _ConcatOpt = None,
    pause_ms: _PauseMsOpt = None,
    server: _ServerOpt = None,
    local: _LocalOpt = False,
    async_mode: _AsyncOpt = False,
    poll_interval: _PollIntervalOpt = 0.25,
    device: _DeviceOpt = None,
    model_size: _ModelSizeOpt = None,
    no_normalize: _NoNormalizeOpt = False,
    no_trim: _NoTrimOpt = False,
    play: _PlayOpt = False,
    json_output: _GenJsonOpt = False,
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
    _finalize_and_run_generation(
        "voice_design",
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
    text: _TextArg = None,
    voice: Optional[str] = typer.Option(None, "--voice", help="Saved voice name to use instead of --ref-audio."),
    ref_audio: _RefAudioOpt = None,
    ref_text: _RefTextOpt = None,
    ref_text_file: _RefTextFileOpt = None,
    x_vector_only: bool = typer.Option(False, "--x-vector-only", help="Clone using speaker embedding only (no --ref-text required)."),
    language: _LanguageOpt = "English",
    file: _FileOpt = None,
    batch_json: _BatchJsonOpt = None,
    out: _OutOpt = None,
    output_dir: _OutputDirOpt = None,
    audio_format: _AudioFormatOpt = None,
    seed: _SeedOpt = None,
    temperature: _TemperatureOpt = None,
    top_p: _TopPOpt = None,
    top_k: _TopKOpt = None,
    repetition_penalty: _RepetitionPenaltyOpt = None,
    max_new_tokens: _MaxNewTokensOpt = None,
    chunk: _ChunkOpt = False,
    max_chars: _MaxCharsOpt = None,
    concat: _ConcatOpt = None,
    pause_ms: _PauseMsOpt = None,
    server: _ServerOpt = None,
    local: _LocalOpt = False,
    async_mode: _AsyncOpt = False,
    poll_interval: _PollIntervalOpt = 0.25,
    device: _DeviceOpt = None,
    model_size: _ModelSizeOpt = None,
    no_normalize: _NoNormalizeOpt = False,
    no_trim: _NoTrimOpt = False,
    play: _PlayOpt = False,
    json_output: _GenJsonOpt = False,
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
    _finalize_and_run_generation(
        "voice_clone",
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
    json_output: _JsonOpt = False,
) -> None:
    """List available built-in speakers."""
    if json_output:
        _print_json(SPEAKERS)
        return
    for name, info in SPEAKERS.items():
        print(f"{name:12s}  {info['gender']:6s}  {info['native']:26s}  {info['description']}")


@app.command("languages")
def languages_cmd(
    json_output: _JsonOpt = False,
) -> None:
    """List supported languages."""
    if json_output:
        _print_json(LANGUAGES)
        return
    for lang in LANGUAGES:
        print(lang)


@app.command("profiles")
def profiles_cmd(
    tag: Optional[str] = typer.Option(None, "--tag", help="Filter profiles by tag."),
    language: Optional[str] = typer.Option(None, "--language", help="Filter profiles by language."),
    json_output: _JsonOpt = False,
) -> None:
    """List curated voice profiles, optionally filtered by tag or language."""
    matched = filter_profiles(tag=tag, language=language)
    if json_output:
        _print_json(matched)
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
    json_output: _JsonOpt = False,
) -> None:
    """List saved voice clone prompts."""
    target_server = _resolve_server_url(server, local=local)
    if target_server is not None:
        voices = _server_request(
            "GET",
            target_server,
            "/api/voices",
            timeout=10.0,
            error_prefix="Server error listing voices",
        )
    else:
        from resona.voices import VoiceStore

        cfg = ResonaConfig.from_env()
        voices = VoiceStore(cfg.voices_dir).list_voices()

    if json_output:
        _print_json(voices)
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
    ref_audio: _RefAudioOpt = None,
    ref_text: _RefTextOpt = None,
    ref_text_file: _RefTextFileOpt = None,
    x_vector_only: bool = typer.Option(False, "--x-vector-only", help="Extract speaker embedding only (no --ref-text required)."),
    instruct: Optional[str] = typer.Option(None, "-i", "--instruct", help="Natural-language voice description for design-then-clone."),
    sample_text: Optional[str] = typer.Option(None, "--sample-text", help="Reference sentence to synthesize for design-then-clone."),
    language: _LanguageOpt = "English",
    server: Optional[str] = typer.Option(None, "--server", help="Save voice on a running Resona server."),
    local: _LocalOpt = False,
    device: _DeviceOpt = None,
    model_size: _ModelSizeOpt = None,
    json_output: _JsonOpt = False,
) -> None:
    """Save a reusable voice clone prompt from reference audio or a voice description."""
    resolved_ref_text = _read_ref_text_file(ref_text, ref_text_file)

    target_server = _resolve_server_url(server, local=local)
    if target_server is not None:
        _reject_server_local_flags(device, model_size)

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

        meta = _server_request(
            "POST",
            target_server,
            "/api/voices",
            timeout=300.0,
            error_prefix="Server rejected voice save",
            json_body=payload,
        )
    else:
        engine = _build_local_engine(device=device, model_size=model_size)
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
        _print_json(meta)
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
    json_output: _JsonOpt = False,
) -> None:
    """Delete a saved voice clone prompt."""
    from resona.voices import VoiceStore, validate_voice_name

    try:
        validated = validate_voice_name(name)
    except ValueError as exc:
        _fail(str(exc))

    target_server = _resolve_server_url(server, local=local)
    if target_server is not None:
        result = _server_request(
            "DELETE",
            target_server,
            f"/api/voices/{validated}",
            timeout=10.0,
            error_prefix="Server rejected voice deletion",
        )
    else:
        cfg = ResonaConfig.from_env()
        try:
            VoiceStore(cfg.voices_dir).delete_voice(validated)
            result = {"status": "deleted", "name": validated}
        except (ValueError, FileNotFoundError) as exc:
            _fail(str(exc))

    if json_output:
        _print_json(result)
        return
    print(f"Deleted voice '{result.get('name', name)}'")


@app.command("inspect")
def inspect_cmd(
    paths: list[Path] = typer.Argument(..., help="Audio file path(s) to inspect."),
    json_output: _JsonOpt = False,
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
        _print_json(payload)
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
    server: _LifecycleServerOpt = None,
    json_output: _JsonOpt = False,
) -> None:
    """Query the status of a running Resona server."""
    base_url = _resolve_server_url(server, default_local_http=True) or ""
    payload = _server_request(
        "GET",
        base_url,
        "/api/status",
        timeout=10.0,
        error_prefix="Server error",
    )

    if json_output:
        _print_json(payload)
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
    server: _LifecycleServerOpt = None,
    json_output: _JsonOpt = False,
) -> None:
    """Preload a model into memory on a running Resona server."""
    try:
        validate_mode(mode)
    except ValueError as exc:
        _fail(str(exc))

    base_url = _resolve_server_url(server, default_local_http=True) or ""
    with _open_client(base_url, timeout=30.0) as client:
        payload = _client_request(
            client,
            "POST",
            f"{base_url}/api/preload",
            error_prefix="Server rejected preload",
            json_body={"mode": mode},
        )

        if wait:
            while True:
                status_data = _client_request(
                    client,
                    "GET",
                    f"{base_url}/api/status",
                    error_prefix="Server error polling status",
                )
                if status_data.get("error") and not status_data.get("loading"):
                    _fail(f"Preload failed: {status_data['error']}")
                if (
                    status_data.get("loaded")
                    and status_data.get("mode") == mode
                    and not status_data.get("loading")
                ):
                    payload = status_data
                    break
                time.sleep(max(poll_interval, 0.005))

    if json_output:
        _print_json(payload)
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
    server: _LifecycleServerOpt = None,
    json_output: _JsonOpt = False,
) -> None:
    """Unload the active model from memory on a running Resona server."""
    base_url = _resolve_server_url(server, default_local_http=True) or ""
    payload = _server_request(
        "POST",
        base_url,
        "/api/unload",
        timeout=30.0,
        error_prefix="Server rejected unload",
    )

    if json_output:
        _print_json(payload)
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
    server: _LifecycleServerOpt = None,
    json_output: _JsonOpt = False,
) -> None:
    """Check the status of asynchronous generation jobs on a Resona server."""
    base_url = _resolve_server_url(server, default_local_http=True) or ""
    with _open_client(base_url, timeout=30.0) as client:
        if wait:
            payload = _poll_jobs(client, base_url, paths, poll_interval)
        else:
            payload = _client_request(
                client,
                "POST",
                f"{base_url}/api/jobs/check",
                error_prefix="Server error checking jobs",
                json_body={"paths": paths},
            )

    if json_output:
        _print_json(payload)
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
