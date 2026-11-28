"""Audio chunking, concatenation, multi-format encoding, and embedded metadata."""

from __future__ import annotations

import io
import json
import re
import shlex
import shutil
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import resona

FILE_AUDIO_FORMATS: tuple[str, ...] = ("wav", "flac", "ogg", "mp3", "opus")
SUPPORTED_AUDIO_FORMATS: tuple[str, ...] = (*FILE_AUDIO_FORMATS, "pcm")

AUDIO_CONTENT_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "pcm": "audio/pcm",
}

_SOUNDFILE_WRITE_KWARGS: dict[str, dict[str, str]] = {
    "wav": {"format": "WAV", "subtype": "PCM_16"},
    "flac": {"format": "FLAC"},
    "ogg": {"format": "OGG", "subtype": "VORBIS"},
    "opus": {"format": "OGG", "subtype": "OPUS"},
    "mp3": {"format": "MP3", "subtype": "MPEG_LAYER_III"},
}

_MODE_TO_CLI_SUBCOMMAND: dict[str, str] = {
    "custom_voice": "speak",
    "voice_design": "design",
    "voice_clone": "clone",
}

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _can_soundfile_encode(fmt: str) -> bool:
    import soundfile as sf

    formats = sf.available_formats()
    if fmt == "wav":
        return "WAV" in formats
    if fmt == "flac":
        return "FLAC" in formats
    if fmt == "ogg":
        return "OGG" in formats and "VORBIS" in sf.available_subtypes("OGG")
    if fmt == "opus":
        return "OGG" in formats and "OPUS" in sf.available_subtypes("OGG")
    if fmt == "mp3":
        return "MP3" in formats and bool(sf.available_subtypes("MP3"))
    if fmt == "pcm":
        return True
    return False


def validate_output_format(
    fmt: str | None = None,
    *,
    out_path: str | Path | None = None,
    allow_pcm: bool = False,
) -> str:
    """Resolve and validate an output audio format and verify encoder availability."""
    inferred_suffix: str | None = None
    if out_path is not None:
        raw_suffix = Path(out_path).suffix.lstrip(".").lower()
        if raw_suffix:
            inferred_suffix = raw_suffix

    if fmt is None:
        resolved = inferred_suffix or "wav"
    else:
        if not isinstance(fmt, str) or not fmt.strip():
            raise ValueError("'format' must be a non-empty string")
        resolved = fmt.strip().lower().lstrip(".")
        if inferred_suffix is not None and inferred_suffix != resolved:
            raise ValueError(
                f"Output format '{resolved}' conflicts with file extension '.{inferred_suffix}' on '{out_path}'"
            )

    allowed = SUPPORTED_AUDIO_FORMATS if allow_pcm else FILE_AUDIO_FORMATS
    if resolved not in allowed:
        raise ValueError(
            f"Unsupported audio format '{resolved}'. Supported formats: {', '.join(allowed)}"
        )

    if resolved == "pcm":
        return resolved

    if _can_soundfile_encode(resolved):
        return resolved

    if resolved in ("mp3", "opus") and shutil.which("ffmpeg") is not None:
        return resolved

    raise ValueError(
        f"Audio format '{resolved}' is unavailable: libsndfile lacks support and 'ffmpeg' was not found on PATH."
    )


def _prepare_waveform(wav: Any) -> tuple[Any, int]:
    import numpy as np

    audio = np.asarray(wav, dtype=np.float32)
    if audio.ndim == 1:
        channels = 1
    elif audio.ndim == 2:
        channels = int(audio.shape[1])
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {audio.shape}")
    return audio, channels


def _encode_wav_bytes(audio: Any, sr: int, channels: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    with sf.SoundFile(
        buf,
        mode="w",
        samplerate=sr,
        channels=channels,
        format="WAV",
        subtype="PCM_16",
    ) as handle:
        handle.write(audio)
    return buf.getvalue()


def _ffmpeg_codec_args(fmt: str) -> list[str]:
    if fmt == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", "192k"]
    if fmt == "opus":
        return ["-c:a", "libopus", "-b:a", "96k"]
    raise ValueError(f"ffmpeg fallback does not support format '{fmt}'")


def _serialize_metadata(metadata: dict[str, Any] | None) -> str | None:
    if metadata is None:
        return None
    return json.dumps(metadata, separators=(",", ":"), ensure_ascii=False)


def write_audio_file(
    path: str | Path,
    wav: Any,
    sr: int,
    fmt: str | None = None,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write audio samples to disk in the requested format, optionally embedding metadata."""
    import soundfile as sf

    out_path = Path(path)
    resolved_fmt = validate_output_format(fmt, out_path=out_path, allow_pcm=False)
    audio, channels = _prepare_waveform(wav)
    comment = _serialize_metadata(metadata)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if _can_soundfile_encode(resolved_fmt):
        sf_kwargs = _SOUNDFILE_WRITE_KWARGS[resolved_fmt]
        with sf.SoundFile(
            str(out_path),
            mode="w",
            samplerate=sr,
            channels=channels,
            **sf_kwargs,
        ) as handle:
            if comment is not None:
                handle.comment = comment
            handle.write(audio)
        return out_path

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError(
            f"Audio format '{resolved_fmt}' requires 'ffmpeg', which was not found on PATH."
        )

    wav_bytes = _encode_wav_bytes(audio, sr, channels)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0"]
    cmd.extend(_ffmpeg_codec_args(resolved_fmt))
    if comment is not None:
        cmd.extend(["-metadata", f"comment={comment}"])
    cmd.append(str(out_path.resolve()))

    proc = subprocess.run(cmd, input=wav_bytes, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed encoding '{resolved_fmt}': {err}")
    return out_path


def encode_audio_bytes(
    wav: Any,
    sr: int,
    fmt: str = "wav",
    *,
    metadata: dict[str, Any] | None = None,
) -> bytes:
    """Encode audio samples into in-memory bytes in the requested format."""
    import numpy as np
    import soundfile as sf

    resolved_fmt = validate_output_format(fmt, allow_pcm=True)
    audio, channels = _prepare_waveform(wav)

    if resolved_fmt == "pcm":
        clipped = np.clip(audio, -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2").tobytes()

    comment = _serialize_metadata(metadata)
    if _can_soundfile_encode(resolved_fmt):
        buf = io.BytesIO()
        sf_kwargs = _SOUNDFILE_WRITE_KWARGS[resolved_fmt]
        with sf.SoundFile(
            buf,
            mode="w",
            samplerate=sr,
            channels=channels,
            **sf_kwargs,
        ) as handle:
            if comment is not None:
                handle.comment = comment
            handle.write(audio)
        return buf.getvalue()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError(
            f"Audio format '{resolved_fmt}' requires 'ffmpeg', which was not found on PATH."
        )

    wav_bytes = _encode_wav_bytes(audio, sr, channels)
    container = "mp3" if resolved_fmt == "mp3" else "ogg"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0"]
    cmd.extend(_ffmpeg_codec_args(resolved_fmt))
    if comment is not None:
        cmd.extend(["-metadata", f"comment={comment}"])
    cmd.extend(["-f", container, "pipe:1"])

    proc = subprocess.run(cmd, input=wav_bytes, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed encoding '{resolved_fmt}': {err}")
    return proc.stdout


def _split_long_segment(segment: str, max_chars: int) -> list[str]:
    words = segment.split()
    if not words:
        return []

    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(word), max_chars):
                chunks.append(word[start : start + max_chars])
            continue

        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word

    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Split text into chunks up to max_chars along paragraph, sentence, then word boundaries."""
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("'max_chars' must be an integer >= 1")

    stripped = text.strip()
    if not stripped:
        return []

    paragraphs = [
        re.sub(r"\s+", " ", part).strip()
        for part in _PARAGRAPH_SPLIT_RE.split(stripped)
        if part.strip()
    ]

    chunks: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            chunks.append(paragraph)
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
        current = ""
        for sentence in sentences:
            if len(sentence) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_long_segment(sentence, max_chars))
                continue

            candidate = f"{current} {sentence}" if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sentence

        if current:
            chunks.append(current)

    return chunks


def concatenate_audio(wavs: list[Any], sr: int, pause_ms: int = 250) -> Any:
    """Join 1D audio waveforms with pause_ms of silence between consecutive clips."""
    import numpy as np

    if sr <= 0:
        raise ValueError("'sr' must be > 0")
    if pause_ms < 0:
        raise ValueError("'pause_ms' must be >= 0")

    if not wavs:
        return np.zeros(0, dtype=np.float32)

    arrays = [np.asarray(wav, dtype=np.float32).reshape(-1) for wav in wavs]
    if len(arrays) == 1:
        return arrays[0].copy()

    gap_samples = int(round(sr * (pause_ms / 1000.0)))
    if gap_samples == 0:
        return np.concatenate(arrays)

    gap = np.zeros(gap_samples, dtype=np.float32)
    parts: list[Any] = []
    for idx, arr in enumerate(arrays):
        if idx > 0:
            parts.append(gap)
        parts.append(arr)
    return np.concatenate(parts)


def _build_recreate_cli(metadata: dict[str, Any]) -> str:
    mode = str(metadata["mode"])
    subcommand = _MODE_TO_CLI_SUBCOMMAND.get(mode, mode)
    tokens: list[str] = ["resona", subcommand]

    text = str(metadata.get("text", ""))
    defer_text = text.startswith("-")
    if not defer_text:
        tokens.append(text)

    if metadata.get("model_size"):
        tokens.extend(["--model-size", str(metadata["model_size"])])

    if mode == "custom_voice":
        if metadata.get("profile"):
            tokens.extend(["--profile", str(metadata["profile"])])
        if metadata.get("speaker"):
            tokens.extend(["--speaker", str(metadata["speaker"])])
        if metadata.get("language"):
            tokens.extend(["--language", str(metadata["language"])])
        if metadata.get("instruct"):
            tokens.extend(["--instruct", str(metadata["instruct"])])
    elif mode == "voice_design":
        if metadata.get("instruct"):
            tokens.extend(["--instruct", str(metadata["instruct"])])
        if metadata.get("language"):
            tokens.extend(["--language", str(metadata["language"])])
    elif mode == "voice_clone":
        if metadata.get("voice"):
            tokens.extend(["--voice", str(metadata["voice"])])
        if metadata.get("ref_audio"):
            tokens.extend(["--ref-audio", str(metadata["ref_audio"])])
        if metadata.get("ref_text"):
            tokens.extend(["--ref-text", str(metadata["ref_text"])])
        if metadata.get("x_vector_only_mode") is True:
            tokens.append("--x-vector-only")
        if metadata.get("language"):
            tokens.extend(["--language", str(metadata["language"])])

    if metadata.get("seed") is not None:
        tokens.extend(["--seed", str(metadata["seed"])])
    if metadata.get("temperature") is not None:
        tokens.extend(["--temperature", str(metadata["temperature"])])
    if metadata.get("top_p") is not None:
        tokens.extend(["--top-p", str(metadata["top_p"])])
    if metadata.get("top_k") is not None:
        tokens.extend(["--top-k", str(metadata["top_k"])])
    if metadata.get("repetition_penalty") is not None:
        tokens.extend(["--repetition-penalty", str(metadata["repetition_penalty"])])
    if metadata.get("max_new_tokens") is not None:
        tokens.extend(["--max-new-tokens", str(metadata["max_new_tokens"])])

    if metadata.get("normalize") is False:
        tokens.append("--no-normalize")
    if metadata.get("trim_silence") is False:
        tokens.append("--no-trim")

    if metadata.get("chunk") is True:
        tokens.append("--chunk")
        if metadata.get("max_chars") is not None:
            tokens.extend(["--max-chars", str(metadata["max_chars"])])
    if metadata.get("concatenate") is True:
        tokens.append("--concatenate")
    elif metadata.get("chunk") is True and metadata.get("concatenate") is False:
        tokens.append("--no-concatenate")
    if metadata.get("pause_ms") is not None and metadata.get("concatenate") is True:
        tokens.extend(["--pause-ms", str(metadata["pause_ms"])])

    fmt = metadata.get("format")
    if fmt and fmt != "wav":
        tokens.extend(["--format", str(fmt)])

    if defer_text:
        tokens.extend(["--", text])

    return " ".join(shlex.quote(tok) for tok in tokens)


def build_recreation_metadata(
    *,
    mode: str,
    text: str,
    model_size: str | None = None,
    language: str | None = None,
    speaker: str | None = None,
    profile: str | None = None,
    instruct: str | None = None,
    voice: str | None = None,
    ref_audio: str | None = None,
    ref_text: str | None = None,
    x_vector_only_mode: bool | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    max_new_tokens: int | None = None,
    normalize: bool | None = None,
    trim_silence: bool | None = None,
    chunk: bool | None = None,
    max_chars: int | None = None,
    concatenate: bool | None = None,
    pause_ms: int | None = None,
    format: str | None = None,
    sample_rate: int | None = None,
    duration_seconds: float | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build a versioned recreation metadata payload with a shell-quoted CLI command."""
    meta: dict[str, Any] = {
        "schema_version": 1,
        "resona_version": resona.__version__,
        "created_at": created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "text": text,
    }

    optional_strings = (
        ("model_size", model_size),
        ("language", language),
        ("speaker", speaker),
        ("profile", profile),
        ("instruct", instruct),
        ("voice", voice),
        ("ref_audio", ref_audio),
        ("ref_text", ref_text),
        ("format", format),
    )
    for key, val in optional_strings:
        if val is not None and val != "":
            meta[key] = val

    optional_values = (
        ("x_vector_only_mode", x_vector_only_mode),
        ("seed", seed),
        ("temperature", temperature),
        ("top_p", top_p),
        ("top_k", top_k),
        ("repetition_penalty", repetition_penalty),
        ("max_new_tokens", max_new_tokens),
        ("normalize", normalize),
        ("trim_silence", trim_silence),
        ("chunk", chunk),
        ("max_chars", max_chars),
        ("concatenate", concatenate),
        ("pause_ms", pause_ms),
        ("sample_rate", sample_rate),
        ("duration_seconds", duration_seconds),
    )
    for key, val in optional_values:
        if val is not None:
            meta[key] = val

    meta["recreate_cli"] = _build_recreate_cli(meta)
    return meta


def _parse_resona_comment(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and "resona_version" in parsed:
        return parsed
    return None


def _read_wav_riff_icmt(path: Path) -> str | None:
    """Parse WAV RIFF LIST/INFO ICMT directly for comments exceeding libsndfile's read buffer."""
    with path.open("rb") as fh:
        header = fh.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return None

        while True:
            chunk_hdr = fh.read(8)
            if len(chunk_hdr) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
            padded_size = chunk_size + (chunk_size & 1)

            if chunk_id == b"LIST":
                data = fh.read(padded_size)
                if len(data) < 4 or data[:4] != b"INFO":
                    continue
                pos = 4
                end = min(len(data), chunk_size)
                while pos + 8 <= end:
                    sub_id, sub_size = struct.unpack_from("<4sI", data, pos)
                    pos += 8
                    sub_data = data[pos : pos + sub_size]
                    pos += sub_size + (sub_size & 1)
                    if sub_id == b"ICMT":
                        return sub_data.rstrip(b"\x00").decode("utf-8", errors="replace")
            else:
                fh.seek(padded_size, io.SEEK_CUR)
    return None


def _probe_with_ffprobe(path: Path) -> dict[str, Any] | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path.resolve()),
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        parsed = json.loads(proc.stdout.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_ffprobe_comment(probe: dict[str, Any]) -> str | None:
    tag_sources: list[dict[str, Any]] = []
    fmt_tags = probe.get("format", {}).get("tags")
    if isinstance(fmt_tags, dict):
        tag_sources.append(fmt_tags)
    for stream in probe.get("streams", []):
        if isinstance(stream, dict) and isinstance(stream.get("tags"), dict):
            tag_sources.append(stream["tags"])

    for tags in tag_sources:
        for key, value in tags.items():
            if isinstance(key, str) and key.lower() == "comment" and isinstance(value, str):
                return value
    return None


def _normalize_soundfile_format(sf_format: str | None, sf_subtype: str | None, path: Path) -> str:
    fmt_upper = (sf_format or "").upper()
    sub_upper = (sf_subtype or "").upper()
    if fmt_upper == "WAV":
        return "wav"
    if fmt_upper == "FLAC":
        return "flac"
    if fmt_upper == "OGG":
        return "opus" if sub_upper == "OPUS" else "ogg"
    if fmt_upper == "MP3":
        return "mp3"
    suffix = path.suffix.lstrip(".").lower()
    return suffix or fmt_upper.lower()


def _extract_metadata_with_fallbacks(
    file_path: Path,
    sf_comment: str | None,
    sf_readable: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    meta = _parse_resona_comment(sf_comment)
    if meta is not None:
        return meta, None

    riff_comment = _read_wav_riff_icmt(file_path)
    meta = _parse_resona_comment(riff_comment)
    if meta is not None:
        return meta, None

    probe = _probe_with_ffprobe(file_path)
    if probe is not None:
        probe_comment = _extract_ffprobe_comment(probe)
        meta = _parse_resona_comment(probe_comment)
        return meta, probe

    if not sf_readable:
        raise ValueError(f"Unable to read audio file: {file_path}")
    return None, None


def read_audio_metadata(path: str | Path) -> dict[str, Any] | None:
    """Read embedded Resona recreation metadata from an audio file, or return None."""
    import soundfile as sf

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Not a file: {file_path}")

    sf_comment: str | None = None
    sf_readable = False
    try:
        with sf.SoundFile(str(file_path), mode="r") as handle:
            sf_readable = True
            sf_comment = handle.comment
    except Exception:
        sf_readable = False

    meta, _ = _extract_metadata_with_fallbacks(file_path, sf_comment, sf_readable)
    return meta


def inspect_audio_file(path: str | Path) -> dict[str, Any]:
    """Return audio properties and any embedded Resona metadata without importing torch."""
    import soundfile as sf

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Not a file: {file_path}")

    sf_comment: str | None = None
    sf_readable = False
    fmt = ""
    sample_rate = 0
    duration_seconds = 0.0

    try:
        with sf.SoundFile(str(file_path), mode="r") as handle:
            sf_readable = True
            sf_comment = handle.comment
            fmt = _normalize_soundfile_format(handle.format, handle.subtype, file_path)
            sample_rate = int(handle.samplerate)
            duration_seconds = (
                round(handle.frames / handle.samplerate, 4) if handle.samplerate > 0 else 0.0
            )
    except Exception:
        sf_readable = False

    metadata, probe = _extract_metadata_with_fallbacks(file_path, sf_comment, sf_readable)

    if not sf_readable:
        if probe is None:
            raise ValueError(f"Unable to read audio file: {file_path}")
        probe_fmt = probe.get("format", {})
        fmt_name = str(probe_fmt.get("format_name", "")).split(",")[0].lower()
        fmt = file_path.suffix.lstrip(".").lower() or fmt_name
        duration_raw = probe_fmt.get("duration")
        duration_seconds = round(float(duration_raw), 4) if duration_raw is not None else 0.0
        for stream in probe.get("streams", []):
            if isinstance(stream, dict) and stream.get("codec_type") == "audio":
                if stream.get("sample_rate"):
                    sample_rate = int(stream["sample_rate"])
                if stream.get("codec_name") == "opus":
                    fmt = "opus"
                break

    return {
        "path": str(file_path),
        "format": fmt,
        "sample_rate": sample_rate,
        "duration_seconds": duration_seconds,
        "size_bytes": file_path.stat().st_size,
        "has_resona_metadata": metadata is not None,
        "metadata": metadata,
    }
