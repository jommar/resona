"""Tests for audio chunking, concatenation, format validation, and encoding."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest


def test_chunk_and_concatenate_audio_helpers():
    from resona.audio import chunk_text, concatenate_audio

    para1 = "First sentence ends here. Second sentence follows cleanly."
    para2 = (
        "Third sentence starts paragraph two. "
        "Fourth sentence keeps going nicely. "
        "Fifth sentence finishes the paragraph."
    )
    text = f"{para1}\n\n{para2}"

    chunks = chunk_text(text, max_chars=80)
    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)
    assert all(chunk.endswith(".") for chunk in chunks)
    assert " ".join(chunks).split() == text.split()

    a = np.full(1000, 0.25, dtype=np.float32)
    b = np.full(1200, -0.5, dtype=np.float32)
    joined = concatenate_audio([a, b], sr=24000, pause_ms=200)

    assert joined.ndim == 1
    assert len(joined) == 7000
    assert np.allclose(joined[:1000], a)
    assert np.all(joined[1000:5800] == 0.0)
    assert np.allclose(joined[5800:], b)


def test_output_format_validation_and_encoding(tmp_path: Path, monkeypatch):
    import soundfile as sf

    from resona.audio import encode_audio_bytes, validate_output_format, write_audio_file

    for fmt in ("wav", "flac", "ogg", "mp3", "opus"):
        assert validate_output_format(fmt) == fmt

    assert validate_output_format("pcm", allow_pcm=True) == "pcm"

    with pytest.raises(ValueError):
        validate_output_format("aac")

    sr = 24000
    t = np.linspace(0.0, 0.1, int(sr * 0.1), dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    for fmt in ("wav", "flac", "ogg", "mp3", "opus"):
        out_file = tmp_path / f"sample.{fmt}"
        write_audio_file(out_file, wav, sr, fmt)
        assert out_file.exists()
        assert out_file.stat().st_size > 0

    wav_bytes = encode_audio_bytes(wav, sr, "wav")
    assert isinstance(wav_bytes, bytes)
    assert len(wav_bytes) > 44
    assert wav_bytes[:4] == b"RIFF"

    pcm_bytes = encode_audio_bytes(wav, sr, "pcm")
    assert isinstance(pcm_bytes, bytes)
    assert len(pcm_bytes) == len(wav) * 2

    monkeypatch.setattr(sf, "available_formats", lambda: {"WAV": "WAV (Microsoft)"})
    monkeypatch.setattr(sf, "available_subtypes", lambda fmt=None: {})
    monkeypatch.setattr(shutil, "which", lambda name: None)

    with pytest.raises(ValueError):
        validate_output_format("opus")


def test_audio_metadata_roundtrip_large_wav_and_non_resona(tmp_path: Path):
    import shlex

    import soundfile as sf

    import resona
    from resona.audio import (
        build_recreation_metadata,
        inspect_audio_file,
        read_audio_metadata,
        write_audio_file,
    )

    sr = 24000
    t = np.linspace(0.0, 0.1, int(sr * 0.1), dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    sample_text = "Hello world; it's a metadata test!"
    meta = build_recreation_metadata(
        mode="custom_voice",
        model_size="1.7B",
        text=sample_text,
        language="English",
        speaker="Ryan",
        profile="narrator",
        seed=42,
        temperature=0.7,
        normalize=True,
        trim_silence=False,
        format="wav",
        sample_rate=sr,
        duration_seconds=0.1,
    )

    assert meta["schema_version"] == 1
    assert meta["resona_version"] == resona.__version__
    assert isinstance(meta["created_at"], str) and meta["created_at"]
    assert meta["mode"] == "custom_voice"
    assert meta["model_size"] == "1.7B"
    assert meta["text"] == sample_text
    assert meta["profile"] == "narrator"
    assert meta["seed"] == 42
    assert meta["temperature"] == pytest.approx(0.7)
    assert meta["normalize"] is True
    assert meta["trim_silence"] is False
    assert "ref_audio" not in meta
    assert "voice" not in meta
    assert "instruct" not in meta

    cli_tokens = shlex.split(meta["recreate_cli"])
    assert cli_tokens[:2] == ["resona", "speak"]
    assert sample_text in cli_tokens
    assert "--seed" in cli_tokens and "42" in cli_tokens
    assert "--no-trim" in cli_tokens
    assert not ({"-o", "--out", "-d", "--output-dir"} & set(cli_tokens))

    for fmt in ("wav", "flac", "ogg", "opus", "mp3"):
        fmt_dir = tmp_path / f"fmt_{fmt}"
        fmt_dir.mkdir()
        out_file = fmt_dir / f"clip.{fmt}"
        fmt_meta = {**meta, "format": fmt}
        write_audio_file(out_file, wav, sr, fmt, metadata=fmt_meta)
        assert list(fmt_dir.iterdir()) == [out_file]

        read_back = read_audio_metadata(out_file)
        assert read_back == fmt_meta

        inspected = inspect_audio_file(out_file)
        assert inspected["has_resona_metadata"] is True
        assert inspected["metadata"] == fmt_meta
        assert inspected["format"] == fmt
        assert inspected["sample_rate"] > 0
        assert inspected["duration_seconds"] > 0
        assert inspected["size_bytes"] == out_file.stat().st_size

    # Exceeds libsndfile's ~2 KB WAV ICMT comment read buffer to exercise RIFF fallback.
    long_text = "Long narration sentence for WAV fallback. " * 90
    assert len(long_text.encode("utf-8")) > 3000
    large_meta = build_recreation_metadata(
        mode="custom_voice",
        model_size="1.7B",
        text=long_text,
        language="English",
        speaker="Ryan",
        format="wav",
        sample_rate=sr,
        duration_seconds=0.1,
    )
    large_wav = tmp_path / "large.wav"
    write_audio_file(large_wav, wav, sr, "wav", metadata=large_meta)
    assert read_audio_metadata(large_wav) == large_meta

    plain_wav = tmp_path / "plain.wav"
    sf.write(str(plain_wav), wav, sr)
    assert read_audio_metadata(plain_wav) is None
    plain_info = inspect_audio_file(plain_wav)
    assert plain_info["has_resona_metadata"] is False
    assert plain_info["metadata"] is None

    for name, comment in (
        ("plain_comment.wav", "Not JSON at all"),
        ("other_json.wav", '{"author": "external-tool"}'),
    ):
        other_wav = tmp_path / name
        with sf.SoundFile(str(other_wav), mode="w", samplerate=sr, channels=1, format="WAV") as handle:
            handle.comment = comment
            handle.write(wav)
        assert read_audio_metadata(other_wav) is None
        info = inspect_audio_file(other_wav)
        assert info["has_resona_metadata"] is False
        assert info["metadata"] is None

    with pytest.raises(FileNotFoundError):
        read_audio_metadata(tmp_path / "missing.wav")
    with pytest.raises(FileNotFoundError):
        inspect_audio_file(tmp_path / "missing.wav")
