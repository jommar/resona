"""Stdlib-only catalog of models, speakers, languages, and voice profile helpers."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Optional

from resona.profiles import PROFILES

DEFAULT_PROFILES_FILENAMES: tuple[str, ...] = ("profiles.toml", "profiles.json")

VALID_MODES: tuple[str, ...] = ("custom_voice", "voice_design", "voice_clone")

MODEL_MAP: dict[str, dict[str, str]] = {
    "0.6B": {
        "custom_voice": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "voice_clone": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    },
    "1.7B": {
        "custom_voice": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "voice_design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "voice_clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    },
}

SPEAKERS: dict[str, dict[str, str]] = {
    "Ryan": {
        "gender": "male",
        "description": "Dynamic male voice with strong rhythmic drive",
        "native": "English",
    },
    "Aiden": {
        "gender": "male",
        "description": "Sunny American male voice with clear midrange",
        "native": "English",
    },
    "Vivian": {
        "gender": "female",
        "description": "Bright, edgy young female voice",
        "native": "Chinese",
    },
    "Serena": {
        "gender": "female",
        "description": "Warm, gentle young female voice",
        "native": "Chinese",
    },
    "Uncle_Fu": {
        "gender": "male",
        "description": "Seasoned male voice with low, mellow timbre",
        "native": "Chinese",
    },
    "Dylan": {
        "gender": "male",
        "description": "Youthful Beijing male voice",
        "native": "Chinese (Beijing Dialect)",
    },
    "Eric": {
        "gender": "male",
        "description": "Lively Chengdu male voice",
        "native": "Chinese (Sichuan Dialect)",
    },
    "Ono_Anna": {
        "gender": "female",
        "description": "Playful Japanese female voice",
        "native": "Japanese",
    },
    "Sohee": {
        "gender": "female",
        "description": "Warm Korean female voice with rich emotion",
        "native": "Korean",
    },
}

LANGUAGES: list[str] = [
    "English",
    "Chinese",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
    "Auto",
]


def _resolve_profiles_file(profiles_file: Optional[str | Path] = None) -> Optional[Path]:
    """Locate the configured or default user profiles file, if present."""
    if profiles_file is not None:
        raw = str(profiles_file).strip()
        if raw:
            candidate = Path(raw).expanduser()
            return candidate if candidate.is_file() else None

    env_path = os.environ.get("RESONA_PROFILES_FILE", "").strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        return candidate if candidate.is_file() else None

    config_dir = Path.home() / ".config" / "resona"
    for filename in DEFAULT_PROFILES_FILENAMES:
        candidate = config_dir / filename
        if candidate.is_file():
            return candidate
    return None


def _read_profiles_file(path: Path) -> dict:
    """Parse a TOML or JSON user profiles file into a top-level mapping."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".toml":
            with path.open("rb") as fh:
                data = tomllib.load(fh)
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            raise ValueError(
                f"Unsupported profiles file format '{path.suffix}' for '{path}'. "
                "Expected .toml or .json."
            )
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse profiles file '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Profiles file '{path}' must contain a top-level mapping.")
    return data


def _validate_user_profile(name: str, entry: object) -> dict:
    """Validate a single user-defined profile against SPEAKERS and LANGUAGES."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Profile name must be a non-empty string.")
    if not isinstance(entry, dict):
        raise ValueError(f"Profile '{name}' must be a mapping.")

    speaker = entry.get("speaker")
    if not isinstance(speaker, str) or speaker not in SPEAKERS:
        available = ", ".join(sorted(SPEAKERS))
        raise ValueError(
            f"Profile '{name}' has invalid speaker {speaker!r}. "
            f"Available speakers: {available}"
        )

    language = entry.get("language")
    if not isinstance(language, str) or language not in LANGUAGES:
        available = ", ".join(LANGUAGES)
        raise ValueError(
            f"Profile '{name}' has invalid language {language!r}. "
            f"Available languages: {available}"
        )

    instruct = entry.get("instruct", "")
    if not isinstance(instruct, str):
        raise ValueError(f"Profile '{name}' field 'instruct' must be a string.")

    description = entry.get("description", "")
    if not isinstance(description, str):
        raise ValueError(f"Profile '{name}' field 'description' must be a string.")

    raw_tags = entry.get("tags", [])
    if not isinstance(raw_tags, (list, tuple)) or not all(
        isinstance(t, str) for t in raw_tags
    ):
        raise ValueError(f"Profile '{name}' field 'tags' must be a list of strings.")

    return {
        "speaker": speaker,
        "language": language,
        "instruct": instruct,
        "description": description,
        "tags": list(raw_tags),
    }


def load_all_profiles(profiles_file: Optional[str | Path] = None) -> dict[str, dict]:
    """Return built-in profiles merged with validated user-defined profiles."""
    merged: dict[str, dict] = {name: dict(profile) for name, profile in PROFILES.items()}
    path = _resolve_profiles_file(profiles_file)
    if path is None:
        return merged

    raw_profiles = _read_profiles_file(path)
    for name, entry in raw_profiles.items():
        merged[name] = _validate_user_profile(name, entry)
    return merged


def resolve_profile(name: str, profiles_file: Optional[str | Path] = None) -> dict:
    """Return a copy of the named voice profile or raise ValueError."""
    profiles = load_all_profiles(profiles_file=profiles_file)
    if name not in profiles:
        available = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown profile '{name}'. Available profiles: {available}")
    return dict(profiles[name])


def filter_profiles(
    tag: Optional[str] = None,
    language: Optional[str] = None,
    profiles_file: Optional[str | Path] = None,
) -> dict[str, dict]:
    """Filter merged profiles by optional tag and/or language."""
    tag_needle = tag.lower() if tag else None
    lang_needle = language.lower() if language else None

    matched: dict[str, dict] = {}
    for name, profile in load_all_profiles(profiles_file=profiles_file).items():
        if lang_needle and profile.get("language", "").lower() != lang_needle:
            continue
        if tag_needle:
            tags = [t.lower() for t in profile.get("tags", ())]
            if tag_needle not in tags:
                continue
        matched[name] = profile
    return matched
