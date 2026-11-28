"""Stdlib-only catalog of models, speakers, languages, and voice profile helpers."""

from __future__ import annotations

from typing import Optional

from resona.profiles import PROFILES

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


def resolve_profile(name: str) -> dict:
    """Return a copy of the named voice profile or raise ValueError."""
    if name not in PROFILES:
        available = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unknown profile '{name}'. Available profiles: {available}")
    return dict(PROFILES[name])


def filter_profiles(
    tag: Optional[str] = None,
    language: Optional[str] = None,
) -> dict[str, dict]:
    """Filter PROFILES by optional tag and/or language."""
    tag_needle = tag.lower() if tag else None
    lang_needle = language.lower() if language else None

    matched: dict[str, dict] = {}
    for name, profile in PROFILES.items():
        if lang_needle and profile.get("language", "").lower() != lang_needle:
            continue
        if tag_needle:
            tags = [t.lower() for t in profile.get("tags", ())]
            if tag_needle not in tags:
                continue
        matched[name] = profile
    return matched
