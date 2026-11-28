"""Persistent saved voice clone prompt storage using safetensors and JSON."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from resona.config import default_voices_dir

VOICE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
VALID_SOURCE_MODES = ("voice_clone", "voice_design")


def validate_voice_name(name: str) -> str:
    """Validate a saved voice name against path traversal and invalid characters."""
    if not isinstance(name, str) or not VOICE_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid voice name {name!r}. Must match {VOICE_NAME_RE.pattern} "
            "(1-64 chars, starting with ASCII alphanumeric, containing only letters, digits, '.', '_', '-')."
        )
    return name


class VoiceStore:
    """File-backed store for named voice clone prompts under a voices directory."""

    def __init__(self, voices_dir: Path | str | None = None) -> None:
        if voices_dir is None:
            self.voices_dir = default_voices_dir()
        else:
            self.voices_dir = Path(voices_dir).expanduser()

    def voice_dir(self, name: str) -> Path:
        validated = validate_voice_name(name)
        base = self.voices_dir.resolve()
        target = (base / validated).resolve()
        if not target.is_relative_to(base) or target == base:
            raise ValueError(f"Invalid voice name {name!r}: escapes voices directory.")
        return target

    def exists(self, name: str) -> bool:
        target = self.voice_dir(name)
        return (target / "meta.json").is_file() and (target / "prompt.safetensors").is_file()

    def list_voices(self) -> list[dict[str, Any]]:
        """List saved voice metadata using stdlib only."""
        if not self.voices_dir.is_dir():
            return []

        base = self.voices_dir.resolve()
        voices: list[dict[str, Any]] = []
        for entry in sorted(self.voices_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or not VOICE_NAME_RE.fullmatch(entry.name):
                continue
            resolved = entry.resolve()
            if not resolved.is_relative_to(base) or resolved == base:
                continue
            meta_path = resolved / "meta.json"
            if not meta_path.is_file():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                voices.append(meta)
        return voices

    def save_prompt(
        self,
        name: str,
        prompt_items: Any,
        *,
        model_size: str,
        source_mode: str = "voice_clone",
        instruct: Optional[str] = None,
        language: Optional[str] = None,
        ref_text: Optional[str] = None,
        ref_audio: Optional[tuple[Any, int]] = None,
    ) -> dict[str, Any]:
        """Persist a voice clone prompt using safetensors (no pickle) and JSON metadata."""
        validated_name = validate_voice_name(name)
        if source_mode not in VALID_SOURCE_MODES:
            raise ValueError(
                f"Invalid source_mode {source_mode!r}. Expected one of: {', '.join(VALID_SOURCE_MODES)}."
            )
        if not isinstance(model_size, str) or not model_size.strip():
            raise ValueError("model_size must be a non-empty string.")

        if isinstance(prompt_items, (list, tuple)):
            if not prompt_items:
                raise ValueError("prompt_items must not be empty.")
            item = prompt_items[0]
        else:
            item = prompt_items
        if item is None or getattr(item, "ref_spk_embedding", None) is None:
            raise ValueError("prompt_items must contain a VoiceClonePromptItem with ref_spk_embedding.")

        from safetensors.torch import save_file

        tensors = {
            "ref_spk_embedding": item.ref_spk_embedding.detach().cpu().contiguous(),
        }
        ref_code = getattr(item, "ref_code", None)
        if ref_code is not None:
            tensors["ref_code"] = ref_code.detach().cpu().contiguous()

        target = self.voice_dir(validated_name)
        target.mkdir(parents=True, exist_ok=True)

        prompt_path = target / "prompt.safetensors"
        save_file(tensors, str(prompt_path))

        ref_wav_path = target / "ref.wav"
        has_ref_audio = False
        if ref_audio is not None:
            import soundfile as sf

            wav, sr = ref_audio
            sf.write(str(ref_wav_path), wav, sr, format="WAV")
            has_ref_audio = True
        elif ref_wav_path.exists():
            ref_wav_path.unlink()

        x_vector_only = bool(getattr(item, "x_vector_only_mode", False))
        icl_mode = bool(getattr(item, "icl_mode", not x_vector_only))
        effective_ref_text = ref_text if ref_text is not None else getattr(item, "ref_text", None)

        meta: dict[str, Any] = {
            "name": validated_name,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_mode": source_mode,
            "x_vector_only_mode": x_vector_only,
            "icl_mode": icl_mode,
            "ref_text": effective_ref_text,
            "instruct": instruct,
            "language": language,
            "model_size": model_size,
            "has_ref_code": ref_code is not None,
            "has_ref_audio": has_ref_audio,
        }
        (target / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return meta

    def load_prompt(
        self,
        name: str,
        *,
        expected_model_size: Optional[str] = None,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Load a saved voice prompt as [VoiceClonePromptItem] plus metadata."""
        validated_name = validate_voice_name(name)
        target = self.voice_dir(validated_name)
        meta_path = target / "meta.json"
        prompt_path = target / "prompt.safetensors"

        if not meta_path.is_file() or not prompt_path.is_file():
            raise FileNotFoundError(f"Saved voice {validated_name!r} not found.")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_model_size = meta.get("model_size")
        if expected_model_size is not None and saved_model_size != expected_model_size:
            raise ValueError(
                f"Saved voice {validated_name!r} was created with model_size={saved_model_size!r}, "
                f"which is incompatible with expected model_size={expected_model_size!r}."
            )

        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
        from safetensors.torch import load_file

        tensors = load_file(str(prompt_path), device="cpu")
        if "ref_spk_embedding" not in tensors:
            raise ValueError(f"Saved voice {validated_name!r} is missing ref_spk_embedding tensor.")

        x_vector_only = bool(meta.get("x_vector_only_mode", False))
        icl_mode = bool(meta.get("icl_mode", not x_vector_only))
        item = VoiceClonePromptItem(
            ref_code=tensors.get("ref_code"),
            ref_spk_embedding=tensors["ref_spk_embedding"],
            x_vector_only_mode=x_vector_only,
            icl_mode=icl_mode,
            ref_text=meta.get("ref_text"),
        )
        return [item], meta

    def delete_voice(self, name: str) -> None:
        """Delete a saved voice directory."""
        validated_name = validate_voice_name(name)
        target = self.voice_dir(validated_name)
        if not target.exists():
            raise FileNotFoundError(f"Saved voice {validated_name!r} not found.")
        shutil.rmtree(target)
