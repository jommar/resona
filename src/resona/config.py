"""Environment-backed runtime configuration for Resona."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Optional


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes")


@dataclass
class ResonaConfig:
    model_size: str = "1.7B"
    device: str = "cuda:0"
    output_dir: Path = Path("output")
    torch_compile: bool = False
    compile_mode: str = "reduce-overhead"
    normalize: bool = True
    trim_silence: bool = True
    max_idle_seconds: float = 30.0
    idle_check_ms: float = 5000.0
    attn_impl: Optional[str] = None
    warmup: bool = True

    @classmethod
    def from_env(cls, **overrides: Any) -> "ResonaConfig":
        valid_names = {f.name for f in fields(cls)}
        unknown = set(overrides) - valid_names
        if unknown:
            raise TypeError(f"Unknown config override(s): {sorted(unknown)}")

        attn_env = os.environ.get("RESONA_ATTN_IMPL", "").strip()
        values: dict[str, Any] = {
            "model_size": os.environ.get("RESONA_MODEL_SIZE", "1.7B"),
            "device": os.environ.get("RESONA_DEVICE", "cuda:0"),
            "output_dir": Path(
                os.environ.get("RESONA_OUTPUT_DIR", str(Path.cwd() / "output"))
            ),
            "torch_compile": _parse_bool(os.environ.get("RESONA_TORCH_COMPILE", "")),
            "compile_mode": os.environ.get("RESONA_COMPILE_MODE", "reduce-overhead"),
            "normalize": _parse_bool(os.environ.get("RESONA_NORMALIZE", "1")),
            "trim_silence": _parse_bool(os.environ.get("RESONA_TRIM_SILENCE", "1")),
            "max_idle_seconds": float(os.environ.get("RESONA_MAX_IDLE_SECONDS", "30")),
            "idle_check_ms": float(os.environ.get("RESONA_IDLE_CHECK_MS", "5000")),
            "attn_impl": attn_env or None,
            "warmup": _parse_bool(os.environ.get("RESONA_WARMUP", "1")),
        }

        for key, value in overrides.items():
            if value is None:
                continue
            if key == "output_dir":
                values[key] = Path(value)
            elif key in ("max_idle_seconds", "idle_check_ms"):
                values[key] = float(value)
            else:
                values[key] = value

        return cls(**values)
