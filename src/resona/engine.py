"""Transport-agnostic synthesis engine and thread-safe background job store."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

from resona.catalog import (
    LANGUAGES,
    MODEL_MAP,
    SPEAKERS,
    VALID_MODES,
    filter_profiles,
    resolve_profile,
)
from resona.config import ResonaConfig
from resona.model_manager import ModelManager, post_process_audio, suppress_noise

logger = logging.getLogger("resona")


def _write_audio_to_paths(wavs, sr: int, paths: list[str]) -> None:
    import soundfile as sf

    if not wavs:
        return
    with ThreadPoolExecutor(max_workers=min(len(wavs), 8)) as pool:
        futures = [
            pool.submit(sf.write, path, wav, sr)
            for wav, path in zip(wavs, paths)
        ]
        for fut in as_completed(futures):
            fut.result()


def _expand_profile_fields(
    arguments: dict[str, Any],
    count: int,
) -> tuple[Any, Any, Any]:
    """Resolve optional profile field(s) while letting explicit arguments override."""
    speaker = arguments.get("speaker")
    language = arguments.get("language")
    instruct = arguments.get("instruct")
    profile_arg = arguments.get("profile")

    if profile_arg is None:
        return speaker, language, instruct

    if isinstance(profile_arg, str):
        if not profile_arg:
            return speaker, language, instruct
        profile = resolve_profile(profile_arg)
        if not speaker:
            speaker = [profile["speaker"]] * count
        if not language:
            language = [profile["language"]] * count
        if not instruct:
            instruct = [profile["instruct"]] * count
        return speaker, language, instruct

    if isinstance(profile_arg, list):
        if not profile_arg:
            return speaker, language, instruct
        if len(profile_arg) != count:
            raise ValueError(
                f"'profile' length ({len(profile_arg)}) must match 'text' length ({count})"
            )
        if not all(isinstance(name, str) and name for name in profile_arg):
            raise ValueError("'profile' elements must be non-empty strings")
        resolved = [resolve_profile(name) for name in profile_arg]
        if not speaker:
            speaker = [p["speaker"] for p in resolved]
        if not language:
            language = [p["language"] for p in resolved]
        if not instruct:
            instruct = [p["instruct"] for p in resolved]
        return speaker, language, instruct

    raise ValueError("'profile' must be a profile name string or list of profile names")


class ResonaEngine:
    """Shared validation, output path resolution, and synchronous synthesis core."""

    def __init__(
        self,
        manager: ModelManager,
        config: Optional[ResonaConfig] = None,
    ):
        self.manager = manager
        self.config = (
            config
            if config is not None
            else getattr(manager, "config", None) or ResonaConfig.from_env()
        )

    def validate_generation_args(
        self,
        mode: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(mode, str) or mode not in VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Valid modes: {', '.join(VALID_MODES)}"
            )

        text = arguments.get("text", [])
        if not text or not isinstance(text, list) or not all(isinstance(t, str) for t in text):
            raise ValueError("'text' must be a non-empty array of strings")

        count = len(text)
        raw_out_path = arguments.get("out_path")
        raw_output_path = arguments.get("output_path")
        if raw_out_path is not None and not isinstance(raw_out_path, str):
            raise ValueError("'out_path' must be a string")
        if raw_output_path is not None and not isinstance(raw_output_path, str):
            raise ValueError("'output_path' must be a string")
        out_path = raw_out_path or raw_output_path
        if out_path and count > 1:
            raise ValueError(
                "Cannot use 'out_path' with multiple utterances; use 'output_dir' instead."
            )

        output_dir = arguments.get("output_dir")
        if output_dir is not None and not isinstance(output_dir, str):
            raise ValueError("'output_dir' must be a string")

        speaker = arguments.get("speaker")
        language = arguments.get("language")
        instruct = arguments.get("instruct")

        if mode == "custom_voice":
            speaker, language, instruct = _expand_profile_fields(arguments, count)

        if not language or not isinstance(language, list):
            raise ValueError("'language' must be a non-empty array of strings")
        if len(language) != count:
            raise ValueError(
                f"'text' length ({count}) must match 'language' length ({len(language)})"
            )
        for i, lang in enumerate(language):
            if not isinstance(lang, str) or lang not in LANGUAGES:
                idx_suffix = f" at index {i}" if count > 1 else ""
                raise ValueError(
                    f"Invalid language '{lang}'{idx_suffix}. "
                    f"Valid languages: {', '.join(LANGUAGES)}"
                )

        normalized: dict[str, Any] = {
            "text": list(text),
            "language": list(language),
        }
        if output_dir:
            normalized["output_dir"] = output_dir
        if out_path:
            normalized["out_path"] = out_path

        if mode == "custom_voice":
            if not speaker or not isinstance(speaker, list):
                raise ValueError("'speaker' must be a non-empty array of strings")
            if len(speaker) != count:
                raise ValueError(
                    f"'speaker' length ({len(speaker)}) must match 'text' length ({count})"
                )
            for i, spk in enumerate(speaker):
                if not isinstance(spk, str) or spk not in SPEAKERS:
                    idx_suffix = f" at index {i}" if count > 1 else ""
                    raise ValueError(
                        f"Invalid speaker '{spk}'{idx_suffix}. "
                        f"Valid speakers: {', '.join(SPEAKERS)}"
                    )
            if instruct is not None and instruct != []:
                if (
                    not isinstance(instruct, list)
                    or len(instruct) != count
                    or not all(isinstance(item, str) for item in instruct)
                ):
                    raise ValueError(
                        f"'instruct' must be an array of {count} strings"
                    )
                normalized["instruct"] = list(instruct)
            else:
                normalized["instruct"] = [""] * count
            normalized["speaker"] = list(speaker)

        elif mode == "voice_design":
            if (
                not instruct
                or not isinstance(instruct, list)
                or not all(isinstance(item, str) for item in instruct)
            ):
                raise ValueError("'instruct' must be a non-empty array of strings")
            if len(instruct) != count:
                raise ValueError(
                    f"'instruct' length ({len(instruct)}) must match 'text' length ({count})"
                )
            normalized["instruct"] = list(instruct)

        elif mode == "voice_clone":
            ref_audio = arguments.get("ref_audio")
            ref_text = arguments.get("ref_text")
            if not isinstance(ref_audio, str) or not ref_audio:
                raise ValueError("'ref_audio' must be a non-empty string for voice_clone")
            if not isinstance(ref_text, str) or not ref_text:
                raise ValueError("'ref_text' must be a non-empty string for voice_clone")
            normalized["ref_audio"] = ref_audio
            normalized["ref_text"] = ref_text

        return normalized

    def resolve_output_paths(
        self,
        mode: str,
        count: int,
        output_dir: Optional[str | Path] = None,
        out_path: Optional[str | Path] = None,
    ) -> list[str]:
        if out_path is not None and str(out_path) != "":
            if count > 1:
                raise ValueError(
                    "Cannot use 'out_path' with multiple utterances; use 'output_dir' instead."
                )
            target = Path(out_path).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            return [str(target)]

        base_dir = (
            Path(output_dir).resolve()
            if output_dir is not None and str(output_dir) != ""
            else self.manager.output_dir.resolve()
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        return [str((base_dir / f"{mode}_{i}_{ts}.wav").resolve()) for i in range(count)]

    def synthesize(
        self,
        mode: str,
        arguments: dict[str, Any],
        files: Optional[list[str]] = None,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        norm = self.validate_generation_args(mode, arguments)
        target_files = (
            list(files)
            if files is not None
            else self.resolve_output_paths(
                mode,
                count=len(norm["text"]),
                output_dir=norm.get("output_dir"),
                out_path=norm.get("out_path"),
            )
        )

        if on_stage is not None:
            on_stage("loading_model")

        with suppress_noise():
            with self.manager.use_model(mode) as model:
                if on_stage is not None:
                    on_stage("generating")

                if mode == "custom_voice":
                    wavs, sr = model.generate_custom_voice(
                        text=norm["text"],
                        language=norm["language"],
                        speaker=norm["speaker"],
                        instruct=norm["instruct"],
                    )
                elif mode == "voice_design":
                    wavs, sr = model.generate_voice_design(
                        text=norm["text"],
                        language=norm["language"],
                        instruct=norm["instruct"],
                    )
                elif mode == "voice_clone":
                    wavs, sr = model.generate_voice_clone(
                        text=norm["text"],
                        language=norm["language"],
                        ref_audio=norm["ref_audio"],
                        ref_text=norm["ref_text"],
                    )
                else:
                    raise ValueError(f"Invalid mode '{mode}'")

        processed = [
            post_process_audio(
                w,
                sr,
                normalize=self.config.normalize,
                trim_silence=self.config.trim_silence,
            )
            for w in wavs
        ]

        if on_stage is not None:
            on_stage("writing_files")

        _write_audio_to_paths(processed, sr, target_files)
        return {
            "files": target_files,
            "total": len(target_files),
            "sample_rate": sr,
        }

    def model_status(self) -> dict[str, Any]:
        return {
            "loaded": self.manager.is_loaded,
            "loading": self.manager.is_loading,
            "mode": self.manager.current_mode,
            "size": self.manager.model_size,
            "idle_after_seconds": self.manager.idle_seconds,
            "error": getattr(self.manager, "last_error", None),
        }

    def get_speakers(self) -> dict[str, dict[str, str]]:
        return SPEAKERS

    def get_languages(self) -> list[str]:
        return LANGUAGES

    def get_profiles(
        self,
        tag: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict[str, dict]:
        return filter_profiles(tag=tag, language=language)


class JobStore:
    """Thread-safe background job tracker for MCP and HTTP server modes."""

    def __init__(
        self,
        engine: ResonaEngine,
        max_workers: int = 2,
        ttl_seconds: float = 1800.0,
        start_cleanup: bool = False,
    ):
        self.engine = engine
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._cleanup_thread: Optional[threading.Thread] = None

        if start_cleanup:
            self.start_cleanup_thread()

    def start_cleanup_thread(self) -> None:
        with self._lock:
            if self._cleanup_thread is not None and self._cleanup_thread.is_alive():
                return
            self._cleanup_thread = threading.Thread(
                target=self._cleanup_stale_jobs,
                name="resona-job-cleanup",
                daemon=True,
            )
            self._cleanup_thread.start()

    def _cleanup_stale_jobs(self) -> None:
        while True:
            time.sleep(300)
            now = time.time()
            with self._lock:
                stale = [
                    p
                    for p, entry in self._jobs.items()
                    if now - entry.get("_created", 0) > self._ttl_seconds
                ]
                for p in stale:
                    del self._jobs[p]
            if stale:
                logger.debug("Cleaned up %d stale job(s)", len(stale))

    def _set_status(
        self,
        files: list[str],
        status: str,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            for path in files:
                entry = self._jobs.get(path)
                if entry is None:
                    entry = {"_created": time.time()}
                    self._jobs[path] = entry
                entry["status"] = status
                if error is not None:
                    entry["error"] = error

    def submit_generation(
        self,
        mode: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        norm = self.engine.validate_generation_args(mode, arguments)
        files = self.engine.resolve_output_paths(
            mode,
            count=len(norm["text"]),
            output_dir=norm.get("output_dir"),
            out_path=norm.get("out_path"),
        )

        now = time.time()
        with self._lock:
            for path in files:
                self._jobs[path] = {"status": "pending", "_created": now}

        self._executor.submit(self._run_generation, mode, norm, files)

        return {
            "files": files,
            "total": len(files),
            "message": (
                "Generation started in the background. "
                "Files are NOT ready yet — use check_job with the file paths "
                "to wait until status is 'done' before playing or using them."
            ),
        }

    def _run_generation(
        self,
        mode: str,
        norm: dict[str, Any],
        files: list[str],
    ) -> None:
        try:
            self.engine.synthesize(
                mode,
                norm,
                files=files,
                on_stage=lambda stage: self._set_status(files, stage),
            )
            self._set_status(files, "done")
        except Exception as exc:
            logger.exception("Background generation failed for %s", mode)
            self._set_status(files, "error", error=str(exc))

    def check_job(
        self,
        paths: list[str],
        *,
        allowed_fallback_dir: Optional[Path] = None,
    ) -> dict[str, dict[str, Any]]:
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(p, str) and p for p in paths)
        ):
            raise ValueError("'paths' must be a non-empty array of non-empty strings")

        fallback_root = allowed_fallback_dir.resolve() if allowed_fallback_dir is not None else None
        results: dict[str, dict[str, Any]] = {}
        to_delete: list[str] = []
        with self._lock:
            for path in paths:
                if path in self._jobs:
                    entry = {
                        k: v
                        for k, v in self._jobs[path].items()
                        if k != "_created"
                    }
                    results[path] = entry
                    if entry.get("status") in ("done", "error"):
                        to_delete.append(path)
                else:
                    candidate = Path(path)
                    if fallback_root is not None:
                        if not candidate.resolve().is_relative_to(fallback_root):
                            results[path] = {"status": "unknown"}
                            continue
                    if candidate.exists():
                        results[path] = {"status": "done"}
                    else:
                        results[path] = {"status": "pending"}
            for path in to_delete:
                self._jobs.pop(path, None)
        return results

    def submit_preload(self, mode: str = "custom_voice") -> dict[str, Any]:
        if not isinstance(mode, str) or mode not in VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Valid modes: {', '.join(VALID_MODES)}"
            )
        size = self.engine.manager.model_size
        available = MODEL_MAP.get(size, {})
        if available and mode not in available:
            raise ValueError(
                f"Mode '{mode}' not available at {size}. "
                f"Available: {list(available.keys())}."
            )

        if self.engine.manager.is_loading:
            return {
                "status": "already_loading",
                "mode": self.engine.manager.current_mode or mode,
            }
        if self.engine.manager.is_loaded and self.engine.manager.current_mode == mode:
            return {
                "status": "already_loaded",
                "mode": mode,
            }

        if hasattr(self.engine.manager, "clear_last_error"):
            self.engine.manager.clear_last_error()
        self._executor.submit(self._run_preload, mode)
        return {
            "status": "loading_started",
            "mode": mode,
        }

    def _run_preload(self, mode: str) -> None:
        try:
            with suppress_noise():
                self.engine.manager.preload(mode)
        except Exception:
            logger.exception("Preload failed for %s", mode)
