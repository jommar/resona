"""Transport-agnostic synthesis engine and thread-safe background job store."""

from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

from resona.audio import (
    AUDIO_CONTENT_TYPES,
    build_recreation_metadata,
    chunk_text,
    concatenate_audio,
    encode_audio_bytes,
    inspect_audio_file,
    validate_output_format,
    write_audio_file,
)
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
from resona.voices import VoiceStore, validate_voice_name

logger = logging.getLogger("resona")

DEFAULT_DESIGN_SAMPLE_TEXT = (
    "Hello, this is a clear reference recording to capture the natural tone and pacing of this voice."
)


def _write_audio_to_paths(
    wavs: list[Any],
    sr: int,
    paths: list[str],
    *,
    fmt: str = "wav",
    metadata_list: Optional[list[Optional[dict[str, Any]]]] = None,
) -> None:
    if not wavs:
        return
    metas = metadata_list if metadata_list is not None else [None] * len(wavs)
    with ThreadPoolExecutor(max_workers=min(len(wavs), 8)) as pool:
        futures = [
            pool.submit(write_audio_file, path, wav, sr, fmt, metadata=meta)
            for wav, path, meta in zip(wavs, paths, metas)
        ]
        for fut in as_completed(futures):
            fut.result()


def _expand_profile_fields(
    arguments: dict[str, Any],
    count: int,
    *,
    profiles_file: Optional[str | Path] = None,
) -> tuple[Any, Any, Any, Optional[list[str]]]:
    """Resolve optional profile field(s) while letting explicit arguments override."""
    speaker = arguments.get("speaker")
    language = arguments.get("language")
    instruct = arguments.get("instruct")
    profile_arg = arguments.get("profile")

    if profile_arg is None:
        return speaker, language, instruct, None

    if isinstance(profile_arg, str):
        if not profile_arg:
            return speaker, language, instruct, None
        profile = resolve_profile(profile_arg, profiles_file=profiles_file)
        if not speaker:
            speaker = [profile["speaker"]] * count
        if not language:
            language = [profile["language"]] * count
        if not instruct:
            instruct = [profile["instruct"]] * count
        return speaker, language, instruct, [profile_arg] * count

    if isinstance(profile_arg, list):
        if not profile_arg:
            return speaker, language, instruct, None
        if len(profile_arg) != count:
            raise ValueError(
                f"'profile' length ({len(profile_arg)}) must match 'text' length ({count})"
            )
        if not all(isinstance(name, str) and name for name in profile_arg):
            raise ValueError("'profile' elements must be non-empty strings")
        resolved = [resolve_profile(name, profiles_file=profiles_file) for name in profile_arg]
        if not speaker:
            speaker = [p["speaker"] for p in resolved]
        if not language:
            language = [p["language"] for p in resolved]
        if not instruct:
            instruct = [p["instruct"] for p in resolved]
        return speaker, language, instruct, list(profile_arg)

    raise ValueError("'profile' must be a profile name string or list of profile names")


def _validate_optional_bool(arguments: dict[str, Any], key: str, default: bool) -> bool:
    val = arguments.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValueError(f"'{key}' must be a boolean")
    return val


def _validate_generation_controls(arguments: dict[str, Any]) -> dict[str, Any]:
    controls: dict[str, Any] = {}

    seed = arguments.get("seed")
    if seed is not None:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("'seed' must be an integer")
        controls["seed"] = seed

    temperature = arguments.get("temperature")
    if temperature is not None:
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("'temperature' must be a number >= 0")
        controls["temperature"] = float(temperature)

    top_p = arguments.get("top_p")
    if top_p is not None:
        if (
            not isinstance(top_p, (int, float))
            or isinstance(top_p, bool)
            or not math.isfinite(top_p)
            or top_p <= 0
            or top_p > 1
        ):
            raise ValueError("'top_p' must be a number in (0, 1]")
        controls["top_p"] = float(top_p)

    top_k = arguments.get("top_k")
    if top_k is not None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("'top_k' must be an integer >= 0")
        controls["top_k"] = top_k

    repetition_penalty = arguments.get("repetition_penalty")
    if repetition_penalty is not None:
        if (
            not isinstance(repetition_penalty, (int, float))
            or isinstance(repetition_penalty, bool)
            or not math.isfinite(repetition_penalty)
            or repetition_penalty <= 0
        ):
            raise ValueError("'repetition_penalty' must be a number > 0")
        controls["repetition_penalty"] = float(repetition_penalty)

    max_new_tokens = arguments.get("max_new_tokens")
    if max_new_tokens is not None:
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
            raise ValueError("'max_new_tokens' must be an integer >= 1")
        controls["max_new_tokens"] = max_new_tokens

    return controls


def _build_model_gen_kwargs(norm: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    temperature = norm.get("temperature")
    if temperature is not None:
        if temperature == 0:
            kwargs["do_sample"] = False
            kwargs["subtalker_dosample"] = False
        else:
            kwargs["temperature"] = temperature
    if norm.get("top_p") is not None:
        kwargs["top_p"] = norm["top_p"]
    if norm.get("top_k") is not None:
        kwargs["top_k"] = norm["top_k"]
    if norm.get("repetition_penalty") is not None:
        kwargs["repetition_penalty"] = norm["repetition_penalty"]
    if norm.get("max_new_tokens") is not None:
        kwargs["max_new_tokens"] = norm["max_new_tokens"]
    return kwargs


def _expand_chunks(norm: dict[str, Any]) -> dict[str, list[Any]]:
    """Expand normalized utterance lists across chunk boundaries when chunk=True."""
    texts: list[str] = norm["text"]
    languages: list[str] = norm["language"]
    speakers: Optional[list[str]] = norm.get("speaker")
    instructs: Optional[list[str]] = norm.get("instruct")
    profiles: Optional[list[str]] = norm.get("profile")

    if not norm.get("chunk", False):
        return {
            "text": list(texts),
            "language": list(languages),
            "speaker": list(speakers) if speakers is not None else None,
            "instruct": list(instructs) if instructs is not None else None,
            "profile": list(profiles) if profiles is not None else None,
        }

    max_chars = norm["max_chars"]
    out_text: list[str] = []
    out_lang: list[str] = []
    out_spk: list[str] = []
    out_inst: list[str] = []
    out_prof: list[str] = []

    for idx, t in enumerate(texts):
        pieces = chunk_text(t, max_chars=max_chars) or [t]
        for piece in pieces:
            out_text.append(piece)
            out_lang.append(languages[idx])
            if speakers is not None:
                out_spk.append(speakers[idx])
            if instructs is not None:
                out_inst.append(instructs[idx])
            if profiles is not None:
                out_prof.append(profiles[idx])

    return {
        "text": out_text,
        "language": out_lang,
        "speaker": out_spk if speakers is not None else None,
        "instruct": out_inst if instructs is not None else None,
        "profile": out_prof if profiles is not None else None,
    }


def _output_file_count(norm: dict[str, Any]) -> int:
    if norm.get("concatenate", False):
        return 1
    if norm.get("chunk", False):
        max_chars = norm["max_chars"]
        return sum(max(1, len(chunk_text(t, max_chars=max_chars))) for t in norm["text"])
    return len(norm["text"])


class ResonaEngine:
    """Shared validation, output path resolution, and synchronous synthesis core."""

    def __init__(
        self,
        manager: ModelManager,
        config: Optional[ResonaConfig] = None,
        voice_store: Optional[VoiceStore] = None,
    ):
        self.manager = manager
        self.config = (
            config
            if config is not None
            else getattr(manager, "config", None) or ResonaConfig.from_env()
        )
        self.voice_store = (
            voice_store
            if voice_store is not None
            else VoiceStore(self.config.voices_dir)
        )

    def validate_generation_args(
        self,
        mode: str,
        arguments: dict[str, Any],
        *,
        allow_pcm: bool = False,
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

        output_dir = arguments.get("output_dir")
        if output_dir is not None and not isinstance(output_dir, str):
            raise ValueError("'output_dir' must be a string")

        chunk = _validate_optional_bool(arguments, "chunk", False)
        raw_max_chars = arguments.get("max_chars")
        if raw_max_chars is None:
            max_chars = 400
        else:
            if not isinstance(raw_max_chars, int) or isinstance(raw_max_chars, bool) or raw_max_chars < 20:
                raise ValueError("'max_chars' must be an integer >= 20")
            max_chars = raw_max_chars

        raw_concat = arguments.get("concatenate")
        if raw_concat is None:
            concatenate = bool(chunk)
        else:
            if not isinstance(raw_concat, bool):
                raise ValueError("'concatenate' must be a boolean")
            concatenate = raw_concat

        raw_pause_ms = arguments.get("pause_ms")
        if raw_pause_ms is None:
            pause_ms = 250
        else:
            if not isinstance(raw_pause_ms, int) or isinstance(raw_pause_ms, bool) or raw_pause_ms < 0:
                raise ValueError("'pause_ms' must be an integer >= 0")
            pause_ms = raw_pause_ms

        normalize = _validate_optional_bool(arguments, "normalize", self.config.normalize)
        trim_silence = _validate_optional_bool(arguments, "trim_silence", self.config.trim_silence)

        resolved_format = validate_output_format(
            arguments.get("format"),
            out_path=out_path,
            allow_pcm=allow_pcm,
        )

        controls = _validate_generation_controls(arguments)

        speaker = arguments.get("speaker")
        language = arguments.get("language")
        instruct = arguments.get("instruct")
        profile_names: Optional[list[str]] = None

        if mode == "custom_voice":
            speaker, language, instruct, profile_names = _expand_profile_fields(
                arguments,
                count,
                profiles_file=self.config.profiles_file,
            )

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
            "format": resolved_format,
            "normalize": normalize,
            "trim_silence": trim_silence,
            "chunk": chunk,
            "max_chars": max_chars,
            "concatenate": concatenate,
            "pause_ms": pause_ms,
            **controls,
        }
        if output_dir:
            normalized["output_dir"] = output_dir
        if out_path:
            normalized["out_path"] = out_path
        if profile_names is not None:
            normalized["profile"] = profile_names

        if out_path and _output_file_count(normalized) > 1:
            raise ValueError(
                "Cannot use 'out_path' with multiple utterances; use 'output_dir' instead."
            )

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
            voice = arguments.get("voice")
            ref_audio = arguments.get("ref_audio")
            ref_text = arguments.get("ref_text")
            x_vector_only = _validate_optional_bool(arguments, "x_vector_only_mode", False)

            if voice is not None and voice != "":
                if not isinstance(voice, str):
                    raise ValueError("'voice' must be a non-empty string for voice_clone")
                validated_voice = validate_voice_name(voice)
                if ref_audio is not None and ref_audio != "":
                    raise ValueError(
                        "Cannot specify both 'voice' and 'ref_audio' for voice_clone"
                    )
                normalized["voice"] = validated_voice
            else:
                if not isinstance(ref_audio, str) or not ref_audio:
                    raise ValueError(
                        "'ref_audio' (or saved 'voice') must be a non-empty string for voice_clone"
                    )
                if x_vector_only:
                    if ref_text is not None and not isinstance(ref_text, str):
                        raise ValueError("'ref_text' must be a string")
                    normalized["ref_audio"] = ref_audio
                    if ref_text:
                        normalized["ref_text"] = ref_text
                    normalized["x_vector_only_mode"] = True
                else:
                    if not isinstance(ref_text, str) or not ref_text:
                        raise ValueError(
                            "'ref_text' must be a non-empty string for voice_clone"
                        )
                    normalized["ref_audio"] = ref_audio
                    normalized["ref_text"] = ref_text
                    normalized["x_vector_only_mode"] = False

        return normalized

    def resolve_output_paths(
        self,
        mode: str,
        count: int,
        output_dir: Optional[str | Path] = None,
        out_path: Optional[str | Path] = None,
        *,
        fmt: str = "wav",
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
        ext = fmt.lstrip(".").lower() or "wav"
        return [str((base_dir / f"{mode}_{i}_{ts}.{ext}").resolve()) for i in range(count)]

    def _run_model_inference(
        self,
        mode: str,
        norm: dict[str, Any],
        expanded: dict[str, Any],
        *,
        voice_prompt: Optional[list[Any]] = None,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> tuple[list[Any], int]:
        gen_kwargs = _build_model_gen_kwargs(norm)
        seed = norm.get("seed")

        def _invoke(model: Any) -> tuple[list[Any], int]:
            if mode == "custom_voice":
                return model.generate_custom_voice(
                    text=expanded["text"],
                    language=expanded["language"],
                    speaker=expanded["speaker"],
                    instruct=expanded["instruct"],
                    **gen_kwargs,
                )
            if mode == "voice_design":
                return model.generate_voice_design(
                    text=expanded["text"],
                    language=expanded["language"],
                    instruct=expanded["instruct"],
                    **gen_kwargs,
                )
            if mode == "voice_clone":
                if voice_prompt is not None:
                    return model.generate_voice_clone(
                        text=expanded["text"],
                        language=expanded["language"],
                        voice_clone_prompt=voice_prompt,
                        **gen_kwargs,
                    )
                clone_kwargs: dict[str, Any] = {
                    "text": expanded["text"],
                    "language": expanded["language"],
                    "ref_audio": norm["ref_audio"],
                    **gen_kwargs,
                }
                if norm.get("x_vector_only_mode"):
                    clone_kwargs["x_vector_only_mode"] = True
                    if norm.get("ref_text"):
                        clone_kwargs["ref_text"] = norm["ref_text"]
                else:
                    clone_kwargs["ref_text"] = norm["ref_text"]
                return model.generate_voice_clone(**clone_kwargs)
            raise ValueError(f"Invalid mode '{mode}'")

        if on_stage is not None:
            on_stage("loading_model")

        with suppress_noise():
            with self.manager.use_model(mode) as model:
                if on_stage is not None:
                    on_stage("generating")
                if seed is not None:
                    import torch

                    devices = (
                        list(range(torch.cuda.device_count()))
                        if torch.cuda.is_available()
                        else []
                    )
                    with torch.random.fork_rng(devices=devices, enabled=True):
                        torch.manual_seed(seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(seed)
                        return _invoke(model)
                return _invoke(model)

    def _post_process_waveforms(
        self,
        wavs: list[Any],
        sr: int,
        norm: dict[str, Any],
    ) -> list[Any]:
        normalize = norm["normalize"]
        trim_silence = norm["trim_silence"]
        if norm.get("concatenate", False):
            trimmed = [
                post_process_audio(w, sr, normalize=False, trim_silence=trim_silence)
                for w in wavs
            ]
            joined = concatenate_audio(trimmed, sr, pause_ms=norm["pause_ms"])
            return [
                post_process_audio(joined, sr, normalize=normalize, trim_silence=False)
            ]
        return [
            post_process_audio(w, sr, normalize=normalize, trim_silence=trim_silence)
            for w in wavs
        ]

    def _build_metadata_for_outputs(
        self,
        mode: str,
        norm: dict[str, Any],
        expanded: dict[str, Any],
        processed: list[Any],
        sr: int,
    ) -> list[dict[str, Any]]:
        fmt = norm["format"]
        is_concat = bool(norm.get("concatenate", False))
        is_chunk = bool(norm.get("chunk", False))

        metas: list[dict[str, Any]] = []
        for idx, wav in enumerate(processed):
            duration_seconds = round(len(wav) / sr, 4) if sr > 0 else 0.0
            if is_concat:
                text_val = "\n\n".join(norm["text"])
                lang_val = norm["language"][0]
                speaker_val = norm["speaker"][0] if norm.get("speaker") else None
                profile_val = norm["profile"][0] if norm.get("profile") else None
                instruct_val = (
                    norm["instruct"][0]
                    if norm.get("instruct") and norm["instruct"][0]
                    else None
                )
            else:
                text_val = expanded["text"][idx]
                lang_val = expanded["language"][idx]
                speaker_val = expanded["speaker"][idx] if expanded.get("speaker") else None
                profile_val = expanded["profile"][idx] if expanded.get("profile") else None
                instruct_val = (
                    expanded["instruct"][idx]
                    if expanded.get("instruct") and expanded["instruct"][idx]
                    else None
                )

            meta = build_recreation_metadata(
                mode=mode,
                model_size=self.manager.model_size,
                text=text_val,
                language=lang_val,
                speaker=speaker_val,
                profile=profile_val,
                instruct=instruct_val,
                voice=norm.get("voice"),
                ref_audio=norm.get("ref_audio"),
                ref_text=norm.get("ref_text"),
                x_vector_only_mode=True if norm.get("x_vector_only_mode") else None,
                seed=norm.get("seed"),
                temperature=norm.get("temperature"),
                top_p=norm.get("top_p"),
                top_k=norm.get("top_k"),
                repetition_penalty=norm.get("repetition_penalty"),
                max_new_tokens=norm.get("max_new_tokens"),
                normalize=norm["normalize"],
                trim_silence=norm["trim_silence"],
                chunk=True if is_chunk else None,
                max_chars=norm["max_chars"] if is_chunk else None,
                concatenate=is_concat if (is_chunk or is_concat) else None,
                pause_ms=norm["pause_ms"] if is_concat else None,
                format=fmt,
                sample_rate=sr,
                duration_seconds=duration_seconds,
            )
            metas.append(meta)
        return metas

    def synthesize(
        self,
        mode: str,
        arguments: dict[str, Any],
        files: Optional[list[str]] = None,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        norm = self.validate_generation_args(mode, arguments)
        voice_prompt: Optional[list[Any]] = None
        if mode == "voice_clone" and norm.get("voice"):
            voice_prompt, _ = self.voice_store.load_prompt(
                norm["voice"],
                expected_model_size=self.manager.model_size,
            )

        expanded = _expand_chunks(norm)
        output_count = 1 if norm.get("concatenate", False) else len(expanded["text"])
        target_files = (
            list(files)
            if files is not None
            else self.resolve_output_paths(
                mode,
                count=output_count,
                output_dir=norm.get("output_dir"),
                out_path=norm.get("out_path"),
                fmt=norm["format"],
            )
        )

        wavs, sr = self._run_model_inference(
            mode,
            norm,
            expanded,
            voice_prompt=voice_prompt,
            on_stage=on_stage,
        )
        processed = self._post_process_waveforms(wavs, sr, norm)
        metadata_list = self._build_metadata_for_outputs(mode, norm, expanded, processed, sr)

        if on_stage is not None:
            on_stage("writing_files")

        _write_audio_to_paths(
            processed,
            sr,
            target_files,
            fmt=norm["format"],
            metadata_list=metadata_list,
        )

        file_metadata: dict[str, dict[str, Any]] = {}
        for path, wav in zip(target_files, processed):
            duration_seconds = round(len(wav) / sr, 4) if sr > 0 else 0.0
            file_metadata[path] = {
                "duration_seconds": duration_seconds,
                "sample_rate": sr,
                "format": norm["format"],
                "size_bytes": Path(path).stat().st_size,
            }

        return {
            "files": target_files,
            "total": len(target_files),
            "sample_rate": sr,
            "format": norm["format"],
            "file_metadata": file_metadata,
        }

    def synthesize_in_memory(
        self,
        mode: str,
        arguments: dict[str, Any],
        *,
        response_format: Optional[str] = None,
    ) -> dict[str, Any]:
        req = dict(arguments)
        if response_format is not None:
            req["format"] = response_format
        if req.get("concatenate") is None:
            req["concatenate"] = True
        norm = self.validate_generation_args(mode, req, allow_pcm=True)

        voice_prompt: Optional[list[Any]] = None
        if mode == "voice_clone" and norm.get("voice"):
            voice_prompt, _ = self.voice_store.load_prompt(
                norm["voice"],
                expected_model_size=self.manager.model_size,
            )

        expanded = _expand_chunks(norm)
        wavs, sr = self._run_model_inference(
            mode,
            norm,
            expanded,
            voice_prompt=voice_prompt,
        )
        processed = self._post_process_waveforms(wavs, sr, norm)
        wav = processed[0]
        fmt = norm["format"]
        duration_seconds = round(len(wav) / sr, 4) if sr > 0 else 0.0

        meta = None
        if fmt != "pcm":
            meta = self._build_metadata_for_outputs(mode, norm, expanded, [wav], sr)[0]

        audio_bytes = encode_audio_bytes(wav, sr, fmt, metadata=meta)
        return {
            "audio": audio_bytes,
            "format": fmt,
            "content_type": AUDIO_CONTENT_TYPES[fmt],
            "sample_rate": sr,
            "duration_seconds": duration_seconds,
            "size_bytes": len(audio_bytes),
        }

    def save_voice(
        self,
        name: str,
        *,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        x_vector_only_mode: bool = False,
        instruct: Optional[str] = None,
        sample_text: Optional[str] = None,
        language: str = "English",
    ) -> dict[str, Any]:
        validated_name = validate_voice_name(name)
        if not isinstance(x_vector_only_mode, bool):
            raise ValueError("'x_vector_only_mode' must be a boolean")
        if ref_audio is not None and not isinstance(ref_audio, str):
            raise ValueError("'ref_audio' must be a string")
        if instruct is not None and not isinstance(instruct, str):
            raise ValueError("'instruct' must be a string")

        has_ref_audio = bool(ref_audio and ref_audio.strip())
        has_instruct = bool(instruct and instruct.strip())
        if has_ref_audio and has_instruct:
            raise ValueError("Specify either 'ref_audio' or 'instruct', not both.")
        if not has_ref_audio and not has_instruct:
            raise ValueError("Must specify either 'ref_audio' or 'instruct' to save a voice.")

        if has_ref_audio:
            if not x_vector_only_mode and (not isinstance(ref_text, str) or not ref_text.strip()):
                raise ValueError(
                    "'ref_text' is required when saving a voice from 'ref_audio' "
                    "unless x_vector_only_mode=True."
                )
            with suppress_noise():
                with self.manager.use_model("voice_clone") as model:
                    prompt_kwargs: dict[str, Any] = {
                        "ref_audio": ref_audio,
                        "x_vector_only_mode": x_vector_only_mode,
                    }
                    if ref_text:
                        prompt_kwargs["ref_text"] = ref_text
                    prompt_items = model.create_voice_clone_prompt(**prompt_kwargs)

            return self.voice_store.save_prompt(
                validated_name,
                prompt_items,
                model_size=self.manager.model_size,
                source_mode="voice_clone",
                language=language or None,
                ref_text=ref_text or None,
            )

        if not isinstance(language, str) or language not in LANGUAGES:
            raise ValueError(
                f"Invalid language '{language}'. Valid languages: {', '.join(LANGUAGES)}"
            )
        available = MODEL_MAP.get(self.manager.model_size, {})
        if available and "voice_design" not in available:
            raise ValueError(
                f"Mode 'voice_design' is not available at {self.manager.model_size}. "
                f"Available: {list(available.keys())}."
            )

        effective_text = (
            sample_text.strip()
            if isinstance(sample_text, str) and sample_text.strip()
            else DEFAULT_DESIGN_SAMPLE_TEXT
        )

        with suppress_noise():
            with self.manager.use_model("voice_design") as design_model:
                wavs, sr = design_model.generate_voice_design(
                    text=[effective_text],
                    language=[language],
                    instruct=[instruct],
                )

        ref_wav = post_process_audio(
            wavs[0],
            sr,
            normalize=self.config.normalize,
            trim_silence=self.config.trim_silence,
        )

        with suppress_noise():
            with self.manager.use_model("voice_clone") as clone_model:
                prompt_items = clone_model.create_voice_clone_prompt(
                    ref_audio=(ref_wav, sr),
                    ref_text=effective_text,
                    x_vector_only_mode=False,
                )

        return self.voice_store.save_prompt(
            validated_name,
            prompt_items,
            model_size=self.manager.model_size,
            source_mode="voice_design",
            instruct=instruct,
            language=language,
            ref_text=effective_text,
            ref_audio=(ref_wav, sr),
        )

    def list_voices(self) -> list[dict[str, Any]]:
        return self.voice_store.list_voices()

    def delete_voice(self, name: str) -> dict[str, Any]:
        validated = validate_voice_name(name)
        self.voice_store.delete_voice(validated)
        return {"status": "deleted", "name": validated}

    def unload(self) -> dict[str, Any]:
        return self.manager.unload()

    def inspect_audio(self, path: str | Path) -> dict[str, Any]:
        return inspect_audio_file(path)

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
        return filter_profiles(
            tag=tag,
            language=language,
            profiles_file=self.config.profiles_file,
        )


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

    def _evict_expired_locked(self, now: float) -> int:
        stale: list[str] = []
        for path, entry in self._jobs.items():
            if entry.get("status") in ("done", "error"):
                ref_ts = entry.get("_completed", entry.get("_created", 0.0))
            else:
                ref_ts = entry.get("_created", 0.0)
            if now - ref_ts > self._ttl_seconds:
                stale.append(path)
        for path in stale:
            del self._jobs[path]
        return len(stale)

    def _cleanup_stale_jobs(self) -> None:
        while True:
            time.sleep(300)
            now = time.time()
            with self._lock:
                removed = self._evict_expired_locked(now)
            if removed:
                logger.debug("Cleaned up %d stale job(s)", removed)

    def _set_status(
        self,
        files: list[str],
        status: str,
        error: Optional[str] = None,
        file_metadata: Optional[dict[str, dict[str, Any]]] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            for path in files:
                entry = self._jobs.get(path)
                if entry is None:
                    entry = {"_created": now}
                    self._jobs[path] = entry
                entry["status"] = status
                if status in ("done", "error"):
                    entry["_completed"] = now
                if error is not None:
                    entry["error"] = error
                if file_metadata is not None and path in file_metadata:
                    entry.update(file_metadata[path])

    def submit_generation(
        self,
        mode: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        norm = self.engine.validate_generation_args(mode, arguments)
        files = self.engine.resolve_output_paths(
            mode,
            count=_output_file_count(norm),
            output_dir=norm.get("output_dir"),
            out_path=norm.get("out_path"),
            fmt=norm["format"],
        )

        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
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
            result = self.engine.synthesize(
                mode,
                norm,
                files=files,
                on_stage=lambda stage: self._set_status(files, stage),
            )
            self._set_status(
                files,
                "done",
                file_metadata=result.get("file_metadata"),
            )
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
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            for path in paths:
                if path in self._jobs:
                    entry = {
                        k: v
                        for k, v in self._jobs[path].items()
                        if not k.startswith("_")
                    }
                    results[path] = entry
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
        return results

    def unload(self) -> dict[str, Any]:
        return self.engine.unload()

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
