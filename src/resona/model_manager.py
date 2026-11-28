"""Lazy model loading with single-active-model management, inference optimizations, and audio post-processing."""

from __future__ import annotations

import logging
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import warnings
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np

from resona.catalog import LANGUAGES, MODEL_MAP, SPEAKERS, VALID_MODES, load_all_profiles
from resona.config import ResonaConfig
from resona.profiles import PROFILES

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

for lib in ("qwen_tts", "transformers", "huggingface_hub", "gradio", "sox", "absl", "torch"):
    logging.getLogger(lib).setLevel(logging.WARNING)

warnings.filterwarnings("ignore", message=".*flash-attn.*")
warnings.filterwarnings("ignore", message=".*pad_token_id.*")
warnings.filterwarnings("ignore", message=".*sox.*")

logger = logging.getLogger("resona")

__all__ = [
    "LANGUAGES",
    "MODEL_MAP",
    "PROFILES",
    "SPEAKERS",
    "VALID_MODES",
    "ModelManager",
    "post_process_audio",
    "suppress_noise",
]


def _detect_attn_impl(explicit: Optional[str] = None) -> Optional[str]:
    """Return the best available attention implementation, or None for default."""
    if explicit:
        return explicit
    env_explicit = os.environ.get("RESONA_ATTN_IMPL", "").strip()
    if env_explicit:
        return env_explicit
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except ImportError:
        pass
    return None


def post_process_audio(
    wav,
    sr: int,
    target_rms: float = 0.1,
    normalize: Optional[bool] = None,
    trim_silence: Optional[bool] = None,
):
    """Apply optional silence trimming and RMS normalization to a waveform.

    Returns a float32 numpy array.
    """
    if normalize is None or trim_silence is None:
        cfg = ResonaConfig.from_env()
        if normalize is None:
            normalize = cfg.normalize
        if trim_silence is None:
            trim_silence = cfg.trim_silence

    wav = np.asarray(wav, dtype=np.float32).copy()

    if trim_silence:
        threshold = 0.01 * np.max(np.abs(wav))
        if threshold > 0:
            non_silent = np.where(np.abs(wav) > threshold)[0]
            if len(non_silent) > 0:
                pad = max(int(sr * 0.05), 1)
                start = max(0, non_silent[0] - pad)
                end = min(len(wav), non_silent[-1] + pad + 1)
                wav = wav[start:end]

    if normalize:
        rms = np.sqrt(np.mean(wav ** 2))
        if rms > 0:
            wav = wav * (target_rms / rms)
        peak = np.max(np.abs(wav))
        if peak > 0.99:
            wav = wav / peak * 0.99

    return wav


def _write_silent_wav(path: str, duration_s: float = 0.8, sr: int = 16000) -> None:
    """Write a silent mono 16-bit WAV file for voice_clone warmup."""
    n_samples = int(sr * duration_s)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))


_suppress_lock = threading.Lock()
_suppress_count = 0
_suppress_stdout_proxy: Optional["_ThreadLocalStreamProxy"] = None
_suppress_stderr_proxy: Optional["_ThreadLocalStreamProxy"] = None
_suppressed_threads = threading.local()


class _ThreadLocalStreamProxy:
    """Proxy stream that suppresses writes only on threads inside suppress_noise."""

    def __init__(self, wrapped):
        self._wrapped = wrapped

    def _is_suppressed(self) -> bool:
        return getattr(_suppressed_threads, "depth", 0) > 0

    def write(self, s):
        if self._is_suppressed():
            return len(s)
        return self._wrapped.write(s)

    def writelines(self, lines):
        if self._is_suppressed():
            return None
        return self._wrapped.writelines(lines)

    def flush(self):
        if self._is_suppressed():
            return None
        return self._wrapped.flush()

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


class suppress_noise:
    """Thread-safe, thread-local stdout/stderr suppression for library calls."""

    def __enter__(self):
        global _suppress_count, _suppress_stdout_proxy, _suppress_stderr_proxy
        with _suppress_lock:
            if _suppress_count == 0:
                if not isinstance(sys.stdout, _ThreadLocalStreamProxy):
                    _suppress_stdout_proxy = _ThreadLocalStreamProxy(sys.stdout)
                    sys.stdout = _suppress_stdout_proxy
                if not isinstance(sys.stderr, _ThreadLocalStreamProxy):
                    _suppress_stderr_proxy = _ThreadLocalStreamProxy(sys.stderr)
                    sys.stderr = _suppress_stderr_proxy
            _suppress_count += 1
        _suppressed_threads.depth = getattr(_suppressed_threads, "depth", 0) + 1
        return self

    def __exit__(self, *args):
        global _suppress_count, _suppress_stdout_proxy, _suppress_stderr_proxy
        depth = getattr(_suppressed_threads, "depth", 0)
        if depth > 0:
            _suppressed_threads.depth = depth - 1
        with _suppress_lock:
            if _suppress_count <= 0:
                return
            _suppress_count -= 1
            if _suppress_count == 0:
                if _suppress_stdout_proxy is not None and sys.stdout is _suppress_stdout_proxy:
                    sys.stdout = _suppress_stdout_proxy._wrapped
                if _suppress_stderr_proxy is not None and sys.stderr is _suppress_stderr_proxy:
                    sys.stderr = _suppress_stderr_proxy._wrapped
                _suppress_stdout_proxy = None
                _suppress_stderr_proxy = None


def _quiet_import_sox_if_missing() -> None:
    """Pre-import upstream `sox` with OS stderr muted when the `sox` binary is absent."""
    if "sox" in sys.modules or shutil.which("sox") is not None:
        return
    try:
        sys.stderr.flush()
    except Exception:
        pass
    try:
        stderr_fd = sys.__stderr__.fileno() if sys.__stderr__ is not None else 2
        saved_fd = os.dup(stderr_fd)
    except (OSError, ValueError, AttributeError):
        return
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            try:
                import sox  # noqa: F401
            except ImportError:
                pass
    finally:
        os.dup2(saved_fd, stderr_fd)
        os.close(saved_fd)


class ModelManager:
    def __init__(
        self,
        config: Optional[ResonaConfig] = None,
        enable_idle_unload: Optional[bool] = None,
    ):
        self.config = config if config is not None else ResonaConfig.from_env()
        self._model = None
        self._current_mode: Optional[str] = None
        self._loading: bool = False
        self._loaded: bool = False
        self._last_error: Optional[str] = None
        self._active_inferences: int = 0
        self._lock = threading.Condition(threading.Lock())
        self._size = self.config.model_size
        self._device = self.config.device
        self._output_dir = Path(self.config.output_dir)
        self._last_use = time.monotonic()

        should_unload = (
            self.config.max_idle_seconds > 0
            if enable_idle_unload is None
            else (enable_idle_unload and self.config.max_idle_seconds > 0)
        )
        if should_unload:
            threading.Thread(
                target=self._idle_monitor,
                name="resona-idle-unload",
                daemon=True,
            ).start()
            logger.info(
                "Idle unload enabled: unloading after %.0fs idle (check every %.0fms)",
                self.config.max_idle_seconds,
                self.config.idle_check_ms,
            )

    @property
    def output_dir(self) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        return self._output_dir

    @property
    def current_mode(self) -> Optional[str]:
        return self._current_mode

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_loading(self) -> bool:
        return self._loading

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def clear_last_error(self) -> None:
        self._last_error = None

    @property
    def model_size(self) -> str:
        return self._size

    @property
    def idle_seconds(self) -> float:
        return self.config.max_idle_seconds

    def _touch(self) -> None:
        self._last_use = time.monotonic()

    def _unload_locked(self, reason: str = "idle") -> None:
        if self._model is None and not self._loaded:
            return
        self._model = None
        self._current_mode = None
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if reason == "idle":
            logger.info("Model unloaded after %.0fs idle", self.config.max_idle_seconds)
        else:
            logger.info("Model unloaded (%s)", reason)

    def _unload(self) -> None:
        with self._lock:
            if self._active_inferences > 0:
                return
            self._unload_locked()

    def unload(self) -> dict:
        """Unload the active model from memory/VRAM if idle."""
        if self._loading:
            return {
                "status": "busy",
                "mode": self._current_mode,
                "loading": True,
                "active_inferences": self._active_inferences,
            }
        with self._lock:
            if self._loading or self._active_inferences > 0:
                return {
                    "status": "busy",
                    "mode": self._current_mode,
                    "loading": self._loading,
                    "active_inferences": self._active_inferences,
                }
            if self._model is None and not self._loaded:
                return {"status": "already_unloaded"}
            previous_mode = self._current_mode
            self._unload_locked(reason="on-demand")
            return {
                "status": "unloaded",
                "previous_mode": previous_mode,
            }

    def _idle_monitor(self) -> None:
        while True:
            time.sleep(self.config.idle_check_ms / 1000.0)
            with self._lock:
                if self._loading or self._active_inferences > 0:
                    continue
                if (
                    self._loaded
                    and time.monotonic() - self._last_use >= self.config.max_idle_seconds
                ):
                    self._unload_locked()

    def _get_model_path(self, mode: str) -> str:
        models = MODEL_MAP.get(self._size, {})
        if mode not in models:
            available = list(models.keys())
            raise ValueError(
                f"Mode '{mode}' not available at {self._size}. "
                f"Available: {available}. Try RESONA_MODEL_SIZE=1.7B."
            )
        env_key = f"RESONA_MODEL_{mode.upper()}_PATH"
        return os.environ.get(env_key, models[mode])

    def _load_model(self, mode: str) -> None:
        self._loading = True
        self._loaded = False
        self._last_error = None
        try:
            logger.info("Loading %s model: %s", mode, self._get_model_path(mode))
            with suppress_noise():
                import torch
                if "qwen_tts" not in sys.modules and not logger.isEnabledFor(logging.INFO):
                    _quiet_import_sox_if_missing()
                from qwen_tts import Qwen3TTSModel

                is_cpu = str(self._device).strip().lower().startswith("cpu")
                dtype = torch.float32 if is_cpu else torch.bfloat16

                load_kwargs: dict = {
                    "device_map": self._device,
                    "dtype": dtype,
                }
                attn = _detect_attn_impl(self.config.attn_impl)
                if attn:
                    load_kwargs["attn_implementation"] = attn
                    logger.info("Using attention implementation: %s", attn)

                try:
                    self._model = Qwen3TTSModel.from_pretrained(
                        self._get_model_path(mode),
                        **load_kwargs,
                    )
                except TypeError:
                    if attn:
                        logger.warning(
                            "attn_implementation='%s' not supported by qwen-tts, "
                            "loading with default attention",
                            attn,
                        )
                        load_kwargs.pop("attn_implementation", None)
                        self._model = Qwen3TTSModel.from_pretrained(
                            self._get_model_path(mode),
                            **load_kwargs,
                        )
                    else:
                        raise

                if self.config.torch_compile:
                    target = getattr(self._model, "model", self._model)
                    if hasattr(target, "forward"):
                        try:
                            compiled = torch.compile(
                                target,
                                mode=self.config.compile_mode,
                            )
                            if target is self._model:
                                self._model = compiled
                            else:
                                self._model.model = compiled
                            logger.info(
                                "Model compiled with mode=%s",
                                self.config.compile_mode,
                            )
                        except Exception as exc:
                            logger.warning("torch.compile failed: %s", exc)

                if self.config.warmup:
                    self._warmup(mode)

            self._current_mode = mode
            self._loaded = True
            self._touch()
            logger.info("%s model loaded successfully", mode)
        except Exception as exc:
            self._last_error = str(exc)
            raise
        finally:
            self._loading = False

    def _warmup(self, mode: str) -> None:
        """Run a tiny inference to warm CUDA kernels and avoid first-call latency."""
        logger.info("Running warmup for %s", mode)

        def _run():
            if mode == "custom_voice":
                self._model.generate_custom_voice(
                    text=["warmup"],
                    language=["Auto"],
                    speaker=["Ryan"],
                    instruct=[""],
                )
            elif mode == "voice_design":
                self._model.generate_voice_design(
                    text=["warmup"],
                    language=["Auto"],
                    instruct=["neutral"],
                )
            elif mode == "voice_clone":
                with tempfile.NamedTemporaryFile(
                    suffix=".wav",
                    prefix="resona_warmup_",
                    delete=True,
                ) as tmp:
                    _write_silent_wav(tmp.name, duration_s=0.8, sr=16000)
                    self._model.generate_voice_clone(
                        text=["warmup"],
                        language=["Auto"],
                        ref_audio=tmp.name,
                        ref_text="warmup",
                    )

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _run()
                end.record()
                torch.cuda.synchronize()
                elapsed = start.elapsed_time(end)
                logger.info("Warmup completed in %.0f ms", elapsed)
            else:
                _run()
                logger.info("Warmup completed")
        except Exception as exc:
            logger.warning("Warmup skipped: %s", exc)

    def _ensure_model_locked(self, mode: str) -> None:
        while self._current_mode != mode or self._model is None:
            if self._active_inferences > 0:
                self._lock.wait()
                continue
            if self._model is not None:
                del self._model
                self._model = None
                self._loaded = False
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._load_model(mode)
            break

    @contextmanager
    def use_model(self, mode: str):
        """Hold an exclusive inference lease on the model so inference and unload never race."""
        with self._lock:
            while self._active_inferences > 0:
                self._lock.wait()
            self._touch()
            self._ensure_model_locked(mode)
            self._active_inferences += 1
            model = self._model
        try:
            yield model
        finally:
            with self._lock:
                self._active_inferences -= 1
                self._touch()
                if self._active_inferences == 0:
                    self._lock.notify_all()

    def get_model(self, mode: str):
        with self._lock:
            self._touch()
            self._ensure_model_locked(mode)
            return self._model

    def preload(self, mode: str):
        return self.get_model(mode)

    def get_speakers(self):
        return SPEAKERS

    def get_languages(self):
        return LANGUAGES

    def get_profiles(self):
        return load_all_profiles(self.config.profiles_file)
