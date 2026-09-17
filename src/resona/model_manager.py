"""Lazy model loading with single-active-model management, inference optimizations, and audio post-processing."""

import os
import tempfile
import logging
import threading
import time
import wave
import struct
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Optional

import numpy as np

from resona.profiles import PROFILES

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

for lib in ("qwen_tts", "transformers", "huggingface_hub", "gradio", "sox", "absl", "torch"):
    logging.getLogger(lib).setLevel(logging.WARNING)

import warnings
warnings.filterwarnings("ignore", message=".*flash-attn.*")
warnings.filterwarnings("ignore", message=".*pad_token_id.*")
warnings.filterwarnings("ignore", message=".*sox.*")

logger = logging.getLogger("resona")

# ---------------------------------------------------------------------------
# Inference optimizations — environment-controlled feature flags
# ---------------------------------------------------------------------------

_RESONA_COMPILE = os.environ.get("RESONA_TORCH_COMPILE", "").lower() in ("1", "true", "yes")
_RESONA_COMPILE_MODE = os.environ.get("RESONA_COMPILE_MODE", "reduce-overhead")
_RESONA_NORMALIZE = os.environ.get("RESONA_NORMALIZE", "1").lower() in ("1", "true", "yes")
_RESONA_TRIM_SILENCE = os.environ.get("RESONA_TRIM_SILENCE", "1").lower() in ("1", "true", "yes")
_RESONA_MAX_IDLE = float(os.environ.get("RESONA_MAX_IDLE_SECONDS", "30"))
_RESONA_IDLE_CHECK_MS = float(os.environ.get("RESONA_IDLE_CHECK_MS", "5000"))


def _detect_attn_impl():
    """Return the best available attention implementation, or None for default."""
    explicit = os.environ.get("RESONA_ATTN_IMPL", "")
    if explicit:
        return explicit
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except ImportError:
        pass
    return None  # use model default (usually "sdpa" on modern torch)


def post_process_audio(wav, sr, target_rms=0.1):
    """Apply RMS normalization and silence trimming to a waveform.

    Returns a float32 numpy array.
    """
    wav = np.asarray(wav, dtype=np.float32).copy()

    if _RESONA_TRIM_SILENCE:
        threshold = 0.01 * np.max(np.abs(wav))
        if threshold > 0:
            non_silent = np.where(np.abs(wav) > threshold)[0]
            if len(non_silent) > 0:
                pad = max(int(sr * 0.05), 1)  # 50 ms padding
                start = max(0, non_silent[0] - pad)
                end = min(len(wav), non_silent[-1] + pad + 1)
                wav = wav[start:end]

    if _RESONA_NORMALIZE:
        rms = np.sqrt(np.mean(wav ** 2))
        if rms > 0:
            wav = wav * (target_rms / rms)
        peak = np.max(np.abs(wav))
        if peak > 0.99:
            wav = wav / peak * 0.99

    return wav

MODEL_MAP = {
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

SPEAKERS = {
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

LANGUAGES = [
    "English", "Chinese", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
    "Auto",
]


def _write_silent_wav(path: str, duration_s: float = 0.8, sr: int = 16000):
    """Write a silent mono 16-bit WAV file for voice_clone warmup."""
    n_samples = int(sr * duration_s)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))


class suppress_noise:
    """Thread-safe stdout/stderr suppression for library calls."""

    def __init__(self):
        self._devnull = None
        self._out_ctx = None
        self._err_ctx = None

    def __enter__(self):
        self._devnull = open(os.devnull, "w")
        self._out_ctx = redirect_stdout(self._devnull)
        self._err_ctx = redirect_stderr(self._devnull)
        self._out_ctx.__enter__()
        self._err_ctx.__enter__()
        return self

    def __exit__(self, *args):
        self._err_ctx.__exit__(*args)
        self._out_ctx.__exit__(*args)
        self._devnull.close()


class ModelManager:
    def __init__(self):
        self._model = None
        self._current_mode: Optional[str] = None
        self._loading: bool = False
        self._loaded: bool = False
        self._lock = threading.Lock()
        self._size = os.environ.get("RESONA_MODEL_SIZE", "1.7B")
        self._device = os.environ.get("RESONA_DEVICE", "cuda:0")
        self._output_dir = Path(
            os.environ.get("RESONA_OUTPUT_DIR", str(Path.cwd() / "output"))
        )
        self._last_use = time.monotonic()
        if _RESONA_MAX_IDLE > 0:
            threading.Thread(target=self._idle_monitor, name="resona-idle-unload", daemon=True).start()
            logger.info(
                "Idle unload enabled: unloading after %.0fs idle (check every %.0fms)",
                _RESONA_MAX_IDLE, _RESONA_IDLE_CHECK_MS,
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
    def model_size(self) -> str:
        return self._size

    @property
    def idle_seconds(self) -> float:
        return _RESONA_MAX_IDLE

    def _touch(self):
        self._last_use = time.monotonic()

    def _unload(self):
        with self._lock:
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
            logger.info("Model unloaded after %.0fs idle", _RESONA_MAX_IDLE)

    def _idle_monitor(self):
        while True:
            time.sleep(_RESONA_IDLE_CHECK_MS / 1000.0)
            if self._loading:
                continue
            if self._loaded and time.monotonic() - self._last_use >= _RESONA_MAX_IDLE:
                self._unload()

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

    def _load_model(self, mode: str):
        self._loading = True
        self._loaded = False
        logger.info("Loading %s model: %s", mode, self._get_model_path(mode))
        try:
            with suppress_noise():
                import torch
                from qwen_tts import Qwen3TTSModel

                load_kwargs: dict = {
                    "device_map": self._device,
                    "dtype": torch.bfloat16,
                }
                attn = _detect_attn_impl()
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
                            "loading with default attention", attn,
                        )
                        load_kwargs.pop("attn_implementation", None)
                        self._model = Qwen3TTSModel.from_pretrained(
                            self._get_model_path(mode),
                            **load_kwargs,
                        )
                    else:
                        raise

                if _RESONA_COMPILE:
                    target = getattr(self._model, "model", self._model)
                    if hasattr(target, "forward"):
                        try:
                            compiled = torch.compile(
                                target, mode=_RESONA_COMPILE_MODE,
                            )
                            if target is self._model:
                                self._model = compiled
                            else:
                                self._model.model = compiled
                            logger.info(
                                "Model compiled with mode=%s", _RESONA_COMPILE_MODE,
                            )
                        except Exception as exc:
                            logger.warning("torch.compile failed: %s", exc)

                self._warmup(mode)

            self._current_mode = mode
            self._loaded = True
            logger.info("%s model loaded successfully", mode)
        finally:
            self._loading = False

    def _warmup(self, mode: str):
        """Run a tiny inference to warm CUDA kernels and avoid first-call latency."""
        logger.info("Running warmup for %s", mode)

        def _run():
            if mode == "custom_voice":
                self._model.generate_custom_voice(
                    text=["warmup"], language=["Auto"],
                    speaker=["Ryan"], instruct=[""],
                )
            elif mode == "voice_design":
                self._model.generate_voice_design(
                    text=["warmup"], language=["Auto"],
                    instruct=["neutral"],
                )
            elif mode == "voice_clone":
                with tempfile.NamedTemporaryFile(
                    suffix=".wav", prefix="resona_warmup_", delete=True,
                ) as tmp:
                    _write_silent_wav(tmp.name, duration_s=0.8, sr=16000)
                    self._model.generate_voice_clone(
                        text=["warmup"], language=["Auto"],
                        ref_audio=tmp.name, ref_text="warmup",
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

    def get_model(self, mode: str):
        self._touch()
        with self._lock:
            if self._current_mode != mode:
                if self._model is not None:
                    del self._model
                    self._model = None
                    self._loaded = False
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                self._load_model(mode)
            return self._model

    def preload(self, mode: str):
        return self.get_model(mode)

    def get_speakers(self):
        return SPEAKERS

    def get_languages(self):
        return LANGUAGES

    def get_profiles(self):
        return PROFILES
