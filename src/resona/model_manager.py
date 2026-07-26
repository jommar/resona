"""Lazy model loading with single-active-model management."""

import os
import sys
import io
import logging
import threading
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Optional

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

                self._model = Qwen3TTSModel.from_pretrained(
                    self._get_model_path(mode),
                    device_map=self._device,
                    dtype=torch.bfloat16,
                )
            self._current_mode = mode
            self._loaded = True
            logger.info("%s model loaded successfully", mode)
        finally:
            self._loading = False

    def get_model(self, mode: str):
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
