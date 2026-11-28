"""Shared test fakes and helpers for offline Resona tests."""

from __future__ import annotations

import contextlib
import socket
import threading
import time
import wave
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest


class FakeTTSModel:
    """Deterministic in-memory stand-in for Qwen3TTSModel."""

    def __init__(self, sample_rate: int = 24000, delay_s: float = 0.0, fail_with: Exception | None = None):
        self.sample_rate = sample_rate
        self.delay_s = delay_s
        self.fail_with = fail_with
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _make_wavs(self, count: int) -> list[np.ndarray]:
        t = np.linspace(0.0, 0.1, int(self.sample_rate * 0.1), dtype=np.float32)
        tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        return [tone.copy() for _ in range(count)]

    def _run(self, method: str, kwargs: dict[str, Any]):
        self.calls.append((method, dict(kwargs)))
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.fail_with is not None:
            raise self.fail_with
        return self._make_wavs(len(kwargs["text"])), self.sample_rate

    def generate_custom_voice(self, **kwargs):
        return self._run("generate_custom_voice", kwargs)

    def generate_voice_design(self, **kwargs):
        return self._run("generate_voice_design", kwargs)

    def generate_voice_clone(self, **kwargs):
        return self._run("generate_voice_clone", kwargs)


class FakeModelManager:
    """In-memory ModelManager stand-in with no GPU or weight loading."""

    def __init__(self, output_dir: Path, model: FakeTTSModel | None = None, config: Any = None):
        self._output_dir = Path(output_dir)
        self._model = model or FakeTTSModel()
        self.config = config
        self._loaded = False
        self._loading = False
        self._current_mode: str | None = None
        self._size = getattr(config, "model_size", "1.7B") if config is not None else "1.7B"
        self._idle_seconds = getattr(config, "max_idle_seconds", 30.0) if config is not None else 30.0
        self.used_modes: list[str] = []
        self.preloaded_modes: list[str] = []

    @property
    def output_dir(self) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        return self._output_dir

    @property
    def current_mode(self) -> str | None:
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
        return self._idle_seconds

    @contextlib.contextmanager
    def use_model(self, mode: str):
        self.used_modes.append(mode)
        self._current_mode = mode
        self._loaded = True
        yield self._model

    def get_model(self, mode: str):
        self.used_modes.append(mode)
        self._current_mode = mode
        self._loaded = True
        return self._model

    def preload(self, mode: str):
        self.preloaded_modes.append(mode)
        self._current_mode = mode
        self._loaded = True
        return self._model


def write_test_wav(path: Path, duration_s: float = 0.1, sample_rate: int = 16000) -> Path:
    n_samples = int(sample_rate * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))
    return path


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def run_asgi_server(asgi_app):
    """Run a Starlette ASGI app on an ephemeral localhost port for HTTP integration tests."""
    import uvicorn

    port = find_free_port()
    config = uvicorn.Config(asgi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started, "Test HTTP server failed to start"

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.fixture
def fake_model() -> FakeTTSModel:
    return FakeTTSModel()


@pytest.fixture
def fake_manager(tmp_path: Path, fake_model: FakeTTSModel) -> FakeModelManager:
    return FakeModelManager(output_dir=tmp_path / "out", model=fake_model)
