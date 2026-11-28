"""Shared test fakes and helpers for offline Resona tests."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import struct
import sys
import threading
import time
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import pytest

_T = TypeVar("_T")


def make_sine_tone(
    sample_rate: int = 24000,
    duration_s: float = 0.1,
    freq_hz: float = 440.0,
    amplitude: float = 0.25,
) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), dtype=np.float32)
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def make_padded_tone(
    sample_rate: int = 24000,
    *,
    pad_s: float = 0.5,
    duration_s: float = 0.1,
    amplitude: float = 0.25,
    dc: bool = False,
) -> np.ndarray:
    silence = np.zeros(int(sample_rate * pad_s), dtype=np.float32)
    if dc:
        signal = np.full(int(sample_rate * duration_s), amplitude, dtype=np.float32)
    else:
        signal = make_sine_tone(
            sample_rate=sample_rate,
            duration_s=duration_s,
            amplitude=amplitude,
        )
    return np.concatenate([silence, signal, silence])


def make_prompt_item(
    *,
    ref_text: str | None = None,
    x_vector_only_mode: bool = False,
):
    import torch
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

    ref_code = None if x_vector_only_mode else torch.arange(8, dtype=torch.long).reshape(1, 8)
    ref_spk = torch.linspace(0.1, 1.6, 16, dtype=torch.float32).reshape(1, 16)
    return VoiceClonePromptItem(
        ref_code=ref_code,
        ref_spk_embedding=ref_spk,
        x_vector_only_mode=x_vector_only_mode,
        icl_mode=not x_vector_only_mode,
        ref_text=ref_text,
    )


@dataclass
class _FakeVoiceClonePromptItem:
    ref_code: Any = None
    ref_spk_embedding: Any = None
    x_vector_only_mode: bool = False
    icl_mode: bool = True
    ref_text: str | None = None


def install_fake_qwen(
    monkeypatch: pytest.MonkeyPatch,
    model_or_factory: Any,
    *,
    set_env: bool = False,
) -> None:
    """Register opt-in qwen_tts stub modules into sys.modules via monkeypatch."""
    from_pretrained = (
        model_or_factory
        if callable(model_or_factory)
        else (lambda *args, **kwargs: model_or_factory)
    )

    fake_qwen = types.ModuleType("qwen_tts")
    fake_qwen.__path__ = []
    fake_qwen.Qwen3TTSModel = types.SimpleNamespace(from_pretrained=from_pretrained)

    fake_inference = types.ModuleType("qwen_tts.inference")
    fake_inference.__path__ = []

    fake_model_mod = types.ModuleType("qwen_tts.inference.qwen3_tts_model")
    fake_model_mod.VoiceClonePromptItem = _FakeVoiceClonePromptItem

    fake_qwen.inference = fake_inference
    fake_inference.qwen3_tts_model = fake_model_mod

    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)
    monkeypatch.setitem(sys.modules, "qwen_tts.inference", fake_inference)
    monkeypatch.setitem(sys.modules, "qwen_tts.inference.qwen3_tts_model", fake_model_mod)
    if set_env:
        monkeypatch.setenv("RESONA_DEVICE", "cpu")
        monkeypatch.setenv("RESONA_WARMUP", "0")


class FakeTTSModel:
    """Deterministic in-memory stand-in for Qwen3TTSModel."""

    def __init__(self, sample_rate: int = 24000, delay_s: float = 0.0, fail_with: Exception | None = None):
        self.sample_rate = sample_rate
        self.delay_s = delay_s
        self.fail_with = fail_with
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _make_wavs(self, count: int) -> list[np.ndarray]:
        tone = make_sine_tone(sample_rate=self.sample_rate)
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

    def create_voice_clone_prompt(self, **kwargs):
        self.calls.append(("create_voice_clone_prompt", dict(kwargs)))
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.fail_with is not None:
            raise self.fail_with
        return [
            make_prompt_item(
                ref_text=kwargs.get("ref_text"),
                x_vector_only_mode=bool(kwargs.get("x_vector_only_mode", False)),
            )
        ]


class FakeModelManager:
    """In-memory ModelManager stand-in with no GPU or weight loading."""

    def __init__(self, output_dir: Path, model: FakeTTSModel | None = None, config: Any = None):
        self._output_dir = Path(output_dir)
        self._model = model or FakeTTSModel()
        self.config = config
        self._loaded = False
        self._loading = False
        self._active_inferences = 0
        self._lock = threading.Lock()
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
        with self._lock:
            self.used_modes.append(mode)
            self._current_mode = mode
            self._loaded = True
            self._active_inferences += 1
        try:
            yield self._model
        finally:
            with self._lock:
                self._active_inferences -= 1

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

    def unload(self) -> dict[str, Any]:
        with self._lock:
            if self._loading or self._active_inferences > 0:
                return {
                    "status": "busy",
                    "mode": self._current_mode,
                    "loading": self._loading,
                    "active_inferences": self._active_inferences,
                }
            if not self._loaded:
                return {"status": "already_unloaded"}
            previous = self._current_mode
            self._loaded = False
            self._current_mode = None
            return {"status": "unloaded", "previous_mode": previous}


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


def make_engine_and_store(
    tmp_path: Path,
    *,
    model: FakeTTSModel | None = None,
    manager: Any = None,
    voices_dir: Path | None = None,
    output_dir: Path | None = None,
    ttl_seconds: float = 1800.0,
    start_cleanup: bool = False,
):
    from resona.config import ResonaConfig
    from resona.engine import JobStore, ResonaEngine

    out_dir = output_dir if output_dir is not None else tmp_path / "out"
    manager_cfg = getattr(manager, "config", None) if manager is not None else None
    cfg = manager_cfg or ResonaConfig.from_env(
        device="cpu",
        output_dir=out_dir,
        voices_dir=voices_dir,
        warmup=False,
    )
    if manager is None:
        active_model = model if model is not None else FakeTTSModel()
        active_manager = FakeModelManager(output_dir=out_dir, model=active_model, config=cfg)
    else:
        active_manager = manager
        active_model = model if model is not None else getattr(manager, "_model", None)
    engine = ResonaEngine(active_manager, config=cfg)
    store = JobStore(engine, ttl_seconds=ttl_seconds, start_cleanup=start_cleanup)
    return engine, store, active_model


def make_http_client(
    tmp_path: Path,
    *,
    model: FakeTTSModel | None = None,
    manager: Any = None,
    voices_dir: Path | None = None,
    output_dir: Path | None = None,
    ttl_seconds: float = 1800.0,
):
    from starlette.testclient import TestClient

    from resona.http_api import create_http_app

    engine, store, _ = make_engine_and_store(
        tmp_path,
        model=model,
        manager=manager,
        voices_dir=voices_dir,
        output_dir=output_dir,
        ttl_seconds=ttl_seconds,
    )
    client = TestClient(create_http_app(engine=engine, job_store=store))
    return client, engine, store


def extract_voice_names(payload: Any) -> set[str]:
    if isinstance(payload, dict):
        if "voices" in payload and isinstance(payload["voices"], (list, dict)):
            return extract_voice_names(payload["voices"])
        return set(payload.keys())
    if isinstance(payload, list):
        names: set[str] = set()
        for item in payload:
            if isinstance(item, dict) and "name" in item:
                names.add(str(item["name"]))
            elif isinstance(item, str):
                names.add(item)
        return names
    return set()


def poll_until(
    check_fn: Callable[[], _T | None | bool],
    *,
    timeout: float = 5.0,
    interval: float = 0.02,
    description: str = "condition",
) -> _T:
    deadline = time.monotonic() + timeout
    while True:
        result = check_fn()
        if result:
            return result  # type: ignore[return-value]
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out after {timeout:.2f}s waiting for {description}")
        time.sleep(interval)


async def async_poll_until(
    check_fn: Callable[[], Any],
    *,
    timeout: float = 5.0,
    interval: float = 0.02,
    description: str = "condition",
) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        result = await check_fn()
        if result:
            return result
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out after {timeout:.2f}s waiting for {description}")
        await asyncio.sleep(interval)


@pytest.fixture
def fake_model() -> FakeTTSModel:
    return FakeTTSModel()


@pytest.fixture
def voices_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "voices"
    monkeypatch.setenv("RESONA_VOICES_DIR", str(path))
    return path
