"""Tests for ModelManager lifecycle, dtype selection, audio post-processing, and suppress_noise."""

from __future__ import annotations

import io
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeTTSModel


class TestModelManager:
    def test_use_model_blocks_mid_inference_unload_and_unloads_after_release(
        self, monkeypatch, tmp_path: Path
    ):
        from resona.config import ResonaConfig
        from resona.model_manager import ModelManager

        fake_model = FakeTTSModel()
        fake_qwen = types.SimpleNamespace(
            Qwen3TTSModel=types.SimpleNamespace(from_pretrained=lambda *a, **kw: fake_model)
        )
        monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)

        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            max_idle_seconds=0.06,
            idle_check_ms=10.0,
            warmup=False,
        )
        manager = ModelManager(config=cfg, enable_idle_unload=True)

        with manager.use_model("custom_voice") as model:
            assert model is fake_model
            assert manager.is_loaded is True
            # Sleep longer than max_idle_seconds while inference is active.
            time.sleep(0.16)
            assert manager.is_loaded is True
            assert manager._model is fake_model

        # After leaving use_model, the idle monitor should unload once max_idle_seconds elapses.
        deadline = time.monotonic() + 1.0
        while manager.is_loaded and time.monotonic() < deadline:
            time.sleep(0.02)
        assert manager.is_loaded is False

    def test_concurrent_mode_switch_waits_for_active_inference(self, monkeypatch, tmp_path: Path):
        from resona.config import ResonaConfig
        from resona.model_manager import ModelManager

        events: list[str] = []
        inference_started = threading.Event()
        allow_release = threading.Event()
        second_load_started = threading.Event()
        load_count = 0

        def fake_from_pretrained(*_args, **_kwargs):
            nonlocal load_count
            load_count += 1
            if load_count > 1:
                events.append("second_load_started")
                second_load_started.set()
            return FakeTTSModel()

        fake_qwen = types.SimpleNamespace(
            Qwen3TTSModel=types.SimpleNamespace(from_pretrained=fake_from_pretrained)
        )
        monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)

        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            max_idle_seconds=0.0,
            warmup=False,
        )
        manager = ModelManager(config=cfg, enable_idle_unload=False)
        errors: list[BaseException] = []

        def hold_custom_voice():
            try:
                with manager.use_model("custom_voice"):
                    inference_started.set()
                    allow_release.wait(timeout=5.0)
                    events.append("inference_done")
            except BaseException as exc:
                errors.append(exc)

        def switch_to_voice_design():
            try:
                with manager.use_model("voice_design"):
                    pass
            except BaseException as exc:
                errors.append(exc)

        t_hold = threading.Thread(target=hold_custom_voice, daemon=True)
        t_hold.start()
        assert inference_started.wait(timeout=5.0)

        t_switch = threading.Thread(target=switch_to_voice_design, daemon=True)
        t_switch.start()

        switched_early = second_load_started.wait(timeout=0.15)
        allow_release.set()

        t_hold.join(timeout=5.0)
        t_switch.join(timeout=5.0)

        assert errors == [], f"Unexpected thread errors: {errors!r}"
        assert not switched_early, "Mode switch started loading while inference was still active"
        assert events == ["inference_done", "second_load_started"]
        assert manager.current_mode == "voice_design"

    def test_load_model_uses_float32_on_cpu(self, monkeypatch, tmp_path: Path):
        import torch
        from resona.config import ResonaConfig
        from resona.model_manager import ModelManager

        captured: dict = {}

        def fake_from_pretrained(model_path, **kwargs):
            captured["model_path"] = model_path
            captured["kwargs"] = kwargs
            return FakeTTSModel()

        fake_qwen = types.SimpleNamespace(
            Qwen3TTSModel=types.SimpleNamespace(from_pretrained=fake_from_pretrained)
        )
        monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)

        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            max_idle_seconds=0.0,
            warmup=False,
        )
        manager = ModelManager(config=cfg, enable_idle_unload=False)
        manager._load_model("custom_voice")

        assert captured["kwargs"]["device_map"] == "cpu"
        assert captured["kwargs"]["dtype"] == torch.float32

    def test_post_process_audio_respects_normalize_and_trim_flags(self):
        from resona.model_manager import post_process_audio

        sr = 16000
        silence = np.zeros(int(sr * 0.5), dtype=np.float32)
        signal = np.full(int(sr * 0.2), 0.02, dtype=np.float32)
        raw = np.concatenate([silence, signal, silence])
        raw_rms = float(np.sqrt(np.mean(raw ** 2)))

        untouched = post_process_audio(raw, sr, normalize=False, trim_silence=False)
        assert len(untouched) == len(raw)
        assert float(np.sqrt(np.mean(untouched ** 2))) == pytest.approx(raw_rms, rel=1e-4)

        trimmed_only = post_process_audio(raw, sr, normalize=False, trim_silence=True)
        assert len(trimmed_only) < len(raw)
        assert float(np.max(np.abs(trimmed_only))) == pytest.approx(0.02, rel=1e-4)

        normalized_only = post_process_audio(raw, sr, target_rms=0.1, normalize=True, trim_silence=False)
        assert len(normalized_only) == len(raw)
        assert float(np.sqrt(np.mean(normalized_only ** 2))) == pytest.approx(0.1, rel=1e-2)

    def test_serializes_same_mode_inference_without_blocking_status(
        self, monkeypatch, tmp_path: Path
    ):
        from starlette.testclient import TestClient

        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine
        from resona.http_api import create_http_app
        from resona.model_manager import ModelManager

        fake_qwen = types.SimpleNamespace(
            Qwen3TTSModel=types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTTSModel())
        )
        monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)

        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            max_idle_seconds=0.0,
            warmup=False,
        )
        manager = ModelManager(config=cfg, enable_idle_unload=False)
        engine = ResonaEngine(manager, config=cfg)
        store = JobStore(engine, start_cleanup=False)
        app = create_http_app(engine=engine, job_store=store)
        client = TestClient(app)

        state_lock = threading.Lock()
        active = 0
        max_active = 0
        events: list[str] = []
        errors: list[BaseException] = []
        first_entered = threading.Event()
        release_first = threading.Event()
        second_entered = threading.Event()

        def first_worker():
            nonlocal active, max_active
            try:
                with manager.use_model("custom_voice"):
                    with state_lock:
                        active += 1
                        max_active = max(max_active, active)
                        events.append("first_enter")
                    first_entered.set()
                    release_first.wait(timeout=5.0)
                    with state_lock:
                        events.append("first_exit")
                        active -= 1
            except BaseException as exc:
                errors.append(exc)

        def second_worker():
            nonlocal active, max_active
            try:
                with manager.use_model("custom_voice"):
                    with state_lock:
                        active += 1
                        max_active = max(max_active, active)
                        events.append("second_enter")
                    second_entered.set()
                    with state_lock:
                        events.append("second_exit")
                        active -= 1
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=first_worker, daemon=True)
        t2 = threading.Thread(target=second_worker, daemon=True)
        t1.start()
        try:
            assert first_entered.wait(timeout=5.0)
            t2.start()

            second_entered_early = second_entered.wait(timeout=0.15)
            health_resp = client.get("/health")
            status_resp = client.get("/api/status")
        finally:
            release_first.set()
            t1.join(timeout=5.0)
            if t2.is_alive():
                t2.join(timeout=5.0)

        assert errors == [], f"Unexpected thread errors: {errors!r}"
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert status_resp.status_code == 200
        assert status_resp.json()["loaded"] is True
        assert status_resp.json()["mode"] == "custom_voice"
        assert not second_entered_early, "Second inference entered while first still held the model lease"
        assert max_active == 1
        assert events == ["first_enter", "first_exit", "second_enter", "second_exit"]

    def test_unload_idle_already_unloaded_and_busy(self, monkeypatch, tmp_path: Path):
        from resona.config import ResonaConfig
        from resona.model_manager import ModelManager

        fake_qwen = types.SimpleNamespace(
            Qwen3TTSModel=types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTTSModel())
        )
        monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)

        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            max_idle_seconds=0.0,
            warmup=False,
        )
        manager = ModelManager(config=cfg, enable_idle_unload=False)

        with manager.use_model("custom_voice"):
            assert manager.is_loaded is True

        unloaded = manager.unload()
        assert unloaded == {"status": "unloaded", "previous_mode": "custom_voice"}
        assert manager.is_loaded is False

        already = manager.unload()
        assert already == {"status": "already_unloaded"}

        entered = threading.Event()
        release = threading.Event()
        errors: list[BaseException] = []

        def hold_inference():
            try:
                with manager.use_model("custom_voice"):
                    entered.set()
                    release.wait(timeout=5.0)
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=hold_inference, daemon=True)
        worker.start()
        try:
            assert entered.wait(timeout=5.0)
            busy = manager.unload()
            assert busy["status"] == "busy"
            assert busy["active_inferences"] >= 1
            assert manager.is_loaded is True
        finally:
            release.set()
            worker.join(timeout=5.0)

        assert errors == [], f"Unexpected thread errors: {errors!r}"


class TestSuppressNoise:
    def test_concurrent_threads_restore_streams_without_closed_file_errors(self):
        from resona.model_manager import suppress_noise

        orig_stdout = sys.stdout
        orig_stderr = sys.stderr
        barrier = threading.Barrier(16)
        errors: list[BaseException] = []

        def worker(idx: int):
            try:
                barrier.wait()
                for step in range(25):
                    with suppress_noise():
                        sys.stdout.write(f"noisy stdout {idx}-{step}\n")
                        sys.stderr.write(f"noisy stderr {idx}-{step}\n")
                        time.sleep(0.0005)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert errors == [], f"Concurrent suppress_noise raised: {errors!r}"
        assert sys.stdout is orig_stdout
        assert sys.stderr is orig_stderr
        assert not isinstance(sys.stdout, io.IOBase) or not sys.stdout.closed
        assert not isinstance(sys.stderr, io.IOBase) or not sys.stderr.closed
