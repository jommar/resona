"""Tests for extended HTTP API routes: unload, saved voices, scoped file serving, and OpenAI speech."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
from starlette.testclient import TestClient

from conftest import FakeModelManager, FakeTTSModel, run_asgi_server, write_test_wav


def _make_engine_and_store(tmp_path: Path, model: FakeTTSModel | None = None):
    from resona.config import ResonaConfig
    from resona.engine import JobStore, ResonaEngine

    cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
    active_model = model or FakeTTSModel()
    manager = FakeModelManager(output_dir=tmp_path / "out", model=active_model, config=cfg)
    engine = ResonaEngine(manager, config=cfg)
    store = JobStore(engine, start_cleanup=False)
    return engine, store, active_model


def _extract_voice_names(payload) -> set[str]:
    if isinstance(payload, dict):
        if "voices" in payload and isinstance(payload["voices"], (list, dict)):
            return _extract_voice_names(payload["voices"])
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


def test_http_unload_endpoint(tmp_path: Path):
    from resona.http_api import create_http_app

    engine, store, _ = _make_engine_and_store(tmp_path)
    client = TestClient(create_http_app(engine=engine, job_store=store))

    engine.manager.preload("custom_voice")
    assert engine.manager.is_loaded is True

    resp_unloaded = client.post("/api/unload")
    assert resp_unloaded.status_code == 200
    assert resp_unloaded.json() == {"status": "unloaded", "previous_mode": "custom_voice"}
    assert engine.manager.is_loaded is False

    resp_again = client.post("/api/unload")
    assert resp_again.status_code == 200
    assert resp_again.json() == {"status": "already_unloaded"}

    engine.manager._active_inferences = 1
    engine.manager._loaded = True
    engine.manager._current_mode = "custom_voice"
    try:
        resp_busy = client.post("/api/unload")
        assert resp_busy.status_code == 409
        assert resp_busy.json()["status"] == "busy"
    finally:
        engine.manager._active_inferences = 0

    resp_origin = client.post("/api/unload", headers={"Origin": "https://evil.example"})
    assert resp_origin.status_code == 403


def test_http_saved_voice_endpoints(monkeypatch, tmp_path: Path):
    from resona.http_api import create_http_app

    monkeypatch.setenv("RESONA_VOICES_DIR", str(tmp_path / "voices"))
    engine, store, _ = _make_engine_and_store(tmp_path)
    client = TestClient(create_http_app(engine=engine, job_store=store))
    ref_wav = write_test_wav(tmp_path / "ref.wav")

    resp_save = client.post(
        "/api/voices",
        json={"name": "alice", "ref_audio": str(ref_wav), "ref_text": "Reference text"},
    )
    assert resp_save.status_code in (200, 201)

    resp_list = client.get("/api/voices")
    assert resp_list.status_code == 200
    assert "alice" in _extract_voice_names(resp_list.json())

    resp_clone = client.post(
        "/api/generate/voice_clone",
        json={"text": ["Hello alice"], "language": ["English"], "voice": "alice"},
    )
    assert resp_clone.status_code == 200
    files = resp_clone.json()["files"]
    assert len(files) == 1

    deadline = time.monotonic() + 5.0
    check_data = {}
    while time.monotonic() < deadline:
        resp_check = client.post("/api/jobs/check", json={"paths": files})
        assert resp_check.status_code == 200
        check_data = resp_check.json()
        if check_data[files[0]]["status"] == "done":
            break
        time.sleep(0.02)
    assert check_data[files[0]]["status"] == "done"

    resp_delete = client.delete("/api/voices/alice")
    assert resp_delete.status_code == 200

    resp_delete_again = client.delete("/api/voices/alice")
    assert resp_delete_again.status_code == 404


def test_get_api_files_serves_scoped_and_blocks_escapes(tmp_path: Path):
    from resona.http_api import create_http_app

    engine, store, _ = _make_engine_and_store(tmp_path)
    client = TestClient(create_http_app(engine=engine, job_store=store))

    top_wav = write_test_wav(engine.manager.output_dir / "sample.wav")
    nested_wav = write_test_wav(engine.manager.output_dir / "sub" / "clip.wav")

    resp_top = client.get("/api/files/sample.wav")
    assert resp_top.status_code == 200
    assert resp_top.content == top_wav.read_bytes()
    assert resp_top.headers["content-type"].startswith("audio/")

    resp_nested = client.get("/api/files/sub/clip.wav")
    assert resp_nested.status_code == 200
    assert resp_nested.content == nested_wav.read_bytes()
    assert resp_nested.headers["content-type"].startswith("audio/")

    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("secret", encoding="utf-8")
    resp_traversal = client.get("/api/files/..%2Fsecret.txt")
    assert resp_traversal.status_code in (400, 403)
    assert "error" in resp_traversal.json()

    outside_wav = write_test_wav(tmp_path / "outside.wav")
    symlink_path = engine.manager.output_dir / "escape_link.wav"
    symlink_path.symlink_to(outside_wav)
    resp_symlink = client.get("/api/files/escape_link.wav")
    assert resp_symlink.status_code in (400, 403)
    assert "error" in resp_symlink.json()

    resp_missing = client.get("/api/files/missing.wav")
    assert resp_missing.status_code == 404
    assert "error" in resp_missing.json()

    resp_origin = client.get("/api/files/sample.wav", headers={"Origin": "https://evil.example"})
    assert resp_origin.status_code == 403


def test_v1_audio_speech_openai_compat_nonblocking_and_csrf(monkeypatch, tmp_path: Path):
    from resona.http_api import create_http_app

    monkeypatch.setenv("RESONA_VOICES_DIR", str(tmp_path / "voices"))
    engine, store, _ = _make_engine_and_store(tmp_path)
    client = TestClient(create_http_app(engine=engine, job_store=store))

    resp_wav = client.post(
        "/v1/audio/speech",
        json={"input": "Hello", "voice": "Ryan", "response_format": "wav"},
    )
    assert resp_wav.status_code == 200
    assert len(resp_wav.content) > 0
    assert resp_wav.headers["content-type"].startswith("audio/")
    assert "x-resona-sample-rate" in resp_wav.headers
    assert "x-resona-duration-seconds" in resp_wav.headers
    assert "x-resona-format" in resp_wav.headers

    for fmt in ("mp3", "opus", "flac", "wav", "ogg", "pcm"):
        resp_fmt = client.post(
            "/v1/audio/speech",
            json={"input": "Hello format", "voice": "Ryan", "response_format": fmt},
        )
        assert resp_fmt.status_code == 200, f"failed for format={fmt}: {resp_fmt.text}"
        assert len(resp_fmt.content) > 0
        assert resp_fmt.headers["x-resona-format"] == fmt

    resp_profile = client.post(
        "/v1/audio/speech",
        json={"input": "Hello narrator", "voice": "narrator", "response_format": "wav"},
    )
    assert resp_profile.status_code == 200
    assert len(resp_profile.content) > 0

    ref_wav = write_test_wav(tmp_path / "ref.wav")
    resp_save = client.post(
        "/api/voices",
        json={"name": "alice", "ref_audio": str(ref_wav), "ref_text": "Reference text"},
    )
    assert resp_save.status_code in (200, 201)

    resp_saved_voice = client.post(
        "/v1/audio/speech",
        json={"input": "Hello alice", "voice": "alice", "response_format": "wav"},
    )
    assert resp_saved_voice.status_code == 200
    assert len(resp_saved_voice.content) > 0

    resp_bad_fmt = client.post(
        "/v1/audio/speech",
        json={"input": "Hello", "voice": "Ryan", "response_format": "aac"},
    )
    assert resp_bad_fmt.status_code == 400
    assert "error" in resp_bad_fmt.json()

    resp_bad_voice = client.post(
        "/v1/audio/speech",
        json={"input": "Hello", "voice": "NoSuchVoice", "response_format": "wav"},
    )
    assert resp_bad_voice.status_code == 400
    assert "error" in resp_bad_voice.json()

    resp_origin = client.post(
        "/v1/audio/speech",
        json={"input": "Hello", "voice": "Ryan", "response_format": "wav"},
        headers={"Origin": "https://evil.example"},
    )
    assert resp_origin.status_code == 403
    assert "error" in resp_origin.json()

    slow_engine, slow_store, _ = _make_engine_and_store(
        tmp_path / "slow", model=FakeTTSModel(delay_s=0.35)
    )
    slow_app = create_http_app(engine=slow_engine, job_store=slow_store)

    speech_responses: list[httpx.Response] = []
    speech_errors: list[Exception] = []

    with run_asgi_server(slow_app) as base_url:
        def _run_speech():
            try:
                speech_responses.append(
                    httpx.post(
                        f"{base_url}/v1/audio/speech",
                        json={"input": "Slow synthesis", "voice": "Ryan", "response_format": "wav"},
                        timeout=10.0,
                    )
                )
            except Exception as exc:
                speech_errors.append(exc)

        worker = threading.Thread(target=_run_speech, daemon=True)
        worker.start()
        time.sleep(0.05)

        t0 = time.monotonic()
        health_resp = httpx.get(f"{base_url}/health", timeout=2.0)
        elapsed = time.monotonic() - t0

        worker.join(timeout=5.0)

    assert not speech_errors, f"Speech request raised: {speech_errors}"
    assert health_resp.status_code == 200
    assert elapsed < 0.2, f"/health blocked for {elapsed:.3f}s during /v1/audio/speech"
    assert len(speech_responses) == 1
    assert speech_responses[0].status_code == 200
    assert len(speech_responses[0].content) > 0
