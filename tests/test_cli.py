"""Tests for the Resona Typer CLI and backwards-compatible MCP entrypoint."""

from __future__ import annotations

from dataclasses import dataclass
import json
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from conftest import (
    FakeModelManager,
    FakeTTSModel,
    find_free_port,
    run_asgi_server,
    write_test_wav,
)


runner = CliRunner()


@dataclass
class _FakeVoiceClonePromptItem:
    ref_code: Any = None
    ref_spk_embedding: Any = None
    x_vector_only_mode: bool = False
    icl_mode: bool = True
    ref_text: str | None = None


def _install_fake_qwen(monkeypatch, model: FakeTTSModel) -> None:
    fake_qwen = types.ModuleType("qwen_tts")
    fake_qwen.__path__ = []
    fake_qwen.Qwen3TTSModel = types.SimpleNamespace(from_pretrained=lambda *a, **kw: model)

    fake_inference = types.ModuleType("qwen_tts.inference")
    fake_inference.__path__ = []

    fake_model_mod = types.ModuleType("qwen_tts.inference.qwen3_tts_model")
    fake_model_mod.VoiceClonePromptItem = _FakeVoiceClonePromptItem

    fake_qwen.inference = fake_inference
    fake_inference.qwen3_tts_model = fake_model_mod

    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)
    monkeypatch.setitem(sys.modules, "qwen_tts.inference", fake_inference)
    monkeypatch.setitem(sys.modules, "qwen_tts.inference.qwen3_tts_model", fake_model_mod)
    monkeypatch.setenv("RESONA_DEVICE", "cpu")
    monkeypatch.setenv("RESONA_WARMUP", "0")


class TestCliCatalog:
    def test_speakers_languages_and_profiles_human_and_json(self):
        from resona.catalog import LANGUAGES, SPEAKERS
        from resona.cli import app

        res_spk = runner.invoke(app, ["speakers"])
        assert res_spk.exit_code == 0, res_spk.stderr
        assert "Ryan" in res_spk.stdout

        res_spk_json = runner.invoke(app, ["speakers", "--json"])
        assert res_spk_json.exit_code == 0, res_spk_json.stderr
        assert json.loads(res_spk_json.stdout) == SPEAKERS

        res_lang = runner.invoke(app, ["languages"])
        assert res_lang.exit_code == 0, res_lang.stderr
        assert "English" in res_lang.stdout

        res_lang_json = runner.invoke(app, ["languages", "--json"])
        assert res_lang_json.exit_code == 0, res_lang_json.stderr
        assert json.loads(res_lang_json.stdout) == LANGUAGES

        res_prof = runner.invoke(app, ["profiles", "--tag", "dramatic", "--language", "English"])
        assert res_prof.exit_code == 0, res_prof.stderr
        assert "narrator" in res_prof.stdout

        res_prof_json = runner.invoke(
            app, ["profiles", "--tag", "dramatic", "--language", "English", "--json"]
        )
        assert res_prof_json.exit_code == 0, res_prof_json.stderr
        parsed = json.loads(res_prof_json.stdout)
        assert "narrator" in parsed
        assert "storyteller_cn" not in parsed


class TestCliLocalGeneration:
    def test_speak_profile_override_exact_out_and_stdout_path(self, monkeypatch, tmp_path: Path):
        from resona.cli import app

        model = FakeTTSModel()
        _install_fake_qwen(monkeypatch, model)
        out_file = tmp_path / "spoken.wav"

        res = runner.invoke(
            app,
            [
                "speak",
                "Hello world",
                "--profile",
                "narrator",
                "--speaker",
                "Aiden",
                "-o",
                str(out_file),
            ],
        )
        assert res.exit_code == 0, res.stderr
        assert res.stdout.strip() == str(out_file.resolve())
        assert out_file.exists()
        assert model.calls[0][1]["speaker"] == ["Aiden"]

    def test_speak_file_stdin_batch_json_and_audio_flags(self, monkeypatch, tmp_path: Path):
        import numpy as np
        import soundfile as sf
        from resona.cli import app

        sr = 16000
        silence = np.zeros(int(sr * 0.5), dtype=np.float32)
        signal = np.full(int(sr * 0.2), 0.02, dtype=np.float32)
        padded_low_wav = np.concatenate([silence, signal, silence])
        raw_rms = float(np.sqrt(np.mean(padded_low_wav ** 2)))

        class PaddedLowTTSModel(FakeTTSModel):
            def _make_wavs(self, count: int):
                return [padded_low_wav.copy() for _ in range(count)]

        model = PaddedLowTTSModel(sample_rate=sr)
        _install_fake_qwen(monkeypatch, model)

        # -f / --file with blank lines ignored
        lines_file = tmp_path / "lines.txt"
        lines_file.write_text("First line\n\nSecond line\n", encoding="utf-8")
        out_dir = tmp_path / "from_file"
        res_file = runner.invoke(app, ["speak", "-f", str(lines_file), "-d", str(out_dir)])
        assert res_file.exit_code == 0, res_file.stderr
        paths = [line.strip() for line in res_file.stdout.strip().splitlines() if line.strip()]
        assert len(paths) == 2
        assert all(Path(p).exists() for p in paths)

        # Piped stdin
        stdin_out = tmp_path / "stdin.wav"
        res_stdin = runner.invoke(
            app,
            ["speak", "-", "-o", str(stdin_out)],
            input="Hello from stdin\n",
        )
        assert res_stdin.exit_code == 0, res_stdin.stderr
        assert stdin_out.exists()

        # --batch-json with --no-normalize --no-trim --json
        batch_file = tmp_path / "batch.json"
        batch_file.write_text(
            json.dumps([
                {"text": "One", "speaker": "Ryan", "language": "English"},
                {"text": "Two", "speaker": "Aiden", "language": "English"},
            ]),
            encoding="utf-8",
        )
        batch_dir = tmp_path / "from_batch"
        res_batch = runner.invoke(
            app,
            [
                "speak",
                "--batch-json",
                str(batch_file),
                "-d",
                str(batch_dir),
                "--no-normalize",
                "--no-trim",
                "--json",
            ],
        )
        assert res_batch.exit_code == 0, res_batch.stderr
        payload = json.loads(res_batch.stdout)
        assert len(payload["files"]) == 2
        for path_str in payload["files"]:
            out_path = Path(path_str)
            assert out_path.exists()
            audio, read_sr = sf.read(out_path, dtype="float32")
            assert read_sr == sr
            assert len(audio) == len(padded_low_wav)
            assert float(np.sqrt(np.mean(audio ** 2))) == pytest.approx(raw_rms, rel=1e-2)

    def test_design_and_clone_with_ref_text_file(self, monkeypatch, tmp_path: Path):
        from resona.cli import app

        model = FakeTTSModel()
        _install_fake_qwen(monkeypatch, model)

        design_out = tmp_path / "design.wav"
        res_design = runner.invoke(
            app,
            ["design", "Designed line", "-i", "Deep warm narrator", "-o", str(design_out)],
        )
        assert res_design.exit_code == 0, res_design.stderr
        assert design_out.exists()

        ref_wav = write_test_wav(tmp_path / "ref.wav")
        ref_txt = tmp_path / "ref.txt"
        ref_txt.write_text("Reference spoken text", encoding="utf-8")
        clone_out = tmp_path / "clone.wav"
        res_clone = runner.invoke(
            app,
            [
                "clone",
                "Cloned line",
                "--ref-audio",
                str(ref_wav),
                "--ref-text-file",
                str(ref_txt),
                "-o",
                str(clone_out),
            ],
        )
        assert res_clone.exit_code == 0, res_clone.stderr
        assert clone_out.exists()

    def test_invalid_speaker_and_language_show_inline_valid_options(self, monkeypatch, tmp_path: Path):
        from resona.cli import app

        _install_fake_qwen(monkeypatch, FakeTTSModel())

        res_spk = runner.invoke(
            app, ["speak", "Hello", "--speaker", "Nobody", "-o", str(tmp_path / "bad.wav")]
        )
        assert res_spk.exit_code == 1
        assert "Invalid speaker 'Nobody'." in res_spk.stderr
        assert "Valid speakers:" in res_spk.stderr
        assert "Ryan" in res_spk.stderr
        assert "list_speakers" not in res_spk.stderr
        assert "at index 0" not in res_spk.stderr

        res_lang = runner.invoke(
            app, ["speak", "Hello", "--language", "Klingon", "-o", str(tmp_path / "badl.wav")]
        )
        assert res_lang.exit_code == 1
        assert "Invalid language 'Klingon'." in res_lang.stderr
        assert "Valid languages:" in res_lang.stderr
        assert "English" in res_lang.stderr
        assert "list_languages" not in res_lang.stderr

    def test_model_size_enum_help_and_rejection(self, monkeypatch):
        from resona.cli import app

        for cmd in ("speak", "design", "clone"):
            res_help = runner.invoke(app, [cmd, "--help"])
            assert res_help.exit_code == 0
            assert "0.6B|1.7B" in res_help.stdout

        # Invalid --model-size must be rejected at parse time before ResonaEngine is touched.
        res_bad = runner.invoke(app, ["speak", "hi", "--model-size", "9.9B"])
        assert res_bad.exit_code == 2
        combined = res_bad.stdout + res_bad.stderr
        assert "0.6B" in combined and "1.7B" in combined

    def test_sox_warning_filter_toggles_with_verbose_flag(self):
        import logging
        from resona.cli import _SoxWarningFilter, _configure_cli_logging

        sox_logger = logging.getLogger("sox")
        _configure_cli_logging(verbose=False)
        assert any(isinstance(f, _SoxWarningFilter) for f in sox_logger.filters)

        _configure_cli_logging(verbose=True)
        assert not any(isinstance(f, _SoxWarningFilter) for f in sox_logger.filters)



class TestCliServerRouting:
    def test_local_by_default_explicit_server_env_local_override_and_async(
        self, monkeypatch, tmp_path: Path
    ):
        from resona.cli import app
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine
        from resona.http_api import create_http_app

        server_model = FakeTTSModel()
        server_cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "srv_out", warmup=False)
        server_mgr = FakeModelManager(output_dir=tmp_path / "srv_out", model=server_model, config=server_cfg)
        server_engine = ResonaEngine(server_mgr, config=server_cfg)
        server_store = JobStore(server_engine, start_cleanup=False)
        http_app = create_http_app(engine=server_engine, job_store=server_store)

        local_model = FakeTTSModel()
        _install_fake_qwen(monkeypatch, local_model)
        monkeypatch.delenv("RESONA_SERVER", raising=False)

        with run_asgi_server(http_app) as base_url:
            # 1. Default runs locally in-process without contacting the live server.
            local_out = tmp_path / "default_local.wav"
            res_default = runner.invoke(app, ["speak", "Local default", "-o", str(local_out)])
            assert res_default.exit_code == 0, res_default.stderr
            assert local_out.exists()
            assert len(server_model.calls) == 0
            assert len(local_model.calls) == 1

            # 2. Explicit --server delegates and blocks until done.
            res_remote = runner.invoke(
                app, ["speak", "Via server", "--server", base_url, "--poll-interval", "0.02"]
            )
            assert res_remote.exit_code == 0, res_remote.stderr
            remote_path = Path(res_remote.stdout.strip())
            assert remote_path.exists()
            assert len(server_model.calls) == 1

            # 3. RESONA_SERVER + --async returns immediately with JSON.
            monkeypatch.setenv("RESONA_SERVER", base_url)
            res_async = runner.invoke(app, ["speak", "Async via env", "--async", "--json"])
            assert res_async.exit_code == 0, res_async.stderr
            async_payload = json.loads(res_async.stdout)
            assert len(async_payload["files"]) == 1

            # 4. --local overrides RESONA_SERVER.
            override_out = tmp_path / "override_local.wav"
            local_calls_before = len(local_model.calls)
            res_override = runner.invoke(
                app, ["speak", "Force local", "--local", "-o", str(override_out)]
            )
            assert res_override.exit_code == 0, res_override.stderr
            assert override_out.exists()
            assert len(local_model.calls) == local_calls_before + 1

            # 5. --async in local mode exits non-zero.
            res_bad_async = runner.invoke(app, ["speak", "Bad async", "--local", "--async"])
            assert res_bad_async.exit_code != 0

        # 6. Unreachable --server fails cleanly without falling back to local execution.
        dead_port = find_free_port()
        local_calls_before = len(local_model.calls)
        res_dead = runner.invoke(
            app, ["speak", "Dead server", "--server", f"http://127.0.0.1:{dead_port}"]
        )
        assert res_dead.exit_code != 0
        assert len(local_model.calls) == local_calls_before


class TestCliLifecycleAndPlay:
    def test_status_preload_job_against_live_and_offline_server(self, tmp_path: Path):
        from resona.cli import app
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine
        from resona.http_api import create_http_app

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "srv_out", warmup=False)
        mgr = FakeModelManager(output_dir=tmp_path / "srv_out", model=FakeTTSModel(), config=cfg)
        engine = ResonaEngine(mgr, config=cfg)
        store = JobStore(engine, start_cleanup=False)
        http_app = create_http_app(engine=engine, job_store=store)

        with run_asgi_server(http_app) as base_url:
            res_status = runner.invoke(app, ["status", "--server", base_url, "--json"])
            assert res_status.exit_code == 0, res_status.stderr
            assert "loaded" in json.loads(res_status.stdout)

            res_preload = runner.invoke(
                app,
                [
                    "preload",
                    "custom_voice",
                    "--wait",
                    "--poll-interval",
                    "0.02",
                    "--server",
                    base_url,
                    "--json",
                ],
            )
            assert res_preload.exit_code == 0, res_preload.stderr
            assert json.loads(res_preload.stdout)

            submitted = store.submit_generation(
                "custom_voice",
                {"text": ["Job check"], "language": ["English"], "speaker": ["Ryan"]},
            )
            job_path = submitted["files"][0] if isinstance(submitted, dict) else submitted[0]

            res_job = runner.invoke(
                app,
                ["job", job_path, "--wait", "--poll-interval", "0.02", "--server", base_url, "--json"],
            )
            assert res_job.exit_code == 0, res_job.stderr
            assert json.loads(res_job.stdout)[job_path]["status"] == "done"

        # Offline server exits 1.
        dead_port = find_free_port()
        res_offline = runner.invoke(app, ["status", "--server", f"http://127.0.0.1:{dead_port}"])
        assert res_offline.exit_code == 1

        # Errored job exits 1.
        err_mgr = FakeModelManager(
            output_dir=tmp_path / "err_out",
            model=FakeTTSModel(fail_with=RuntimeError("synth failed")),
            config=cfg,
        )
        err_store = JobStore(ResonaEngine(err_mgr, config=cfg), start_cleanup=False)
        err_app = create_http_app(engine=ResonaEngine(err_mgr, config=cfg), job_store=err_store)
        with run_asgi_server(err_app) as err_url:
            submitted = err_store.submit_generation(
                "custom_voice",
                {"text": ["Fail"], "language": ["English"], "speaker": ["Ryan"]},
            )
            err_path = submitted["files"][0] if isinstance(submitted, dict) else submitted[0]
            res_err_job = runner.invoke(
                app,
                ["job", err_path, "--wait", "--poll-interval", "0.02", "--server", err_url],
            )
            assert res_err_job.exit_code == 1

    def test_preload_wait_waits_for_requested_mode_when_another_mode_loaded(self, tmp_path: Path):
        from resona.cli import app
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine
        from resona.http_api import create_http_app

        class DelayedSwitchManager(FakeModelManager):
            def preload(self, mode: str):
                if mode == "voice_design":
                    time.sleep(0.15)
                return super().preload(mode)

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "srv_out", warmup=False)
        mgr = DelayedSwitchManager(output_dir=tmp_path / "srv_out", model=FakeTTSModel(), config=cfg)
        mgr.preload("custom_voice")
        assert mgr.is_loaded is True
        assert mgr.current_mode == "custom_voice"

        engine = ResonaEngine(mgr, config=cfg)
        store = JobStore(engine, start_cleanup=False)
        http_app = create_http_app(engine=engine, job_store=store)

        with run_asgi_server(http_app) as base_url:
            res = runner.invoke(
                app,
                [
                    "preload",
                    "voice_design",
                    "--wait",
                    "--poll-interval",
                    "0.02",
                    "--server",
                    base_url,
                    "--json",
                ],
            )
            assert res.exit_code == 0, res.stderr
            payload = json.loads(res.stdout)
            assert payload["loaded"] is True
            assert payload["mode"] == "voice_design"

    def test_preload_wait_exits_nonzero_when_background_preload_fails(
        self, monkeypatch, tmp_path: Path
    ):
        from resona.cli import app
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine
        from resona.http_api import create_http_app
        from resona.model_manager import ModelManager

        def fail_load(*_args, **_kwargs):
            raise RuntimeError("simulated OOM loading model")

        fake_qwen = types.SimpleNamespace(
            Qwen3TTSModel=types.SimpleNamespace(from_pretrained=fail_load)
        )
        monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)

        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "srv_out",
            max_idle_seconds=0.0,
            warmup=False,
        )
        mgr = ModelManager(config=cfg, enable_idle_unload=False)
        engine = ResonaEngine(mgr, config=cfg)
        store = JobStore(engine, start_cleanup=False)
        http_app = create_http_app(engine=engine, job_store=store)

        result_box: list = []
        with run_asgi_server(http_app) as base_url:

            def _invoke():
                result_box.append(
                    runner.invoke(
                        app,
                        [
                            "preload",
                            "custom_voice",
                            "--wait",
                            "--poll-interval",
                            "0.02",
                            "--server",
                            base_url,
                        ],
                    )
                )

            thread = threading.Thread(target=_invoke, daemon=True)
            thread.start()
            thread.join(timeout=3.0)
            finished_in_time = not thread.is_alive()

        thread.join(timeout=2.0)
        assert finished_in_time, "preload --wait hung instead of exiting after background load error"
        assert result_box[0].exit_code != 0

    def test_play_warns_on_stderr_when_no_player_installed(self, monkeypatch, tmp_path: Path):
        import shutil
        from resona.cli import app

        _install_fake_qwen(monkeypatch, FakeTTSModel())
        monkeypatch.setattr(shutil, "which", lambda _name: None)

        out_file = tmp_path / "play.wav"
        res = runner.invoke(app, ["speak", "Play me", "-o", str(out_file), "--play"])
        assert res.exit_code == 0, res.stderr
        assert out_file.exists()
        assert res.stderr.strip() != ""


class TestEntrypointCompat:
    def test_bare_resona_and_sse_flags_dispatch_correctly(self, monkeypatch):
        import resona.__main__ as entry

        mock_serve = AsyncMock()
        mock_serve_sse = AsyncMock()
        monkeypatch.setattr(entry, "serve", mock_serve)
        monkeypatch.setattr(entry, "serve_sse", mock_serve_sse)

        monkeypatch.setattr(sys, "argv", ["resona"])
        entry.main()
        assert mock_serve.await_count == 1
        assert mock_serve_sse.await_count == 0

        mock_serve.reset_mock()
        mock_serve_sse.reset_mock()
        monkeypatch.setattr(sys, "argv", ["resona", "--sse", "--host", "0.0.0.0", "--port", "9191"])
        entry.main()
        assert mock_serve.await_count == 0
        mock_serve_sse.assert_awaited_once_with("0.0.0.0", 9191)

        mock_serve.reset_mock()
        mock_serve_sse.reset_mock()
        monkeypatch.setattr(
            sys, "argv", ["resona", "serve", "--sse", "--host", "0.0.0.0", "--port", "9191"]
        )
        entry.main()
        assert mock_serve.await_count == 0
        mock_serve_sse.assert_awaited_once_with("0.0.0.0", 9191)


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


def test_server_flag_forwarding_and_local_only_rejection(tmp_path: Path):
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from resona.cli import app

    captured_bodies: list[dict] = []
    out_file = tmp_path / "srv.wav"

    async def handle_capture(request: Request):
        captured_bodies.append(await request.json())
        return JSONResponse({"files": [str(out_file)], "total": 1, "status": "done"})

    capture_app = Starlette(
        routes=[Route("/api/generate/custom_voice", endpoint=handle_capture, methods=["POST"])]
    )

    with run_asgi_server(capture_app) as base_url:
        res_forward = runner.invoke(
            app,
            [
                "speak",
                "Hi",
                "--server",
                base_url,
                "--no-normalize",
                "--no-trim",
                "--async",
                "--json",
            ],
        )
        assert res_forward.exit_code == 0, res_forward.stderr
        assert len(captured_bodies) == 1
        assert captured_bodies[0].get("normalize") is False
        assert captured_bodies[0].get("trim_silence") is False

        captured_bodies.clear()

        res_device = runner.invoke(
            app, ["speak", "Hi", "--server", base_url, "--device", "cpu"]
        )
        assert res_device.exit_code != 0
        assert res_device.stderr.strip() != ""

        res_size = runner.invoke(
            app, ["speak", "Hi", "--server", base_url, "--model-size", "0.6B"]
        )
        assert res_size.exit_code != 0
        assert res_size.stderr.strip() != ""
        assert len(captured_bodies) == 0


def test_cli_unload_command(tmp_path: Path):
    from resona.cli import app
    from resona.config import ResonaConfig
    from resona.engine import JobStore, ResonaEngine
    from resona.http_api import create_http_app

    cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "srv_out", warmup=False)
    mgr = FakeModelManager(output_dir=tmp_path / "srv_out", model=FakeTTSModel(), config=cfg)
    mgr.preload("custom_voice")
    engine = ResonaEngine(mgr, config=cfg)
    store = JobStore(engine, start_cleanup=False)
    http_app = create_http_app(engine=engine, job_store=store)

    with run_asgi_server(http_app) as base_url:
        res_ok = runner.invoke(app, ["unload", "--server", base_url, "--json"])
        assert res_ok.exit_code == 0, res_ok.stderr
        assert json.loads(res_ok.stdout)["status"] == "unloaded"

        mgr._active_inferences = 1
        mgr._loaded = True
        mgr._current_mode = "custom_voice"
        try:
            res_busy = runner.invoke(app, ["unload", "--server", base_url, "--json"])
            assert res_busy.exit_code != 0
        finally:
            mgr._active_inferences = 0


def test_cli_saved_voice_commands(monkeypatch, tmp_path: Path):
    from resona.cli import app

    monkeypatch.setenv("RESONA_VOICES_DIR", str(tmp_path / "voices"))
    model = FakeTTSModel()
    _install_fake_qwen(monkeypatch, model)
    ref_wav = write_test_wav(tmp_path / "ref.wav")
    out_wav = tmp_path / "cloned_alice.wav"

    res_save = runner.invoke(
        app,
        [
            "voices",
            "save",
            "alice",
            "--ref-audio",
            str(ref_wav),
            "--ref-text",
            "Ref",
            "--json",
        ],
    )
    assert res_save.exit_code == 0, res_save.stderr

    res_list = runner.invoke(app, ["voices", "list", "--json"])
    assert res_list.exit_code == 0, res_list.stderr
    assert "alice" in _extract_voice_names(json.loads(res_list.stdout))

    res_clone = runner.invoke(
        app,
        ["clone", "Hello", "--voice", "alice", "-o", str(out_wav)],
    )
    assert res_clone.exit_code == 0, res_clone.stderr
    assert out_wav.exists()

    res_delete = runner.invoke(app, ["voices", "delete", "alice", "--json"])
    assert res_delete.exit_code == 0, res_delete.stderr


def test_cli_clone_x_vector_only_flag(monkeypatch, tmp_path: Path):
    from resona.cli import app

    model = FakeTTSModel()
    _install_fake_qwen(monkeypatch, model)
    ref_wav = write_test_wav(tmp_path / "ref.wav")
    out_wav = tmp_path / "xvec.wav"

    res = runner.invoke(
        app,
        ["clone", "Hello", "--ref-audio", str(ref_wav), "--x-vector-only", "-o", str(out_wav)],
    )
    assert res.exit_code == 0, res.stderr
    assert out_wav.exists()
    assert model.calls[-1][0] == "generate_voice_clone"
    assert model.calls[-1][1].get("x_vector_only_mode") is True


def test_cli_generation_controls_flags(monkeypatch, tmp_path: Path):
    from resona.cli import app

    model = FakeTTSModel()
    _install_fake_qwen(monkeypatch, model)
    out_wav = tmp_path / "sampled.wav"

    res = runner.invoke(
        app,
        [
            "speak",
            "Hello",
            "--seed",
            "42",
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--top-k",
            "50",
            "--repetition-penalty",
            "1.1",
            "--max-new-tokens",
            "128",
            "-o",
            str(out_wav),
        ],
    )
    assert res.exit_code == 0, res.stderr
    assert out_wav.exists()
    assert model.calls[-1][0] == "generate_custom_voice"
    call_kwargs = model.calls[-1][1]
    assert call_kwargs.get("temperature") == pytest.approx(0.7)
    assert call_kwargs.get("top_p") == pytest.approx(0.9)
    assert call_kwargs.get("top_k") == 50
    assert call_kwargs.get("repetition_penalty") == pytest.approx(1.1)
    assert call_kwargs.get("max_new_tokens") == 128


def test_cli_chunk_and_concatenate_flags(monkeypatch, tmp_path: Path):
    from resona.cli import app

    model = FakeTTSModel()
    _install_fake_qwen(monkeypatch, model)
    out_wav = tmp_path / "chunked.wav"
    long_text = (
        "First sentence is long enough to contribute meaningfully to the total length. "
        "Second sentence adds even more words for splitting cleanly. "
        "Third sentence ensures we exceed one hundred sixty characters easily."
    )
    assert len(long_text) > 160

    res = runner.invoke(
        app,
        [
            "speak",
            long_text,
            "--chunk",
            "--max-chars",
            "80",
            "--pause-ms",
            "200",
            "-o",
            str(out_wav),
        ],
    )
    assert res.exit_code == 0, res.stderr
    assert out_wav.exists()
    assert len(model.calls) >= 1
    assert len(model.calls[0][1]["text"]) > 1


def test_cli_inspect_audio_fast_path_and_errors(monkeypatch, tmp_path: Path):
    import subprocess

    from resona.cli import app

    model = FakeTTSModel()
    _install_fake_qwen(monkeypatch, model)
    resona_wav = tmp_path / "spoken.wav"
    res_gen = runner.invoke(
        app,
        [
            "speak",
            "Inspect CLI line",
            "--speaker",
            "Ryan",
            "--seed",
            "99",
            "-o",
            str(resona_wav),
        ],
    )
    assert res_gen.exit_code == 0, res_gen.stderr
    assert resona_wav.exists()

    plain_wav = write_test_wav(tmp_path / "plain.wav")

    res_human = runner.invoke(app, ["inspect", str(resona_wav)])
    assert res_human.exit_code == 0, res_human.stderr
    assert "Inspect CLI line" in res_human.stdout
    assert "resona speak" in res_human.stdout

    res_single_json = runner.invoke(app, ["inspect", str(resona_wav), "--json"])
    assert res_single_json.exit_code == 0, res_single_json.stderr
    single_parsed = json.loads(res_single_json.stdout)
    single_item = single_parsed[0] if isinstance(single_parsed, list) else single_parsed
    assert single_item["has_resona_metadata"] is True
    assert single_item["metadata"]["text"] == "Inspect CLI line"
    assert single_item["metadata"]["seed"] == 99
    assert "recreate_cli" in single_item["metadata"]

    res_multi_json = runner.invoke(app, ["inspect", str(resona_wav), str(plain_wav), "--json"])
    assert res_multi_json.exit_code == 0, res_multi_json.stderr
    multi_parsed = json.loads(res_multi_json.stdout)
    assert isinstance(multi_parsed, list) and len(multi_parsed) == 2
    assert multi_parsed[0]["has_resona_metadata"] is True
    assert multi_parsed[1]["has_resona_metadata"] is False
    assert multi_parsed[1]["metadata"] is None

    res_missing = runner.invoke(app, ["inspect", str(tmp_path / "missing.wav")])
    assert res_missing.exit_code != 0

    script = "\n".join(
        [
            "import io, json, sys",
            "from contextlib import redirect_stdout",
            "from resona.cli import main",
            "buf = io.StringIO()",
            f"args = ['inspect', {str(resona_wav)!r}, '--json']",
            "sys.argv = ['resona', *args]",
            "try:",
            "    with redirect_stdout(buf):",
            "        main(args)",
            "except SystemExit as e:",
            "    assert e.code in (0, None), e.code",
            "payload = json.loads(buf.getvalue())",
            "item = payload[0] if isinstance(payload, list) else payload",
            "print(json.dumps({",
            "    'has_meta': item['has_resona_metadata'],",
            "    'heavy': [m for m in ('torch', 'qwen_tts') if m in sys.modules],",
            "}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    sub_result = json.loads(proc.stdout)
    assert sub_result["has_meta"] is True
    assert sub_result["heavy"] == []
