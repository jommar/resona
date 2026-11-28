"""Tests for the Resona Typer CLI and backwards-compatible MCP entrypoint."""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from pathlib import Path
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


def _install_fake_qwen(monkeypatch, model: FakeTTSModel) -> None:
    fake_qwen = types.SimpleNamespace(
        Qwen3TTSModel=types.SimpleNamespace(from_pretrained=lambda *a, **kw: model)
    )
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen)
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
