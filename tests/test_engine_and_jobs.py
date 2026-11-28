"""Tests for ResonaEngine synthesis/validation/path resolution and JobStore."""

from __future__ import annotations

import re
import time
import wave
from pathlib import Path

import pytest

from conftest import FakeModelManager, FakeTTSModel, write_test_wav


def _assert_valid_wav(path: Path) -> None:
    assert path.exists(), f"Expected WAV file at {path}"
    with wave.open(str(path), "rb") as wf:
        assert wf.getnframes() > 0
        assert wf.getframerate() == 24000


def _extract_files(result) -> list[str]:
    if isinstance(result, dict):
        return result["files"]
    return list(result)


class TestResonaEngine:
    def test_synthesize_custom_voice_profile_override_and_exact_out_path(
        self, tmp_path: Path, fake_model: FakeTTSModel
    ):
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine
        from resona.profiles import PROFILES

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        target = tmp_path / "exact" / "hello.wav"
        result = engine.synthesize(
            "custom_voice",
            {
                "text": ["Hello world"],
                "profile": "narrator",
                "speaker": ["Aiden"],
                "out_path": str(target),
            },
        )
        files = _extract_files(result)
        assert files == [str(target.resolve())]
        _assert_valid_wav(target)

        assert len(fake_model.calls) == 1
        method, kwargs = fake_model.calls[0]
        assert method == "generate_custom_voice"
        assert kwargs["speaker"] == ["Aiden"]
        assert kwargs["language"] == [PROFILES["narrator"]["language"]]
        assert kwargs["instruct"] == [PROFILES["narrator"]["instruct"]]

    def test_synthesize_voice_design_batch_writes_timestamped_wavs(
        self, tmp_path: Path, fake_model: FakeTTSModel
    ):
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        out_dir = tmp_path / "batch_out"
        cfg = ResonaConfig.from_env(device="cpu", output_dir=out_dir, warmup=False)
        manager = FakeModelManager(output_dir=out_dir, model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        result = engine.synthesize(
            "voice_design",
            {
                "text": ["Line one", "Line two"],
                "language": ["English", "English"],
                "instruct": ["Deep male narrator", "Warm female guide"],
                "output_dir": str(out_dir),
            },
        )
        files = _extract_files(result)
        assert len(files) == 2
        for idx, file_str in enumerate(files):
            path = Path(file_str)
            assert path.parent == out_dir.resolve()
            assert re.match(rf"^voice_design_{idx}_\d+\.wav$", path.name), path.name
            _assert_valid_wav(path)

    def test_synthesize_voice_clone_writes_wav(self, tmp_path: Path, fake_model: FakeTTSModel):
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        ref_wav = write_test_wav(tmp_path / "ref.wav")
        target = tmp_path / "cloned.wav"
        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        result = engine.synthesize(
            "voice_clone",
            {
                "text": ["Cloned speech"],
                "language": ["English"],
                "ref_audio": str(ref_wav),
                "ref_text": "Reference transcript",
                "out_path": str(target),
            },
        )
        files = _extract_files(result)
        assert files == [str(target.resolve())]
        _assert_valid_wav(target)
        assert fake_model.calls[0][0] == "generate_voice_clone"

    def test_out_path_rejected_for_multiple_utterances(self, tmp_path: Path, fake_model: FakeTTSModel):
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        with pytest.raises(ValueError):
            engine.resolve_output_paths(
                "custom_voice",
                count=2,
                output_dir=tmp_path / "out",
                out_path=tmp_path / "single.wav",
            )

        with pytest.raises(ValueError):
            engine.synthesize(
                "custom_voice",
                {
                    "text": ["First", "Second"],
                    "language": ["English", "English"],
                    "speaker": ["Ryan", "Ryan"],
                    "out_path": str(tmp_path / "single.wav"),
                },
            )

    def test_validate_generation_args_rejects_invalid_inputs(self, tmp_path: Path, fake_model: FakeTTSModel):
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        with pytest.raises(ValueError):
            engine.validate_generation_args("invalid_mode", {"text": ["hi"], "language": ["English"]})

        with pytest.raises(ValueError):
            engine.validate_generation_args(
                "custom_voice",
                {"text": ["hi"], "language": ["English"], "speaker": ["NotASpeaker"]},
            )

        with pytest.raises(ValueError):
            engine.validate_generation_args(
                "custom_voice",
                {"text": ["hi"], "language": ["Klingon"], "speaker": ["Ryan"]},
            )

        with pytest.raises(ValueError):
            engine.validate_generation_args(
                "custom_voice",
                {"text": ["hi"], "profile": "no_such_profile"},
            )


class TestJobStore:
    def test_batch_jobs_independent_dicts_no_created_leak_and_cleanup_on_read(
        self, tmp_path: Path
    ):
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine

        model = FakeTTSModel(delay_s=0.05)
        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)
        store = JobStore(engine, start_cleanup=False)

        submitted = store.submit_generation(
            "custom_voice",
            {
                "text": ["One", "Two"],
                "language": ["English", "English"],
                "speaker": ["Ryan", "Aiden"],
            },
        )
        files = _extract_files(submitted)
        assert len(files) == 2

        deadline = time.monotonic() + 5.0
        statuses = {}
        while time.monotonic() < deadline:
            statuses = store.check_job(files)
            for status in statuses.values():
                assert "_created" not in status
            if all(s["status"] == "done" for s in statuses.values()):
                break
            time.sleep(0.02)

        assert all(statuses[p]["status"] == "done" for p in files)
        # Status dicts for distinct paths must be independent objects.
        assert statuses[files[0]] is not statuses[files[1]]
        statuses[files[0]]["mutated"] = True
        assert "mutated" not in statuses[files[1]]

        # Error jobs must be cleaned up after read (no stale error returned on second read).
        failing_model = FakeTTSModel(fail_with=RuntimeError("boom"))
        failing_manager = FakeModelManager(output_dir=tmp_path / "err_out", model=failing_model, config=cfg)
        failing_store = JobStore(ResonaEngine(failing_manager, config=cfg), start_cleanup=False)
        err_files = _extract_files(
            failing_store.submit_generation(
                "custom_voice",
                {"text": ["Fail"], "language": ["English"], "speaker": ["Ryan"]},
            )
        )
        deadline = time.monotonic() + 5.0
        err_status = {}
        while time.monotonic() < deadline:
            err_status = failing_store.check_job(err_files)
            assert "_created" not in err_status[err_files[0]]
            if err_status[err_files[0]]["status"] == "error":
                break
            time.sleep(0.02)
        assert err_status[err_files[0]]["status"] == "error"

        # After reading an error status, the entry is removed from memory.
        after_cleanup = failing_store.check_job(err_files)
        assert after_cleanup[err_files[0]]["status"] != "error"

    def test_submit_preload_validates_mode_upfront(self, tmp_path: Path, fake_model: FakeTTSModel):
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        store = JobStore(ResonaEngine(manager, config=cfg), start_cleanup=False)

        with pytest.raises(ValueError):
            store.submit_preload("invalid_mode")
