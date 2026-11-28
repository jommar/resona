"""Tests for ResonaEngine synthesis/validation/path resolution and JobStore."""

from __future__ import annotations

import json
import re
import shutil
import time
import wave
from pathlib import Path

import numpy as np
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


def _voice_names(voices) -> set[str]:
    if isinstance(voices, dict):
        return set(voices.keys())
    return {v["name"] if isinstance(v, dict) else str(v) for v in voices}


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

    def test_saved_voice_clone_and_validation(self, tmp_path: Path, fake_model: FakeTTSModel):
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        ref_wav = write_test_wav(tmp_path / "ref.wav")
        out_wav = tmp_path / "out_alice.wav"
        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            voices_dir=tmp_path / "voices",
            warmup=False,
        )
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        engine.save_voice(name="alice", ref_audio=str(ref_wav), ref_text="Reference")
        assert "alice" in _voice_names(engine.list_voices())

        result = engine.synthesize(
            "voice_clone",
            {
                "text": ["Hello"],
                "language": ["English"],
                "voice": "alice",
                "out_path": str(out_wav),
            },
        )
        assert _extract_files(result) == [str(out_wav.resolve())]
        _assert_valid_wav(out_wav)

        clone_calls = [kwargs for method, kwargs in fake_model.calls if method == "generate_voice_clone"]
        assert len(clone_calls) == 1
        prompt = clone_calls[0]["voice_clone_prompt"]
        assert isinstance(prompt, list)
        assert len(prompt) == 1
        assert isinstance(prompt[0], VoiceClonePromptItem)

        with pytest.raises(ValueError):
            engine.validate_generation_args(
                "voice_clone",
                {
                    "text": ["Hello"],
                    "language": ["English"],
                    "voice": "alice",
                    "ref_audio": str(ref_wav),
                    "ref_text": "Reference",
                },
            )

        with pytest.raises(ValueError):
            engine.save_voice(name="../bad", ref_audio=str(ref_wav), ref_text="Reference")

        engine.delete_voice("alice")
        assert "alice" not in _voice_names(engine.list_voices())

    def test_design_then_clone_saves_and_reuses_voice(
        self, tmp_path: Path, fake_model: FakeTTSModel
    ):
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        voices_dir = tmp_path / "voices"
        out_wav = tmp_path / "sage_out.wav"
        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            voices_dir=voices_dir,
            warmup=False,
        )
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        engine.save_voice(name="sage", instruct="Calm elder narrator", language="English")
        assert manager.used_modes == ["voice_design", "voice_clone"]

        voice_dir = voices_dir / "sage"
        assert (voice_dir / "prompt.safetensors").exists()
        assert (voice_dir / "ref.wav").exists()
        meta_path = voice_dir / "meta.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["source_mode"] == "voice_design"

        result = engine.synthesize(
            "voice_clone",
            {
                "text": ["Speak"],
                "language": ["English"],
                "voice": "sage",
                "out_path": str(out_wav),
            },
        )
        assert _extract_files(result) == [str(out_wav.resolve())]
        _assert_valid_wav(out_wav)

    def test_voice_clone_x_vector_only_mode(self, tmp_path: Path, fake_model: FakeTTSModel):
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        ref_wav = write_test_wav(tmp_path / "ref.wav")
        out_wav = tmp_path / "xvec.wav"
        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        result = engine.synthesize(
            "voice_clone",
            {
                "text": ["Hi"],
                "language": ["English"],
                "ref_audio": str(ref_wav),
                "x_vector_only_mode": True,
                "out_path": str(out_wav),
            },
        )
        assert _extract_files(result) == [str(out_wav.resolve())]
        _assert_valid_wav(out_wav)

        method, kwargs = fake_model.calls[0]
        assert method == "generate_voice_clone"
        assert kwargs.get("x_vector_only_mode") is True

        with pytest.raises(ValueError):
            engine.validate_generation_args(
                "voice_clone",
                {
                    "text": ["Hi"],
                    "language": ["English"],
                    "ref_audio": str(ref_wav),
                    "x_vector_only_mode": False,
                },
            )

    def test_generation_controls_sampling_greedy_and_seed(self, tmp_path: Path):
        import torch

        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        class SeedRecordingFakeModel(FakeTTSModel):
            def __init__(self):
                super().__init__()
                self.recorded_rands: list[list[float]] = []

            def _run(self, method: str, kwargs: dict):
                self.recorded_rands.append(torch.rand(4).tolist())
                return super()._run(method, kwargs)

        model = SeedRecordingFakeModel()
        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        sampling_args = {
            "text": ["Seeded run"],
            "language": ["English"],
            "speaker": ["Ryan"],
            "seed": 42,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50,
            "repetition_penalty": 1.1,
            "max_new_tokens": 128,
        }
        engine.synthesize("custom_voice", {**sampling_args, "out_path": str(tmp_path / "s1.wav")})
        engine.synthesize("custom_voice", {**sampling_args, "out_path": str(tmp_path / "s2.wav")})

        assert len(model.recorded_rands) == 2
        assert model.recorded_rands[0] == model.recorded_rands[1]
        _, first_kwargs = model.calls[0]
        assert first_kwargs["temperature"] == 0.7
        assert first_kwargs["top_p"] == 0.9
        assert first_kwargs["top_k"] == 50
        assert first_kwargs["repetition_penalty"] == 1.1
        assert first_kwargs["max_new_tokens"] == 128

        engine.synthesize(
            "custom_voice",
            {
                "text": ["Greedy run"],
                "language": ["English"],
                "speaker": ["Ryan"],
                "temperature": 0,
                "out_path": str(tmp_path / "greedy.wav"),
            },
        )
        _, greedy_kwargs = model.calls[2]
        assert greedy_kwargs["do_sample"] is False
        assert greedy_kwargs["subtalker_dosample"] is False
        assert "temperature" not in greedy_kwargs

        base = {"text": ["Check"], "language": ["English"], "speaker": ["Ryan"]}
        for bad_override in (
            {"temperature": -0.1},
            {"top_p": 0.0},
            {"top_p": 1.5},
            {"top_k": -1},
            {"repetition_penalty": 0.0},
            {"max_new_tokens": 0},
        ):
            with pytest.raises(ValueError):
                engine.validate_generation_args("custom_voice", {**base, **bad_override})

    def test_chunk_and_concatenate_engine_and_job_store(self, tmp_path: Path):
        import soundfile as sf

        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine
        from resona.model_manager import post_process_audio

        class PaddedFakeModel(FakeTTSModel):
            def _make_wavs(self, count: int) -> list[np.ndarray]:
                silence = np.zeros(int(self.sample_rate * 0.5), dtype=np.float32)
                t = np.linspace(0.0, 0.1, int(self.sample_rate * 0.1), dtype=np.float32)
                tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
                padded = np.concatenate([silence, tone, silence])
                return [padded.copy() for _ in range(count)]

        model = PaddedFakeModel()
        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        long_text = (
            "First sentence is clearly long enough to force a split on boundary. "
            "Second sentence continues the story with more detail for chunking. "
            "Third sentence wraps up the paragraph past one hundred sixty characters."
        )
        assert len(long_text) > 160

        out_wav = tmp_path / "chunked.wav"
        result = engine.synthesize(
            "custom_voice",
            {
                "text": [long_text],
                "language": ["English"],
                "speaker": ["Ryan"],
                "chunk": True,
                "max_chars": 80,
                "pause_ms": 200,
                "out_path": str(out_wav),
            },
        )
        assert _extract_files(result) == [str(out_wav.resolve())]
        _assert_valid_wav(out_wav)

        chunk_texts = [t for _, kw in model.calls for t in kw["text"]]
        assert len(chunk_texts) > 1

        raw_chunk = model._make_wavs(1)[0]
        trimmed_len = len(
            post_process_audio(raw_chunk, model.sample_rate, normalize=False, trim_silence=True)
        )
        gap_samples = int(model.sample_rate * 0.2)
        expected_len = len(chunk_texts) * trimmed_len + (len(chunk_texts) - 1) * gap_samples

        audio, sr = sf.read(str(out_wav), dtype="float32")
        assert sr == model.sample_rate
        assert abs(len(audio) - expected_len) <= 4
        # Normalizing once after silence-gap insertion keeps the joined RMS near target_rms (0.1).
        rms = float(np.sqrt(np.mean(audio**2)))
        assert abs(rms - 0.1) < 0.015

        store = JobStore(engine, start_cleanup=False)
        job_wav = tmp_path / "chunked_job.wav"
        submitted = store.submit_generation(
            "custom_voice",
            {
                "text": [long_text],
                "language": ["English"],
                "speaker": ["Ryan"],
                "chunk": True,
                "max_chars": 80,
                "pause_ms": 200,
                "out_path": str(job_wav),
            },
        )
        job_files = _extract_files(submitted)
        assert job_files == [str(job_wav.resolve())]

        deadline = time.monotonic() + 5.0
        status = {}
        while time.monotonic() < deadline:
            status = store.check_job(job_files)
            if status[job_files[0]]["status"] == "done":
                break
            time.sleep(0.01)
        assert status[job_files[0]]["status"] == "done"
        _assert_valid_wav(job_wav)

    def test_engine_output_format_inference_and_preflight(
        self, tmp_path: Path, fake_model: FakeTTSModel, monkeypatch: pytest.MonkeyPatch
    ):
        import soundfile as sf

        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        flac_result = engine.synthesize(
            "custom_voice",
            {
                "text": ["Flac test"],
                "language": ["English"],
                "speaker": ["Ryan"],
                "format": "flac",
            },
        )
        flac_path = Path(_extract_files(flac_result)[0])
        assert flac_path.suffix == ".flac"
        assert flac_path.exists() and flac_path.stat().st_size > 0
        assert flac_result["format"] == "flac"

        ogg_path = tmp_path / "clip.ogg"
        ogg_result = engine.synthesize(
            "custom_voice",
            {
                "text": ["Ogg test"],
                "language": ["English"],
                "speaker": ["Ryan"],
                "out_path": str(ogg_path),
            },
        )
        assert ogg_result["format"] == "ogg"
        assert ogg_path.exists() and ogg_path.stat().st_size > 0

        fresh_manager = FakeModelManager(output_dir=tmp_path / "out2", model=fake_model, config=cfg)
        fresh_engine = ResonaEngine(fresh_manager, config=cfg)
        with pytest.raises(ValueError):
            fresh_engine.synthesize(
                "custom_voice",
                {
                    "text": ["Conflict"],
                    "language": ["English"],
                    "speaker": ["Ryan"],
                    "format": "mp3",
                    "out_path": str(tmp_path / "clip.wav"),
                },
            )
        assert fresh_manager.used_modes == []

        monkeypatch.setattr(shutil, "which", lambda _cmd: None)
        monkeypatch.setattr(sf, "available_formats", lambda: {"WAV": "WAV (Microsoft)"})
        monkeypatch.setattr(
            sf,
            "available_subtypes",
            lambda *args, **kwargs: {"PCM_16": "Signed 16 bit PCM"}
            if not args and not kwargs
            else {},
        )
        with pytest.raises(ValueError):
            fresh_engine.synthesize(
                "custom_voice",
                {
                    "text": ["Unavailable opus"],
                    "language": ["English"],
                    "speaker": ["Ryan"],
                    "format": "opus",
                },
            )
        assert fresh_manager.used_modes == []

    def test_engine_embeds_audio_metadata_on_synthesize(
        self, tmp_path: Path, fake_model: FakeTTSModel
    ):
        import shlex

        import resona
        from resona.audio import inspect_audio_file, read_audio_metadata
        from resona.config import ResonaConfig
        from resona.engine import ResonaEngine

        out_dir = tmp_path / "meta_out"
        cfg = ResonaConfig.from_env(device="cpu", output_dir=out_dir, warmup=False)
        manager = FakeModelManager(output_dir=out_dir, model=fake_model, config=cfg)
        engine = ResonaEngine(manager, config=cfg)

        target_flac = out_dir / "narrated.flac"
        engine.synthesize(
            "custom_voice",
            {
                "text": ["Once upon a time."],
                "profile": "narrator",
                "seed": 7,
                "temperature": 0.6,
                "normalize": True,
                "trim_silence": False,
                "format": "flac",
                "out_path": str(target_flac),
            },
        )
        assert list(out_dir.iterdir()) == [target_flac]

        meta = read_audio_metadata(target_flac)
        assert meta is not None
        assert meta["schema_version"] == 1
        assert meta["resona_version"] == resona.__version__
        assert meta["mode"] == "custom_voice"
        assert meta["model_size"] == cfg.model_size
        assert meta["text"] == "Once upon a time."
        assert meta["profile"] == "narrator"
        assert meta["seed"] == 7
        assert meta["temperature"] == pytest.approx(0.6)
        assert meta["normalize"] is True
        assert meta["trim_silence"] is False
        assert meta["format"] == "flac"
        assert meta["sample_rate"] == fake_model.sample_rate
        assert meta["duration_seconds"] > 0

        tokens = shlex.split(meta["recreate_cli"])
        assert tokens[:2] == ["resona", "speak"]
        assert "Once upon a time." in tokens
        assert not ({"-o", "--out", "-d", "--output-dir"} & set(tokens))

        design_wav = out_dir / "designed.wav"
        engine.synthesize(
            "voice_design",
            {
                "text": ["Hello design"],
                "language": ["English"],
                "instruct": ["Warm calm voice"],
                "out_path": str(design_wav),
            },
        )
        design_info = inspect_audio_file(design_wav)
        assert design_info["has_resona_metadata"] is True
        design_meta = design_info["metadata"]
        assert design_meta["mode"] == "voice_design"
        assert design_meta["instruct"] == "Warm calm voice"
        assert shlex.split(design_meta["recreate_cli"])[:2] == ["resona", "design"]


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

        # Error jobs remain readable across repeated checks until TTL expires.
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

        second_read = failing_store.check_job(err_files)
        assert second_read[err_files[0]]["status"] == "error"
        assert "boom" in second_read[err_files[0]]["error"]
        assert "_created" not in second_read[err_files[0]]

    def test_submit_preload_validates_mode_upfront(self, tmp_path: Path, fake_model: FakeTTSModel):
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=fake_model, config=cfg)
        store = JobStore(ResonaEngine(manager, config=cfg), start_cleanup=False)

        with pytest.raises(ValueError):
            store.submit_preload("invalid_mode")

    def test_check_job_retains_terminal_entries_until_ttl(self, tmp_path: Path):
        from resona.config import ResonaConfig
        from resona.engine import JobStore, ResonaEngine

        cfg = ResonaConfig.from_env(device="cpu", output_dir=tmp_path / "out", warmup=False)
        manager = FakeModelManager(output_dir=tmp_path / "out", model=FakeTTSModel(), config=cfg)
        store = JobStore(ResonaEngine(manager, config=cfg), ttl_seconds=0.15, start_cleanup=False)

        submitted = store.submit_generation(
            "custom_voice",
            {"text": ["Hello"], "language": ["English"], "speaker": ["Ryan"]},
        )
        files = _extract_files(submitted)

        deadline = time.monotonic() + 5.0
        first_done = {}
        while time.monotonic() < deadline:
            first_done = store.check_job(files)
            if first_done[files[0]]["status"] == "done":
                break
            time.sleep(0.005)

        second_done = store.check_job(files)
        for poll in (first_done[files[0]], second_done[files[0]]):
            assert poll["status"] == "done"
            assert poll["duration_seconds"] > 0
            assert poll["sample_rate"] == 24000
            assert poll["format"] == "wav"
            assert poll["size_bytes"] > 0
            assert not any(k.startswith("_") for k in poll)

        failing_model = FakeTTSModel(fail_with=RuntimeError("boom"))
        failing_manager = FakeModelManager(
            output_dir=tmp_path / "err_out", model=failing_model, config=cfg
        )
        failing_store = JobStore(
            ResonaEngine(failing_manager, config=cfg), ttl_seconds=0.15, start_cleanup=False
        )
        err_files = _extract_files(
            failing_store.submit_generation(
                "custom_voice",
                {"text": ["Fail"], "language": ["English"], "speaker": ["Ryan"]},
            )
        )

        deadline = time.monotonic() + 5.0
        first_err = {}
        while time.monotonic() < deadline:
            first_err = failing_store.check_job(err_files)
            if first_err[err_files[0]]["status"] == "error":
                break
            time.sleep(0.005)

        second_err = failing_store.check_job(err_files)
        for poll in (first_err[err_files[0]], second_err[err_files[0]]):
            assert poll["status"] == "error"
            assert "boom" in poll["error"]
            assert not any(k.startswith("_") for k in poll)

        time.sleep(0.22)
        after_ttl = failing_store.check_job(err_files)
        assert after_ttl[err_files[0]]["status"] != "error"
