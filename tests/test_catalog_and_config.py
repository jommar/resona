"""Tests for ResonaConfig, catalog/profile integrity, and import-time guards."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


class TestConfigAndCatalog:
    def test_config_from_env_and_override_precedence(self, monkeypatch, tmp_path: Path):
        from resona.config import ResonaConfig

        env_out = tmp_path / "env-out"
        override_out = tmp_path / "override-out"

        monkeypatch.setenv("RESONA_MODEL_SIZE", "0.6B")
        monkeypatch.setenv("RESONA_DEVICE", "cpu")
        monkeypatch.setenv("RESONA_OUTPUT_DIR", str(env_out))
        monkeypatch.setenv("RESONA_TORCH_COMPILE", "1")
        monkeypatch.setenv("RESONA_COMPILE_MODE", "max-autotune")
        monkeypatch.setenv("RESONA_NORMALIZE", "0")
        monkeypatch.setenv("RESONA_TRIM_SILENCE", "false")
        monkeypatch.setenv("RESONA_MAX_IDLE_SECONDS", "12")
        monkeypatch.setenv("RESONA_IDLE_CHECK_MS", "250")
        monkeypatch.setenv("RESONA_ATTN_IMPL", "sdpa")
        monkeypatch.setenv("RESONA_WARMUP", "0")

        from_env = ResonaConfig.from_env()
        assert from_env.model_size == "0.6B"
        assert from_env.device == "cpu"
        assert Path(from_env.output_dir) == env_out
        assert from_env.torch_compile is True
        assert from_env.compile_mode == "max-autotune"
        assert from_env.normalize is False
        assert from_env.trim_silence is False
        assert from_env.max_idle_seconds == pytest.approx(12.0)
        assert from_env.idle_check_ms == pytest.approx(250.0)
        assert from_env.attn_impl == "sdpa"
        assert from_env.warmup is False

        overridden = ResonaConfig.from_env(
            model_size="1.7B",
            device="cuda:0",
            output_dir=override_out,
            normalize=True,
            trim_silence=True,
            max_idle_seconds=0.0,
            warmup=True,
        )
        assert overridden.model_size == "1.7B"
        assert overridden.device == "cuda:0"
        assert Path(overridden.output_dir) == override_out
        assert overridden.normalize is True
        assert overridden.trim_silence is True
        assert overridden.max_idle_seconds == pytest.approx(0.0)
        assert overridden.warmup is True

    def test_all_profiles_valid_against_speakers_and_languages(self):
        from resona.catalog import LANGUAGES, SPEAKERS
        from resona.profiles import PROFILES

        assert len(PROFILES) == 35
        assert PROFILES["sichuan_local"]["language"] == "Chinese"
        assert PROFILES["beijing_local"]["language"] == "Chinese"

        for name, profile in PROFILES.items():
            assert profile["speaker"] in SPEAKERS, f"{name} has invalid speaker {profile['speaker']!r}"
            assert profile["language"] in LANGUAGES, f"{name} has invalid language {profile['language']!r}"

    def test_resolve_and_filter_profiles(self):
        from resona.catalog import filter_profiles, resolve_profile
        from resona.profiles import PROFILES

        narrator = resolve_profile("narrator")
        assert narrator["speaker"] == "Ryan"
        assert narrator["language"] == "English"
        assert "narrator" in narrator["instruct"].lower()

        with pytest.raises(ValueError, match="unknown_profile_xyz"):
            resolve_profile("unknown_profile_xyz")

        all_profiles = filter_profiles()
        assert len(all_profiles) == len(PROFILES)

        chinese = filter_profiles(language="Chinese")
        assert "sichuan_local" in chinese
        assert "beijing_local" in chinese
        assert "narrator" not in chinese
        assert all(p["language"] == "Chinese" for p in chinese.values())

        dramatic_en = filter_profiles(tag="dramatic", language="English")
        assert "narrator" in dramatic_en
        assert "storyteller_cn" not in dramatic_en
        assert all(
            "dramatic" in p["tags"] and p["language"] == "English"
            for p in dramatic_en.values()
        )


class TestImportGuards:
    def _run_subprocess_check(self, code: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        return json.loads(proc.stdout)

    def test_catalog_and_config_import_no_threads_or_heavy_modules(self):
        result = self._run_subprocess_check(
            "import json, sys, threading; "
            "import resona.catalog, resona.config; "
            "print(json.dumps({"
            "'threads': [t.name for t in threading.enumerate()], "
            "'loaded': [m for m in ('torch', 'qwen_tts', 'numpy', 'mcp') if m in sys.modules]"
            "}))"
        )
        assert result["threads"] == ["MainThread"]
        assert result["loaded"] == []

    def test_server_import_spawns_zero_background_threads(self):
        result = self._run_subprocess_check(
            "import json, threading; "
            "import resona.server; "
            "print(json.dumps({'threads': [t.name for t in threading.enumerate()]}))"
        )
        assert result["threads"] == ["MainThread"]

    def test_cli_speakers_json_spawns_no_threads_or_torch(self):
        script = "\n".join([
            "import io, json, sys, threading",
            "from contextlib import redirect_stdout",
            "from resona.cli import main",
            "buf = io.StringIO()",
            "sys.argv = ['resona', 'speakers', '--json']",
            "try:",
            "    with redirect_stdout(buf):",
            "        main(['speakers', '--json'])",
            "except SystemExit as e:",
            "    assert e.code in (0, None), e.code",
            "payload = json.loads(buf.getvalue())",
            "print(json.dumps({",
            "    'has_ryan': 'Ryan' in payload,",
            "    'threads': [t.name for t in threading.enumerate()],",
            "    'heavy': [m for m in ('torch', 'qwen_tts') if m in sys.modules],",
            "}))",
        ])
        result = self._run_subprocess_check(script)
        assert result["has_ryan"] is True
        assert result["threads"] == ["MainThread"]
        assert result["heavy"] == []
