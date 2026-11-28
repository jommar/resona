"""Tests for ResonaConfig, catalog/profile integrity, and import-time guards."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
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

    def test_user_profiles_toml_json_merge_and_validation(self, monkeypatch, tmp_path: Path):
        from resona.catalog import filter_profiles, load_all_profiles, resolve_profile
        from resona.config import ResonaConfig
        from resona.model_manager import ModelManager

        toml_file = tmp_path / "profiles.toml"
        toml_file.write_text(
            '[custom_host]\n'
            'speaker = "Ryan"\n'
            'language = "English"\n'
            'instruct = "Warm host"\n'
            'tags = ["custom"]\n'
            '\n'
            '[narrator]\n'
            'speaker = "Aiden"\n'
            'language = "English"\n'
            'instruct = "Custom narrator"\n'
            'tags = ["dramatic", "custom"]\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("RESONA_PROFILES_FILE", str(toml_file))

        loaded = load_all_profiles()
        assert "custom_host" in loaded
        assert loaded["custom_host"]["speaker"] == "Ryan"
        assert loaded["custom_host"]["language"] == "English"
        assert loaded["custom_host"]["instruct"] == "Warm host"
        assert loaded["custom_host"]["tags"] == ["custom"]
        assert loaded["narrator"]["speaker"] == "Aiden"
        assert "sichuan_local" in loaded

        resolved_custom = resolve_profile("custom_host")
        assert resolved_custom["speaker"] == "Ryan"
        assert resolved_custom["instruct"] == "Warm host"
        assert resolve_profile("narrator")["speaker"] == "Aiden"

        filtered_custom = filter_profiles(tag="custom")
        assert "custom_host" in filtered_custom
        assert "narrator" in filtered_custom
        assert filtered_custom["narrator"]["speaker"] == "Aiden"

        cfg = ResonaConfig.from_env(
            device="cpu",
            output_dir=tmp_path / "out",
            max_idle_seconds=0.0,
            warmup=False,
        )
        manager = ModelManager(config=cfg, enable_idle_unload=False)
        manager_profiles = manager.get_profiles()
        assert "custom_host" in manager_profiles
        assert manager_profiles["narrator"]["speaker"] == "Aiden"
        assert "sichuan_local" in manager_profiles

        json_file = tmp_path / "profiles.json"
        json_file.write_text(
            json.dumps(
                {
                    "json_host": {
                        "speaker": "Serena",
                        "language": "English",
                        "instruct": "Calm host",
                        "tags": ["json"],
                    }
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("RESONA_PROFILES_FILE", str(json_file))

        json_loaded = load_all_profiles()
        assert "json_host" in json_loaded
        assert json_loaded["json_host"]["speaker"] == "Serena"
        assert json_loaded["narrator"]["speaker"] == "Ryan"
        assert resolve_profile("json_host")["instruct"] == "Calm host"

        bad_speaker_file = tmp_path / "bad_speaker.toml"
        bad_speaker_file.write_text(
            '[bad_one]\n'
            'speaker = "NonExistentSpeaker"\n'
            'language = "English"\n'
            'instruct = "Invalid"\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("RESONA_PROFILES_FILE", str(bad_speaker_file))
        with pytest.raises(ValueError):
            load_all_profiles()

        bad_lang_file = tmp_path / "bad_lang.toml"
        bad_lang_file.write_text(
            '[bad_two]\n'
            'speaker = "Ryan"\n'
            'language = "Klingon"\n'
            'instruct = "Invalid"\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("RESONA_PROFILES_FILE", str(bad_lang_file))
        with pytest.raises(ValueError):
            load_all_profiles()

    def test_pyproject_declares_direct_dependencies(self):
        pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with pyproject_path.open("rb") as fh:
            data = tomllib.load(fh)

        dependencies = data["project"]["dependencies"]
        declared = {
            re.split(r"[<>=!~;\s\[]", dep.strip(), maxsplit=1)[0].lower()
            for dep in dependencies
        }
        assert "httpx" in declared
        assert "safetensors" in declared

    def test_catalog_validators_and_edge_cases(self):
        from resona.catalog import (
            validate_int,
            validate_language,
            validate_mode,
            validate_model_mode,
            validate_number,
        )

        assert validate_mode("custom_voice") == "custom_voice"
        with pytest.raises(ValueError):
            validate_mode("invalid_mode")

        assert validate_language("English") == "English"
        with pytest.raises(ValueError, match="at index 2"):
            validate_language("Klingon", index=2)
        with pytest.raises(ValueError, match="Profile 'bad'"):
            validate_language("Klingon", context="Profile 'bad'")

        assert "custom_voice" in validate_model_mode("custom_voice", "0.6B")
        with pytest.raises(ValueError, match="RESONA_MODEL_SIZE=1.7B"):
            validate_model_mode("voice_design", "0.6B", include_hint=True)
        assert validate_model_mode("custom_voice", "99B", allow_unknown_size=True) == {}

        assert validate_int(0, "top_k", min_value=0) == 0
        for bad_int in (True, False, 1.5, "42", None):
            with pytest.raises(ValueError):
                validate_int(bad_int, "seed")
        with pytest.raises(ValueError):
            validate_int(0, "max_new_tokens", min_value=1)

        assert validate_number(1, "temperature", min_value=0) == pytest.approx(1.0)
        for bad_num in (True, False, float("nan"), float("inf"), float("-inf"), "0.5", None):
            with pytest.raises(ValueError):
                validate_number(bad_num, "temperature", min_value=0)
        with pytest.raises(ValueError):
            validate_number(0.0, "top_p", exclusive_min=0, max_value=1)
        with pytest.raises(ValueError):
            validate_number(1.2, "top_p", exclusive_min=0, max_value=1)


class TestImportGuards:
    def _run_subprocess_check(self, code: str, env: dict[str, str] | None = None) -> dict:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            env=env,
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

    def test_catalog_fast_path_no_heavy_imports(self, tmp_path: Path):
        profiles_toml = tmp_path / "profiles.toml"
        profiles_toml.write_text(
            '[fast_profile]\n'
            'speaker = "Ryan"\n'
            'language = "English"\n'
            'instruct = "Crisp fast-path voice"\n'
            'tags = ["fast"]\n',
            encoding="utf-8",
        )
        script = "\n".join([
            "import io, json, sys",
            "from contextlib import redirect_stdout",
            "import resona.catalog",
            "loaded_profiles = resona.catalog.load_all_profiles()",
            "from resona.cli import main",
            "buf = io.StringIO()",
            "sys.argv = ['resona', 'profiles', '--json']",
            "try:",
            "    with redirect_stdout(buf):",
            "        main(['profiles', '--json'])",
            "except SystemExit as e:",
            "    assert e.code in (0, None), e.code",
            "payload = json.loads(buf.getvalue())",
            "print(json.dumps({",
            "    'has_in_loader': 'fast_profile' in loaded_profiles,",
            "    'has_in_cli': 'fast_profile' in payload,",
            "    'heavy': [m for m in ('torch', 'numpy') if m in sys.modules],",
            "}))",
        ])
        env = {**os.environ, "RESONA_PROFILES_FILE": str(profiles_toml)}
        result = self._run_subprocess_check(script, env=env)
        assert result["has_in_loader"] is True
        assert result["has_in_cli"] is True
        assert result["heavy"] == []
