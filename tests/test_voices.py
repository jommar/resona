"""Tests for persistent saved voice prompt storage and validation."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_saved_voice_store_lifecycle_and_validation(tmp_path: Path):
    import torch
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

    from resona.voices import VoiceStore

    voices_dir = tmp_path / "voices"
    store = VoiceStore(voices_dir)

    ref_code = torch.arange(8, dtype=torch.long).reshape(1, 8)
    ref_spk_embedding = torch.linspace(0.1, 1.6, 16, dtype=torch.float32).reshape(1, 16)
    prompt_item = VoiceClonePromptItem(
        ref_code=ref_code,
        ref_spk_embedding=ref_spk_embedding,
        x_vector_only_mode=False,
        icl_mode=True,
        ref_text="Hello",
    )

    for invalid_name in ("../escape", "a/b", "", ".hidden", "bad name"):
        with pytest.raises(ValueError):
            store.save_prompt(
                invalid_name,
                [prompt_item],
                model_size="1.7B",
                source_mode="voice_clone",
            )

    store.save_prompt(
        "alice",
        [prompt_item],
        model_size="1.7B",
        source_mode="voice_clone",
    )

    alice_dir = voices_dir / "alice"
    assert (alice_dir / "prompt.safetensors").is_file()
    assert (alice_dir / "meta.json").is_file()

    voices = store.list_voices()
    assert len(voices) == 1
    assert voices[0]["name"] == "alice"
    assert voices[0]["source_mode"] == "voice_clone"
    assert voices[0]["model_size"] == "1.7B"

    items, meta = store.load_prompt("alice", expected_model_size="1.7B")
    assert isinstance(items, list)
    assert len(items) == 1
    assert isinstance(items[0], VoiceClonePromptItem)
    assert torch.equal(items[0].ref_code, ref_code)
    assert torch.allclose(items[0].ref_spk_embedding, ref_spk_embedding)
    assert items[0].x_vector_only_mode is False
    assert items[0].icl_mode is True
    assert items[0].ref_text == "Hello"
    assert meta["model_size"] == "1.7B"

    with pytest.raises(ValueError):
        store.load_prompt("alice", expected_model_size="0.6B")

    store.delete_voice("alice")
    assert not alice_dir.exists()

    with pytest.raises((ValueError, FileNotFoundError)):
        store.load_prompt("alice", expected_model_size="1.7B")
