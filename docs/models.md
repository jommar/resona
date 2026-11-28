# Models

Resona runs the open-weight **Qwen3-TTS 12Hz** models locally via `qwen_tts.Qwen3TTSModel`. Models default to the **1.7B** size (`RESONA_MODEL_SIZE=1.7B`) and load in `bfloat16` on GPU (`cuda:0` by default) or `float32` on CPU.

## Built-in Model Map

| Mode / CLI Command | `1.7B` (default) | `0.6B` (`--model-size 0.6B`) |
| --- | --- | --- |
| `custom_voice` (`resona speak`) | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` |
| `voice_design` (`resona design`) | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Not available |
| `voice_clone` (`resona clone`) | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |

## Using a Different Model

You can override the model ID or point to a local directory with environment variables:

- `RESONA_MODEL_CUSTOM_VOICE_PATH`
- `RESONA_MODEL_VOICE_DESIGN_PATH`
- `RESONA_MODEL_VOICE_CLONE_PATH`

**Compatibility:**

- Works with fine-tuned Qwen3-TTS checkpoints, local mirrors of the weights (for offline runs), or other Qwen3-TTS variants compatible with `Qwen3TTSModel.from_pretrained(...)` and its `generate_custom_voice`, `generate_voice_design`, and `generate_voice_clone` methods.
- Does not work with unrelated TTS architectures (such as Kokoro, Chatterbox, or XTTS).
- The model-size check runs before reading the path override, so `RESONA_MODEL_VOICE_DESIGN_PATH` still requires `RESONA_MODEL_SIZE=1.7B`.

## Concurrency, VRAM Lifecycle & Compatibility

- **Serialized GPU inference:** `ModelManager` serializes concurrent model executions so simultaneous requests never race on GPU memory or RNG state (enabling deterministic `--seed` runs), while `/health`, `/api/status`, and non-blocking `unload` remain responsive.
- **VRAM unloading:** Models unload automatically after `RESONA_MAX_IDLE_SECONDS` (default `30`s in server mode; disabled in local CLI mode) or on demand via `resona unload`, MCP `unload`, or `POST /api/unload` when idle.
- **Saved voice size compatibility:** Saved voice clone prompts (`prompt.safetensors`) store speaker embeddings whose dimensions depend on `model_size`. A voice saved with `1.7B` cannot be loaded on `0.6B` (and vice versa) — Resona raises a `ValueError` on mismatch.

## Where Models Are Stored on Disk

Models are downloaded automatically from HuggingFace Hub on first use and stored in the standard HuggingFace cache directory:

- Default location: `~/.cache/huggingface/hub` (or `%USERPROFILE%\.cache\huggingface\hub` on Windows)
- Override with `HF_HOME` or `HF_HUB_CACHE`

Each model lives under a `models--<org>--<repo>` folder (for example, `models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice`).

## Checking for Newer Models

1. **Query the HuggingFace API for new Qwen TTS releases** (newest first):

   ```bash
   curl -s 'https://huggingface.co/api/models?author=Qwen&search=TTS&sort=lastModified&direction=-1&limit=10' \
     | jq -r '.[] | "\(.lastModified)  \(.id)"'
   ```

   Also check by pipeline tag in case a future release does not include `TTS` in its name:

   ```bash
   curl -s 'https://huggingface.co/api/models?author=Qwen&pipeline_tag=text-to-speech&sort=lastModified&direction=-1&limit=10' \
     | jq -r '.[] | "\(.lastModified)  \(.id)"'
   ```

2. **Watch the `qwen-tts` package and upstream repositories** (new model generations usually ship with a library update):

   ```bash
   curl -s https://pypi.org/pypi/qwen-tts/json | jq -r '.info.version'
   ```

   - GitHub: <https://github.com/QwenLM/Qwen3-TTS>
   - HuggingFace collection: <https://huggingface.co/collections/Qwen/qwen3-tts>

3. **Check whether weights in an existing repo changed:**

   When online, `Qwen3TTSModel.from_pretrained(...)` checks HuggingFace for newer commits automatically. To check manually, compare the commit hash in `<HF_HUB_CACHE>/models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice/refs/main` against the remote `sha`:

   ```bash
   curl -s https://huggingface.co/api/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice | jq -r '.sha'
   ```
