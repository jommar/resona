# Resona

Bring your own voice model. Run anywhere.

MCP server for Qwen3-TTS — generates speech locally using open-source
models with voice cloning, voice design, and preset voices in 10 languages.

## AI Installation Guide

**Prerequisites:** NVIDIA GPU, CUDA 12.x, Python >= 3.12, [uv]

### Install

```bash
uv tool install git+https://github.com/your-org/resona
```

For local development:

```bash
git clone https://github.com/your-org/resona
cd resona
uv sync
```

### Configure MCP Client

Add to your MCP client config (`claude_desktop_config.json`,
`.opencode/config.json`, etc.):

```json
{
  "mcpServers": {
    "resona": {
      "command": "uvx",
      "args": ["resona"],
      "env": {
        "RESONA_DEVICE": "cuda:0",
        "RESONA_OUTPUT_DIR": "/tmp/resona",
        "RESONA_MODEL_SIZE": "1.7B"
      }
    }
  }
}
```

### Install the Skill (optional)

For AI assistants like Claude Code or OpenCode, install the skill so the
assistant knows how to use the tools effectively:

```bash
# For OpenCode
cp SKILL.md ~/.config/opencode/skills/resona/SKILL.md

# For Claude Code
cp SKILL.md ~/.claude/skills/resona/SKILL.md
```

If you installed via git clone, `SKILL.md` is in the repo root. If you
installed via pip/uv, download it from the repository.

### Verify

Ask your assistant: **"list my resona speakers"**

If the model hasn't downloaded yet, the first generation call will download
~3-5 GB and load the model (~30s cold start). Subsequent calls are instant.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `RESONA_DEVICE` | `cuda:0` | Torch device for inference |
| `RESONA_MODEL_SIZE` | `1.7B` | Model size: `1.7B` or `0.6B` (lower VRAM) |
| `RESONA_OUTPUT_DIR` | `./output` | Where generated WAV files are saved |
| `RESONA_MODEL_CUSTOM_VOICE_PATH` | auto | Override HuggingFace path for custom voice model |
| `RESONA_MODEL_VOICE_DESIGN_PATH` | auto | Override HuggingFace path for voice design model |
| `RESONA_MODEL_VOICE_CLONE_PATH` | auto | Override HuggingFace path for voice clone model |
| `RESONA_TORCH_COMPILE` | (off) | Set to `1` to compile the model with `torch.compile` for faster inference |
| `RESONA_COMPILE_MODE` | `reduce-overhead` | torch.compile mode, only used when `RESONA_TORCH_COMPILE=1` |
| `RESONA_ATTN_IMPL` | auto | Override attention implementation (`flash_attention_2`, `sdpa`, `eager`) |
| `RESONA_NORMALIZE` | `1` | RMS volume normalization on output audio |
| `RESONA_TRIM_SILENCE` | `1` | Trim leading/trailing silence from output audio |

## Tools

### `custom_voice`

Generate speech from 9 preset speakers with optional emotion/style instructions.

| Param | Type | Required | Notes |
|-------|------|----------|-------|
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | yes | Language per line (`Auto` for auto-detect) |
| `speaker` | `string[]` | yes | Speaker per line |
| `instruct` | `string[]` | no | Instruction per line (e.g. "Angry", "Whispering") |

Tip: Use `list_profiles` for ready-made speaker/language/instruct combos.

### `voice_design`

Create a synthetic voice from a natural language description.

| Param | Type | Required |
|-------|------|----------|
| `text` | `string[]` | yes |
| `language` | `string[]` | yes |
| `instruct` | `string[]` | yes |

### `voice_clone`

Clone a voice from an audio sample and speak new text in that voice.

| Param | Type | Required |
|-------|------|----------|
| `text` | `string[]` | yes |
| `language` | `string[]` | yes |
| `ref_audio` | `string` | yes |
| `ref_text` | `string` | yes |

### `list_speakers`

Returns available preset speakers with descriptions, gender, and native language.

### `list_languages`

Returns supported languages including `Auto` for automatic detection.

### `list_profiles`

Returns 35 pre-configured voice profiles across professional, narration,
educational, conversational, emotional, commercial, and character categories.
28 English profiles covering age, gender, tone, and personality.

## Return Format

All audio tools return immediately:

```json
{
  "files": ["/tmp/resona/custom_voice_0_1711234567890.wav"],
  "total": 1
}
```

Use `check_job` to poll file status. Progress stages: `pending` →
`loading_model` → `generating` → `writing_files` → `done`.

Completed files are cleaned from the job tracker after polling. Stale jobs
expire after 30 minutes.

## English Profiles (28)

| Category | Profiles |
|----------|----------|
| Professional | `news_anchor` `ceo` `presenter` `interviewer` |
| Narration | `narrator` `storyteller` `historian` `sports_commentator` |
| Educational | `teacher` `professor` `explainer` `english_tutor` |
| Conversational | `podcast_host` `best_friend` `storyteller_old_man` `teenager` |
| Emotional | `motivational` `calming` `empathetic` `sarcastic` `urgent` `whisper` |
| Commercial | `ad_voiceover` `trailer_voice` `tech_reviewer` |
| Character | `butler` `detective` `wizard` |

Chinese: `assistant` `storyteller_cn` `cheerful` `sichuan_local` `beijing_local`
Japanese/Korean: `japanese_tutor` `korean_guide`

Use `list_profiles` for full details including speaker, instruct, and tags.

## Speakers

| Name | Language | Voice |
|------|----------|-------|
| Ryan | English | Dynamic male, rhythmic drive |
| Aiden | English | Sunny American male, clear |
| Vivian | Chinese | Bright, edgy young female |
| Serena | Chinese | Warm, gentle young female |
| Uncle_Fu | Chinese | Seasoned male, low mellow |
| Dylan | Chinese (Beijing) | Youthful Beijing male |
| Eric | Chinese (Sichuan) | Lively Chengdu male |
| Ono_Anna | Japanese | Playful female |
| Sohee | Korean | Warm female, rich emotion |

## Requirements

- NVIDIA GPU with >= 4 GB VRAM (0.6B) or >= 8 GB VRAM (1.7B)
- Models are auto-downloaded from HuggingFace on first use (~3-5 GB)
- Internet connection for initial model download

## License

Apache 2.0 (Qwen3-TTS models) — same as upstream.

[uv]: https://docs.astral.sh/uv/
