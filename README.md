# Resona

Bring your own voice model. Run anywhere.

MCP server for Qwen3-TTS — generates speech locally using open-source
models with voice cloning, voice design, and preset voices in 10 languages.

## AI Installation Guide

**Prerequisites:** NVIDIA GPU, CUDA 12.x, Python >= 3.12, [uv]

### Install

```bash
uv tool install git+https://github.com/jommar/resona
```

For local development:

```bash
git clone https://github.com/jommar/resona
cd resona
uv sync
```

### Configure MCP Client

If you installed via `uv tool install` (recommended), the `resona` command
is on your PATH. Add to your MCP client config:

#### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "resona": {
      "command": "resona",
      "env": {
        "RESONA_DEVICE": "cuda:0",
        "RESONA_OUTPUT_DIR": "/tmp/resona",
        "RESONA_MODEL_SIZE": "1.7B",
        "RESONA_TORCH_COMPILE": "1",
        "RESONA_NORMALIZE": "1",
        "RESONA_TRIM_SILENCE": "1"
      }
    }
  }
}
```

| Env | What it does |
|-----|-------------|
| `RESONA_DEVICE` | GPU device (`cuda:0`) |
| `RESONA_OUTPUT_DIR` | Where WAV files are written |
| `RESONA_MODEL_SIZE` | `1.7B` (best quality) or `0.6B` (lower VRAM) |
| `RESONA_TORCH_COMPILE` | Set to `1` to JIT-compile the model for ~20% faster inference |
| `RESONA_NORMALIZE` | RMS volume normalization (default on) |
| `RESONA_TRIM_SILENCE` | Strip leading/trailing dead air (default on) |

#### OpenCode (`~/.config/opencode/opencode.json`)

```json
{
  "mcp": {
    "resona": {
      "type": "local",
      "command": ["resona"],
      "enabled": true,
      "environment": {
        "RESONA_DEVICE": "cuda:0",
        "RESONA_OUTPUT_DIR": "/tmp/resona",
        "RESONA_MODEL_SIZE": "1.7B",
        "RESONA_TORCH_COMPILE": "1",
        "RESONA_NORMALIZE": "1",
        "RESONA_TRIM_SILENCE": "1"
      }
    }
  }
}
```

| Env | What it does |
|-----|-------------|
| `RESONA_DEVICE` | GPU device (`cuda:0`) |
| `RESONA_OUTPUT_DIR` | Where WAV files are written |
| `RESONA_MODEL_SIZE` | `1.7B` (best quality) or `0.6B` (lower VRAM) |
| `RESONA_TORCH_COMPILE` | Set to `1` to JIT-compile the model for ~20% faster inference |
| `RESONA_NORMALIZE` | RMS volume normalization (default on) |
| `RESONA_TRIM_SILENCE` | Strip leading/trailing dead air (default on) |

If instead you cloned the repo and used `uv sync`, use `uv run resona` as
the command path in both configs above.

#### Persistent Server

Each MCP client session spawns its own Resona process, loading the ~1.7B
model into GPU memory multiple times. Run Resona as a persistent SSE server
to share the model across sessions:

```bash
resona --sse --host 127.0.0.1 --port 9090
```

Or use the bundled launcher (checks for an existing instance first):

```bash
scripts/resona-server
```

Then connect remotely instead of spawning a subprocess:

**OpenCode** (`~/.config/opencode/opencode.json`):

```json
{
  "mcp": {
    "resona": {
      "type": "remote",
      "url": "http://127.0.0.1:9090/sse",
      "enabled": true
    }
  }
}
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "resona": {
      "type": "sse",
      "url": "http://127.0.0.1:9090/sse"
    }
  }
}
```

**Systemd user service** (auto-start on login):

Create `~/.config/systemd/user/resona.service`:

```ini
[Unit]
Description=Resona TTS MCP server
After=network.target

[Service]
Type=simple
Environment=RESONA_DEVICE=cuda:0
Environment=RESONA_MODEL_SIZE=1.7B
Environment=RESONA_OUTPUT_DIR=/tmp/resona
Environment=RESONA_TORCH_COMPILE=1
ExecStart=%h/.local/bin/resona --sse
Restart=on-failure

[Install]
WantedBy=default.target
```

Enable and start:

```bash
systemctl --user daemon-reload
systemctl --user enable --now resona
```

Check status: `systemctl --user status resona`

### Install the Skill (optional)

For AI assistants like Claude Code or OpenCode, install the skill so the
assistant knows how to use the tools effectively:

```bash
# From a git clone
mkdir -p ~/.config/opencode/skills/resona
cp SKILL.md ~/.config/opencode/skills/resona/SKILL.md

# Or for Claude Code
mkdir -p ~/.claude/skills/resona
cp SKILL.md ~/.claude/skills/resona/SKILL.md

# If installed via uv/pip without cloning, download directly:
mkdir -p ~/.config/opencode/skills/resona
curl -fsSL https://raw.githubusercontent.com/jommar/resona/master/SKILL.md \
  -o ~/.config/opencode/skills/resona/SKILL.md
```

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
| `RESONA_MAX_IDLE_SECONDS` | `30` | Unload the model from VRAM after this many seconds idle (0 = keep loaded) |
| `RESONA_IDLE_CHECK_MS` | `5000` | How often the idle-unload timer checks |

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

### `check_job`

Poll generation status for one or more file paths. Returns `pending`,
`done`, or `error` with optional error message. Progress stages visible
during generation: `loading_model` → `generating` → `writing_files`.

### `model_status`

Check whether the model is loaded, loading, or idle. Returns current mode
and model size.

### `preload`

Preload a voice model into memory. Accepts `mode` (`custom_voice`,
`voice_design`, `voice_clone`). Call this first to avoid timeouts on the
first generation request.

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
