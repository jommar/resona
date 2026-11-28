# Resona

Bring your own voice model. Run anywhere.

CLI and MCP server for Qwen3-TTS — generates speech locally using open-source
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

Run a fast catalog check from the terminal (no GPU or model load required):

```bash
resona speakers
```

Or ask your assistant: **"list my resona speakers"**

If the model hasn't downloaded yet, the first generation call will download
~3-5 GB and load the model (~30s cold start). Subsequent calls are instant.

## CLI Usage

Resona provides a full-parity Typer CLI (`resona <subcommand>`) alongside its
backwards-compatible MCP server entrypoints (`resona` for stdio MCP and
`resona --sse` for SSE HTTP MCP).

### Execution Mode (Local by Default)

Generation commands (`speak`, `design`, `clone`) run **locally in-process by
default** (blocking until synthesis finishes, with warmup and idle-unload
disabled). They never auto-probe a running server.

To reuse a warm model on a persistent server (`resona --sse` or
`resona serve --sse`), pass `--server URL` or set `RESONA_SERVER`:

```bash
# Local in-process (default)
resona speak "Hello world" -o hello.wav

# Delegate to a persistent server (blocks until done)
resona speak "Hello world" --server http://127.0.0.1:9090

# Override RESONA_SERVER and force local execution
RESONA_SERVER=http://127.0.0.1:9090 resona speak "Hello world" --local

# Submit asynchronously to a server and poll later
resona speak "Hello world" --server http://127.0.0.1:9090 --async
```

### Generation Subcommands

#### `resona speak [TEXT...]` (alias: `custom-voice`)

Synthesize speech with a built-in speaker or named voice profile.

```bash
resona speak "Welcome to Resona." --speaker Ryan --language English
resona speak "In a world of local AI..." --profile narrator -o intro.wav
resona speak "Override speaker on a profile" -p narrator -s Aiden
echo "Piped text" | resona speak -p podcast_host --play
resona speak -f lines.txt -d ./out --json
resona speak --batch-json batch.json -d ./out
```

Options: `-p/--profile`, `-s/--speaker` (default `Ryan`), `-l/--language`
(default `English`), `-i/--instruct`, `-f/--file`, `--batch-json`, `-o/--out`
(single utterance only), `-d/--output-dir`.

#### `resona design [TEXT...]` (alias: `voice-design`)

Synthesize speech from a natural-language voice description (requires `1.7B`).

```bash
resona design "Good evening." -i "Deep male narrator, slow and solemn" -o evening.wav
```

Options: `-i/--instruct` (required unless `--batch-json`), `-l/--language`
(default `English`), `-f/--file`, `--batch-json`, `-o/--out`, `-d/--output-dir`.

#### `resona clone [TEXT...]` (alias: `voice-clone`)

Clone a voice from a short reference audio clip and its transcript.

```bash
resona clone "This is my cloned voice." \
  --ref-audio sample.wav \
  --ref-text "Exact transcript of the sample." \
  -o cloned.wav

# Or load the reference transcript from a file
resona clone "Another line." --ref-audio sample.wav --ref-text-file transcript.txt
```

Options: `--ref-audio` (required), `--ref-text` or `--ref-text-file` (one
required), `-l/--language` (default `English`), `-f/--file`, `--batch-json`,
`-o/--out`, `-d/--output-dir`.

#### Shared Generation Options

| Option | Description |
|--------|-------------|
| `--server URL` | Delegate generation to a running Resona HTTP server (or set `RESONA_SERVER`) |
| `--local` | Force local in-process execution, ignoring `RESONA_SERVER` |
| `--async` | Return immediately after submitting to `--server` (server mode only) |
| `--poll-interval S` | Polling interval in seconds when waiting on `--server` (default `0.25`) |
| `--device DEV` | Override torch device (e.g. `cuda:0`, `cpu`) |
| `--model-size SIZE` | Override model size (`0.6B` or `1.7B`) |
| `--no-normalize` | Disable RMS audio normalization |
| `--no-trim` | Disable leading/trailing silence trimming |
| `--play` | Play generated WAV file(s) using `pw-play`, `paplay`, `aplay`, `ffplay`, or `afplay` |
| `--json` | Emit structured JSON on stdout (default stdout prints one absolute WAV path per line) |
| `-v, --verbose` | Global flag (before subcommand) to enable `INFO` logging on stderr |

Input modes: positional `TEXT` argument(s), `-f/--file` (one utterance per
non-empty line, or `-` for stdin), stdin (`-` or piped non-TTY stdin), or
`--batch-json` (JSON array of per-utterance objects). `-o/--out` is rejected
for multi-utterance batches — use `-d/--output-dir` instead.

### Catalog Subcommands (Fast Path)

Catalog commands use stdlib only and do not import `torch` or load models:

```bash
resona speakers [--json]
resona languages [--json]
resona profiles [--tag TAG] [--language LANG] [--json]
```

### Server Lifecycle & Job Subcommands

These target `--server URL`, `RESONA_SERVER`, or
`http://${RESONA_HOST:-127.0.0.1}:${RESONA_PORT:-9090}` and exit non-zero if
the server is unreachable:

```bash
resona status [--server URL] [--json]
resona preload [MODE] [--wait] [--poll-interval S] [--server URL] [--json]
resona job PATH... [--wait] [--poll-interval S] [--server URL] [--json]
```

### Server Subcommand & Backwards Compatibility

```bash
resona                                      # stdio MCP server (legacy default)
resona --sse [--host H] [--port P]          # SSE MCP + HTTP API server (legacy flag)
resona serve [--sse] [--host H] [--port P]  # explicit subcommand (alias: mcp)
```

Both `resona --sse` and `resona serve --sse` honor `RESONA_HOST` and
`RESONA_PORT`.

## HTTP API (SSE Server Mode)

When running in SSE mode (`resona --sse` or `resona serve --sse`), Resona
mounts additive JSON endpoints alongside MCP's `GET /sse` and `Mount("/messages/")`:

| Method & Path | Description |
|---------------|-------------|
| `GET /health` | Liveness check (`{"status": "ok", "version": "..."}`) |
| `GET /api/status` | Model state (`loaded`, `loading`, `mode`, `size`, `idle_after_seconds`, `error`) |
| `GET /api/speakers` | Available built-in speakers |
| `GET /api/languages` | Supported languages |
| `GET /api/profiles` | Voice profiles (optional `?tag=...&language=...`) |
| `POST /api/preload` | Preload a model (`{"mode": "custom_voice"}`) |
| `POST /api/generate/{mode}` | Submit background generation (`custom_voice`, `voice_design`, `voice_clone`) |
| `POST /api/jobs/check` | Poll job status (`{"paths": [...]}`) |

Security notes for `/api/*`:
- Requests carrying a browser `Origin` header are rejected with HTTP `403` (CSRF protection).
- Non-empty `POST` bodies must set `Content-Type: application/json` (otherwise HTTP `415`).
- `out_path`, `output_path`, and `output_dir` must resolve inside the server's configured `RESONA_OUTPUT_DIR` (HTTP `400` otherwise). Untracked `POST /api/jobs/check` paths outside `RESONA_OUTPUT_DIR` return `{"status": "unknown"}`.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `RESONA_DEVICE` | `cuda:0` | Torch device for inference (`cuda:0`, `cpu`, etc.; uses `float32` on CPU) |
| `RESONA_MODEL_SIZE` | `1.7B` | Model size: `1.7B` or `0.6B` (lower VRAM) |
| `RESONA_OUTPUT_DIR` | `./output` | Where generated WAV files are saved |
| `RESONA_SERVER` | (unset) | Base URL of a running Resona HTTP server for CLI delegation (e.g. `http://127.0.0.1:9090`) |
| `RESONA_HOST` | `127.0.0.1` | Bind host for `resona --sse` / `resona serve --sse` and default host for lifecycle CLI commands |
| `RESONA_PORT` | `9090` | Bind port for `resona --sse` / `resona serve --sse` and default port for lifecycle CLI commands |
| `RESONA_WARMUP` | `1` | Run a short warmup pass on model load in server mode (disabled automatically in local CLI mode) |
| `RESONA_MODEL_CUSTOM_VOICE_PATH` | auto | Override HuggingFace path for custom voice model |
| `RESONA_MODEL_VOICE_DESIGN_PATH` | auto | Override HuggingFace path for voice design model |
| `RESONA_MODEL_VOICE_CLONE_PATH` | auto | Override HuggingFace path for voice clone model |
| `RESONA_TORCH_COMPILE` | (off) | Set to `1` to compile the model with `torch.compile` for faster inference |
| `RESONA_COMPILE_MODE` | `reduce-overhead` | `torch.compile` mode, only used when `RESONA_TORCH_COMPILE=1` |
| `RESONA_ATTN_IMPL` | auto | Override attention implementation (`flash_attention_2`, `sdpa`, `eager`) |
| `RESONA_NORMALIZE` | `1` | RMS volume normalization on output audio |
| `RESONA_TRIM_SILENCE` | `1` | Trim leading/trailing silence from output audio |
| `RESONA_MAX_IDLE_SECONDS` | `30` | Unload the model from VRAM after this many seconds idle (`0` = keep loaded; disabled in local CLI mode) |
| `RESONA_IDLE_CHECK_MS` | `5000` | How often the idle-unload timer checks |

## MCP Tools

### `custom_voice`

Generate speech from 9 preset speakers with optional emotion/style instructions
or a named voice profile.

| Param | Type | Required | Notes |
|-------|------|----------|-------|
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | no* | Language per line (`Auto` for auto-detect); optional when `profile` is set |
| `speaker` | `string[]` | no* | Speaker per line; optional when `profile` is set |
| `instruct` | `string[]` | no | Instruction per line (e.g. "Angry", "Whispering") |
| `profile` | `string` | no | Named voice profile supplying default `speaker`, `language`, and `instruct` |
| `output_dir` | `string` | no | Override output directory |
| `output_path` | `string` | no | Exact WAV output file path (single utterance only) |

Tip: Use `list_profiles` for ready-made speaker/language/instruct combos.

### `voice_design`

Create a synthetic voice from a natural language description.

| Param | Type | Required | Notes |
|-------|------|----------|-------|
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | yes | Language per line |
| `instruct` | `string[]` | yes | Natural-language voice description per line |
| `output_dir` | `string` | no | Override output directory |
| `output_path` | `string` | no | Exact WAV output file path (single utterance only) |

### `voice_clone`

Clone a voice from an audio sample and speak new text in that voice.

| Param | Type | Required | Notes |
|-------|------|----------|-------|
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | yes | Language per line |
| `ref_audio` | `string` | yes | Path or URL to reference audio |
| `ref_text` | `string` | yes | Exact transcript of reference audio |
| `output_dir` | `string` | no | Override output directory |
| `output_path` | `string` | no | Exact WAV output file path (single utterance only) |

### `list_speakers`

Returns available preset speakers with descriptions, gender, and native language.

### `list_languages`

Returns supported languages including `Auto` for automatic detection.

### `list_profiles`

Returns 35 pre-configured voice profiles across professional, narration,
educational, conversational, emotional, commercial, and character categories.
Supports optional `tag` and `language` filters. 28 English profiles covering
age, gender, tone, and personality.

### `check_job`

Poll generation status for one or more file paths. Returns `pending`,
`done`, or `error` with optional error message. Progress stages visible
during generation: `loading_model` → `generating` → `writing_files`.

### `model_status`

Check whether the model is loaded, loading, or idle. Returns `loaded`,
`loading`, `mode`, `size`, `idle_after_seconds`, and `error` (if the last load
failed).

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
