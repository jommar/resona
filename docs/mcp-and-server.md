# MCP & Server Guide

Resona runs as a stdio MCP server (`resona`) or as a persistent SSE MCP + HTTP
API server (`resona --sse` or `resona serve --sse`).

## Configure an MCP Client

If you installed via `uv tool install` (recommended), `resona` is on your PATH.
If you cloned the repo and ran `uv sync`, use `uv run resona` as the command.
See [configuration.md](configuration.md) for all environment variables.

### Claude Desktop (`claude_desktop_config.json`)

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

### OpenCode (`~/.config/opencode/opencode.json`)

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

## Persistent SSE Server

Each stdio MCP client session spawns its own Resona process and loads the model
into GPU memory separately. Run Resona as a persistent SSE server to share one
loaded model across clients and CLI calls:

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

### Systemd User Service (Linux, Auto-Start on Login)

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
systemctl --user status resona
```

## Install the Agent Skill (Optional)

Install `SKILL.md` so AI assistants know how to use Resona's CLI and MCP tools:

```bash
# From a git clone (OpenCode)
mkdir -p ~/.config/opencode/skills/resona
cp SKILL.md ~/.config/opencode/skills/resona/SKILL.md

# From a git clone (Claude Code)
mkdir -p ~/.claude/skills/resona
cp SKILL.md ~/.claude/skills/resona/SKILL.md

# Without cloning
mkdir -p ~/.config/opencode/skills/resona
curl -fsSL https://raw.githubusercontent.com/jommar/resona/master/SKILL.md \
  -o ~/.config/opencode/skills/resona/SKILL.md
```

## HTTP API (SSE Server Mode)

When running in SSE mode (`resona --sse` or `resona serve --sse`), Resona
mounts additive JSON endpoints alongside MCP's `GET /sse` and `Mount("/messages/")`:

| Method & Path | Description |
| --- | --- |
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

## MCP Tools

### `custom_voice`

Generate speech from 9 preset speakers with optional emotion/style instructions
or a named voice profile.

| Param | Type | Required | Notes |
| --- | --- | --- | --- |
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | no* | Language per line (`Auto` for auto-detect); optional when `profile` is set |
| `speaker` | `string[]` | no* | Speaker per line; optional when `profile` is set |
| `instruct` | `string[]` | no | Instruction per line (e.g. "Angry", "Whispering") |
| `profile` | `string` | no | Named voice profile supplying default `speaker`, `language`, and `instruct` |
| `output_dir` | `string` | no | Override output directory |
| `output_path` | `string` | no | Exact WAV output file path (single utterance only) |

### `voice_design`

Create a synthetic voice from a natural-language description (requires `1.7B`).

| Param | Type | Required | Notes |
| --- | --- | --- | --- |
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | yes | Language per line |
| `instruct` | `string[]` | yes | Natural-language voice description per line |
| `output_dir` | `string` | no | Override output directory |
| `output_path` | `string` | no | Exact WAV output file path (single utterance only) |

### `voice_clone`

Clone a voice from an audio sample and speak new text in that voice.

| Param | Type | Required | Notes |
| --- | --- | --- | --- |
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | yes | Language per line |
| `ref_audio` | `string` | yes | Path or URL to reference audio |
| `ref_text` | `string` | yes | Exact transcript of reference audio |
| `output_dir` | `string` | no | Override output directory |
| `output_path` | `string` | no | Exact WAV output file path (single utterance only) |

### Catalog & Lifecycle Tools

- **`list_speakers`** — returns available preset speakers with descriptions, gender, and native language.
- **`list_languages`** — returns supported languages including `Auto`.
- **`list_profiles`** — returns 35 pre-configured voice profiles; supports optional `tag` and `language` filters.
- **`check_job`** — polls generation status for one or more file paths (`pending` → `loading_model` → `generating` → `writing_files` → `done`, or `error`).
- **`model_status`** — returns `loaded`, `loading`, `mode`, `size`, `idle_after_seconds`, and `error`.
- **`preload`** — preloads a model (`custom_voice`, `voice_design`, or `voice_clone`) into memory before the first generation request.

### Return Format

All MCP generation tools are non-blocking and return file paths immediately:

```json
{
  "files": ["/tmp/resona/custom_voice_0_1711234567890.wav"],
  "total": 1
}
```

Poll with `check_job` until every path reports `"done"`. Completed files are
cleaned from the job tracker after polling. Stale jobs expire after 30 minutes.
