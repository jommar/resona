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
mounts additive JSON and audio endpoints alongside MCP's `GET /sse` and
`Mount("/messages/")`:

| Method & Path | Description |
| --- | --- |
| `GET /health` | Liveness check (`{"status": "ok", "version": "..."}`), never blocked by inference |
| `GET /api/status` | Model state (`loaded`, `loading`, `mode`, `size`, `idle_after_seconds`, `error`), never blocked by inference |
| `GET /api/speakers` | Available built-in speakers |
| `GET /api/languages` | Supported languages |
| `GET /api/profiles` | Built-in + user-defined voice profiles (optional `?tag=...&language=...`) |
| `POST /api/preload` | Preload a model (`{"mode": "custom_voice"}`) |
| `POST /api/unload` | Unload the active model from memory (`200` with `unloaded`/`already_unloaded`, or `409 Conflict` with `busy` if loading/inferring) |
| `GET /api/voices` | List saved voice clone prompts and metadata |
| `POST /api/voices` | Save a voice clone prompt from `ref_audio` or `instruct` (`201 Created`) |
| `DELETE /api/voices/{name}` | Delete a saved voice (`200`, or `404`/`400`) |
| `GET /api/files/{file_path:path}` | Download a generated audio file scoped strictly inside `RESONA_OUTPUT_DIR` (`400`/`403` on traversal/symlink escape, `404` if missing) |
| `POST /api/generate/{mode}` | Submit background generation (`custom_voice`, `voice_design`, `voice_clone`) |
| `POST /api/jobs/check` | Poll job status (`{"paths": [...]}`); terminal entries retained until TTL (30 min) with completion metadata |
| `POST /v1/audio/speech` | OpenAI-compatible synchronous speech endpoint returning raw audio bytes |

### OpenAI-Compatible `POST /v1/audio/speech`

Accepts JSON with standard OpenAI fields (`input`, `voice`, `model`,
`response_format` defaulting to `"mp3"`) plus optional Resona overrides
(`language`, `instruct`, `seed`, `temperature`, `top_p`, `top_k`,
`repetition_penalty`, `max_new_tokens`, `normalize`, `trim_silence`, `chunk`,
`max_chars`, `pause_ms`).

- **`voice` resolution order:** saved voice name → voice profile → built-in speaker (default `"Ryan"`). Unknown voices return HTTP `400`.
- **Supported `response_format`:** `mp3`, `opus`, `flac`, `wav`, `ogg`, `pcm` (unsupported formats such as `aac` return HTTP `400`).
- **Response:** raw audio bytes with matching `Content-Type` plus `X-Resona-Sample-Rate`, `X-Resona-Duration-Seconds`, and `X-Resona-Format` headers. Runs off the event loop so `/health` and `/api/status` remain responsive.

Security notes for `/api/*` and `/v1/*`:

- Requests carrying a browser `Origin` header are rejected with HTTP `403` (CSRF protection).
- Non-empty `POST` bodies must set `Content-Type: application/json` (otherwise HTTP `415`).
- `out_path`, `output_path`, and `output_dir` must resolve inside the server's configured `RESONA_OUTPUT_DIR` (HTTP `400` otherwise). Untracked `POST /api/jobs/check` paths outside `RESONA_OUTPUT_DIR` return `{"status": "unknown"}`.

## MCP Tools

All MCP tool errors (unknown tool names or caught exceptions) return a protocol
`CallToolResult` with `isError=True` and a JSON body `{"error": "..."}`.

### Shared Generation Parameters (`custom_voice`, `voice_design`, `voice_clone`)

| Param | Type | Required | Notes |
| --- | --- | --- | --- |
| `text` | `string[]` | yes | One or more lines to speak |
| `language` | `string[]` | mode-dep. | Language per line (`Auto` for auto-detect); optional on `custom_voice` when `profile` is set |
| `output_dir` | `string` | no | Override output directory |
| `output_path` | `string` | no | Exact output file path (single utterance or concatenated output) |
| `format` | `string` | no | Output format: `wav`, `flac`, `ogg`, `mp3`, or `opus` (default: inferred from `output_path` or `wav`) |
| `normalize` | `boolean` | no | Peak/RMS normalization override (defaults to server config) |
| `trim_silence` | `boolean` | no | Leading/trailing silence trimming override (defaults to server config) |
| `seed` | `integer` | no | RNG seed for reproducible synthesis |
| `temperature` | `number` | no | Sampling temperature `>= 0` (`0` enables deterministic greedy decoding) |
| `top_p` | `number` | no | Nucleus sampling probability in `(0, 1]` |
| `top_k` | `integer` | no | Top-k sampling cutoff `>= 0` |
| `repetition_penalty` | `number` | no | Repetition penalty `> 0` |
| `max_new_tokens` | `integer` | no | Maximum new tokens to generate (`>= 1`) |
| `chunk` | `boolean` | no | Split long text on paragraph/sentence boundaries before synthesis |
| `max_chars` | `integer` | no | Max characters per chunk when `chunk=true` (`>= 20`, default `400`) |
| `concatenate` | `boolean` | no | Join clips into one file (defaults to `true` when `chunk=true`) |
| `pause_ms` | `integer` | no | Silence gap in ms between concatenated clips (`>= 0`, default `250`) |

### `custom_voice`

Generate speech from 9 preset speakers with optional emotion/style instructions
or a named voice profile (in addition to the shared parameters above).

| Param | Type | Required | Notes |
| --- | --- | --- | --- |
| `speaker` | `string[]` | no* | Speaker per line; optional when `profile` is set |
| `instruct` | `string[]` | no | Instruction per line (e.g. "Angry", "Whispering") |
| `profile` | `string` | no | Named voice profile supplying default `speaker`, `language`, and `instruct` |

### `voice_design`

Create a synthetic voice from a natural-language description (requires `1.7B`).

| Param | Type | Required | Notes |
| --- | --- | --- | --- |
| `instruct` | `string[]` | yes | Natural-language voice description per line |

### `voice_clone`

Clone a voice from a reference audio sample or reuse a saved voice prompt.

| Param | Type | Required | Notes |
| --- | --- | --- | --- |
| `voice` | `string` | no* | Saved voice name to reuse (mutually exclusive with `ref_audio`) |
| `ref_audio` | `string` | no* | Path or URL to reference audio (mutually exclusive with `voice`) |
| `ref_text` | `string` | no* | Exact transcript of reference audio (required with `ref_audio` unless `x_vector_only_mode=true`) |
| `x_vector_only_mode` | `boolean` | no | Use speaker embedding only without requiring `ref_text` (default `false`) |

### Saved Voices, Inspection, Catalog & Lifecycle Tools

- **`save_voice`** — save a reusable voice clone prompt (`name` required; provide either `ref_audio` + `ref_text`/`x_vector_only_mode=true`, or `instruct` + optional `sample_text`/`language` for design-then-clone).
- **`list_voices`** — list all saved reusable voice clone prompts and their metadata.
- **`delete_voice`** — delete a saved voice prompt by `name`.
- **`inspect_audio`** — inspect an audio file's properties (`format`, `sample_rate`, `duration_seconds`, `size_bytes`) and any embedded Resona recreation metadata (`has_resona_metadata`, `metadata` including `recreate_cli`) without loading a model.
- **`list_speakers`** — returns available preset speakers with descriptions, gender, and native language.
- **`list_languages`** — returns supported languages including `Auto`.
- **`list_profiles`** — returns built-in and user-defined voice profiles; supports optional `tag` and `language` filters.
- **`check_job`** — polls generation status for one or more file paths (`pending` → `loading_model` → `generating` → `writing_files` → `done`, or `error`). Terminal `"done"` entries include `duration_seconds`, `sample_rate`, `format`, and `size_bytes`; `"error"` entries include `error`.
- **`model_status`** — returns `loaded`, `loading`, `mode`, `size`, `idle_after_seconds`, and `error`.
- **`preload`** — preloads a model (`custom_voice`, `voice_design`, or `voice_clone`) into memory before the first generation request.
- **`unload`** — unloads the active model from GPU/CPU memory when idle (returns `{"status": "unloaded", "previous_mode": ...}`, `{"status": "already_unloaded"}`, or `{"status": "busy", ...}` if loading or inferring).

### Return Format & Job Retention

All MCP generation tools are non-blocking and return file paths immediately:

```json
{
  "files": ["/tmp/resona/custom_voice_0_1711234567890.wav"],
  "total": 1
}
```

Poll with `check_job` until every path reports `"done"`. Terminal `"done"` and
`"error"` entries are retained until their TTL expires (30 minutes after
completion) so repeated `check_job` calls return consistent status, error
details, and completion metadata. GPU inference is serialized across jobs so
concurrent calls never race on VRAM or RNG state.
