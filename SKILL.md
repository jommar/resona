---
name: resona
description: CLI and MCP server for Qwen3-TTS. Generate speech locally with voice cloning, voice design, and preset voices in 10 languages. Use for text-to-speech, audio generation, voice acting, narration, and any task that needs spoken audio output.
---

# Resona — AI Agent Skill

You have access to **Resona** for local text-to-speech generation via either the
**Resona CLI** (`resona <subcommand>`) or the **Resona MCP server**.
All models run on the user's GPU (or CPU) — no cloud API calls.

## Choosing CLI vs MCP

- **CLI (`resona ...`)**: Runs **locally in-process by default** and **blocks** until audio files are written — ideal for scripts, one-shot synthesis, exact output paths (`-o`), compressed formats (`--format`), piped stdin, or `--play`. Pass `--server URL` (or set `RESONA_SERVER`) to reuse a warm persistent server (`resona --sse`).
- **MCP tools (`custom_voice`, `voice_design`, `voice_clone`, ...)**: Available when the Resona MCP server is connected. Generation is **non-blocking** — always poll `check_job` until `"done"`. All MCP errors set `isError=True` with JSON `{"error": "..."}`.

---

## Resona CLI

### Execution Routing

- Generation commands (`speak`, `design`, `clone`) run **locally in-process by default** (no silent server auto-detect; warmup and idle-unload disabled).
- Set `--server URL` or `RESONA_SERVER` to delegate to a persistent server (`resona --sse` / `resona serve --sse`). If unreachable, the CLI fails loudly without falling back to local execution.
- In `--server` mode, `--no-normalize` and `--no-trim` are forwarded per request; `--device` and `--model-size` fail loudly (pass `--local` to override locally).
- Pass `--local` to override `RESONA_SERVER` and force local in-process execution.
- `--async` is server-only (fails in local mode); it submits and prints output paths immediately for later polling with `resona job`.

### Generation Commands

```bash
# Preset speaker or named profile (alias: custom-voice)
resona speak "Hello world" -s Ryan -l English -o hello.wav
resona speak "Once upon a time..." -p narrator --seed 42 -o intro.mp3
resona speak -f script.txt --chunk --max-chars 400 --pause-ms 250 -o narration.flac
echo "Piped line" | resona speak -p podcast_host --play
resona speak --batch-json batch.json -d ./out

# Voice design from natural-language description (1.7B only; alias: voice-design)
resona design "Good evening." -i "Deep male narrator, slow and solemn" -o evening.wav

# Voice cloning: reference clip + transcript, transcript-free (--x-vector-only), or saved voice (--voice)
resona clone "Speak this in the cloned voice." \
  --ref-audio ref.wav \
  --ref-text "Exact transcript of ref.wav" \
  -o cloned.wav
resona clone "No transcript needed." --ref-audio ref.wav --x-vector-only -o xvec.wav
resona clone "Reuse saved voice." --voice my_narrator -o line.wav
```

**Command-specific options:**
- `speak`: `-p/--profile`, `-s/--speaker` (default `Ryan`), `-l/--language` (default `English`), `-i/--instruct`
- `design`: `-i/--instruct` (required unless `--batch-json`), `-l/--language` (default `English`)
- `clone`: `--voice` (mutually exclusive with `--ref-audio`), `--ref-audio`, `--ref-text` or `--ref-text-file` (required with `--ref-audio` unless `--x-vector-only`), `--x-vector-only`, `-l/--language` (default `English`)

**Shared generation options:**
- Input: positional `TEXT...`, `-f/--file` (one line per utterance, or `-` for stdin), stdin (`-` or piped non-TTY), or `--batch-json` (JSON array of utterance dicts)
- Output & formats: `-o/--out` (exact path; single utterance or concatenated output), `-d/--output-dir`, `--format {wav,flac,ogg,mp3,opus}` (inferred from `-o` suffix or `wav`), `--json` (structured JSON on stdout; default stdout is one absolute path per line)
- Sampling & chunking: `--seed INT`, `--temperature FLOAT` (`0` = deterministic greedy), `--top-p FLOAT`, `--top-k INT`, `--repetition-penalty FLOAT`, `--max-new-tokens INT`, `--chunk`, `--max-chars INT` (default `400`), `--concat/--no-concat` (`--concatenate/--no-concatenate`; defaults on when `--chunk` is set), `--pause-ms INT` (default `250`)
- Routing & runtime: `--server URL`, `--local`, `--async`, `--poll-interval S` (default `0.25`), `--device DEV` (local only), `--model-size {0.6B,1.7B}` (local only), `--no-normalize`, `--no-trim`, `--play`, global `-v/--verbose` (before subcommand)

### Saved Voices (`resona voices`)

Persist reusable voice clone prompts (`prompt.safetensors` + `meta.json` under `RESONA_VOICES_DIR`; honor `--server` / `--local`):

```bash
resona voices list [--server URL] [--local] [--json]
resona voices save alice --ref-audio alice.wav --ref-text "Exact transcript."
resona voices save bob --ref-audio bob.wav --x-vector-only
resona voices save warm_host -i "Warm female narrator" [--sample-text "..."] [-l English]  # design-then-clone (1.7B)
resona voices delete alice [--server URL] [--local] [--json]
```

### Catalog & Inspect Commands (Fast Path — No Model/Torch Load)

```bash
resona speakers [--json]
resona languages [--json]
resona profiles [--tag TAG] [--language LANG] [--json]
resona inspect PATH... [--json]   # reads audio properties + embedded Resona recreation metadata & recreate_cli
```

### Server Lifecycle & Job Commands

Target `--server URL`, `RESONA_SERVER`, or `http://${RESONA_HOST:-127.0.0.1}:${RESONA_PORT:-9090}` (exit non-zero when offline):

```bash
resona status [--server URL] [--json]
resona preload [MODE] [--wait] [--poll-interval S] [--server URL] [--json]
resona unload [--server URL] [--json]   # frees VRAM when idle (exits non-zero on HTTP 409 busy)
resona job PATH... [--wait] [--poll-interval S] [--server URL] [--json]
```

### Starting the Server

```bash
resona                                      # stdio MCP server (legacy default)
resona --sse [--host H] [--port P]          # SSE MCP + HTTP API (/api/*, /api/files/*, /v1/audio/speech)
resona serve [--sse] [--host H] [--port P]  # explicit subcommand (alias: mcp)
```

---

## Resona MCP Server Tools

### Generation Tools (`custom_voice`, `voice_design`, `voice_clone`)

**IMPORTANT: MCP generation is non-blocking.** These tools return file paths immediately
while audio is generated in the background. Files are NOT ready yet when the call returns.
**Always use `check_job` to verify completion before playing, reading, or referencing files.**
GPU inference is serialized; `/health`, `/api/status`, and `unload` never block.

Lifecycle: `preload` (optional) → call generation tool → `check_job` until `"done"` → use files → `unload` (optional).

**Shared optional parameters on all three generation tools:**
```
output_dir?: string          — output directory override
output_path?: string         — exact output path (single utterance or concatenated output)
format?: string              — wav | flac | ogg | mp3 | opus (default: inferred from output_path or wav)
normalize?: boolean          — peak/RMS normalization override
trim_silence?: boolean       — leading/trailing silence trim override
seed?: integer               — RNG seed for reproducible synthesis
temperature?: number         — >= 0 (0 enables deterministic greedy decoding)
top_p?: number               — in (0, 1]
top_k?: integer              — >= 0
repetition_penalty?: number  — > 0
max_new_tokens?: integer     — >= 1
chunk?: boolean              — split long text on paragraph/sentence boundaries
max_chars?: integer          — max chars per chunk (>= 20, default 400)
concatenate?: boolean        — join clips into one file (defaults true when chunk=true)
pause_ms?: integer           — silence gap in ms between concatenated clips (>= 0, default 250)
```

### `custom_voice`
Generate speech using a preset voice (9 speakers across 10 languages) or a named profile (built-in or user-defined).
```
text: string[]        — one or more lines to speak (required)
language?: string[]   — per line (e.g. "English", "Chinese", "Auto"); optional if profile is set
speaker?: string[]    — per line (use list_speakers); optional if profile is set
instruct?: string[]   — optional style per line ("Angry", "Whispering", "Very happy")
profile?: string      — optional named profile supplying default speaker/language/instruct
```
Returns: `{"files": ["/path/to/audio.wav", ...], "total": N, "message": "..."}`

### `voice_design`
Create a synthetic voice from a natural language description. **Only available with `RESONA_MODEL_SIZE=1.7B`.**
```
text: string[]        — one or more lines to speak
language: string[]    — per line
instruct: string[]    — voice description per line
```
Example instruct: `"Deep male narrator, slow and solemn"`, `"Young female anime character, high-pitched and energetic"`, `"Elderly professor, slightly raspy, speaking with wisdom"`.

### `voice_clone`
Clone a voice from a 3-second reference audio or reuse a saved voice prompt.
```
text: string[]               — lines to speak in the cloned voice
language: string[]           — per line
voice?: string               — saved voice name (mutually exclusive with ref_audio)
ref_audio?: string           — path or URL to reference audio file (mutually exclusive with voice)
ref_text?: string            — exact transcript of ref_audio (required unless x_vector_only_mode=true or voice is set)
x_vector_only_mode?: boolean — speaker embedding only without ref_text (default: false)
```

### `save_voice` / `list_voices` / `delete_voice`
- `save_voice`: Save a reusable voice prompt (`name` required; provide `ref_audio` + `ref_text`/`x_vector_only_mode=true`, or `instruct` + optional `sample_text`/`language` for design-then-clone).
- `list_voices`: List all saved voices and their metadata.
- `delete_voice`: Delete a saved voice by `name`.

### `inspect_audio`
Inspect an audio file's properties and embedded Resona recreation metadata (`recreate_cli`, parameters, audio stats) without loading a model:
```
path: string — path to audio file to inspect
```

### `check_job`
Check whether generated audio files are ready.
```
paths: string[] — file paths returned by custom_voice, voice_design, or voice_clone
```
Returns per-path status: `"pending"`, `"loading_model"`, `"generating"`, `"writing_files"`, `"done"` (with `duration_seconds`, `sample_rate`, `format`, `size_bytes`), or `"error"` (with error message). Terminal entries are retained for 30 minutes after completion so repeated polls stay consistent.

### `model_status` / `preload` / `unload`
- `model_status`: Returns `{"loaded": bool, "loading": bool, "mode": str|null, "size": str, "idle_after_seconds": float, "error": str|null}`.
- `preload`: Preload a voice model (`mode`: `"custom_voice"`, `"voice_design"`, or `"voice_clone"`). Returns immediately; poll `model_status`.
- `unload`: Unload the active model from GPU/CPU memory when idle (`"unloaded"`, `"already_unloaded"`, or `"busy"` if loading/inferring).

### `list_speakers` / `list_languages` / `list_profiles`
- `list_speakers`: Returns available preset speakers with gender, description, and native language.
- `list_languages`: Returns all supported languages (including `"Auto"`).
- `list_profiles`: Returns built-in + user-defined voice profiles; supports optional `tag` and `language` filters.

---

## HTTP API Quick Reference (SSE Server Mode)

- `GET /health`, `GET /api/status`, `GET /api/speakers`, `GET /api/languages`, `GET /api/profiles`
- `POST /api/preload`, `POST /api/unload` (`409` if busy)
- `GET /api/voices`, `POST /api/voices`, `DELETE /api/voices/{name}`
- `POST /api/generate/{mode}`, `POST /api/jobs/check`, `GET /api/files/{file_path:path}` (scoped to `RESONA_OUTPUT_DIR`)
- `POST /v1/audio/speech` — OpenAI-compatible synchronous speech endpoint (`mp3`/`opus`/`flac`/`wav`/`ogg`/`pcm`; resolves `voice` as saved voice → profile → built-in speaker)

---

## Voice Profiles (35 Built-in + User-Defined)

Get full details with `resona profiles` or `list_profiles`. Define custom profiles (or override built-ins) in `~/.config/resona/profiles.toml`, `~/.config/resona/profiles.json`, or `RESONA_PROFILES_FILE`.

- **Professional:** `news_anchor` `ceo` `presenter` `interviewer`
- **Narration & Storytelling:** `narrator` `storyteller` `historian` `sports_commentator`
- **Educational:** `teacher` `professor` `explainer` `english_tutor`
- **Conversational:** `podcast_host` `best_friend` `storyteller_old_man` `teenager`
- **Emotional & Tone:** `motivational` `calming` `empathetic` `sarcastic` `urgent` `whisper`
- **Commercial:** `ad_voiceover` `trailer_voice` `tech_reviewer`
- **Character:** `butler` `detective` `wizard`
- **Chinese:** `assistant` `storyteller_cn` `cheerful` `sichuan_local` `beijing_local`
- **Japanese & Korean:** `japanese_tutor` `korean_guide`

---

## Best Practices

1. **CLI blocks; MCP does not:** CLI generation (`resona speak|design|clone`) blocks until files are written unless `--async` is used with `--server`. MCP generation is always non-blocking — always poll `check_job` until `"done"`.
2. **Use `--json` in scripts/agents:** Pass `--json` to CLI commands when parsing structured output; default stdout prints one absolute WAV path per line (progress/warnings go to stderr).
3. **Reuse a warm server for multiple calls:** Start `resona --sse` and pass `--server http://127.0.0.1:9090` (or export `RESONA_SERVER`) so the model stays loaded across invocations. Call `resona preload --wait` (or MCP `preload`) first to avoid cold-start timeouts.
4. **Use profiles directly:** Pass `-p/--profile <name>` on `resona speak` or `profile: "<name>"` on MCP `custom_voice` instead of manually copying speaker/language/instruct. Explicit speaker/language/instruct arguments override individual profile fields.
5. **English is default:** When language is unspecified, default to `"English"`.
6. **No female English preset speakers:** The two English speakers (`Ryan`, `Aiden`) are both male. For female English voices, use `design` / `voice_design` (`1.7B`) or `clone` / `voice_clone`.
7. **Model size:** Use `0.6B` for quick TTS; use `1.7B` for `voice_design` or higher quality.
8. **Keep batches under ~10 lines** for responsiveness. Use `-d/--output-dir` (not `-o/--out`) for multi-utterance batches.
9. **Voice clone reference:** 3–5 seconds of clean audio with an exact transcript.
10. **First call is slow:** Model downloads and loads on first use (~30s). Subsequent calls are ~1–3s per sentence.

---

## Environment Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `RESONA_DEVICE` | `cuda:0` | Torch device for inference (`cuda:0`, `cpu`, etc.) |
| `RESONA_MODEL_SIZE` | `1.7B` | Model size: `1.7B` or `0.6B` |
| `RESONA_OUTPUT_DIR` | `./output` | Where audio files are saved |
| `RESONA_VOICES_DIR` | `~/.config/resona/voices` | Directory for saved voice clone prompts (`prompt.safetensors` + `meta.json`) |
| `RESONA_PROFILES_FILE` | (auto) | Optional `.toml`/`.json` user profiles file (defaults to `~/.config/resona/profiles.{toml,json}`) |
| `RESONA_SERVER` | (unset) | Base URL of a running Resona HTTP server for CLI delegation |
| `RESONA_HOST` | `127.0.0.1` | Bind host for `resona --sse` / `resona serve --sse` and default lifecycle host |
| `RESONA_PORT` | `9090` | Bind port for `resona --sse` / `resona serve --sse` and default lifecycle port |
| `RESONA_WARMUP` | `1` | Warmup pass on model load in server mode (disabled in local CLI mode) |
| `RESONA_TORCH_COMPILE` | (off) | Set to `1` to JIT-compile the model |
| `RESONA_COMPILE_MODE` | `reduce-overhead` | `torch.compile` mode when `RESONA_TORCH_COMPILE=1` |
| `RESONA_ATTN_IMPL` | auto | Attention implementation (`flash_attention_2`, `sdpa`, `eager`) |
| `RESONA_NORMALIZE` | `1` | RMS volume normalization on output audio |
| `RESONA_TRIM_SILENCE` | `1` | Trim leading/trailing silence from output audio |
| `RESONA_MAX_IDLE_SECONDS` | `30` | Unload the model from VRAM after this many seconds idle (`0` = keep loaded) |
| `RESONA_IDLE_CHECK_MS` | `5000` | How often the idle-unload timer checks |
