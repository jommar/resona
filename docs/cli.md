# CLI Usage

Resona provides a full-parity Typer CLI (`resona <subcommand>`) alongside its
backwards-compatible MCP server entrypoints (`resona` for stdio MCP and
`resona --sse` for SSE HTTP MCP).

## Execution Mode (Local by Default)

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

## Generation Subcommands

### `resona speak [TEXT...]` (alias: `custom-voice`)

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

### `resona design [TEXT...]` (alias: `voice-design`)

Synthesize speech from a natural-language voice description (requires `1.7B`).

```bash
resona design "Good evening." -i "Deep male narrator, slow and solemn" -o evening.wav
```

Options: `-i/--instruct` (required unless `--batch-json`), `-l/--language`
(default `English`), `-f/--file`, `--batch-json`, `-o/--out`, `-d/--output-dir`.

### `resona clone [TEXT...]` (alias: `voice-clone`)

Clone a voice from a saved voice name or a short reference audio clip.

```bash
# Full ICL clone with transcript
resona clone "This is my cloned voice." \
  --ref-audio sample.wav \
  --ref-text "Exact transcript of the sample." \
  -o cloned.wav

# Load the reference transcript from a file
resona clone "Another line." --ref-audio sample.wav --ref-text-file transcript.txt

# Transcript-free clone (speaker embedding only)
resona clone "No transcript needed." --ref-audio sample.wav --x-vector-only -o xvec.wav

# Reuse a previously saved voice prompt
resona clone "Consistent voice." --voice my_narrator -o line.wav
```

Options: `--voice` (saved voice name, mutually exclusive with `--ref-audio`),
`--ref-audio`, `--ref-text` or `--ref-text-file` (required with `--ref-audio`
unless `--x-vector-only` is set), `--x-vector-only`, `-l/--language`
(default `English`), `-f/--file`, `--batch-json`, `-o/--out`, `-d/--output-dir`.

## Shared Generation Options

| Option | Description |
| --- | --- |
| `--format FMT` | Output format: `wav`, `flac`, `ogg`, `mp3`, `opus` (default: inferred from `-o` suffix or `wav`; mismatched `--format` vs `-o` suffix fails before model load) |
| `--seed INT` | Random seed for reproducible synthesis |
| `--temperature FLOAT` | Sampling temperature `>= 0` (`0` enables deterministic greedy decoding) |
| `--top-p FLOAT` | Nucleus sampling probability in `(0, 1]` |
| `--top-k INT` | Top-k sampling cutoff `>= 0` |
| `--repetition-penalty FLOAT` | Repetition penalty `> 0` |
| `--max-new-tokens INT` | Maximum generated audio tokens `>= 1` |
| `--chunk` | Split long text on paragraph/sentence boundaries before synthesis |
| `--max-chars INT` | Maximum characters per chunk when `--chunk` is enabled (`>= 20`, default `400`) |
| `--concat/--no-concat` | Concatenate utterances/chunks into one file (aliases: `--concatenate/--no-concatenate`; defaults to enabled when `--chunk` is set) |
| `--pause-ms INT` | Silence gap in milliseconds between concatenated clips (`>= 0`, default `250`) |
| `--server URL` | Delegate generation to a running Resona HTTP server (or set `RESONA_SERVER`) |
| `--local` | Force local in-process execution, ignoring `RESONA_SERVER` |
| `--async` | Return immediately after submitting to `--server` (server mode only) |
| `--poll-interval S` | Polling interval in seconds when waiting on `--server` (default `0.25`) |
| `--device DEV` | Override torch device in local mode (`cuda:0`, `cpu`); rejected with `--server` |
| `--model-size SIZE` | Override model size in local mode (`0.6B`, `1.7B`); rejected with `--server` |
| `--no-normalize` | Disable RMS audio normalization (forwarded per request to `--server`) |
| `--no-trim` | Disable leading/trailing silence trimming (forwarded per request to `--server`) |
| `--play` | Play generated audio file(s) using `pw-play`, `paplay`, `aplay`, `ffplay`, or `afplay` |
| `--json` | Emit structured JSON on stdout (default stdout prints one absolute file path per line) |
| `-v, --verbose` | Global flag (before subcommand) to enable `INFO` logging on stderr |

Server-mode flag rules: when targeting `--server` (or `RESONA_SERVER` without
`--local`), `--no-normalize` and `--no-trim` are forwarded per request in the
HTTP body, while `--device` and `--model-size` exit non-zero before sending a
request (use `--local` to override those locally).

Input modes: positional `TEXT` argument(s), `-f/--file` (one utterance per
non-empty line, or `-` for stdin), stdin (`-` or piped non-TTY stdin), or
`--batch-json` (JSON array of per-utterance objects). `-o/--out` is accepted
for single utterances or concatenated output (`--concat` / `--chunk` without
`--no-concat`) and rejected for unconcatenated multi-utterance batches — use
`-d/--output-dir` instead.

## Saved Voice Subcommands (`resona voices`)

Manage reusable voice clone prompts (`prompt.safetensors` + `meta.json` under
`RESONA_VOICES_DIR`, default `~/.config/resona/voices`). All three commands
honor `--server`, `RESONA_SERVER`, and `--local`:

```bash
# List saved voices (fast path locally, or queries GET /api/voices on --server)
resona voices list [--server URL] [--local] [--json]

# Save a voice from reference audio (ICL or transcript-free --x-vector-only)
resona voices save alice --ref-audio alice.wav --ref-text "Exact transcript."
resona voices save bob --ref-audio bob.wav --x-vector-only

# Design-then-clone: synthesize a designed voice and save its clone prompt (1.7B)
resona voices save host -i "Warm female narrator" [--sample-text "..."] [-l English]

# Delete a saved voice
resona voices delete alice [--server URL] [--local] [--json]
```

## Catalog & Inspect Subcommands (Fast Path)

These commands do not import `torch` or load any model:

```bash
resona speakers [--json]
resona languages [--json]
resona profiles [--tag TAG] [--language LANG] [--json]
resona inspect PATH... [--json]
```

Every Resona-generated audio file embeds its full recreation recipe (versioned
JSON metadata including `mode`, `model_size`, `text`, generation/post-processing
parameters, audio properties, and a shell-quoted `recreate_cli` command) inside
the container comment tag with no sidecar files. `resona inspect` reads audio
properties and embedded metadata back (exiting non-zero on missing/unreadable
files; non-Resona audio files report `has_resona_metadata: false`).

## Server Lifecycle & Job Subcommands

These target `--server URL`, `RESONA_SERVER`, or
`http://${RESONA_HOST:-127.0.0.1}:${RESONA_PORT:-9090}` and exit non-zero if
the server is unreachable:

```bash
resona status [--server URL] [--json]
resona preload [MODE] [--wait] [--poll-interval S] [--server URL] [--json]
resona unload [--server URL] [--json]
resona job PATH... [--wait] [--poll-interval S] [--server URL] [--json]
```

`resona unload` calls `POST /api/unload` to free VRAM when idle and exits
non-zero if the server returns HTTP `409 Conflict` (busy loading or inferring).

## Server Subcommand & Backwards Compatibility

```bash
resona                                      # stdio MCP server (legacy default)
resona --sse [--host H] [--port P]          # SSE MCP + HTTP API server (legacy flag)
resona serve [--sse] [--host H] [--port P]  # explicit subcommand (alias: mcp)
```

Both `resona --sse` and `resona serve --sse` honor `RESONA_HOST` and
`RESONA_PORT`. See [mcp-and-server.md](mcp-and-server.md) for server setup and
HTTP endpoints.
