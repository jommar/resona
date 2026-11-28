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

## Shared Generation Options

| Option | Description |
| --- | --- |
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

## Catalog Subcommands (Fast Path)

Catalog commands use the Python standard library only and do not import `torch`
or load models:

```bash
resona speakers [--json]
resona languages [--json]
resona profiles [--tag TAG] [--language LANG] [--json]
```

## Server Lifecycle & Job Subcommands

These target `--server URL`, `RESONA_SERVER`, or
`http://${RESONA_HOST:-127.0.0.1}:${RESONA_PORT:-9090}` and exit non-zero if
the server is unreachable:

```bash
resona status [--server URL] [--json]
resona preload [MODE] [--wait] [--poll-interval S] [--server URL] [--json]
resona job PATH... [--wait] [--poll-interval S] [--server URL] [--json]
```

## Server Subcommand & Backwards Compatibility

```bash
resona                                      # stdio MCP server (legacy default)
resona --sse [--host H] [--port P]          # SSE MCP + HTTP API server (legacy flag)
resona serve [--sse] [--host H] [--port P]  # explicit subcommand (alias: mcp)
```

Both `resona --sse` and `resona serve --sse` honor `RESONA_HOST` and
`RESONA_PORT`. See [mcp-and-server.md](mcp-and-server.md) for server setup and
HTTP endpoints.
