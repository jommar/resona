# Resona

Bring your own voice model. Run anywhere.

CLI and MCP server for Qwen3-TTS — generates speech locally using open-source
models with preset voices, voice design, and voice cloning in 10 languages.

## Install

**Prerequisites:** NVIDIA GPU (or CPU), CUDA 12.x, Python >= 3.12, [uv]

```bash
uv tool install git+https://github.com/jommar/resona
```

For local development:

```bash
git clone https://github.com/jommar/resona
cd resona
uv sync
```

## Quick Start

Verify the installation (instant, no GPU or model load required):

```bash
resona speakers
```

Generate speech from the CLI (runs locally in-process by default):

```bash
# Preset speaker or named voice profile (supports wav, flac, ogg, mp3, opus)
resona speak "Hello world" -s Ryan -o hello.wav
resona speak "Once upon a time..." -p narrator --seed 42 -o intro.mp3

# Long-text chunking + concatenation into one file
resona speak -f script.txt --chunk --pause-ms 250 -o narration.flac

# Natural-language voice design (1.7B)
resona design "Good evening." -i "Deep male narrator, slow and solemn" -o evening.wav

# Voice cloning from a 3–5s sample (or transcript-free with --x-vector-only)
resona clone "Speak this in the cloned voice." \
  --ref-audio sample.wav \
  --ref-text "Exact transcript of the sample." \
  -o cloned.wav

# Save a reusable voice (from audio or design-then-clone) and reuse it by name
resona voices save narrator_custom -i "Warm, calm female documentary narrator"
resona clone "Consistent voice across every line." --voice narrator_custom -o line1.wav

# Inspect embedded recreation metadata on any Resona output (instant, no torch load)
resona inspect intro.mp3
```

Or run as a persistent MCP + HTTP server (including an OpenAI-compatible
`POST /v1/audio/speech` endpoint and `GET /api/files/...` downloads) to keep
the model warm across calls:

```bash
resona --sse --host 127.0.0.1 --port 9090
resona speak "Hello from the warm server" --server http://127.0.0.1:9090
resona unload --server http://127.0.0.1:9090   # free VRAM on demand when idle
```

First generation downloads the model weights (~3–5 GB) from HuggingFace Hub
(~30s cold start). Subsequent calls take ~1–3s per sentence.

## Documentation

| Doc | Covers |
| --- | --- |
| [docs/cli.md](docs/cli.md) | All CLI subcommands (`speak`, `design`, `clone`, `voices`, `inspect`, `unload`, `status`, `preload`, `job`), chunking, formats, sampling controls, and server delegation |
| [docs/mcp-and-server.md](docs/mcp-and-server.md) | MCP client setup, persistent SSE server, systemd service, HTTP API (`/api/*`, `/api/files/*`, `/v1/audio/speech`), and full MCP tool reference |
| [docs/models.md](docs/models.md) | Qwen3-TTS model map (`1.7B` / `0.6B`), GPU serialization & VRAM unload, custom model path overrides, local cache, and checking for newer releases |
| [docs/voices.md](docs/voices.md) | Built-in speakers (9), languages (10 + Auto), built-in & user-defined profiles, and saved voice clone prompts (including design-then-clone) |
| [docs/configuration.md](docs/configuration.md) | All `RESONA_*` environment variables and defaults |

## Requirements

- NVIDIA GPU with >= 4 GB VRAM (`0.6B`) or >= 8 GB VRAM (`1.7B`), or CPU (`float32`)
- Internet connection for initial model download (~3–5 GB from HuggingFace Hub)

## License

Apache 2.0 (Qwen3-TTS models) — same as upstream.

[uv]: https://docs.astral.sh/uv/
