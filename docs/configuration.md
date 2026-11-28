# Configuration

All Resona runtime settings are controlled via environment variables (and can
be overridden per command with CLI flags where applicable).

| Variable | Default | Description |
| --- | --- | --- |
| `RESONA_DEVICE` | `cuda:0` | Torch device for inference (`cuda:0`, `cpu`, etc.; uses `float32` on CPU) |
| `RESONA_MODEL_SIZE` | `1.7B` | Model size: `1.7B` (best quality) or `0.6B` (lower VRAM) |
| `RESONA_OUTPUT_DIR` | `./output` | Where generated audio files are saved |
| `RESONA_VOICES_DIR` | `~/.config/resona/voices` | Directory for persistent saved voice clone prompts (`prompt.safetensors` + `meta.json`) |
| `RESONA_PROFILES_FILE` | (auto) | Optional path to a `.toml` or `.json` user-defined voice profiles file (defaults to `~/.config/resona/profiles.toml`, then `~/.config/resona/profiles.json`) |
| `RESONA_SERVER` | (unset) | Base URL of a running Resona HTTP server for CLI delegation (e.g. `http://127.0.0.1:9090`) |
| `RESONA_HOST` | `127.0.0.1` | Bind host for `resona --sse` / `resona serve --sse` and default host for lifecycle CLI commands |
| `RESONA_PORT` | `9090` | Bind port for `resona --sse` / `resona serve --sse` and default port for lifecycle CLI commands |
| `RESONA_WARMUP` | `1` | Run a short warmup pass on model load in server mode (disabled automatically in local CLI mode) |
| `RESONA_MODEL_CUSTOM_VOICE_PATH` | auto | Override HuggingFace ID or local path for the custom voice model |
| `RESONA_MODEL_VOICE_DESIGN_PATH` | auto | Override HuggingFace ID or local path for the voice design model |
| `RESONA_MODEL_VOICE_CLONE_PATH` | auto | Override HuggingFace ID or local path for the voice clone model |
| `RESONA_TORCH_COMPILE` | (off) | Set to `1` to JIT-compile the model with `torch.compile` for faster inference |
| `RESONA_COMPILE_MODE` | `reduce-overhead` | `torch.compile` mode, only used when `RESONA_TORCH_COMPILE=1` |
| `RESONA_ATTN_IMPL` | auto | Override attention implementation (`flash_attention_2`, `sdpa`, `eager`) |
| `RESONA_NORMALIZE` | `1` | RMS volume normalization on output audio |
| `RESONA_TRIM_SILENCE` | `1` | Trim leading/trailing silence from output audio |
| `RESONA_MAX_IDLE_SECONDS` | `30` | Unload the model from VRAM after this many seconds idle (`0` = keep loaded; disabled in local CLI mode) |
| `RESONA_IDLE_CHECK_MS` | `5000` | How often the idle-unload timer checks |
