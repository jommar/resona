# Speakers, Languages, Profiles & Saved Voices

Run `resona speakers`, `resona languages`, `resona profiles`, or
`resona voices list` (or the corresponding MCP tools) to inspect the catalog
and saved voices locally without loading a model or importing `torch`.

## Built-in Speakers (9)

| Name | Language | Voice |
| --- | --- | --- |
| `Ryan` | English | Dynamic male, rhythmic drive |
| `Aiden` | English | Sunny American male, clear |
| `Vivian` | Chinese | Bright, edgy young female |
| `Serena` | Chinese | Warm, gentle young female |
| `Uncle_Fu` | Chinese | Seasoned male, low mellow |
| `Dylan` | Chinese (Beijing) | Youthful Beijing male |
| `Eric` | Chinese (Sichuan) | Lively Chengdu male |
| `Ono_Anna` | Japanese | Playful female |
| `Sohee` | Korean | Warm female, rich emotion |

Both built-in English speakers (`Ryan` and `Aiden`) are male. For female
English voices, use `resona design` (`voice_design`, requires `1.7B`) or
`resona clone` (`voice_clone`).

## Supported Languages (10 + Auto)

`English`, `Chinese`, `Japanese`, `Korean`, `German`, `French`, `Russian`,
`Portuguese`, `Spanish`, `Italian`, and `Auto`.

## Voice Profiles (35)

Pass `-p <name>` to `resona speak` or `profile: "<name>"` to MCP `custom_voice`.
Explicit speaker, language, or instruct arguments override individual profile fields.

### English (28)

| Category | Profiles |
| --- | --- |
| Professional | `news_anchor` `ceo` `presenter` `interviewer` |
| Narration | `narrator` `storyteller` `historian` `sports_commentator` |
| Educational | `teacher` `professor` `explainer` `english_tutor` |
| Conversational | `podcast_host` `best_friend` `storyteller_old_man` `teenager` |
| Emotional | `motivational` `calming` `empathetic` `sarcastic` `urgent` `whisper` |
| Commercial | `ad_voiceover` `trailer_voice` `tech_reviewer` |
| Character | `butler` `detective` `wizard` |

### Other Languages (7)

- **Chinese:** `assistant` `storyteller_cn` `cheerful` `sichuan_local` `beijing_local`
- **Japanese & Korean:** `japanese_tutor` `korean_guide`

Run `resona profiles --tag <tag> --language <lang>` for full speaker, instruct,
and tag details.

## User-Defined Voice Profiles

Define custom profiles (or override built-in ones) in a TOML or JSON file.
Resona checks `RESONA_PROFILES_FILE` first, then
`~/.config/resona/profiles.toml`, then `~/.config/resona/profiles.json`.
Profile loading uses the Python standard library only (`tomllib`/`json`) so
`resona profiles` stays instant without importing `torch`.

Each entry must specify a valid built-in `speaker` and `language` (invalid
entries raise `ValueError`), with optional `instruct`, `description`, and
`tags`:

```toml
# ~/.config/resona/profiles.toml
[brand_narrator]
speaker = "Aiden"
language = "English"
instruct = "Calm, clear product narrator at a steady pace"
description = "Product demo narrator"
tags = ["narration", "custom"]
```

User profiles merge over built-in profiles and work everywhere built-in
profiles do (CLI `-p`, MCP `custom_voice` / `list_profiles`, HTTP
`/api/profiles`, and `/v1/audio/speech`).

## Saved Voice Clone Prompts & Design-Then-Clone

Save reusable voice clone prompts once and synthesize new lines across sessions
without re-encoding reference audio. Saved voices are stored under
`RESONA_VOICES_DIR` (default `~/.config/resona/voices/<name>/`) using
pickle-free `prompt.safetensors` + `meta.json` (plus `ref.wav` for
design-then-clone voices). Voice names must match
`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`.

Two ways to create a saved voice:

1. **From reference audio:**
   ```bash
   # Full ICL clone (highest fidelity, requires transcript)
   resona voices save alice --ref-audio alice.wav --ref-text "Exact transcript."

   # Transcript-free clone (speaker embedding only)
   resona voices save bob --ref-audio bob.wav --x-vector-only
   ```
2. **Design-then-clone (requires `1.7B`):**
   Synthesize a reference clip from a natural-language voice description using
   `voice_design`, extract its clone prompt with `voice_clone`, and persist both
   so future lines keep the exact same voice:
   ```bash
   resona voices save warm_host \
     -i "Warm, articulate female podcast host in her 30s" \
     --sample-text "Welcome back to the show, let's dive right in." \
     -l English
   ```

Reuse a saved voice via CLI (`resona clone "New line" --voice warm_host`), MCP
(`voice_clone` with `voice: "warm_host"`), HTTP (`/api/generate/voice_clone`),
or the OpenAI-compatible endpoint (`POST /v1/audio/speech` with
`"voice": "warm_host"`).

Manage saved voices via CLI (`resona voices list|save|delete`), MCP
(`list_voices`, `save_voice`, `delete_voice`), or HTTP (`GET/POST /api/voices`,
`DELETE /api/voices/{name}`). Because speaker embedding dimensions differ
between `0.6B` and `1.7B`, saved voices must be used with the same `model_size`
they were created with.
