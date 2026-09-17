---
name: resona
description: MCP server for Qwen3-TTS. Generate speech locally with voice cloning, voice design, and preset voices in 10 languages. Use for text-to-speech, audio generation, voice acting, narration, and any task that needs spoken audio output.
---

# Resona — AI Agent Skill

You have access to a Resona MCP server for local text-to-speech generation.
All models run on the user's GPU — no cloud API calls.

## Available Tools

### Generation Tools (`custom_voice`, `voice_design`, `voice_clone`)

**IMPORTANT: Generation is non-blocking.** These tools return file paths immediately
but audio is generated in the background. Files are NOT ready yet when the call returns.
**Always use `check_job` to verify completion before playing, reading, or referencing files.**

Lifecycle: `preload` (optional) → call generation tool → `check_job` until `"done"` → use files.

### `custom_voice`
Generate speech using a preset voice (9 speakers across 10 languages).
```
text: string[]       — one or more lines to speak
language: string[]   — per line (e.g. "English", "Chinese", "Auto")
speaker: string[]    — per line (use list_speakers to see options)
instruct?: string[]  — optional style per line ("Angry", "Whispering", "Very happy")
```
Returns: `{"files": ["/path/to/audio.wav", ...], "total": N, "message": "..."}`
The message confirms generation is in progress — files are not ready yet.

### `voice_design`
Create a synthetic voice from a natural language description.
```
text: string[]       — one or more lines to speak
language: string[]   — per line
instruct: string[]   — voice description per line
```
Example instruct: "Deep male narrator, slow and solemn"
Example instruct: "Young female anime character, high-pitched and energetic"
Example instruct: "Elderly professor, slightly raspy, speaking with wisdom"
**Only available with RESONA_MODEL_SIZE=1.7B**

### `voice_clone`
Clone any voice from a 3-second reference audio.
```
text: string[]      — lines to speak in the cloned voice
language: string[]  — per line
ref_audio: string   — path or URL to reference audio file (WAV, MP3, etc.)
ref_text: string    — exact transcript of reference audio
```

### `check_job`
Check whether generated audio files are ready.
```
paths: string[] — file paths returned by custom_voice, voice_design, or voice_clone
```
Returns per-path status: `"done"` (file ready), `"pending"` (still generating),
or `"error"` (generation failed with error message). Poll this after every generation
call until all files are `"done"`.

### `model_status`
Check whether the model is loaded and ready for generation.
Returns `{"loaded": true/false, "loading": true/false, "mode": "...", "size": "..."}`.

### `preload`
Preload a voice model into memory to avoid timeouts on first generation.
```
mode: string — "custom_voice" (default), "voice_design", or "voice_clone"
```
Returns immediately. Use `model_status` to check when loading is complete.

### `list_speakers`
Returns available preset speakers with gender, description, and native language.

### `list_languages`
Returns all supported languages (including "Auto").

### `list_profiles`
Returns pre-configured voice profiles with speaker, language, instruct, and tags.
Use profiles directly: copy a profile's speaker/language/instruct into `custom_voice`.

## Voice Profiles

Get full details with `list_profiles`. Profiles are discoverable by tag (age, gender,
tone, personality). Here are the available profiles by category:

### Professional
`news_anchor` `ceo` `presenter` `interviewer`
— Authoritative, polished, formal delivery for business and journalism.

### Narration & Storytelling
`narrator` `storyteller` `historian` `sports_commentator`
— Cinematic, documentary, audiobook, and live commentary styles.

### Educational
`teacher` `professor` `explainer` `english_tutor`
— Patient, clear, instructional voices for teaching and tutorials.

### Conversational
`podcast_host` `best_friend` `storyteller_old_man` `teenager`
— Warm, casual, friendly voices for apps, podcasts, and informal content.

### Emotional & Tone
`motivational` `calming` `empathetic` `sarcastic` `urgent` `whisper`
— From hype speeches to ASMR whispers. Target specific emotional registers.

### Commercial
`ad_voiceover` `trailer_voice` `tech_reviewer`
— Ad reads, movie trailers, product reviews.

### Character
`butler` `detective` `wizard`
— Stylized character voices for games, fiction, and themed experiences.

### Chinese
`assistant` `storyteller_cn` `cheerful` `sichuan_local` `beijing_local`

### Japanese & Korean
`japanese_tutor` `korean_guide`

## Best Practices

1. **Always check completion**: Generation is non-blocking. After every `custom_voice`,
   `voice_design`, or `voice_clone` call, use `check_job` with the returned file paths
   to verify files are `"done"` before playing or reading them. Never assume files
   are ready on return.
2. **Preload for first call**: Call `preload` before the first generation to avoid
   timeouts. Check `model_status` to confirm the model is loaded.
3. **English is default**: When language is unspecified, default to "English".
   Use `list_profiles` to find the right English profile for the context.
4. **Pick profiles by tags**: Profiles have tags like `male/female`, `young/adult/elder`,
   `formal/casual`, `calm/energetic`. Match the tag to the scenario.
5. **No female English speakers available**: The two English speakers (Ryan, Aiden)
   are both male. For female English voices, use `voice_design` (1.7B) or `voice_clone`.
6. **Model size**: Use 0.6B for quick TTS. Use 1.7B for `voice_design` or higher quality.
7. **Keep batches under ~10 lines** for responsiveness.
8. **Voice clone reference**: 3-5 seconds of clean audio. Include the exact transcript.
9. **First call is slow**: Model downloads and loads on first use (~30s).
   Subsequent calls are ~1-3s per sentence.
10. **Output handling**: Files go to `RESONA_OUTPUT_DIR`. Reference returned paths
    when telling users where audio is saved.

## Environment Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| RESONA_DEVICE | cuda:0 | GPU device for inference |
| RESONA_MODEL_SIZE | 1.7B | Model size: 1.7B or 0.6B |
| RESONA_OUTPUT_DIR | ./output | Where audio files are saved |
| RESONA_MAX_IDLE_SECONDS | 30 | Unload the model from VRAM after this many seconds idle (0 = keep loaded) |
| RESONA_IDLE_CHECK_MS | 5000 | How often the idle-unload timer checks |
