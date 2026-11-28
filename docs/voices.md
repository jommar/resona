# Speakers, Languages & Profiles

Run `resona speakers`, `resona languages`, or `resona profiles` (or the
corresponding MCP tools) to inspect the catalog locally without loading a model.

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
