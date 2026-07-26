"""Pre-configured voice profiles. English-first, diverse across age, gender, tone, and personality."""

PROFILES = {
    # ── English: Professional ──
    "news_anchor": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Professional news anchor. Clear, neutral, authoritative. Steady pace with crisp enunciation.",
        "description": "News broadcasts and formal announcements",
        "tags": ["male", "adult", "authoritative", "neutral", "formal"],
    },
    "ceo": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Confident CEO voice. Deep, commanding, deliberate. Speaks with quiet authority and measured conviction.",
        "description": "Executive keynotes and leadership addresses",
        "tags": ["male", "adult", "authoritative", "confident", "formal"],
    },
    "presenter": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Polished conference presenter. Articulate, engaging, warm yet professional. Natural emphasis on key points.",
        "description": "Business presentations and keynote speeches",
        "tags": ["male", "adult", "confident", "warm", "formal"],
    },
    "interviewer": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Skilled interviewer voice. Curious, attentive, neutral. Asks questions with genuine interest. Calm and inviting.",
        "description": "Podcast interviews and journalistic Q&A",
        "tags": ["male", "adult", "curious", "neutral", "conversational"],
    },

    # ── English: Narration & Storytelling ──
    "narrator": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Deep, cinematic narrator. Rich resonance, measured dramatic pace, gravitas. Like a nature documentary narrator.",
        "description": "Documentaries and cinematic narration",
        "tags": ["male", "adult", "dramatic", "authoritative", "slow"],
    },
    "storyteller": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Warm, engaging storyteller. Expressive and animated. Voices characters with distinct tones. Playful when appropriate.",
        "description": "Audiobooks and bedtime stories",
        "tags": ["male", "adult", "warm", "expressive", "animated"],
    },
    "historian": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Wise, scholarly historian. Older gravitas, thoughtful pauses. Speaks as if recalling important events with reverence.",
        "description": "Historical documentaries and educational content",
        "tags": ["male", "elder", "wise", "scholarly", "measured"],
    },
    "sports_commentator": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "High-energy sports commentator. Fast, excited, punchy delivery. Urgent and dynamic. Rising intensity at key moments.",
        "description": "Live sports commentary and highlights",
        "tags": ["male", "adult", "energetic", "excited", "fast"],
    },

    # ── English: Educational ──
    "teacher": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Patient, encouraging teacher. Clear pronunciation, slightly slower pace. Breaks down concepts warmly. Supportive tone.",
        "description": "Educational videos and tutorials",
        "tags": ["male", "adult", "patient", "warm", "clear"],
    },
    "professor": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Distinguished university professor. Intellectual, precise, slightly dry. Enunciates technical terms carefully. Scholarly authority.",
        "description": "Academic lectures and advanced topics",
        "tags": ["male", "elder", "intellectual", "precise", "formal"],
    },
    "explainer": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Friendly explainer voice. Enthusiastic and curious. Makes complex ideas feel simple. Like a great science communicator.",
        "description": "Explainer videos and how-to content",
        "tags": ["male", "adult", "enthusiastic", "friendly", "conversational"],
    },
    "english_tutor": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Clear ESL tutor. Careful enunciation, moderate pace, neutral American accent. Pronounces difficult words slowly.",
        "description": "English language instruction",
        "tags": ["male", "adult", "patient", "clear", "neutral"],
    },

    # ── English: Conversational ──
    "podcast_host": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Charming podcast host. Warm, conversational, naturally funny timing. Like talking to a witty friend. Relaxed and unscripted.",
        "description": "Casual podcast hosting",
        "tags": ["male", "adult", "warm", "witty", "casual"],
    },
    "best_friend": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Supportive best friend. Casual, warm, slightly playful. Speaks like someone who genuinely cares. Relaxed and encouraging.",
        "description": "Companion apps and friendly notifications",
        "tags": ["male", "adult", "friendly", "warm", "casual"],
    },
    "storyteller_old_man": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Gentle old man telling a cherished memory. Slow, reflective, slightly raspy warmth. Long thoughtful pauses. Nostalgic tone.",
        "description": "Elderly character narration and memoirs",
        "tags": ["male", "elder", "gentle", "nostalgic", "slow"],
    },
    "teenager": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Energetic teenager. Faster pace, casual slang rhythm, slightly dramatic. Upbeat and a bit irreverent. Modern and youthful.",
        "description": "Youth-oriented content and social media",
        "tags": ["male", "young", "energetic", "casual", "fast"],
    },

    # ── English: Emotional & Tone ──
    "motivational": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Powerful motivational speaker. Rising intensity, dramatic pauses, passionate conviction. Building emotional momentum throughout.",
        "description": "Motivational speeches and hype content",
        "tags": ["male", "adult", "passionate", "energetic", "dramatic"],
    },
    "calming": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Exceptionally calm and soothing voice. Very slow, soft, peaceful. Gentle breath control. Like a guided meditation instructor.",
        "description": "Meditation and relaxation audio",
        "tags": ["male", "adult", "calm", "soft", "very slow"],
    },
    "empathetic": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Deeply empathetic and caring. Soft, gentle, understanding. Speaks as if comforting someone. Warm and unhurried.",
        "description": "Mental health and wellness content",
        "tags": ["male", "adult", "empathetic", "gentle", "slow"],
    },
    "sarcastic": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Dry, sarcastic, slightly deadpan. Understated wit. Speaks with a knowing smirk in the voice. Intelligent and ironic.",
        "description": "Satire and comedic content",
        "tags": ["male", "adult", "witty", "dry", "conversational"],
    },
    "urgent": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Urgent, insistent, with rising tension. Fast and clipped. Sounds like an important warning or breaking news alert.",
        "description": "Emergency alerts and urgent announcements",
        "tags": ["male", "adult", "urgent", "tense", "fast"],
    },
    "whisper": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Very soft whisper. Intimate and close. Barely audible, breathy delivery. Like sharing a secret in a quiet room.",
        "description": "ASMR and intimate audio experiences",
        "tags": ["male", "adult", "soft", "intimate", "very slow"],
    },

    # ── English: Commercial ──
    "ad_voiceover": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Classic commercial voiceover. Bright, persuasive, punchy. Sells with enthusiasm. Polished and professional ad delivery.",
        "description": "Radio and TV commercials",
        "tags": ["male", "adult", "persuasive", "bright", "fast"],
    },
    "trailer_voice": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Epic movie trailer voice. Deep, booming, dramatic. Intense pauses between phrases. In a world... Everything is monumental.",
        "description": "Movie trailers and dramatic promos",
        "tags": ["male", "adult", "dramatic", "deep", "epic"],
    },
    "tech_reviewer": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Enthusiastic tech reviewer. Fast, excited about features. Knowledgeable and slightly geeky. Modern YouTube reviewer energy.",
        "description": "Tech reviews and product demos",
        "tags": ["male", "adult", "enthusiastic", "fast", "casual"],
    },

    # ── English: Character ──
    "butler": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Formal British-style butler. Precise, proper, dignified. Slightly stiff upper lip. Courteous and impeccably mannered.",
        "description": "Character voices and themed experiences",
        "tags": ["male", "elder", "formal", "dignified", "measured"],
    },
    "detective": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Gritty noir detective. World-weary, gruff, cynical. Speaks through experience and disappointment. Minimal, punchy delivery.",
        "description": "Noir and mystery narration",
        "tags": ["male", "adult", "gruff", "cynical", "slow"],
    },
    "wizard": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Ancient wise wizard. Deep, resonant, mystical. Speaks in riddles and portents. Long dramatic pauses. Otherworldly gravitas.",
        "description": "Fantasy characters and RPG narration",
        "tags": ["male", "elder", "mystical", "deep", "dramatic"],
    },

    # ── Chinese ──
    "assistant": {
        "speaker": "Serena",
        "language": "Chinese",
        "instruct": "Friendly and helpful assistant. Professional yet warm. Clear Mandarin with natural conversational flow.",
        "description": "Chinese AI assistant and customer service",
        "tags": ["female", "adult", "warm", "professional", "clear"],
    },
    "storyteller_cn": {
        "speaker": "Uncle_Fu",
        "language": "Chinese",
        "instruct": "Expressive Chinese storyteller. Rich emotional range, dramatic pacing. Traditional narrative style with warmth and depth.",
        "description": "Chinese audiobooks and storytelling",
        "tags": ["male", "elder", "expressive", "warm", "dramatic"],
    },
    "cheerful": {
        "speaker": "Vivian",
        "language": "Chinese",
        "instruct": "Bright, cheerful, and upbeat. Energetic and engaging. Young female voice full of positive energy.",
        "description": "Happy announcements and promotional content",
        "tags": ["female", "young", "cheerful", "energetic", "fast"],
    },
    "sichuan_local": {
        "speaker": "Eric",
        "language": "Chinese (Sichuan Dialect)",
        "instruct": "Lively Sichuan dialect. Natural regional flow. Casual and friendly local character.",
        "description": "Sichuan dialect and regional content",
        "tags": ["male", "adult", "lively", "casual", "regional"],
    },
    "beijing_local": {
        "speaker": "Dylan",
        "language": "Chinese (Beijing Dialect)",
        "instruct": "Casual Beijing dialect. Natural, everyday conversational tone with authentic local character.",
        "description": "Beijing dialect and casual conversation",
        "tags": ["male", "young", "casual", "authentic", "regional"],
    },

    # ── Japanese & Korean ──
    "japanese_tutor": {
        "speaker": "Ono_Anna",
        "language": "Japanese",
        "instruct": "Clear and patient Japanese teacher. Slow, careful pronunciation for learners. Playful and encouraging.",
        "description": "Japanese language instruction",
        "tags": ["female", "young", "patient", "playful", "clear"],
    },
    "korean_guide": {
        "speaker": "Sohee",
        "language": "Korean",
        "instruct": "Warm and inviting Korean narrator. Rich emotional expression. Flowing natural delivery with gentle warmth.",
        "description": "Korean narration and guided tours",
        "tags": ["female", "adult", "warm", "expressive", "clear"],
    },
}
