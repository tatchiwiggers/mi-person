"""Human-facing details for each emotion: its emoji (from the original 2022 app) and a reply tip."""

from mi_person.labels import EMOTIONS, SENTIMENT_GROUPS

EMOJI: dict[str, str] = {
    # positive
    "admiration": "🤩", "amusement": "😆", "approval": "👍🏽", "caring": "🫂", "desire": "😍",
    "excitement": "🤗", "gratitude": "🙏🏽", "joy": "😂", "love": "💜", "optimism": "😃",
    "pride": "😎", "relief": "😌",
    # negative
    "anger": "😡", "annoyance": "🙄", "disappointment": "😔", "disapproval": "👎🏽", "disgust": "😬",
    "embarrassment": "😳", "fear": "😱", "grief": "😭", "nervousness": "😰", "remorse": "😖",
    "sadness": "😢",
    # ambiguous
    "confusion": "🤔", "curiosity": "🤓", "realization": "🥹", "surprise": "😮",
    # neutral
    "neutral": "🫥",
}

SENTIMENT_EMOJI = {"positive": "🙂", "neutral": "😐", "negative": "🙁"}

# The original app's verdicts: "say the right thing at the right time".
VERDICT = {
    "positive": "Positive, say something nice back :)",
    "neutral": "Neutral, so no problem here ;)",
    "negative": "Negative, try to chill a bit before answering...",
}

TIP: dict[str, str] = {
    "admiration": "They think highly of something. Thank them and share the credit.",
    "amusement": "They're having fun. It's fine to match the light tone.",
    "approval": "They agree. Confirm the next step while the mood is good.",
    "caring": "They're looking out for someone. Acknowledge the kindness.",
    "desire": "They want something. Be clear about whether and how they can get it.",
    "excitement": "They're excited. Share the energy and keep momentum.",
    "gratitude": "They're thankful. A warm \"happy to help!\" goes a long way.",
    "joy": "They're happy. Celebrate with them.",
    "love": "Strong affection. Respond warmly and personally.",
    "optimism": "They're hopeful. Encourage it, but don't over-promise.",
    "pride": "They're proud of something. Recognise the achievement.",
    "relief": "A worry just went away. Confirm it's really sorted.",
    "anger": "They're angry. Acknowledge the problem first, then explain what you'll do. Don't argue.",
    "annoyance": "They're irritated. Keep it short, own the issue and fix it fast.",
    "disappointment": "Expectations weren't met. Say what went wrong and how you'll make it right.",
    "disapproval": "They disagree. Ask what they'd prefer before defending your position.",
    "disgust": "Strong rejection. Take it seriously and avoid jokes.",
    "embarrassment": "They feel awkward. Reassure them, and don't dwell on it.",
    "fear": "They're scared. Be calm, concrete and say what happens next.",
    "grief": "They're grieving. Lead with empathy; solutions can wait.",
    "nervousness": "They're anxious. Give clear, simple information and reassurance.",
    "remorse": "They feel sorry. Accept the apology graciously.",
    "sadness": "They're sad. Show you've heard them before offering help.",
    "confusion": "They're lost. Explain again, more simply, with an example.",
    "curiosity": "They want to know more. Give a direct answer and a pointer for more.",
    "realization": "Something just clicked. Confirm their understanding.",
    "surprise": "They didn't expect this. Give context for what happened.",
    "neutral": "Plain and factual. Reply with the facts they need.",
}

GROUP: dict[str, str] = {e: g for g, members in SENTIMENT_GROUPS.items() for e in members} | {"neutral": "neutral"}

assert set(EMOJI) == set(TIP) == set(GROUP) == set(EMOTIONS)


def label(emotion: str) -> str:
    return f"{EMOJI[emotion]} {emotion}"
