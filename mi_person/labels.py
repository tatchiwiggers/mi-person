"""GoEmotions label set and the mapping from emotions to sentiment.

Label order and the sentiment grouping are the dataset authors' own
(google-research/goemotions: emotions.txt and sentiment_mapping.json).
"""

from __future__ import annotations

from collections.abc import Iterable

# Index i in a GoEmotions `labels` list refers to EMOTIONS[i].
EMOTIONS: list[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]
NEUTRAL = "neutral"

SENTIMENT_GROUPS: dict[str, list[str]] = {
    "positive": ["amusement", "excitement", "joy", "love", "desire", "optimism", "caring", "pride",
                 "admiration", "gratitude", "relief", "approval"],
    "negative": ["fear", "nervousness", "remorse", "embarrassment", "disappointment", "sadness",
                 "grief", "disgust", "anger", "annoyance", "disapproval"],
    "ambiguous": ["realization", "surprise", "curiosity", "confusion"],
}
SENTIMENTS: list[str] = ["negative", "neutral", "positive"]

_GROUP_OF = {emotion: group for group, members in SENTIMENT_GROUPS.items() for emotion in members}


def emotion_names(label_ids: Iterable[int]) -> list[str]:
    return [EMOTIONS[i] for i in label_ids]


def sentiment_of(label_ids: Iterable[int]) -> str | None:
    """Collapse a text's emotion labels into one sentiment, or None when it is not clear-cut.

    positive / negative: at least one emotion of that polarity and none of the other
    (ambiguous emotions such as surprise may appear alongside).
    neutral: labelled only `neutral`.
    None: mixed positive and negative, or only ambiguous emotions. These texts are
    left out of sentiment training and evaluation, since they have no single right answer.
    """
    names = set(emotion_names(label_ids))
    groups = {_GROUP_OF[n] for n in names if n != NEUTRAL}
    if not groups:
        return "neutral" if NEUTRAL in names else None
    has_pos, has_neg = "positive" in groups, "negative" in groups
    if has_pos and not has_neg:
        return "positive"
    if has_neg and not has_pos:
        return "negative"
    return None
