"""Load the trained models and score text.

Sentiment scores are class probabilities. Emotion scores are not: each emotion's classifier
was trained with balanced class weights, which inflates its raw score, so an emotion is
"detected" when its score clears the threshold tuned for it on the validation set.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass(frozen=True)
class Models:
    sentiment: object
    emotions: object
    thresholds: np.ndarray
    emotion_labels: list[str]


@lru_cache(maxsize=1)
def load_models(models_dir: Path = MODELS_DIR) -> Models:
    sentiment = joblib.load(models_dir / "sentiment.joblib")
    bundle = joblib.load(models_dir / "emotions.joblib")
    return Models(
        sentiment=sentiment,
        emotions=bundle["pipeline"],
        thresholds=np.asarray(bundle["thresholds"], dtype=float),
        emotion_labels=list(bundle["labels"]),
    )


def analyze(text: str, models: Models | None = None) -> dict:
    """Score one text: sentiment probabilities plus every emotion's score and threshold."""
    m = models or load_models()
    probs = m.sentiment.predict_proba([text])[0]
    sentiment = dict(zip(m.sentiment.classes_, probs.round(4).tolist()))
    scores = m.emotions.predict_proba([text])[0]
    emotions = pd.DataFrame({
        "emotion": m.emotion_labels,
        "score": scores.round(4),
        "threshold": m.thresholds.round(4),
    })
    emotions["detected"] = emotions["score"] >= emotions["threshold"]
    # Rank by how far each score clears its own threshold, so emotions are comparable.
    emotions["margin"] = (emotions["score"] - emotions["threshold"]).round(4)
    emotions = emotions.sort_values("margin", ascending=False, ignore_index=True)
    return {
        "sentiment": max(sentiment, key=sentiment.get),
        "sentiment_probabilities": sentiment,
        "emotions": emotions,
    }


def predict_batch(texts: list[str] | pd.Series, models: Models | None = None) -> pd.DataFrame:
    """Score many texts at once. One row per text, in the input order."""
    m = models or load_models()
    texts = pd.Series(texts, dtype="string").fillna("").tolist()
    if not texts:
        return pd.DataFrame(columns=["text", "sentiment", "sentiment_confidence", "emotions"])
    probs = m.sentiment.predict_proba(texts)
    scores = m.emotions.predict_proba(texts)
    margins = scores - m.thresholds
    labels = np.array(m.emotion_labels)
    emotions = []
    for row in margins:
        hits = np.flatnonzero(row >= 0)
        emotions.append(", ".join(labels[hits[np.argsort(-row[hits])]]))
    return pd.DataFrame({
        "text": texts,
        "sentiment": m.sentiment.classes_[probs.argmax(axis=1)],
        "sentiment_confidence": probs.max(axis=1).round(3),
        "emotions": emotions,
    })
