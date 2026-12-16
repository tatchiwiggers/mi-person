"""Load the trained models and score text.

Sentiment scores are class probabilities. Emotion scores are not: each emotion's classifier
was trained with balanced class weights, which inflates its raw score, so an emotion is
"detected" when its score clears the threshold tuned for it on the validation set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import strip_accents_unicode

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
        return pd.DataFrame(columns=["text", "sentiment", "sentiment_confidence", "emotions",
                                     *(f"p_{c}" for c in m.sentiment.classes_)])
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
        **{f"p_{c}": probs[:, i].round(3) for i, c in enumerate(m.sentiment.classes_)},
    })


TOKEN = re.compile(r"(?u)\b\w\w+\b")  # the vectorizer's own token pattern


def explain(text: str, models: Models | None = None) -> pd.DataFrame:
    """How much each word in `text` pushes the sentiment model toward positive (> 0) or negative (< 0).

    The model is linear, so a feature's push is its TF-IDF value times the difference between its
    positive and negative weights. Word pairs share their push equally between their two words.
    Returns one row per word occurrence, in text order, with its character span.
    """
    m = models or load_models()
    tfidf, clf = m.sentiment.named_steps["tfidf"], m.sentiment.named_steps["clf"]
    classes = list(clf.classes_)
    direction = clf.coef_[classes.index("positive")] - clf.coef_[classes.index("negative")]
    x = tfidf.transform([text]).tocsr()
    push = dict(zip(x.indices, x.data * direction[x.indices]))
    vocab = tfidf.vocabulary_

    matches = list(TOKEN.finditer(text))
    words = [strip_accents_unicode(mt.group().lower()) for mt in matches]
    counts = pd.Series(words).value_counts() if words else pd.Series(dtype=int)
    bigram_counts = pd.Series([f"{a} {b}" for a, b in zip(words, words[1:])]).value_counts()
    scores = np.zeros(len(words))
    for i, word in enumerate(words):
        scores[i] += push.get(vocab.get(word, -1), 0.0) / counts[word]
        for a, b in ((i - 1, i), (i, i + 1)):
            if 0 <= a and b < len(words):
                pair = f"{words[a]} {words[b]}"
                scores[i] += 0.5 * push.get(vocab.get(pair, -1), 0.0) / bigram_counts[pair]
    return pd.DataFrame({
        "word": [mt.group() for mt in matches],
        "start": [mt.start() for mt in matches],
        "end": [mt.end() for mt in matches],
        "push": scores.round(4),
    })
