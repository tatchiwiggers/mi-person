"""Train the sentiment and emotion models on GoEmotions, evaluate them on the test split,
and write the models to models/ and every number to reports/metrics.json.

    python -m mi_person.train

Model selection (regularisation strength, per-emotion thresholds) uses only the validation
split; the test split is scored once at the end.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from mi_person.data import load_split
from mi_person.labels import EMOTIONS, SENTIMENTS

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
ALPHAS = (1.0, 0.5, 0.25)  # inverse of the old `C`: larger alpha = stronger regularisation
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def vectorizer() -> TfidfVectorizer:
    # Words and word pairs; sublinear tf dampens repeated words; min_df drops one-off typos.
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")


def sentiment_pipeline(alpha: float) -> Pipeline:
    return Pipeline([
        ("tfidf", vectorizer()),
        ("clf", LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=3000)),
    ])


def emotion_pipeline(alpha: float) -> Pipeline:
    return Pipeline([
        ("tfidf", vectorizer()),
        ("clf", OneVsRestClassifier(
            LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=3000), n_jobs=-1)),
    ])


def vader_sentiment(texts: pd.Series) -> list[str]:
    """VADER's standard rule: compound >= 0.05 positive, <= -0.05 negative, else neutral."""
    analyzer = SentimentIntensityAnalyzer()
    out = []
    for text in texts:
        compound = analyzer.polarity_scores(text)["compound"]
        out.append("positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral")
    return out


def sentiment_report(y_true, y_pred) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=SENTIMENTS, zero_division=0)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=SENTIMENTS, average="macro"), 4),
        "per_class": {
            s: {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "support": int(n)}
            for s, p, r, f, n in zip(SENTIMENTS, precision, recall, f1, support)
        },
        # rows = true label, columns = predicted label, both in SENTIMENTS order
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=SENTIMENTS).tolist(),
    }


def bootstrap_ci(metric, *arrays, rounds: int = 1000, seed: int = 0) -> list[float]:
    """95% bootstrap interval of `metric(*resampled_arrays)`, resampling test rows with replacement.

    Passing two models' predictions inside `metric` makes it a paired comparison: both are
    scored on the same resampled texts each round.
    """
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        stats.append(metric(*(a[idx] for a in arrays)))
    low, high = np.percentile(stats, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def tune_thresholds(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """For each emotion, the score cut-off that maximises its F1 on the validation split."""
    return np.array([
        max(THRESHOLD_GRID, key=lambda t: f1_score(y[:, j], scores[:, j] >= t, zero_division=0))
        for j in range(y.shape[1])
    ])


def main() -> None:
    started = time.time()
    train, val, test = (load_split(s) for s in ("train", "validation", "test"))
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------ sentiment (3 classes)
    s_train, s_val, s_test = (d.dropna(subset=["sentiment"]) for d in (train, val, test))
    search = {}
    for alpha in ALPHAS:
        model = sentiment_pipeline(alpha).fit(s_train["text"], s_train["sentiment"])
        search[alpha] = (f1_score(s_val["sentiment"], model.predict(s_val["text"]), average="macro"), model)
        print(f"sentiment alpha={alpha}: validation macro-F1 {search[alpha][0]:.4f}")
    best_alpha = max(search, key=lambda a: search[a][0])
    sentiment_model = search[best_alpha][1]
    model_pred = sentiment_model.predict(s_test["text"])
    vader_pred = np.array(vader_sentiment(s_test["text"]))
    y_true = s_test["sentiment"].to_numpy()
    macro = lambda t, p: f1_score(t, p, labels=SENTIMENTS, average="macro")  # noqa: E731
    sentiment_metrics = {
        "alpha": best_alpha,
        "validation_macro_f1": round(search[best_alpha][0], 4),
        "test": sentiment_report(y_true, model_pred),
        "vader_test": sentiment_report(y_true, vader_pred),
        "bootstrap_95ci": {
            "model_macro_f1": bootstrap_ci(macro, y_true, model_pred),
            "vader_macro_f1": bootstrap_ci(macro, y_true, vader_pred),
            "difference_macro_f1": bootstrap_ci(lambda t, m, v: macro(t, m) - macro(t, v),
                                                y_true, model_pred, vader_pred),
        },
        "rows": {split: {"used": int(len(d)), "excluded_mixed_or_ambiguous": int(full["sentiment"].isna().sum())}
                 for split, d, full in [("train", s_train, train), ("validation", s_val, val), ("test", s_test, test)]},
    }
    joblib.dump(sentiment_model, MODELS_DIR / "sentiment.joblib", compress=3)

    # ------------------------------------------------------------ emotions (28 labels, multi-label)
    mlb = MultiLabelBinarizer(classes=list(range(len(EMOTIONS))))
    y_train, y_val, y_test = (mlb.fit_transform(d["labels"]) for d in (train, val, test))
    search = {}
    for alpha in ALPHAS:
        model = emotion_pipeline(alpha).fit(train["text"], y_train)
        val_scores = model.predict_proba(val["text"])
        thresholds = tune_thresholds(val_scores, y_val)
        val_f1 = f1_score(y_val, val_scores >= thresholds, average="macro", zero_division=0)
        search[alpha] = (val_f1, model, thresholds)
        print(f"emotions alpha={alpha}: validation macro-F1 (tuned thresholds) {val_f1:.4f}")
    best_alpha = max(search, key=lambda a: search[a][0])
    _, emotion_model, thresholds = search[best_alpha]
    test_pred = emotion_model.predict_proba(test["text"]) >= thresholds
    precision, recall, f1, support = precision_recall_fscore_support(y_test, test_pred, zero_division=0)
    emotion_metrics = {
        "alpha": best_alpha,
        "validation_macro_f1": round(search[best_alpha][0], 4),
        "test": {
            "macro_f1": round(f1_score(y_test, test_pred, average="macro", zero_division=0), 4),
            "micro_f1": round(f1_score(y_test, test_pred, average="micro", zero_division=0), 4),
            "macro_f1_bootstrap_95ci": bootstrap_ci(
                lambda t, p: f1_score(t, p, average="macro", zero_division=0), y_test, test_pred),
            "per_emotion": {
                e: {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "support": int(n),
                    "threshold": float(t)}
                for e, p, r, f, n, t in zip(EMOTIONS, precision, recall, f1, support, thresholds)
            },
        },
        "reference": {"model": "fine-tuned BERT (Demszky et al., 2020)", "test_macro_f1": 0.46},
    }
    # Store the 28 weight vectors as float32 (half the file size), after checking that this
    # changes no test prediction.
    for estimator in emotion_model.named_steps["clf"].estimators_:
        estimator.coef_ = estimator.coef_.astype(np.float32)
        estimator.intercept_ = estimator.intercept_.astype(np.float32)
    changed = int(((emotion_model.predict_proba(test["text"]) >= thresholds) != test_pred).sum())
    print(f"float32 weights: {changed} of {test_pred.size} test decisions changed")
    emotion_metrics["test"]["float32_decisions_changed"] = changed
    joblib.dump({"pipeline": emotion_model, "thresholds": thresholds, "labels": EMOTIONS},
                MODELS_DIR / "emotions.joblib", compress=3)

    # ------------------------------------------------------------ report
    report = {
        "dataset": {"name": "GoEmotions (simplified)", "source": "google-research-datasets/go_emotions",
                    "rows": {"train": len(train), "validation": len(val), "test": len(test)}},
        "sentiment": sentiment_metrics,
        "emotions": emotion_metrics,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "sentiment_test": {k: sentiment_metrics["test"][k] for k in ("accuracy", "macro_f1")},
        "sentiment_bootstrap_95ci": sentiment_metrics["bootstrap_95ci"],
        "emotions_macro_f1_95ci": emotion_metrics["test"]["macro_f1_bootstrap_95ci"],
        "vader_test": {k: sentiment_metrics["vader_test"][k] for k in ("accuracy", "macro_f1")},
        "emotions_test": {k: emotion_metrics["test"][k] for k in ("macro_f1", "micro_f1")},
    }, indent=2))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
