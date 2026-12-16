import numpy as np
import pytest

from mi_person.labels import EMOTIONS
from mi_person.predict import analyze, explain, load_models, predict_batch


@pytest.fixture(scope="module")
def models():
    return load_models()


def test_analyze_returns_probabilities_and_all_emotions(models):
    result = analyze("Thank you so much, I love it!", models)
    probs = result["sentiment_probabilities"]
    assert set(probs) == {"negative", "neutral", "positive"}
    assert sum(probs.values()) == pytest.approx(1, abs=1e-3)
    assert result["sentiment"] == "positive"
    emotions = result["emotions"]
    assert sorted(emotions["emotion"]) == sorted(EMOTIONS)
    assert (emotions["detected"] == (emotions["score"] >= emotions["threshold"])).all()
    assert {"gratitude", "love"} <= set(emotions.loc[emotions["detected"], "emotion"])


def test_negative_text(models):
    assert analyze("This is awful, I hate it.", models)["sentiment"] == "negative"


def test_batch_keeps_order_and_handles_missing_text(models):
    out = predict_batch(["great job", None, "this is terrible"], models)
    assert out["text"].tolist() == ["great job", "", "this is terrible"]
    assert out["sentiment"].iloc[0] == "positive" and out["sentiment"].iloc[2] == "negative"
    assert out["sentiment_confidence"].between(0, 1).all()


def test_batch_matches_single_analysis(models):
    text = "Wait, she actually said yes?? I did not see that coming."
    single = analyze(text, models)
    batch = predict_batch([text], models).iloc[0]
    assert batch["sentiment"] == single["sentiment"]
    detected = single["emotions"].loc[single["emotions"]["detected"], "emotion"].tolist()
    assert batch["emotions"] == ", ".join(detected)


def test_empty_batch(models):
    assert predict_batch([], models).empty


def test_thresholds_line_up_with_labels(models):
    assert len(models.thresholds) == len(models.emotion_labels) == 28
    assert np.all((models.thresholds > 0) & (models.thresholds < 1))


def test_explain_points_the_right_way(models):
    words = explain("Thanks a lot, but I am not happy.", models).set_index("word")["push"]
    assert words["Thanks"] > 0
    assert words["not"] < 0


def test_explain_handles_text_without_words(models):
    assert explain("!!! ...", models).empty
