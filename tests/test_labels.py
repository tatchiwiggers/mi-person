import pytest

from mi_person.labels import EMOTIONS, SENTIMENT_GROUPS, emotion_names, sentiment_of

ID = {name: i for i, name in enumerate(EMOTIONS)}


def test_28_labels_with_neutral_last():
    assert len(EMOTIONS) == 28 and EMOTIONS[-1] == "neutral"


def test_every_emotion_has_exactly_one_group():
    grouped = [e for members in SENTIMENT_GROUPS.values() for e in members]
    assert sorted(grouped) == sorted(EMOTIONS[:-1])


@pytest.mark.parametrize("labels, expected", [
    (["joy"], "positive"),
    (["joy", "surprise"], "positive"),       # ambiguous emotions don't change the sign
    (["anger", "annoyance"], "negative"),
    (["neutral"], "neutral"),
    (["joy", "anger"], None),                 # mixed: no single right answer
    (["surprise"], None),                     # only ambiguous
])
def test_sentiment_of(labels, expected):
    assert sentiment_of([ID[name] for name in labels]) == expected


def test_emotion_names_round_trip():
    assert emotion_names([ID["love"], ID["fear"]]) == ["love", "fear"]
