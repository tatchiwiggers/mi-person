from mi_person.catalog import EMOJI, GROUP, TIP, VERDICT
from mi_person.labels import EMOTIONS


def test_every_emotion_has_an_emoji_tip_and_group():
    assert set(EMOJI) == set(TIP) == set(GROUP) == set(EMOTIONS)


def test_verdicts_cover_the_three_sentiments():
    assert set(VERDICT) == {"positive", "neutral", "negative"}
