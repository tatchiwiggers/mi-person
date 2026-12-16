import numpy as np

from mi_person.train import bootstrap_ci, vader_sentiment


def test_bootstrap_ci_brackets_the_mean():
    values = np.random.default_rng(1).normal(10, 1, 2000)
    low, high = bootstrap_ci(np.mean, values, rounds=300)
    assert low < values.mean() < high
    assert high - low < 0.2


def test_vader_rule():
    texts = ["I love this, it is wonderful", "This is horrible and I hate it", "The bus leaves at noon"]
    assert vader_sentiment(texts) == ["positive", "negative", "neutral"]
