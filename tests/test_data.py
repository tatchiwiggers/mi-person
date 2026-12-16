import pandas as pd
import pytest

from mi_person.data import load_split


def test_load_split_reads_cached_parquet_and_adds_sentiment(tmp_path):
    pd.DataFrame({
        "text": ["thanks a lot!", "meh", "ugh but wow"],
        "labels": [[15], [27], [2, 17]],   # gratitude / neutral / anger + joy
        "id": ["a", "b", "c"],
    }).to_parquet(tmp_path / "test.parquet")

    df = load_split("test", raw_dir=tmp_path)

    assert list(df.columns) == ["id", "text", "labels", "sentiment"]
    assert df["sentiment"].iloc[:2].tolist() == ["positive", "neutral"]
    assert pd.isna(df["sentiment"].iloc[2])  # mixed positive + negative: excluded from sentiment


def test_unknown_split_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_split("dev", raw_dir=tmp_path)
