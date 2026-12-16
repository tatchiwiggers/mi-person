"""Load the GoEmotions splits (the "simplified" version: 54k Reddit comments, 28 labels)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from mi_person.labels import sentiment_of

SPLITS = ("train", "validation", "test")
PARQUET_URL = ("https://huggingface.co/api/datasets/google-research-datasets/go_emotions/"
               "parquet/simplified/{split}/0.parquet")
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def load_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """One official split as a DataFrame with `text`, `labels` (list of ids) and `sentiment`.

    Downloads the parquet file from Hugging Face on first use and caches it in data/raw/.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    path = raw_dir / f"{split}.parquet"
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        response = requests.get(PARQUET_URL.format(split=split), timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    df = pd.read_parquet(path)[["id", "text", "labels"]]
    df["labels"] = df["labels"].map(lambda ids: [int(i) for i in ids])
    df["sentiment"] = df["labels"].map(sentiment_of)
    return df
