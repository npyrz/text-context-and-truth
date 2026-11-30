"""The rebuilt speaker-disjoint split must match the committed files (needs data/raw/*.tsv)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import RAW_DIR, SPLIT_DIR, load_splits  # noqa: E402


@pytest.mark.skipif(not (RAW_DIR / "train.tsv").exists(), reason="LIAR files not downloaded")
def test_disjoint_split_matches_committed_files():
    for part, name in zip(load_splits("disjoint"), ["train", "valid", "test"]):
        want = pd.read_csv(SPLIT_DIR / f"disjoint_{name}.tsv", sep="\t", usecols=["id"]).id
        assert list(part.id) == list(want)
