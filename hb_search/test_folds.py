"""Checks for the deterministic fold builder (issue #2).

Run: python hb_search/test_folds.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hb_search import folds as F  # noqa: E402


def sample(n=200, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "segment_id": np.arange(1000, 1000 + n),
        "lga": rng.choice(["A", "B", "C", "D"], size=n),
    })


def test_partition():
    df = sample()
    f = F.assign_folds(df, k=5, seed=42)
    assert len(f) == len(df)
    assert f["segment_id"].is_unique
    for i in range(5):
        tr, te = F.split(f, i)
        assert len(np.intersect1d(tr, te)) == 0
        assert len(tr) + len(te) == len(df)
    print("  random folds: disjoint, complete, 5 folds")


def test_reproducible():
    df = sample()
    a = F.assign_folds(df, k=5, seed=42)
    b = F.assign_folds(df, k=5, seed=42)
    c = F.assign_folds(df, k=5, seed=43)
    assert a.equals(b), "same seed gave different folds"
    assert not a.equals(c), "different seed gave the same folds"
    print("  same seed reproduces the split, a new seed changes it")


def test_lga():
    df = sample()
    f = F.lga_folds(df, group_col="lga", id_col="segment_id")
    groups = df["lga"].unique()
    assert f["fold"].nunique() == len(groups)
    for g, code in zip(sorted(groups), range(len(groups))):
        held = set(df.loc[df["lga"] == g, "segment_id"])
        assert set(f.loc[f["fold"] == code, "segment_id"]) == held
    print(f"  LGA folds: each of {len(groups)} LGAs held out exactly once")


def test_duplicate_rejected():
    df = sample(10)
    df = pd.concat([df, df.head(1)], ignore_index=True)
    try:
        F.assign_folds(df, k=5)
    except Exception:
        pass
    dupe = pd.DataFrame({"segment_id": [1, 1], "fold": [0, 1]})
    try:
        F.check_partition(dupe, k=2)
    except F.FoldError:
        print("  duplicate segment across folds is rejected")
        return
    raise AssertionError("duplicate segment across folds accepted")


if __name__ == "__main__":
    for fn in [test_partition, test_reproducible, test_lga, test_duplicate_rejected]:
        print(fn.__name__)
        fn()
    print("PASSED test_folds")
