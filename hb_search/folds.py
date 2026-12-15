"""Deterministic, auditable train/test splits (repository issue #2).

The old code drew a fold label per row inside `hb_search/validation.py` and
never stored the segment IDs, so a split could not be checked after the fact.
This module builds folds from segment IDs, can write the membership to a CSV
(write_folds), and refuses to return a split that shares a segment between
train and test.

Schemes:
  random  - k folds over segment IDs, seeded
  lga     - leave-one-LGA-out; every LGA is held out exactly once
"""
import numpy as np
import pandas as pd


class FoldError(ValueError):
    """Raised when a split is not a valid partition."""


def assign_folds(df, k=5, seed=42, id_col="segment_id"):
    """Assign each segment to one of k folds. Returns segment_id, fold."""
    if id_col not in df.columns:
        raise FoldError(f"missing id column {id_col!r}")
    ids = pd.Series(df[id_col]).drop_duplicates().to_numpy()
    if len(ids) < k:
        raise FoldError(f"{len(ids)} segments cannot fill {k} folds")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    fold = np.empty(len(ids), dtype=int)
    fold[order] = np.arange(len(ids)) % k
    out = pd.DataFrame({id_col: ids, "fold": fold})
    check_partition(out, k=k, id_col=id_col)
    return out.sort_values(id_col).reset_index(drop=True)


def lga_folds(df, group_col="lga", id_col="segment_id"):
    """Leave-one-group-out folds. Rows with no group are dropped."""
    if group_col not in df.columns:
        raise FoldError(f"missing group column {group_col!r}")
    sub = df[[id_col, group_col]].dropna(subset=[group_col])
    if sub[id_col].duplicated().any():
        raise FoldError("a segment appears under more than one group")
    groups = sorted(sub[group_col].unique())
    out = pd.DataFrame({id_col: sub[id_col].to_numpy(),
                        "fold": pd.Categorical(sub[group_col], categories=groups).codes})
    check_partition(out, k=len(groups), id_col=id_col)
    return out.sort_values(id_col).reset_index(drop=True)


def check_partition(folds, k, id_col="segment_id"):
    """Every segment in exactly one fold, and every fold non-empty."""
    if folds[id_col].duplicated().any():
        raise FoldError("a segment is assigned to more than one fold")
    if folds["fold"].nunique() != k:
        raise FoldError(f"expected {k} folds, found {folds['fold'].nunique()}")
    if (folds["fold"].value_counts() == 0).any():
        raise FoldError("an empty fold")
    return True


def write_folds(folds, path, id_col="segment_id"):
    """Write the segment_id -> fold membership so a split can be audited."""
    cols = [id_col, "fold"]
    folds[cols].to_csv(path, index=False)
    return path


def split(folds, f, id_col="segment_id"):
    """Return (train_ids, test_ids) for fold f. Disjoint by construction."""
    test = folds.loc[folds["fold"] == f, id_col].to_numpy()
    train = folds.loc[folds["fold"] != f, id_col].to_numpy()
    if np.intersect1d(train, test).size:
        raise FoldError("train and test share a segment")
    return train, test
