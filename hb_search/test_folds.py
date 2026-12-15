"""Checks for the deterministic fold builder (issue #2).

Run: python hb_search/test_folds.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hb_search import folds as F  # noqa: E402
from hb_search import provenance as PV  # noqa: E402
from hb_search import validation as V  # noqa: E402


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


# -- leakage-safe K-fold (issue #2) ----------------------------------------
class _Scaler:
    """Minimal numpy standardiser (avoids a sklearn dependency in tests)."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mu) / self.sd


def _leak_frame(n=120, seed=5):
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    df = pd.DataFrame({
        "segment_id": [f"S{k}" for k in range(n)],
        "AADT": 100.0 + (i % 17) + rng.normal(0, 1, n),
        "SL": 1.0 + (i % 5) + rng.normal(0, 1, n),
        "log_len": 0.5 + 0.01 * (i % 9),
        "nm_total": (i * 7) % 11,
        "ObsCrashes": (i * 3) % 4,
    })
    return df


def _stub_fits(seen):
    def stub(frame, features, y_col, offset_col="log_len", label=""):
        seen.append(frame.copy())
        mu = np.exp(frame[offset_col].to_numpy(float))
        alpha = float(np.log(2.0))
        return {
            "label": label, "features": list(features), "y_col": y_col,
            "params": np.r_[0.0, np.zeros(len(features)), 0.0],
            "scaler": _Scaler().fit(frame[features].to_numpy(float)),
            "coef_table": pd.DataFrame({"Variable":
                ["(Intercept)"] + list(features) + ["ln(overdispersion)"]}),
            "ll": float(V._nb2_loglik(frame[y_col].to_numpy(float), mu, alpha)),
            "n": len(frame), "provenance": PV.frame_provenance(frame),
        }
    return stub


def _run_with_stub(call):
    seen = []
    real = V.fit_nb_model
    V.fit_nb_model = _stub_fits(seen)
    try:
        return call(), seen
    finally:
        V.fit_nb_model = real


def test_kfold_split_comes_from_segment_ids():
    df = _leak_frame()
    PV.stamp(df, PV.fingerprint(__file__, df))
    (agg, per), seen = _run_with_stub(
        lambda: V.kfold_oos(df, ["AADT", "SL"], "nm_total", k=5, seed=42,
                            label="t"))
    _, fold_tbl = V.split_table(df, ["AADT", "SL"], "nm_total", k=5, seed=42)
    assert list(per["fold"]) == [0, 1, 2, 3, 4]
    assert len(seen) == len(per) == 5
    for row, fitted in zip(per.to_dict("records"), seen):
        f = row["fold"]
        test_ids = set(fold_tbl.loc[fold_tbl["fold"] == f, "segment_id"])
        assert row["fold_test_ids_sha256"] == V._ids_digest(test_ids)
        assert set(fitted["segment_id"]).isdisjoint(test_ids)
        assert len(fitted) == row["n_train_rows"]
        assert row["n"] == len(test_ids)
    assert int(per["n"].sum()) == len(df), "each segment tested exactly once"
    print("  K-fold split is by segment_id, disjoint, complete and auditable")


def test_selection_runs_on_training_rows_only():
    df = _leak_frame()
    PV.stamp(df, PV.fingerprint(__file__, df))
    calls = []

    def selector(tr, y_col, offset_col):
        calls.append(tr.copy())
        return ["AADT"] if tr["nm_total"].mean() > 3.0 else ["SL"]

    (_, per), seen = _run_with_stub(
        lambda: V.kfold_oos(df, ["AADT", "SL"], "nm_total", k=5, seed=7,
                            label="t", select_fn=selector))
    dfx, fold_tbl = V.split_table(df, ["AADT", "SL"], "nm_total", k=5, seed=7)
    assert len(calls) == len(per) == 5
    for tr, row in zip(calls, per.to_dict("records")):
        f = row["fold"]
        test_ids = set(fold_tbl.loc[fold_tbl["fold"] == f, "segment_id"])
        assert set(tr["segment_id"]).isdisjoint(test_ids), \
            "selector saw held-out rows"
        train_ids = set(fold_tbl.loc[fold_tbl["fold"] != f, "segment_id"])
        assert set(tr["segment_id"]) == train_ids
        expected = ("AADT" if tr["nm_total"].mean() > 3.0 else "SL")
        assert row["selected_features"] == expected
        assert row["n_features"] == 1
    assert all("AADT" in fitted.columns or "SL" in fitted.columns
               for fitted in seen)
    print("  selector runs per fold on training rows only and its pick is used")


def test_scaling_uses_training_moments_only():
    df = _leak_frame()
    tr, te = df.iloc[:96].copy(), df.iloc[96:].copy()
    tr_s, te_s, mu, sd = V.standardize_fold(tr, te, ["AADT"])
    assert abs(float(tr_s["AADT"].mean())) < 1e-12
    assert abs(float(tr_s["AADT"].std(ddof=0)) - 1.0) < 1e-12
    assert float(mu["AADT"]) == float(tr["AADT"].mean())
    assert np.allclose(te_s["AADT"],
                       (te["AADT"] - tr["AADT"].mean()) / tr["AADT"].std(ddof=0))
    te2 = te.copy()
    te2["AADT"] = te2["AADT"] * 1e6 + 12345.0
    _, _, mu2, sd2 = V.standardize_fold(tr, te2, ["AADT"])
    assert np.allclose(mu.values, mu2.values) and np.allclose(sd.values, sd2.values), \
        "test rows changed the training moments"

    PV.stamp(df, PV.fingerprint(__file__, df))
    (_, _), seen = _run_with_stub(
        lambda: V.kfold_oos(df, ["AADT"], "nm_total", k=5, seed=42, label="t"))
    for fitted in seen:
        assert abs(float(fitted["AADT"].mean())) < 1e-9
        assert abs(float(fitted["AADT"].std(ddof=0)) - 1.0) < 1e-9
    print("  scaling uses train-fold moments only; fitted folds are standardised")


def test_kfold_needs_unique_segment_id():
    df = _leak_frame()
    try:
        V.kfold_oos(df.drop(columns=["segment_id"]), ["AADT"], "nm_total")
    except F.FoldError as exc:
        assert "segment_id" in str(exc)
    else:
        raise AssertionError("framed without segment_id accepted")
    df2 = _leak_frame()
    df2.loc[1, "segment_id"] = df2.loc[0, "segment_id"]
    try:
        V.kfold_oos(df2, ["AADT"], "nm_total")
    except F.FoldError:
        print("  K-fold refuses a frame without unique segment_id")
        return
    raise AssertionError("duplicate segment_id accepted")


if __name__ == "__main__":
    for fn in [test_partition, test_reproducible, test_lga, test_duplicate_rejected,
               test_kfold_split_comes_from_segment_ids,
               test_selection_runs_on_training_rows_only,
               test_scaling_uses_training_moments_only,
               test_kfold_needs_unique_segment_id]:
        print(fn.__name__)
        fn()
    print("PASSED test_folds")
