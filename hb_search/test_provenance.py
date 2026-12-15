#!/usr/bin/env python3
"""
Checks for the provenance stamps that every fit and table carries.
===================================================================
Run:  python hb_search/test_provenance.py     (pytest also collects the tests)

The guarantees exercised here are the ones the paper depends on: a fit records
the frame it actually consumed, a derived frame is recorded rather than
mistaken for the whole table, a frame that cannot be a derivation of its stamp
is refused, every per-fit row (K-fold, leave-one-LGA-out, temporal) plus the
artefact receipt is wired to those facts rather than to a bare helper, and a
fit with no stamp is refused instead of being written as NaN provenance.
"""
import os
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import provenance as PV


def _frame(n=6):
    return pd.DataFrame({
        "segment_id": [f"S{i}" for i in range(n)],
        "nm_total": [10, 0, 5, 1, 0, 3][:n],
        "ObsCrashes": [1, 0, 2, 0, 3, 0][:n],
        "AADT": [1000.0 * (i + 1) for i in range(n)],
    })


def _stamped():
    """A frame stamped with a real fingerprint (file identity of this script)."""
    df = _frame()
    fp = PV.stamp(df, PV.fingerprint(__file__, df))
    return df, fp


def _expect_refusal(fn, needle):
    try:
        fn()
    except PV.ProvenanceError as exc:
        assert needle in str(exc), f"unexpected message: {exc}"
    else:
        raise AssertionError(f"expected ProvenanceError mentioning {needle!r}")


# -- driving the real designs with a stubbed model fit ----------------------
def _segment_table(n=120):
    """A modelling table: both count responses, a covariate and an offset."""
    i = np.arange(n)
    return pd.DataFrame({
        "segment_id": [f"S{k}" for k in range(n)],
        "AADT": 1000.0 + 50.0 * (i % 40),
        "log_len": 0.2 + 0.01 * (i % 30),
        "nm_total": (i * 7) % 11,
        "ObsCrashes": (i * 3) % 4,
    })


def _fit_stub(seen):
    """Stand-in for fit_nb_model that records every frame handed to it.

    All parameters are zero, so the mean is exp(offset); the fit reports the
    log-likelihood that validation.self_check() reconstructs from it, which is
    all the plumbing under test needs and keeps MCR out of this suite.
    """
    import validation as V

    class _Scaler:
        """Minimal numpy standardiser (no sklearn needed for this test)."""

        def fit(self, X):
            X = np.asarray(X, float)
            self.mu = X.mean(axis=0)
            sd = X.std(axis=0)
            self.sd = np.where(sd > 0, sd, 1.0)
            return self

        def transform(self, X):
            return (np.asarray(X, float) - self.mu) / self.sd

    def stub_fit(frame, features, y_col, offset_col="log_len", label=""):
        seen.append(frame)
        mu = np.exp(frame[offset_col].to_numpy(float))
        alpha = float(np.log(2.0))                 # softplus(0) = ln 2
        return {"label": label, "features": list(features), "y_col": y_col,
                "params": np.r_[0.0, np.zeros(len(features)), 0.0],
                "scaler": _Scaler().fit(frame[features].to_numpy(float)),
                "coef_table": pd.DataFrame(
                    {"Variable": ["(Intercept)"] + list(features)
                     + ["ln(overdispersion)"]}),
                "ll": float(V._nb2_loglik(frame[y_col].to_numpy(float),
                                         mu, alpha)),
                "n": len(frame),
                "provenance": PV.frame_provenance(frame)}
    return stub_fit


def _run_stubbed(call):
    """Run `call` with the model fit stubbed; return (result, frames fitted)."""
    import validation as V
    seen = []
    real = V.fit_nb_model
    V.fit_nb_model = _fit_stub(seen)
    try:
        return call(), seen
    finally:
        V.fit_nb_model = real


def _assert_per_fit_row(row, fitted, fp):
    """One per-fit row labels the frame that fit actually consumed."""
    assert row["prov_data_file"] == "test_provenance.py"
    assert row["prov_frame_sha256"] == fp["frame_sha256"][:12]
    assert row["prov_frame_sha256_used"] == PV.frame_digest(fitted)[:12]
    assert row["prov_frame_sha256_used"] != row["prov_frame_sha256"]
    assert row["prov_train_rows"] == len(fitted)


# -- the stamp itself -------------------------------------------------------
def test_exact_frame_returns_its_stamp():
    df, fp = _stamped()
    got = PV.frame_provenance(df)
    assert got == fp
    assert "frame_sha256_used" not in got      # nothing was derived
    assert got["n_rows"] == 6 and got["hb_total"] == 19


def test_unstamped_frame_has_no_provenance():
    assert PV.frame_provenance(_frame()) is None


# -- derivations are recorded, never mistaken for the whole table -----------
def test_subset_records_the_digest_it_used():
    df, fp = _stamped()
    sub = df[df["nm_total"] > 0].copy()
    got = PV.frame_provenance(sub)
    assert got["data_sha256"] == fp["data_sha256"]          # same file
    assert got["frame_sha256"] == fp["frame_sha256"]        # file identity kept
    assert got["frame_sha256_used"] == PV.frame_digest(sub)
    assert got["frame_sha256_used"] != fp["frame_sha256"]
    assert got["hb_total"] == fp["hb_total"] == 19          # parent totals kept


def test_truncated_frame_is_visible_not_silent():
    """A fit on fewer rows must not pass for the full table.

    `check_frame` used to refuse this; the receipt now carries the evidence
    instead, so data_provenance.csv shows the fit consumed a different frame.
    """
    df, fp = _stamped()
    cut = df.iloc[:-1].copy()
    got = PV.frame_provenance(cut)
    assert got["frame_sha256_used"] != fp["frame_sha256"]
    assert got["frame_sha256_used"] == PV.frame_digest(cut)
    assert got["frame_sha256"] == fp["frame_sha256"]
    assert "frame_sha256_used" not in fp        # the stamp is not rewritten


def test_engineered_column_is_a_recorded_derivation():
    df, fp = _stamped()
    d = df.copy()
    d["log_len"] = 1.0
    got = PV.frame_provenance(d)
    assert got["frame_sha256_used"] == PV.frame_digest(d) != fp["frame_sha256"]


def test_mutated_covariate_is_a_recorded_derivation():
    df, fp = _stamped()
    d = df.copy()
    d.loc[0, "AADT"] = 99999.0        # response totals unchanged
    got = PV.frame_provenance(d)
    assert got["frame_sha256_used"] == PV.frame_digest(d) != fp["frame_sha256"]
    assert got["hb_total"] == fp["hb_total"]


# -- frames that cannot be derivations are refused --------------------------
def test_frame_with_extra_rows_is_refused():
    df, fp = _stamped()
    grown = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    _expect_refusal(lambda: PV.frame_provenance(grown), "not a subset")


def test_frame_with_more_events_than_stamp_is_refused():
    df, fp = _stamped()
    d = df.copy()
    d.loc[0, "nm_total"] = 10 ** 6          # same rows, impossible event total
    _expect_refusal(lambda: PV.frame_provenance(d), "not a subset")


# -- what tables and receipts get ------------------------------------------
def test_attach_copies_the_short_digests():
    df, fp = _stamped()
    out = PV.attach(pd.DataFrame({"x": [1]}), PV.frame_provenance(df))
    assert out.loc[0, "prov_data_file"] == "test_provenance.py"
    assert out.loc[0, "prov_frame_sha256"] == fp["frame_sha256"][:12]
    assert out.loc[0, "prov_n_rows"] == 6


def test_fit_provenance_cols_carry_the_fold_digest():
    """Per-fold rows label the frame that fold was fitted on."""
    df, fp = _stamped()
    tr = df.iloc[:4].copy()
    cols = PV.fit_provenance_cols({"provenance": PV.frame_provenance(tr), "n": 4})
    assert cols["prov_frame_sha256_used"] == PV.frame_digest(tr)[:12]
    assert cols["prov_frame_sha256_used"] != fp["frame_sha256"][:12]
    assert cols["prov_frame_sha256"] == fp["frame_sha256"][:12]
    assert cols["prov_data_file"] == "test_provenance.py"
    assert cols["prov_train_rows"] == 4


def test_fit_provenance_cols_refuses_an_unstamped_fit():
    """No stamp: refuse, rather than a row whose provenance columns are NaN."""
    _expect_refusal(lambda: PV.fit_provenance_cols({"n": 3, "label": "t-f0"}),
                    "no provenance stamp")
    _expect_refusal(lambda: PV.fit_provenance_cols(None), "no provenance stamp")


def test_a_design_refuses_to_emit_a_fit_without_a_stamp():
    """kfold_oos on an unstamped table stops instead of writing NaN provenance."""
    import validation as V
    df = _segment_table(120)                      # deliberately never stamped
    _expect_refusal(
        lambda: _run_stubbed(
            lambda: V.kfold_oos(df, ["AADT"], "nm_total", k=5, label="t")),
        "no provenance stamp")


def test_record_refuses_a_missing_fingerprint():
    tmp = tempfile.mkdtemp()
    _expect_refusal(lambda: PV.record(tmp, "x.csv", None), "no provenance")


def test_fit_source_rejects_mixed_files():
    df, fp = _stamped()
    a = {"provenance": PV.frame_provenance(df)}
    b = {"provenance": dict(PV.frame_provenance(df), data_sha256="0" * 64)}
    _expect_refusal(lambda: PV.fit_source(a, b, label="t"), "mix data files")


def test_fit_source_keeps_the_digest_used():
    df, fp = _stamped()
    sub = df[df["nm_total"] > 0].copy()
    out = PV.fit_source({"provenance": PV.frame_provenance(sub)},
                        {"provenance": PV.frame_provenance(df)}, label="t")
    assert out["frame_sha256_used"] == PV.frame_digest(sub)
    assert out["data_sha256"] == fp["data_sha256"]


def test_no_unused_verifier_is_left_behind():
    """The module exposes one way to check a frame: frame_provenance()."""
    assert not hasattr(PV, "check_frame")


# -- the wiring: each design's rows and the receipt ------------------------
def test_kfold_rows_carry_their_fold_provenance():
    """Every K-fold row labels its own training frame, one digest per fold."""
    import validation as V
    df = _segment_table(120)
    fp = PV.stamp(df, PV.fingerprint(__file__, df))

    (_, per), seen = _run_stubbed(
        lambda: V.kfold_oos(df, ["AADT"], "nm_total", k=5, label="t"))

    assert len(seen) == len(per) == 5, "expected one fit per fold"
    for row, tr in zip(per.to_dict("records"), seen):
        _assert_per_fit_row(row, tr, fp)


def test_spatial_rows_carry_their_held_out_region_provenance():
    """Each LGA fold's row labels the frame trained on the other regions."""
    import validation as V
    df = _segment_table(240)
    df["lga"] = ["A"] * 120 + ["B"] * 120
    fp = PV.stamp(df, PV.fingerprint(__file__, df))

    (_, per), seen = _run_stubbed(
        lambda: V.spatial_transfer(df, ["AADT"], "nm_total", label="t"))

    assert len(seen) == len(per) == 2, "expected one fit per LGA"
    for row, tr in zip(per.to_dict("records"), seen):
        held = df[df["lga"] == row["region"]]
        assert len(tr) == len(df) - len(held)      # trains on the others
        _assert_per_fit_row(row, tr, fp)


def test_temporal_row_carries_its_fit_provenance():
    """The wiring, not just the helper: a temporal_transfer row is labelled.

    temporal_transfer fits an engineered early/late frame, so its row must
    carry the table stamp, that frame's own digest, the rows fitted, and the
    untruncated fingerprint that provenance.record() needs for the artefact
    receipt.
    """
    import validation as V
    df = _segment_table(12)
    fp = PV.stamp(df, PV.fingerprint(__file__, df))
    months = [f"2025-0{m}" for m in range(1, 7)]
    panel = pd.DataFrame([{"segment_id": s, "ym": m, "hb_count": (i + 1) % 4}
                          for i, s in enumerate(df["segment_id"])
                          for m in months])

    # the offset column stays out of `features`, as in the pipeline
    row, seen = _run_stubbed(
        lambda: V.temporal_transfer(df, panel, ["AADT"], label="t"))

    assert seen, "temporal_transfer never fitted a frame"
    fitted = seen[0]
    _assert_per_fit_row(row, fitted, fp)
    full = row["_provenance"]
    assert isinstance(full, dict), "receipt fingerprint was not carried"
    assert full["frame_sha256_used"] == PV.frame_digest(fitted)   # untruncated


def test_run_holdout_records_the_temporal_receipt():
    """The receipt is written, not merely offered: the row is in the CSV."""
    import finalize as F

    df = _segment_table(240)
    df["lga"] = ["A"] * 120 + ["B"] * 120
    fp = PV.stamp(df, PV.fingerprint(__file__, df))
    months = [f"2025-0{m}" for m in range(1, 7)]
    panel = pd.DataFrame([{"segment_id": s, "ym": m, "hb_count": (i + 7) % 5}
                          for i, s in enumerate(df["segment_id"])
                          for m in months])

    with tempfile.TemporaryDirectory(prefix="prov_holdout_") as out:
        _, seen = _run_stubbed(
            lambda: F.run_holdout(df, panel, ["AADT"], ["AADT"], out))

        fitted = [f for f in seen if "y_early" in f.columns]
        assert len(fitted) == 1, "temporal_transfer did not fit one frame"

        prov_path = os.path.join(out, "data_provenance.csv")
        assert os.path.exists(prov_path), "no data_provenance.csv was written"
        table = pd.read_csv(prov_path)
        assert list(table["artifact"]) == ["transfer_temporal.csv"]
        rec = table.iloc[0]

        # the receipt is about the frame the temporal fit consumed
        assert rec["data_sha256"] == fp["data_sha256"]
        assert rec["frame_sha256"] == fp["frame_sha256"]
        assert rec["frame_sha256_used"] == PV.frame_digest(fitted[0])
        assert int(rec["n_rows"]) == len(fitted[0])

        # and it matches the artefact that was written beside it
        written = pd.read_csv(os.path.join(out, "transfer_temporal.csv"))
        assert "_provenance" not in written.columns
        _assert_per_fit_row(written.iloc[0], fitted[0], fp)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  [ok]   {name}")
        except Exception:
            failed += 1
            print(f"  [FAIL] {name}")
            traceback.print_exc()
    print(f"\n  {len(tests) - failed}/{len(tests)} provenance checks passed")
    sys.exit(1 if failed else 0)
