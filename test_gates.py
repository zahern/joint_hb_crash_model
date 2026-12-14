"""Tests for the write-time gates (issues #7 and #8).

Run: python test_gates.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copula_numerics as cn  # noqa: E402
import trb_empirical_bayes as eb  # noqa: E402


def test_copula_gate_passes_clean_rows():
    rows = [{"model": "Frank", "nclip": 0, "nclip_indep": 0, "valid": True},
            {"model": "Gaussian", "nclip": 0, "nclip_indep": 0, "valid": True}]
    assert cn.gate_or_exit(rows, "unit") is True
    print("  clean fits pass the copula gate")


def test_gate_names_the_column():
    rows = [{"copula": "frank", "nclip": 4, "nclip_indep": 0, "valid": False}]
    try:
        cn.gate_or_exit(rows, "copula_comparison", name_key="copula")
    except SystemExit as exc:
        assert "issue #8" in str(exc), exc
        print("  gate reports the right row name")
        return
    raise AssertionError("gate let a floored fit through")


def test_zero_dispersion_drops_eb_ref():
    assert eb.ref_prior_ok(0.42)
    assert not eb.ref_prior_ok(0.0)
    assert not eb.ref_prior_ok(-1.0)
    assert not eb.ref_prior_ok(float("nan"))
    print("  zero or negative reference dispersion marks EB_ref unusable")


def test_zero_dispersion_drop_keeps_posterior_csv():
    import tempfile

    df = pd.DataFrame({"segment_id": ["a", "b", "c"],
                       "ObsCrashes": [0, 2, 1],
                       "ExpCrashes": [1.0, 2.0, 1.5],
                       "EB_hb": [0.4, 1.2, 0.9]})
    ok = df["ExpCrashes"] > 0
    lam = df.loc[ok, "ExpCrashes"].values
    y = df.loc[ok, "ObsCrashes"].values

    post, ref_ok = eb.attach_eb_ref(df, ok, lam, y, 0.0)
    assert ref_ok is False
    assert "EB_ref" not in post.columns
    assert "EB_ref" not in df.columns, "the input frame must not be changed"
    assert "EB(f=ref)" not in eb.cv_estimators(ref_ok)
    assert "Reference(ExpCrashes)" in eb.cv_estimators(ref_ok)

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "eb_posterior.csv")
        post.to_csv(path, index=False)
        assert os.path.isfile(path), "eb_posterior.csv was not written"
        back = pd.read_csv(path)
    assert len(back) == 3
    assert "EB_ref" not in back.columns
    assert "EB_hb" in back.columns and "ObsCrashes" in back.columns
    print("  zero dispersion drops EB_ref and its CV row, posterior still written")

    post2, ref_ok2 = eb.attach_eb_ref(df, ok, lam, y, 0.5)
    assert ref_ok2 is True
    assert "EB_ref" in post2.columns and post2["EB_ref"].notna().all()
    assert "EB(f=ref)" in eb.cv_estimators(ref_ok2)
    print("  a positive dispersion keeps EB_ref and its CV row")


def test_copula_gate_stops_floored_fit():
    rows = [{"model": "Frank", "nclip": 0, "nclip_indep": 0, "valid": True},
            {"model": "Frank (RP margins)", "nclip": 6632, "nclip_indep": 0,
             "valid": False}]
    try:
        cn.gate_or_exit(rows, "copula_rp_all")
    except SystemExit as exc:
        assert "issue #8" in str(exc), exc
        print("  a floored fit stops the run before the table is written")
        return
    raise AssertionError("gate let a floored fit through")


def test_flag_from_counts():
    assert cn.fit_is_valid(0, 0)
    assert not cn.fit_is_valid(1, 0)
    assert not cn.fit_is_valid(0, 1)
    print("  valid flag follows both floor counts")


def test_truthful_mode_labels_pass():
    lam = np.array([1.0, 2.0, 3.0])
    w = np.array([0.5, 0.5, 0.5])
    y = np.array([0.0, 5.0, 1.0])
    preds = {"SPF": lambda yy: lam,
             "EB": lambda yy: eb.retrospective_eb(lam, w, yy)}
    mode = {"SPF": "prospective", "EB": "retrospective"}
    assert eb.check_labelled_modes(preds, y, mode) is True
    print("  truthful prospective/retrospective labels pass")


def test_mislabelled_row_stops_run():
    lam = np.array([1.0, 2.0, 3.0])
    w = np.array([0.5, 0.5, 0.5])
    y = np.array([0.0, 5.0, 1.0])
    preds = {"SPF": lambda yy: lam,
             "EB": lambda yy: eb.retrospective_eb(lam, w, yy)}
    for bad_mode in ({"SPF": "prospective", "EB": "prospective"},
                     {"SPF": "retrospective", "EB": "retrospective"}):
        try:
            eb.check_labelled_modes(preds, y, bad_mode)
        except eb.LeakageError as exc:
            assert "issue #7" in str(exc), exc
        else:
            raise AssertionError(f"mislabel accepted: {bad_mode}")
    print("  a wrong mode label stops the run before eb_crossval.csv")


if __name__ == "__main__":
    for fn in [test_copula_gate_passes_clean_rows, test_gate_names_the_column,
               test_copula_gate_stops_floored_fit, test_flag_from_counts,
               test_zero_dispersion_drops_eb_ref,
               test_zero_dispersion_drop_keeps_posterior_csv,
               test_truthful_mode_labels_pass,
               test_mislabelled_row_stops_run]:
        print(fn.__name__)
        fn()
    print("PASSED test_gates")
