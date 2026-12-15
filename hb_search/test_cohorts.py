"""Checks for the shared cohort loader and manifest (issue #1).

Run: python hb_search/test_cohorts.py
Needs no project data file: every test builds a small table in a temp folder.
"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hb_search import cohorts as C  # noqa: E402


def _table():
    return pd.DataFrame({
        "segment_id": ["s1", "s2", "s3", "s4"],
        "ObsCrashes": [2.0, 0.0, np.nan, -1.0],
        "ExpCrashes": [1.5, 0.0, 0.4, 0.2],
        "nm_total": [3.0, np.nan, 1.0, 5.0],
        "AADT": [100.0, np.nan, 250.0, 300.0],
        "SL": [1.0, 2.0, 3.0, 4.0],
        "segment_length_m": [500.0, 0.0, 1000.0, 800.0],
        "lga": ["A", None, "B", "C"],
    })


def test_one_filter_pipeline():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "near_miss_hb_ecf.csv")
        _table().to_csv(p, index=False)
        df, geo = C.load_segment_table(p)
    # NaN crash and negative crash rows are dropped; the other two stay.
    assert list(df["segment_id"]) == ["s1", "s2"], list(df["segment_id"])
    assert len(df["segment_id"].unique()) == 2
    # Missing geometry cell filled with 0; raw scale is preserved (not z-scored).
    assert float(df.loc[df["segment_id"] == "s2", "AADT"].iloc[0]) == 0.0
    assert float(df.loc[df["segment_id"] == "s1", "AADT"].iloc[0]) == 100.0
    # Zero-length segment clipped to 1 m, so log_len is finite.
    assert float(df.loc[df["segment_id"] == "s2", "seg_len_km"].iloc[0]) == 0.001
    assert np.isfinite(df["log_len"]).all()
    assert np.isfinite(df["log_ecf"]).all()
    # Missing HB count filled with 0.
    assert float(df.loc[df["segment_id"] == "s2", "nm_total"].iloc[0]) == 0.0
    assert "AADT" in geo and "SL" in geo
    print("  one shared filter: drops bad crashes, fills cells, keeps raw scale")


def test_named_cohort_uses_same_loader():
    with tempfile.TemporaryDirectory() as td:
        _table().to_csv(os.path.join(td, "near_miss_hb_ecf.csv"), index=False)
        a, ga = C.load_cohort("hb_ecf", root=td)
        b, gb = C.load_segment_table(os.path.join(td, "near_miss_hb_ecf.csv"))
    assert a.equals(b) and ga == gb
    print("  load_cohort('hb_ecf') is the shared segment loader")


def test_manifest_written():
    with tempfile.TemporaryDirectory() as td:
        _table().to_csv(os.path.join(td, "near_miss_hb_ecf.csv"), index=False)
        _table().to_csv(os.path.join(td, "near_miss_hb_ecf_year.csv"), index=False)
        jp, cp = C.write_manifest(out_dir=td, root=td)
        assert os.path.isfile(jp) and os.path.isfile(cp)
        with open(jp, encoding="utf-8") as fh:
            man = json.load(fh)
        audit = pd.read_csv(cp)
    assert man["schema"] == "hb_search.cohorts/1"
    by = {c["cohort"]: c for c in man["cohorts"]}
    assert by["hb_ecf"]["status"] == "present"
    assert by["hb_ecf"]["rows_raw"] == 4 and by["hb_ecf"]["rows_used"] == 2
    assert by["hb_ecf"]["rows_dropped_missing_crash"] == 1
    assert by["hb_ecf"]["rows_dropped_negative_crash"] == 1
    assert by["hb_ecf"]["obs_crashes_total"] == 2
    assert len(by["hb_ecf"]["sha256"]) == 64
    assert by["legacy_ecf"]["status"] == "missing"
    assert man["panel"]["status"] == "missing"
    assert {o["name"] for o in man["offsets"]} == {
        "log_len", "log_expo", "log_len + log(months)"}
    assert "raw scale" in man["scaling"]
    assert {"hb_ecf", "hb_ecf_year", "legacy_ecf"} <= set(audit["cohort"])
    print("  manifest records bytes, sha256, rows, drops, totals and offsets")


def test_duplicate_segment_rows_counted():
    with tempfile.TemporaryDirectory() as td:
        t = _table()
        t.loc[1, "segment_id"] = "s1"       # a second row for segment s1
        t.to_csv(os.path.join(td, "near_miss_hb_ecf.csv"), index=False)
        man, _ = C.build_manifest(td)
    rec = {c["cohort"]: c for c in man["cohorts"]}["hb_ecf"]
    assert rec["rows_used"] == 2
    assert rec["unique_segment_ids"] == 1
    assert rec["duplicate_segment_rows"] == 1
    print("  repeated segment ids are visible in the audit")


if __name__ == "__main__":
    for fn in [test_one_filter_pipeline, test_named_cohort_uses_same_loader,
               test_manifest_written, test_duplicate_segment_rows_counted]:
        print(fn.__name__)
        fn()
    print("PASSED test_cohorts")
