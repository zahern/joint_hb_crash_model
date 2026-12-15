#!/usr/bin/env python3
"""Named analysis cohorts, one loader and the data manifest (issue #1).

Before this module four scripts each cleaned the modelling table their own
way (`hb_vs_crash_prediction_search.load_data`, `nearmiss_crash_analysis.load_data`,
`nearmiss_hb_analysis.load_data`, and the frames `validation.py` received).
This module is the single definition of:

  * the candidate geometry/traffic columns (`GEO`),
  * the row filter and fill rule (`clean_segment_table`),
  * the exposure offsets the models use (`OFFSETS`),
  * one loader per named cohort (`COHORTS` + `load_cohort`), and
  * a manifest of bytes, SHA-256, rows and totals (`write_manifest`).

Features are returned on their RAW scale. Standardising them is the job of
each fit (`fit_nb_model`) and, for held-out designs, of each training fold
(`hb_search/validation.standardize_fold`); a cohort loader never scales
across all rows.

Run:
  python hb_search/cohorts.py          # print the cohort audit
  python hb_search/cohorts.py --write  # write data_manifest.json + cohort_audit.csv
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# The candidate geometry/traffic columns, in the order used by the models.
GEO = [
    "AADT", "SL", "NL", "SKD_SP", "CU_MOD", "CU_SHA", "CU_VSHA",
    "DEL_P", "IC", "IP", "MEDPM", "MEDSFBar", "PA_COM1",
    "PSPS1T24", "PSPSNIL", "PSDSG24", "PSDS1T24", "PSDSNIL",
    "IV_VL", "IV_L", "IV_M", "IV_100",
    "RSPSDL5", "RSDSDL1", "RSDSDG10", "RSDSO",
    "RSPSDL1", "RSDSDL5", "RSPSDL10", "RSDSDL10", "RSPSDG10",
]

# Count columns filled with 0 when a cell is missing, if the cohort has them.
RESPONSE_COLS = ("ObsCrashes", "nm_total", "nm_braking",
                 "hb_candidate", "hb_critical", "hb_extreme")

COHORTS = {
    "hb_ecf": {
        "file": "near_miss_hb_ecf.csv",
        "description": "segment-level modelling table built by run_hb.pbs "
                       "(one-month HB counts, 10,780 segments)",
        "source": "hb_search/aggregate_hb_year.py / run_hb.pbs",
    },
    "hb_ecf_year": {
        "file": "near_miss_hb_ecf_year.csv",
        "description": "year-aggregated segment table used by the paper's fits "
                       "(10,780 segments)",
        "source": "hb_search/aggregate_hb_year.py",
    },
    "legacy_ecf": {
        "file": "near_miss_ecf.csv",
        "description": "legacy located sample: 10,302 sub-segments with "
                       "centroids; segment_id repeats across sub-segments",
        "source": "legacy export kept two folders up in demand_/",
    },
}

PANEL = {
    "panel_year": {
        "file": "near_miss_hb_panel_year.csv",
        "description": "segment x year-month hard-braking panel "
                       "(sparse; absent segment-months are zeros)",
        "source": "hb_search/aggregate_hb_year.py",
    },
}

FILTERS = [
    "drop rows where ObsCrashes is missing",
    "drop rows where ObsCrashes < 0",
    "missing geometry cells are filled with 0.0",
    "missing response cells are filled with 0.0",
    "seg_len_km = clip(segment_length_m / 1000, 0.001, None)",
    "log_len = log(seg_len_km)",
    "log_ecf = log(max(ExpCrashes, 1e-6)) when ExpCrashes is present",
]

SCALING = ("none at load time: features are returned on their raw scale. "
           "Fits standardise on the rows they are given (fit_nb_model); the "
           "K-fold design standardises inside each training fold only.")

OFFSETS = [
    {
        "name": "log_len",
        "definition": "log(clip(segment_length_m / 1000, 0.001, None))",
        "used_by": "hb_search/validation.py (K-fold, LGA transfer, temporal "
                   "base) and hb_vs_crash_prediction_search.py",
    },
    {
        "name": "log_expo",
        "definition": "log_len + log(AADT) + log(obs_years); obs_years = "
                      "distinct panel months / 12, clipped at 1/12",
        "used_by": "exposure.add_exposure_offsets (imported by "
                   "joint_mask_refit.py)",
    },
    {
        "name": "log_len + log(months)",
        "definition": "log_len + log(number of months in the train or test "
                      "window)",
        "used_by": "hb_search/validation.py::temporal_transfer",
    },
]

AUDIT_COLS = [
    "cohort", "kind", "file", "status", "bytes", "sha256", "rows_raw",
    "rows_used", "rows_dropped_missing_crash", "rows_dropped_negative_crash",
    "columns_raw", "columns_used", "n_geo_features", "has_centroids",
    "missing_lga_rows", "unique_segment_ids", "duplicate_segment_rows",
    "zero_hb_rows", "obs_crashes_total", "nm_total",
]


def _py(v):
    """Convert numpy scalars to plain Python values for JSON."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def clean_segment_table(df):
    """Apply the one shared cleaning rule to a segment-level table.

    Returns (clean_frame, geo_columns, info). The geometry list is taken from
    the raw frame (present and with spread > 1e-10) before any row is dropped,
    which is how the old `load_data` functions chose it.
    """
    if "ObsCrashes" not in df.columns:
        raise KeyError("segment cohort has no ObsCrashes column")
    n_raw = int(len(df))
    geo = [c for c in GEO if c in df.columns
           and float(pd.to_numeric(df[c], errors="coerce").std()) > 1e-10]

    obs = pd.to_numeric(df["ObsCrashes"], errors="coerce")
    missing_crash = obs.isna()
    negative_crash = (~missing_crash) & (obs < 0)
    keep = ~(missing_crash | negative_crash)
    out = df.loc[keep].copy()

    for c in geo:
        v = pd.to_numeric(out[c], errors="coerce")
        if v.isna().any():
            out[c] = v.fillna(0.0)
    for c in RESPONSE_COLS:
        if c in out.columns:
            v = pd.to_numeric(out[c], errors="coerce")
            if v.isna().any():
                out[c] = v.fillna(0.0)

    if "segment_length_m" in out.columns:
        length = pd.to_numeric(out["segment_length_m"], errors="coerce").fillna(0.0)
    else:
        length = pd.Series(0.0, index=out.index)
    out["seg_len_km"] = (length / 1000.0).clip(lower=0.001)
    out["log_len"] = np.log(out["seg_len_km"])
    if "ExpCrashes" in out.columns:
        ecf = pd.to_numeric(out["ExpCrashes"], errors="coerce").fillna(0.0)
        out["log_ecf"] = np.log(np.maximum(ecf, 1e-6))

    info = {
        "rows_raw": n_raw,
        "rows_used": int(len(out)),
        "rows_dropped_missing_crash": int(missing_crash.sum()),
        "rows_dropped_negative_crash": int(negative_crash.sum()),
    }
    return out, geo, info


def load_segment_table(path):
    """Read one segment-level CSV and apply the shared cleaning rule."""
    df = pd.read_csv(path, low_memory=False)
    out, geo, _ = clean_segment_table(df)
    return out, geo


def load_cohort(name, path=None, root=ROOT):
    """Load a named cohort (see COHORTS). Returns (frame, geo_columns)."""
    if name not in COHORTS:
        raise KeyError(f"unknown cohort {name!r}; known: {sorted(COHORTS)}")
    meta = COHORTS[name]
    return load_segment_table(path or os.path.join(root, meta["file"]))


def load_panel(name="panel_year", path=None, root=ROOT):
    """Load the named segment x month panel."""
    if name not in PANEL:
        raise KeyError(f"unknown panel {name!r}; known: {sorted(PANEL)}")
    meta = PANEL[name]
    p = path or os.path.join(root, meta["file"])
    return pd.read_csv(p, dtype={"segment_id": str})


def _cohort_record(name, meta, root):
    path = os.path.join(root, meta["file"])
    rec = {"cohort": name, "kind": "segment", "file": meta["file"],
           "description": meta["description"], "source": meta["source"]}
    if not os.path.isfile(path):
        rec.update(status="missing", exists=False)
        return rec
    raw = pd.read_csv(path, low_memory=False)
    out, geo, info = clean_segment_table(raw)
    has_hb = "nm_total" in out.columns
    has_lga = "lga" in out.columns
    rec.update({
        "status": "present",
        "exists": True,
        "bytes": int(os.path.getsize(path)),
        "sha256": _sha256(path),
        "rows_raw": info["rows_raw"],
        "rows_used": info["rows_used"],
        "rows_dropped_missing_crash": info["rows_dropped_missing_crash"],
        "rows_dropped_negative_crash": info["rows_dropped_negative_crash"],
        "columns_raw": int(raw.shape[1]),
        "columns_used": int(out.shape[1]),
        "geo_features": list(geo),
        "n_geo_features": len(geo),
        "has_centroids": bool("centroid_lat" in out.columns
                              and "centroid_lon" in out.columns),
        "missing_lga_rows": int((out["lga"].isna()
                                 | (out["lga"].astype(str) == "")).sum())
        if has_lga else None,
        "unique_segment_ids": int(out["segment_id"].nunique())
        if "segment_id" in out.columns else None,
        "duplicate_segment_rows": int(out["segment_id"].duplicated().sum())
        if "segment_id" in out.columns else None,
        "zero_hb_rows": int((pd.to_numeric(out["nm_total"], errors="coerce")
                             <= 0).sum()) if has_hb else None,
        "obs_crashes_total": _py(pd.to_numeric(out["ObsCrashes"],
                                               errors="coerce").sum()),
        "nm_total": _py(pd.to_numeric(out["nm_total"], errors="coerce").sum())
        if has_hb else None,
    })
    return rec


def _panel_record(root):
    meta = PANEL["panel_year"]
    path = os.path.join(root, meta["file"])
    rec = {"cohort": "panel_year", "kind": "panel", "file": meta["file"],
           "description": meta["description"], "source": meta["source"]}
    if not os.path.isfile(path):
        rec.update(status="missing", exists=False)
        return rec
    p = pd.read_csv(path, dtype={"segment_id": str})
    count_col = "hb_count" if "hb_count" in p.columns else None
    rec.update({
        "status": "present",
        "exists": True,
        "bytes": int(os.path.getsize(path)),
        "sha256": _sha256(path),
        "rows_raw": int(len(p)),
        "rows_used": int(len(p)),
        "columns_raw": int(p.shape[1]),
        "columns_used": int(p.shape[1]),
        "unique_segment_ids": int(p["segment_id"].nunique())
        if "segment_id" in p.columns else None,
        "panel_months": int(p["ym"].nunique()) if "ym" in p.columns else None,
        "panel_first_ym": str(p["ym"].min()) if "ym" in p.columns else None,
        "panel_last_ym": str(p["ym"].max()) if "ym" in p.columns else None,
        "hb_total": _py(pd.to_numeric(p[count_col], errors="coerce").sum())
        if count_col else None,
    })
    return rec


def build_manifest(root=ROOT):
    """Audit every named cohort and return (manifest_dict, audit_frame)."""
    cohorts = [_cohort_record(name, meta, root) for name, meta in COHORTS.items()]
    manifest = {
        "schema": "hb_search.cohorts/1",
        "generated_by": "python hb_search/cohorts.py --write",
        "filters": list(FILTERS),
        "scaling": SCALING,
        "offsets": [dict(o) for o in OFFSETS],
        "cohorts": cohorts,
        "panel": _panel_record(root),
    }
    rows = []
    for c in cohorts:
        row = {k: (json.dumps(v) if isinstance(v, list) else v)
               for k, v in c.items()}
        rows.append(row)
    audit = pd.DataFrame(rows).reindex(columns=AUDIT_COLS)
    return manifest, audit


def write_manifest(out_dir=None, root=ROOT):
    """Write data_manifest.json and cohort_audit.csv. Returns their paths."""
    out_dir = out_dir or root
    os.makedirs(out_dir, exist_ok=True)
    manifest, audit = build_manifest(root)
    jpath = os.path.join(out_dir, "data_manifest.json")
    cpath = os.path.join(out_dir, "cohort_audit.csv")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    audit.to_csv(cpath, index=False)
    return jpath, cpath


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cohorts, loader and manifest (issue #1)")
    ap.add_argument("--root", default=ROOT, help="folder holding the cohort CSVs")
    ap.add_argument("--out-dir", default=None,
                    help="where to write the manifest (default: --root)")
    ap.add_argument("--write", action="store_true",
                    help="write data_manifest.json and cohort_audit.csv")
    args = ap.parse_args(argv)
    if args.write:
        jp, cp = write_manifest(args.out_dir, args.root)
        print(f"wrote {jp}")
        print(f"wrote {cp}")
    manifest, audit = build_manifest(args.root)
    for c in manifest["cohorts"]:
        if c["status"] == "present":
            print(f"  {c['cohort']:<12s} {c['file']:<28s} rows={c['rows_used']:,} "
                  f"geo={c['n_geo_features']} crashes={c['obs_crashes_total']} "
                  f"hb={c['nm_total']} sha256={(c['sha256'] or '')[:12]}")
        else:
            print(f"  {c['cohort']:<12s} {c['file']:<28s} MISSING")
    p = manifest["panel"]
    if p["status"] == "present":
        print(f"  {'panel_year':<12s} {p['file']:<28s} rows={p['rows_used']:,} "
              f"segments={p['unique_segment_ids']} months={p['panel_months']}")
    else:
        print(f"  {'panel_year':<12s} {p['file']:<28s} MISSING")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
