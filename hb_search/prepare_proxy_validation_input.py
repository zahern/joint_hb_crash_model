#!/usr/bin/env python3
"""Build the prepared segment input for the held-out HB proxy validation.

The canonical full-year segment table stores HB counts as zero for 4,156
segments. The data bundle shows two distinct groups:

  * 3,633 segments have no `lga` label and no matched telematics events:
    these have missing telematics coverage, not observed zeros;
  * 523 segments have an `lga` label and zero HB counts: these are observed
    zeros;
  * 6,624 segments have at least one matched HB event.

This script keeps all 10,780 rows but marks coverage explicitly. Rate
predictors are set to missing where coverage is missing, so the validation
complete-case filter excludes only those rows. Raw rates and `log1p(rate)`
columns are both written; the log columns are the stable model inputs because
a few very short segments have extreme events-per-km values.

Geometry columns missing values are filled with 0.0, matching
`hb_search.cohorts.clean_segment_table`. Crash exposure is segment length in
km and HB rates are counts per km.

Usage:
  python hb_search/prepare_proxy_validation_input.py \
      --input near_miss_hb_ecf_year.csv --out prepared_segments.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Fixed crash-specification geometry/traffic columns (paper DE spec).
GEOMETRY = ["AADT", "SL", "IP", "MEDSFBar", "PSDS1T24", "PSDSNIL",
            "IV_VL", "RSDSDG10", "RSDSO", "RSDSDL5"]

HB_COUNT_COLUMNS = {
    "hb": "HB_Total",
    "candidate": "hb_candidate",
    "critical": "hb_critical",
    "extreme": "hb_extreme",
}


def prepare(df, geometry=GEOMETRY):
    """Return (prepared_frame, summary_dict)."""
    need = ["segment_id", "ObsCrashes", "seg_len_km", "lga"] + list(geometry)
    need += list(HB_COUNT_COLUMNS.values())
    missing = sorted(set(need) - set(df.columns))
    if missing:
        raise ValueError(f"missing input columns: {missing}")

    out = pd.DataFrame(index=df.index)
    out["segment_id"] = df["segment_id"].astype(str).str.strip()
    out["ObsCrashes"] = pd.to_numeric(df["ObsCrashes"], errors="coerce")
    exposure = pd.to_numeric(df["seg_len_km"], errors="coerce").clip(lower=0.001)
    out["crash_exposure"] = exposure

    lga = df["lga"]
    missing_lga = lga.isna() | (lga.astype(str).str.strip() == "")
    counts = {}
    for key, col in HB_COUNT_COLUMNS.items():
        counts[key] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    has_events = np.column_stack([counts[k].to_numpy() > 0
                                  for k in HB_COUNT_COLUMNS]).any(axis=1)
    # Covered if the segment has an LGA label or any matched telematics event.
    coverage = (~missing_lga.to_numpy()) | has_events
    out["telematics_coverage"] = coverage.astype(int)

    for col in geometry:
        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    for key in ("hb", "candidate", "critical", "extreme"):
        rate = counts[key] / exposure
        rate = rate.where(coverage, np.nan)
        out[f"{key}_per_km"] = rate
        out[f"log1p_{key}_per_km"] = np.log1p(rate)

    out["hb_rate_missing"] = 1 - out["telematics_coverage"]
    out["hb_zero_observed"] = (
        (out["telematics_coverage"] == 1)
        & (counts["hb"].to_numpy() == 0)).astype(int)

    summary = {
        "rows": int(len(out)),
        "covered_rows": int(coverage.sum()),
        "missing_coverage_rows": int((~coverage).sum()),
        "observed_zero_hb_rows": int(out["hb_zero_observed"].sum()),
        "positive_hb_rows": int((counts["hb"].to_numpy() > 0).sum()),
        "rate_definition": "counts per km; log1p rates provided for modelling",
        "geometry": list(geometry),
    }
    return out, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="near_miss_hb_ecf_year.csv")
    ap.add_argument("--out", default="prepared_segments.csv")
    ap.add_argument("--geometry", default=",".join(GEOMETRY))
    args = ap.parse_args(argv)
    geometry = [s.strip() for s in args.geometry.split(",") if s.strip()]
    src = Path(args.input)
    dst = Path(args.out)
    df = pd.read_csv(src, low_memory=False)
    out, summary = prepare(df, geometry)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    summary["input"] = str(src)
    summary["intercept_only_rows_kept_for_audit"] = True
    print(json.dumps(summary, indent=2))
    print(f"wrote {dst} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
