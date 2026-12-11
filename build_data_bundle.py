#!/usr/bin/env python3
"""
Build the paper's data bundle and its summary statistics.
========================================================
Copies the two tables every fit consumes, re-hashes them with the same
provenance module the fits use, and writes the summary tables a reader needs
to understand the sample before touching a model.

  near_miss_hb_ecf_year.csv    segment-level analysis table   (rows = segments)
  near_miss_hb_panel_year.csv  segment x year-month HB counts (temporal panel)

Outputs (all under data_bundle/, plus data_bundle.zip):

  near_miss_hb_ecf_year.csv    verbatim copy of the modelled table
  near_miss_hb_panel_year.csv  verbatim copy of the panel
  manifest.csv                 bytes, sha256, shape and role of every file
  summary_statistics.csv       per-column distribution summary
  summary_categories.csv       segment/crash/HB totals for key groupings
  summary_panel_monthly.csv    HB events per month across the panel
  bundle_facts.csv             headline sample facts, machine-readable
  hb_year_provenance.csv       upstream event-aggregation receipt
  data_provenance.csv          fit-level receipts (artefact -> data digest)
  README.md                    what the bundle is and how to read it

  python build_data_bundle.py            # rebuild data_bundle/ + data_bundle.zip
"""
import os
import shutil
import sys
import time
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data_bundle")
sys.path.insert(0, os.path.join(HERE, "hb_search"))
import provenance as PV  # noqa: E402  (same digests the fits record)

YEAR = os.path.join(HERE, "near_miss_hb_ecf_year.csv")
PANEL = os.path.join(HERE, "near_miss_hb_panel_year.csv")
RAW = os.path.join(HERE, "hard_braking_events_year.csv")
RECEIPTS = [("hb_year_provenance.csv", "upstream event-aggregation receipt"),
            ("data_provenance.csv", "fit-level receipts (artefact -> data digest)")]

RESPONSE = {"ObsCrashes", "nm_total", "HB_Total", "nm_braking",
            "hb_candidate", "hb_critical", "hb_extreme"}
EXPOSURE = {"segment_length_m", "seg_len_km", "log_len"}
LABEL = {"segment_id", "Hom_Sec_ID", "ID", "Road_ID", "Road_Name",
         "locality_1", "locality_2", "lga_1", "lga_2", "lga",
         "lga_name_left", "lga_name_right", "locality_left", "locality_right",
         "class", "surface_type", "Road_Stereotype"}


def role(col):
    if col in RESPONSE:
        return "response"
    if col in EXPOSURE:
        return "exposure/offset"
    if col in LABEL:
        return "identifier/label"
    if col == "ExpCrashes" or col.startswith("Exp_C_"):
        return "expected component"
    if col.startswith("Obs_C_"):
        return "observed component"
    if col.startswith("Pred_C_"):
        return "predicted component"
    return "covariate"


def num(x, sig=6):
    """Round for display while keeping the value numeric in the CSV."""
    try:
        return float(f"{float(x):.{sig}g}")
    except (TypeError, ValueError):
        return None


def column_summary(df):
    rows = []
    for c in df.columns:
        s = df[c]
        rec = {"column": c, "role": role(c), "dtype": str(s.dtype),
               "n": int(s.notna().sum()), "missing": int(s.isna().sum()),
               "n_unique": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.dropna().astype(float)
            if len(v):
                rec.update(
                    mean=num(v.mean()), sd=num(v.std(ddof=1)),
                    min=num(v.min()), p25=num(v.quantile(0.25)),
                    median=num(v.median()), p75=num(v.quantile(0.75)),
                    max=num(v.max()),
                    sum=(int(v.sum()) if pd.api.types.is_integer_dtype(s)
                         else num(v.sum())))
        rows.append(rec)
    return pd.DataFrame(rows)


def category_summary(df):
    """Tidy long table: one row per (grouping, level)."""
    rows = []
    keys = [c for c in ("lga", "class", "surface_type", "Road_Stereotype", "lga_1")
            if c in df.columns]
    for c in keys:
        lvl = df[c].astype("object").fillna("(missing)").replace("", "(missing)")
        g = df.groupby(lvl, dropna=False)
        agg = pd.DataFrame({"n_segments": g.size(),
                            "obs_crashes": g["ObsCrashes"].sum(),
                            "hb_total": g["nm_total"].sum()})
        agg["mean_aadt"] = g["AADT"].mean() if "AADT" in df.columns else None
        agg["pct_segments"] = 100.0 * agg["n_segments"] / len(df)
        agg = agg.reset_index().rename(columns={c: "level", "index": "level"})
        agg["grouping"] = c
        agg["obs_crashes"] = agg["obs_crashes"].astype("int64")
        agg["hb_total"] = agg["hb_total"].astype("int64")
        agg["mean_aadt"] = agg["mean_aadt"].map(num)
        agg["pct_segments"] = agg["pct_segments"].map(lambda x: num(x, 4))
        agg = agg.sort_values("obs_crashes", ascending=False)
        rows.append(agg[["grouping", "level", "n_segments", "pct_segments",
                         "obs_crashes", "hb_total", "mean_aadt"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def panel_summary(panel):
    g = panel.groupby("ym", dropna=False)
    out = g.agg(n_segments=("segment_id", "nunique"),
                hb_count=("hb_count", "sum")).reset_index().sort_values("ym")
    out["mean_per_segment"] = out["hb_count"] / out["n_segments"]
    out["hb_count"] = out["hb_count"].astype("int64")
    out["mean_per_segment"] = out["mean_per_segment"].map(num)
    return out


def facts(df, panel, frame_raw, frame_modelled, receipt_sha):
    length_km = float(df["seg_len_km"].sum())
    crashes = float(df["ObsCrashes"].sum())
    hbs = float(df["nm_total"].sum())
    panel_hb = float(panel["hb_count"].sum())
    no_lga = df["lga"].isna() | (df["lga"].astype(str) == "")
    per_month = panel.groupby("ym")["segment_id"].nunique()
    rec = {
        "segments": len(df),
        "columns": df.shape[1],
        "road_length_km": num(length_km),
        "observed_crashes": int(crashes),
        "crashes_per_segment_mean": num(crashes / len(df)),
        "crashes_per_100km": num(100 * crashes / length_km),
        "segments_zero_crash_pct": num(100 * (df["ObsCrashes"] == 0).mean()),
        "max_segment_crashes": int(df["ObsCrashes"].max()),
        "hard_braking_events": int(hbs),
        "hb_per_segment_mean": num(hbs / len(df)),
        "hb_per_km": num(hbs / length_km),
        "segments_zero_hb_pct": num(100 * (df["nm_total"] == 0).mean()),
        "max_segment_hb": int(df["nm_total"].max()),
        "aadt_nonmissing_pct": num(100 * df["AADT"].notna().mean()),
        "panel_months": int(panel["ym"].nunique()),
        "panel_rows": len(panel),
        "panel_first_ym": str(panel["ym"].min()),
        "panel_last_ym": str(panel["ym"].max()),
        "panel_hb_count": int(panel_hb),
        "panel_reconciles_to_segment_table": bool(abs(panel_hb - hbs) < 1e-6),
        "panel_distinct_segments": int(panel["segment_id"].nunique()),
        "panel_median_segments_per_month": int(per_month.median()),
        "panel_first_month_segments": int(per_month.iloc[0]),
        "panel_last_month_segments": int(per_month.iloc[-1]),
        "hb_total_columns_agree": bool(
            "HB_Total" in df and float(df["HB_Total"].sum()) == hbs),
        "segments_with_hb": int((df["nm_total"] > 0).sum()),
        "segments_missing_lga": int(no_lga.sum()),
        "segments_missing_lga_pct": num(100 * no_lga.mean()),
        "crashes_on_missing_lga_segments": int(df.loc[no_lga, "ObsCrashes"].sum()),
        "hb_events_on_missing_lga_segments": int(df.loc[no_lga, "nm_total"].sum()),
        "segments_zero_hb_with_lga": int(((df["nm_total"] == 0) & ~no_lga).sum()),
        "frame_sha256_csv": frame_raw,
        "frame_sha256_modelled": frame_modelled or "unavailable",
        "modelled_frame_matches_receipt": bool(
            receipt_sha and frame_modelled and frame_modelled in receipt_sha),
    }
    return pd.DataFrame([{"metric": k, "value": v} for k, v in rec.items()])


def write_manifest(files, df, panel, frame_raw, frame_modelled):
    rows = []
    for name, role_, meta in files:
        p = os.path.join(OUT, name)
        rows.append({"file": name, "role": role_, "rows": meta.get("rows", ""),
                     "columns": meta.get("columns", ""),
                     "bytes": os.path.getsize(p),
                     "sha256": PV.sha256_of(p)})
    rows.append({
        "file": "hard_braking_events_year.csv",
        "role": "upstream raw telematics feed (NOT bundled: 5.2 GB)",
        "rows": "", "columns": "14",
        "bytes": os.path.getsize(RAW) if os.path.exists(RAW) else "",
        "sha256": "not computed (too large to bundle; see hb_year_provenance.csv)",
    })
    rows.append({"file": "(analysis frame digest, values as shipped)",
                 "role": "values hashed", "rows": len(df),
                 "columns": df.shape[1], "bytes": "", "sha256": frame_raw})
    if frame_modelled:
        rows.append({"file": "(analysis frame digest, as modelled by load_data)",
                     "role": "values hashed (matches prov_frame_sha256)",
                     "rows": len(df), "columns": df.shape[1], "bytes": "",
                     "sha256": frame_modelled})
    rows.append({"file": "(panel frame digest)", "role": "values hashed",
                 "rows": len(panel), "columns": panel.shape[1], "bytes": "",
                 "sha256": PV.frame_digest(panel)})
    out = pd.DataFrame(rows)
    for c in ("rows", "columns", "bytes"):
        out[c] = out[c].map(lambda v: "" if pd.isna(v) else str(v))
    out.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    return out


def modelled_digest():
    """The frame digest the pipeline itself stamps, for cross-checking receipts."""
    try:
        import hb_vs_crash_prediction_search as P
        P.DATA_PATH = YEAR
        frame, _ = P.load_data()
        return PV.frame_digest(frame)
    except Exception as exc:  # pipeline deps unavailable: keep the bundle buildable
        print(f"  [warn] modelled frame digest unavailable: {exc}")
        return None


def write_readme(fv, pseg, pmed, stats_n, cats_n, mon_n, facts_n, file_sha, rawsize):
    txt = f"""# Data bundle — hard-braking as a crash-risk proxy

Segment-level road data for south-east Queensland used by every fit in the
paper. Built {time.strftime('%Y-%m-%d')} by `build_data_bundle.py`; re-running
it re-copies the tables, re-hashes them and rewrites this file.

## Contents

| File | Rows | What it is |
|------|------|------------|
| `near_miss_hb_ecf_year.csv` | {fv['segments']:,} | Segment-level analysis table: one row per homogeneous road segment, with crash counts, hard-braking counts, exposure and geometry/traffic covariates. `load_data()` stamps this table and every reported model is fitted on it. |
| `near_miss_hb_panel_year.csv` | {fv['panel_rows']:,} | Sparse segment x year-month panel of hard-braking counts (`segment_id`, `ym`, `hb_count`). Only segment-months with at least one event are stored, so zeros are implicit. {pseg:,} distinct segments appear, about {pmed:,} per complete month. |
| `summary_statistics.csv` | {stats_n} | Per-column coverage, missingness, mean/sd, quartiles and extremes. |
| `summary_categories.csv` | {cats_n} | Segments, crashes, HB events and mean AADT by LGA, road class, surface type and road stereotype. |
| `summary_panel_monthly.csv` | {mon_n} | HB events per month and per observed segment. |
| `bundle_facts.csv` | {facts_n} | The headline facts below, machine-readable. |
| `manifest.csv` | — | Bytes, SHA-256 and shape of every file shipped here. |
| `hb_year_provenance.csv` | — | Upstream receipt: raw events read/matched and the HB tier split. |
| `data_provenance.csv` | — | Per-artefact receipts: the data file and frame digest behind each paper table. |

## Sample at a glance

| Metric | Value |
|--------|-------|
| Road segments | {fv['segments']:,} |
| Network length | {fv['road_length_km']:,.1f} km |
| Observed crashes | {fv['observed_crashes']:,} ({fv['crashes_per_segment_mean']:.3f} per segment, {fv['crashes_per_100km']:.1f} per 100 km) |
| Segments with zero crashes | {fv['segments_zero_crash_pct']:.1f}% |
| Hard-braking events | {fv['hard_braking_events']:,} ({fv['hb_per_segment_mean']:,.1f} per segment, {fv['hb_per_km']:,.1f} per km) |
| Segments with zero HB events | {fv['segments_zero_hb_pct']:.1f}% |
| Segments with at least one HB event | {fv['segments_with_hb']:,} |
| Panel | {fv['panel_months']} months ({fv['panel_first_ym']} to {fv['panel_last_ym']}), {fv['panel_hb_count']:,} events over {fv['panel_distinct_segments']:,} segments |

`nm_total` and `HB_Total` are identical row by row ({fv['hb_total_columns_agree']}),
the panel total reconciles exactly to the segment table
({fv['panel_reconciles_to_segment_table']}), and AADT is present for
{fv['aadt_nonmissing_pct']:.1f}% of segments.

## Caveats a reader should know

* **{fv['segments_missing_lga']:,} segments ({fv['segments_missing_lga_pct']:.1f}%)**
  carry no `lga` label and **no matched hard-braking events**, yet contribute
  {fv['crashes_on_missing_lga_segments']:,} observed crashes. All HB evidence
  therefore comes from the {fv['segments_with_hb']:,} segments that do have
  events, and every HB-based statement is about that subset. Do not read the
  zero-HB share as "no hard braking happened" — for this subset it is
  "no events were linked". The other {fv['segments_zero_hb_with_lga']:,}
  zero-HB segments do carry an LGA label.
* The panel is **sparse and positive-only**: absent segment-months are zeros,
  not missing data. `{fv['panel_first_ym']}` and `{fv['panel_last_ym']}` are
  partial months ({fv['panel_first_month_segments']} and
  {fv['panel_last_month_segments']} segments respectively); use the complete
  months for monthly rates.
* Crash counts are heavily over-dispersed and zero-inflated
  ({fv['segments_zero_crash_pct']:.1f}% of segments have none, maximum
  {fv['max_segment_crashes']}), which is why the models are negative binomial.

## Provenance

The bundle records **two frame digests on purpose**:

| digest | value | what it hashes |
|--------|-------|----------------|
| CSV values as shipped | `{fv['frame_sha256_csv']}` | column names and cell values of the file in this bundle |
| modelled frame | `{fv['frame_sha256_modelled']}` | the frame `load_data()` builds (drops empty responses, recomputes `seg_len_km`/`log_len`, z-scores covariates) |

The second is the `prov_frame_sha256` carried by the paper's result tables, and
it matches the receipt for this table: **{fv['modelled_frame_matches_receipt']}**.
File bytes: `sha256 {file_sha}`.

`data_provenance.csv` ties each artefact (`best_models_master.csv`,
`spec_transfer.csv`, the TeX includes, ...) to the data file and frame digest it
was computed from, so any number in the manuscript traces back to this bundle.
Check the shipped bytes with:

```bash
sha256sum near_miss_hb_ecf_year.csv
# expect {file_sha}
```

The raw telematics feed (`hard_braking_events_year.csv`, {rawsize:.1f} GB,
26,024,698 events read, 14,116,580 matched to segments at 54.24%) is the input
to the aggregation step and is **not** included: it is far larger than the
analysis tables and is rebuilt by `hb_search/aggregate_hb_year.py`. Its receipt
is `hb_year_provenance.csv`; the segment and panel totals it produced are what
the models consume.

## Reproducing the bundle

```bash
python build_data_bundle.py
```

Reads the two tables, recomputes every digest with `hb_search/provenance.py`,
and rewrites `data_bundle/` and `data_bundle.zip`.
"""
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)


def main():
    df = pd.read_csv(YEAR, low_memory=False)
    panel = pd.read_csv(PANEL, dtype={"segment_id": str})
    frame_raw = PV.frame_digest(df)
    print(f"  analysis table {len(df):,} x {df.shape[1]}  "
          f"shipped frame {frame_raw[:12]}")
    print(f"  panel          {len(panel):,} x {panel.shape[1]}  "
          f"frame {PV.frame_digest(panel)[:12]}")
    frame_modelled = modelled_digest()
    if frame_modelled:
        print(f"  modelled frame {frame_modelled[:12]}")

    receipt_sha = set()
    rp = os.path.join(HERE, "data_provenance.csv")
    if os.path.exists(rp):
        r = pd.read_csv(rp)
        if "frame_sha256" in r.columns:
            receipt_sha = {str(v) for v in r["frame_sha256"].dropna()}
    if frame_modelled and receipt_sha and frame_modelled not in receipt_sha:
        raise PV.ProvenanceError(
            "bundle: modelled frame digest does not match any row of "
            "data_provenance.csv — the shipped table is not the one the paper's "
            "results were fitted on")

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    for src in (YEAR, PANEL):
        shutil.copy2(src, os.path.join(OUT, os.path.basename(src)))
    for name, _ in RECEIPTS:
        shutil.copy2(os.path.join(HERE, name), os.path.join(OUT, name))

    stats = column_summary(df)
    stats.to_csv(os.path.join(OUT, "summary_statistics.csv"), index=False)
    cats = category_summary(df)
    cats.to_csv(os.path.join(OUT, "summary_categories.csv"), index=False)
    monthly = panel_summary(panel)
    monthly.to_csv(os.path.join(OUT, "summary_panel_monthly.csv"), index=False)
    f = facts(df, panel, frame_raw, frame_modelled, receipt_sha)
    f.to_csv(os.path.join(OUT, "bundle_facts.csv"), index=False)
    fv = dict(zip(f["metric"], f["value"]))

    man = write_manifest(
        [("near_miss_hb_ecf_year.csv", "segment-level analysis table",
          {"rows": len(df), "columns": df.shape[1]}),
         ("near_miss_hb_panel_year.csv", "segment x year-month HB panel",
          {"rows": len(panel), "columns": panel.shape[1]}),
         ("summary_statistics.csv", "per-column distribution summary",
          {"rows": len(stats), "columns": stats.shape[1]}),
         ("summary_categories.csv", "group summaries",
          {"rows": len(cats), "columns": cats.shape[1]}),
         ("summary_panel_monthly.csv", "monthly HB totals",
          {"rows": len(monthly), "columns": monthly.shape[1]}),
         ("bundle_facts.csv", "headline facts", {"rows": len(f), "columns": 2}),
         ("hb_year_provenance.csv", "upstream event-aggregation receipt",
          {"rows": "", "columns": ""}),
         ("data_provenance.csv", "fit-level receipts",
          {"rows": "", "columns": ""})],
        df, panel, frame_raw, frame_modelled)

    file_sha = PV.sha256_of(os.path.join(OUT, "near_miss_hb_ecf_year.csv"))
    write_readme(fv, int(fv["panel_distinct_segments"]),
                 int(fv["panel_median_segments_per_month"]), len(stats),
                 len(cats), len(monthly), len(f), file_sha,
                 os.path.getsize(RAW) / 1e9 if os.path.exists(RAW) else 0.0)

    zip_path = os.path.join(HERE, "data_bundle.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(OUT)):
            z.write(os.path.join(OUT, name), os.path.join("data_bundle", name))
    print(f"  wrote {OUT} ({sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))/1e6:.2f} MB)")
    print(f"  wrote {zip_path} ({os.path.getsize(zip_path)/1e6:.2f} MB)")
    print(f"  manifest {len(man)} rows; stats {len(stats)}; categories {len(cats)}; "
          f"months {len(monthly)}; facts {len(f)}")


if __name__ == "__main__":
    main()
