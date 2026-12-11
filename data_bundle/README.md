# Data bundle — hard-braking as a crash-risk proxy

Segment-level road data for south-east Queensland used by every fit in the
paper. Built 2026-11-20 by `build_data_bundle.py`; re-running
it re-copies the tables, re-hashes them and rewrites this file.

## Contents

| File | Rows | What it is |
|------|------|------------|
| `near_miss_hb_ecf_year.csv` | 10,780 | Segment-level analysis table: one row per homogeneous road segment, with crash counts, hard-braking counts, exposure and geometry/traffic covariates. `load_data()` stamps this table and every reported model is fitted on it. |
| `near_miss_hb_panel_year.csv` | 81,495 | Sparse segment x year-month panel of hard-braking counts (`segment_id`, `ym`, `hb_count`). Only segment-months with at least one event are stored, so zeros are implicit. 6,624 distinct segments appear, about 5,390 per complete month. |
| `summary_statistics.csv` | 75 | Per-column coverage, missingness, mean/sd, quartiles and extremes. |
| `summary_categories.csv` | 90 | Segments, crashes, HB events and mean AADT by LGA, road class, surface type and road stereotype. |
| `summary_panel_monthly.csv` | 17 | HB events per month and per observed segment. |
| `bundle_facts.csv` | 34 | The headline facts below, machine-readable. |
| `manifest.csv` | — | Bytes, SHA-256 and shape of every file shipped here. |
| `hb_year_provenance.csv` | — | Upstream receipt: raw events read/matched and the HB tier split. |
| `data_provenance.csv` | — | Per-artefact receipts: the data file and frame digest behind each paper table. |

## Sample at a glance

| Metric | Value |
|--------|-------|
| Road segments | 10,780 |
| Network length | 37,606.3 km |
| Observed crashes | 19,716 (1.829 per segment, 52.4 per 100 km) |
| Segments with zero crashes | 59.1% |
| Hard-braking events | 14,116,580 (1,309.5 per segment, 375.4 per km) |
| Segments with zero HB events | 38.6% |
| Segments with at least one HB event | 6,624 |
| Panel | 17 months (2024-12 to 2026-04), 14,116,580 events over 6,624 segments |

`nm_total` and `HB_Total` are identical row by row (True),
the panel total reconciles exactly to the segment table
(True), and AADT is present for
100.0% of segments.

## Caveats a reader should know

* **3,633 segments (33.7%)**
  carry no `lga` label and **no matched hard-braking events**, yet contribute
  4,738 observed crashes. All HB evidence
  therefore comes from the 6,624 segments that do have
  events, and every HB-based statement is about that subset. Do not read the
  zero-HB share as "no hard braking happened" — for this subset it is
  "no events were linked". The other 523
  zero-HB segments do carry an LGA label.
* The panel is **sparse and positive-only**: absent segment-months are zeros,
  not missing data. `2024-12` and `2026-04` are
  partial months (3 and
  38 segments respectively); use the complete
  months for monthly rates.
* Crash counts are heavily over-dispersed and zero-inflated
  (59.1% of segments have none, maximum
  142), which is why the models are negative binomial.

## Provenance

The bundle records **two frame digests on purpose**:

| digest | value | what it hashes |
|--------|-------|----------------|
| CSV values as shipped | `af6935e3806ffa1b7fecd0ee5dcbd95f24f93a26e5a79005032bd89bdf45f8d8` | column names and cell values of the file in this bundle |
| modelled frame | `234d9743cb551332db0a3e535c8982b6b640e407f86bb427b9d45b82bea18e74` | the frame `load_data()` builds (drops empty responses, recomputes `seg_len_km`/`log_len`, z-scores covariates) |

The second is the `prov_frame_sha256` carried by the paper's result tables, and
it matches the receipt for this table: **True**.
File bytes: `sha256 9f7d7f4963a389877a068fef21998a82c0e2ff4a83997f5d305dfc23593418a8`.

`data_provenance.csv` ties each artefact (`best_models_master.csv`,
`spec_transfer.csv`, the TeX includes, ...) to the data file and frame digest it
was computed from, so any number in the manuscript traces back to this bundle.
Check the shipped bytes with:

```bash
sha256sum near_miss_hb_ecf_year.csv
# expect 9f7d7f4963a389877a068fef21998a82c0e2ff4a83997f5d305dfc23593418a8
```

The raw telematics feed (`hard_braking_events_year.csv`, 5.2 GB,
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
