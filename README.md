# TRB_LaTeX_tex

A LaTeX template for preparing papers for the **Transportation Research Board (TRB) Annual Meeting**. This template offers a pragmatic starting point for authors using LaTeX (and related literate programming tools) while matching TRB submission guidance.

## Usage

1. Copy `trb.bst` and `trbunofficial.cls` into your project directory.
1. Update your preamble in `archive/trb_template.tex` to supplement those already in `trbunofficial.cls`.
2. Run `latexmk`, which automatically recompiles when source files change.
3. If using version control (recommended), commit the template files to your repository.

> **Note:** the TRB-format source is archived at `archive/trb_template.tex` (rationale and provenance in `archive/README.md`); the live document is `preprint_main.tex`. `trb_template.bib` stays in the project root, because `preprint_main.tex` draws its bibliography from it via `\bibliography{trb_template}`.

## Main .tex file name flexibility
The template automatically detects the main TeX file name for word counting.  If you rename your main file, no changes are needed in `trbunofficial.cls`.

This works by including:
```bash
\usepackage[realmainfile]{currfile}
\quickwordcount{\currfilebase}
```

## Automated page count
The title page now includes an automated page count. Starting with the 2027 TRB Annual Meeting cycle, TRB replaced the 7,500-word limit with a 20-page limit for paper submissions.

## Automated submission date
The included `latexmkrc` file ensures the submission date on the title page auto-populates according to TRB’s event clock: https://trb.secure-platform.com/a/page/TRBPaperReview/trbamfaq#due

## Checks that run without the data

These test files run on a plain Python 3 with numpy and scipy:

```bash
python test_copula_numerics.py     # copula rectangle likelihood (issue #8)
python test_copula_stress.py       # synthetic known-parameter recovery (issue #8)
python test_gates.py               # the write-time gates (issues #7, #8)
python test_eb_leakage.py          # EB leakage guard (issue #7, needs statsmodels)
python hb_search/test_folds.py     # deterministic, leak-safe folds (issue #2)
python hb_search/test_cohorts.py   # shared cohort loader and manifest (issue #1)
```

`python hb_search/cohorts.py --write` regenerates `data_manifest.json` and
`cohort_audit.csv` from the cohort CSVs in the project folder.

`ISSUE_AUDIT.md` records what each repository issue found in the code and
what is still open.

## Data files not in this repository

The repository holds the code, the LaTeX sources, the small result tables and
the figures. The large data files are listed in `.gitignore` and are not here,
because the largest is 4.9 GB and GitHub refuses files over 100 MB. A fresh
clone therefore cannot rebuild the paper's tables until these files are put
back in the project folder.

| File | Size | What it is | Where it comes from |
|------|------|------------|---------------------|
| `hard_braking_events_year.csv` | 4.9 GB | Raw telematics export, Jan 2025 onward, 26.0 M events | Vendor feed. Input to `hb_search/aggregate_hb_year.py`; receipt in `data_bundle/hb_year_provenance.csv` |
| `hard_braking_events.csv` | 428 MB | Earlier raw telematics export, 2.5 M events | Vendor feed. Input to `hb_state_space.py` via `run_state_space.pbs` |
| `SEQ_maps/speed_mapped.gpkg` | 205 MB | South-east Queensland road network with speeds | Input to `network_cross_k.py` and `network_cross_k_sensitivity.py` via `run_network_cross_k.pbs` |
| `hb_state_space_prediction.csv` | 164 MB | Per-cell-period crash-risk predictions | Output of `hb_state_space.py` |
| `SEQ_Expected_Crashes_with_HardBraking.csv` | 26 MB | Segment table with crash and hard-braking counts | Export of `../crash_info_zonal/SEQ_Expected_Crashes_with_HardBraking.gpkg`; input to `run_hb.pbs` |
| `eb_posterior.csv` | 13 MB | Per-segment SPF, weight and EB estimate | Output of `trb_empirical_bayes.py` |
| `copula_conditional_predictions.csv` | 12.5 MB | Copula conditional predictions | Output of `nearmiss_crash_analysis.py` via `run_nearmiss.pbs` |
| `near_miss_ecf.csv` | 11.6 MB | Legacy located segment table, 10,302 sub-segments with centroids | Kept two folders up in `demand_/`; input to `network_cross_k*.py` |
| `eb_searched_posterior.csv` | 10.1 MB | Per-segment SPF, weight and EB estimate, searched priors | Output of `eb_searched_rp.py` |
| `data_cleaned.csv` | 9.9 MB | Cleaned modelling frame | Output of `hb_search/hb_vs_crash_prediction_search.py` |
| `near_miss_hb_ecf.csv` | 6.7 MB | Modelling table, one row per segment | Built by `run_hb.pbs` from the crash gpkg |
| `near_miss_hb_ecf_year.csv` | 6.4 MB | Segment table used by the paper's fits | Output of `hb_search/aggregate_hb_year.py`; the copy in `data_bundle/` is in this repo |
| `near_miss_hb_panel_year.csv` | 2.7 MB | Segment x year-month hard-braking panel | Same script; the copy in `data_bundle/` is in this repo |

The two raw telematics exports come from the data provider and cannot be
rebuilt from this repository. Every other file is written by a script here.
The canonical analysis tables are in `data_bundle/`, with bytes and SHA-256
receipts in `data_bundle/manifest.csv`.

# Overleaf

This template is also available on Overleaf: https://www.overleaf.com/latex/templates/transportation-research-board-trb-latex-template/jkfndnnkkksw
