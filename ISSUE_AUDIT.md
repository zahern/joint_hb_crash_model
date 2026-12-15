# Audit of the repository issues (2026-12-11)

Ten issues were opened against `zahern/joint_hb_crash_model`. This file records
what the code does today, which defects were fixed, and what is still open.
Every claim below was checked by reading the code; the numbers are from the
files in this folder, not from new fits.

## What was fixed here

| Issue | Change | Check |
|-------|--------|-------|
| #8 | One floor for both copula likelihoods. `copula_classic_fix.py`, `copula_extensions.py` and `copula_rp_tiers.py` now take `FLOOR` from `copula_numerics.py`; the independence baseline no longer floors at `1e-10` while the copula floors at `1e-300`. `copula_refresh.py`, `copula_struct_search.py` and `copula_identity_check.py` now use the shared `copula_numerics.ifm_fit` / `nb_margins` / `log_pmf` path, and the first two run the gate before writing their outputs. Each fit reports `nclip`, `nclip_indep` and a `valid` flag, and `copula_numerics.gate_or_exit` stops the script before any CSV or .tex is written when a fit is invalid. The older copula block in `hb_search/hb_vs_crash_prediction_search.py` now uses the same floor and gate for `copula_comparison.csv`. | `python test_copula_numerics.py` and `python test_gates.py` pass: identity gap 3.9e-12, mass 1.000000 for all four families, LR exactly 0 at the independence value, floored fit rejected, IFM helper reports floor counts and validity. `python test_copula_stress.py` passes 80 known-parameter cases (4 families x 5 regimes x 4 dependence levels), multistart agreement, extreme fits inside bounds, and valid tail rows, with no floored rows; worst recovery gap/tol is 0.96 (Frank, base, weak). `ifm_fit` uses L-BFGS-B on a row-centred log-likelihood as the main fit and falls back to Nelder-Mead only when L-BFGS-B fails or stops at its start value. With the centring alone, 22 of 240 starts fail or stick and one case (Frank, large counts, strong) stays at the start value, so the fallback is needed; no single L-BFGS-B option change removed all failures (maxls=50 left one failure and two stuck starts), and Powell with bounds failed on a line search at a bound. |
| #7 | `eb_posterior` takes an explicit `mode`. `prospective_eb` never sees the target; `retrospective_eb` does. `check_labelled_modes` runs inside the CV loop: a prospective row must be invariant to the target and a retrospective row must not, so a wrong label stops the run before `eb_crossval.csv` is written. A zero-dispersion reference prior drops `EB_ref` (and its `EB(f=ref)` CV row) with a printed reason instead of stopping the run, because `EB_ref` would equal `ExpCrashes`; `eb_posterior.csv` and the other rows are still written. | `python test_eb_leakage.py` and `python test_gates.py` pass |
| #1 | New `hb_search/cohorts.py`: one candidate column list, one cleaning rule, one loader per named cohort (`hb_ecf`, `hb_ecf_year`, `legacy_ecf`), `load_panel`, and `write_manifest` writing `data_manifest.json` and `cohort_audit.csv` (bytes, SHA-256, rows, drops, totals, the three offsets). `hb_vs_crash_prediction_search.load_data` now calls it; features load on their raw scale. | `python hb_search/test_cohorts.py` passes; manifest generated from the local tables |
| #2 | `validation.kfold_oos` splits by `segment_id` through `hb_search/folds.py` (`split_table`), records `fold_seed` and `fold_test_ids_sha256` per row, writes `oos_folds.csv` from `finalize.run_holdout`, and runs feature selection (`select_fn`, `de_selector`) and scaling (`standardize_fold`) on training rows only. `load_data(standardize=False)` gives the held-out designs the raw-scale frame; the pipeline passes a fold-internal DE selector. | `python hb_search/test_folds.py` passes; `python hb_search/test_provenance.py` 19/20 (the last check stops in `PV.record`: no metacountregressor metadata on this machine) |

These tests do not need MetaCount, the data files or the cluster. They also do
not re-fit anything, so no manuscript number changed.

## Issue by issue

### #1 - Cohorts, windows, exposure (fixed in code; two loaders pending)
Four loaders used to filter differently: `hb_vs_crash_prediction_search.py`,
`nearmiss_crash_analysis.py`, `nearmiss_hb_analysis.py`, and the frames
`hb_search/validation.py` received. `hb_search/cohorts.py` now holds the one
candidate column list, the one cleaning rule, a named loader per cohort and
the manifest writer; `data_manifest.json` and `cohort_audit.csv` are generated
from the local tables. Features are returned unscaled. The three exposure
denominators are recorded in the manifest: `log_len`, `log_expo` (length x
AADT x years, `exposure.py`, imported only by `joint_mask_refit.py`) and
`log_len + log(months)` (`temporal_transfer`). `hb_vs_crash_prediction_search.load_data`
now calls the shared loader. `nearmiss_crash_analysis.py` and
`nearmiss_hb_analysis.py` still keep their own copy of the filter: those files
carry uncommitted edits and jobs 25082675 / 25082739 are queued, so they were
left untouched. Switching them to `cohorts.load_segment_table` is the next
step.

### #2 - Leakage-safe folds (fixed in code; held-out tables not regenerated)
`hb_search/validation.py` now assigns folds by `segment_id` through
`hb_search/folds.py` (`split_table`), so the split is reproducible from
`(seed, k)` and each per-fold row carries `fold_seed` and the digest of its
test segment IDs; `finalize.run_holdout` also writes `oos_folds.csv` with the
membership. Inside each fold, selection (`select_fn`, `validation.de_selector`)
and scaling (`validation.standardize_fold`) use the training rows only. The
pipeline passes `load_data(standardize=False)` (raw-scale features) and a
fold-internal DE selector; `make_interim_tables.py` gives the holdout design
the raw-scale frame but keeps its fixed specifications (no search). The
checked-in `oos_kfold.csv`, `oos_folds.csv` (new) and `best_models_master.*`
were produced before this change and were not regenerated here: the real fits
need sklearn, MCR and JAX. They must be regenerated by the HPC run before the
manuscript quotes K-fold numbers under the leak-safe design.

### #3 - Comparable baselines and likelihood tables (open)
- The Poisson rows of `local_model_comparison_results.csv` print `k=12` and
  `k=16`, but their own AIC and BIC were computed with `k=11` and `k=15`: the
  generator counted a dispersion parameter that a Poisson fit does not have.
- The "ECF Benchmark (offset-only)" row of `model_comparison.csv` is a scored
  external prediction, not a fitted model. Its log-likelihood is 6,794 units
  better than a nested 9-parameter NB fit, which no valid likelihood allows.
  Every `delta_BIC` in that file is measured against it.
- `model_comparison.csv` uses n=10,302 (`near_miss_ecf.csv`); all paper tables
  use n=10,780.
- Non-converged fits are not flagged: `nearmiss_crash_analysis.py:245` stores
  `converged` and no writer reads it. `nearmiss_hb_analysis.py:325-355` can
  keep `best_ll = -inf` and fall back to the last start.
- `local_model_comparison.tex`, `model_comparison.csv` and
  `best_models_master.tex` have no generator in the repository.

### #4 - Incremental M0-M5 test (open, primary result)
`hb_encompassing.tex`, `joint_hb_crash.py` and `nearmiss_hb_analysis.py` hold
the current comparison, which is an in-sample nested LR, not the held-out
M2-M1 endpoint the issue asks for.

### #5 - Proportionality, stability, transfer (open)
`hb_proportionality.csv` reports one point estimate (`k_hat`, `R2_prop`,
`corr`) with no bootstrap, no constraint feasibility check and no seed
stability. The synthetic null/alternative study the issue requires does not
exist.

### #6 - Leave-one-LGA-out screening (open)
Implemented twice, differently: `hb_search/validation.py:200-206` keeps
unlabelled segments in every training fold and never tests them (3,633 of
10,780, per `transfer_spatial.csv`), while `nearmiss_hb_analysis.py:1636-1700`
drops them and fits the transfer-index denominator on the held-out LGA itself.

### #7 - EB outcome leakage (partly fixed)
Confirmed in `trb_empirical_bayes.py` (CV loop) and `eb_searched_rp.py:745-770`:
the value `eb_posterior(lam_te, wte, yte)` is scored against `yte`. So the
RMSE 1.45 / 0.25 in `eb_crossval.csv` and 1.46 / 0.25 in
`eb_searched_crossval.csv` are not forecast errors. `EB_ref` is degenerate:
`EB_ref` equals `ExpCrashes` on all 10,780 rows, because
`ref_prior_dispersion` clips alpha to 0 and the weight goes to 1. The manuscript
also quotes two different weightings: 0.714 (`eb_results.tex`) and 0.20
(`preprint_main.tex:754`). The guard and the labels are in place; the tables
still need regenerating with the modes separated.

### #8 - Copula rectangle likelihood (partly fixed)
Flooring: 0 rows in `copula_classic.csv` (DE-spec margins), 21-30% of rows in
the Candidate tier, 7.7% in Extreme, up to 61.5% with random-parameter margins
(`copula_tiers.csv`, `copula_rp_all.csv`). With the old floors, one floored row
cost 667.75 more in the copula likelihood: 6,632 floored rows times 667.75
times 2 is 8,857,076, which is 99.98% of the reported Frank LR of -8,858,888.
The floor is now shared and every fit reports its floor count, but the copula
tables have not been regenerated, and the existing tables must be treated as
withheld until they are.

`copula_numerics.py` now also holds `nb_margins` and `ifm_fit`, so the
re-fit scripts use one floor, one CDF clip and one validity check.
`copula_refresh.py` (previously calling the old `nearmiss_hb_analysis`
helper), `copula_struct_search.py` and the diagnostic `copula_identity_check.py`
use that path; the refresh and structure search call `gate_or_exit` before
their CSV/TeX files. `nearmiss_hb_analysis.py` and
`nearmiss_crash_analysis.py` still contain the old `fit_bivariate_copula` /
`fit_joint_copula_full` helpers that floor the independence baseline at
`1e-10`. Those files were not edited while jobs 25082675 / 25082739 are queued.
`eb_searched_rp.py` uses the `1e-300` rectangle floor through `_joint_pmf_vec`
but does not yet report `nclip` or run the gate. All copula tables still need
an HPC re-run with this code before any copula number is quoted.

### #9 - Robustness and network diagnostics (open)
No severity-weighted comparison on frozen cohorts, no fleet-coverage strata,
and no exposure-aware permutations in `network_cross_k.py`.

### #10 - Runner, registry, regeneration gate (open)
No config-driven runner and no result registry. `HPC_RERUN_CHECKLIST.md` and the
`.pbs` jobs are the current substitute.

## What must happen next, in order

1. Regenerate `eb_crossval.csv` and `eb_searched_crossval.csv` with the modes
   separated, and change the manuscript to call the EB rows retrospective
   screening (#7). Do not compare outcome-assisted EB against geometry-only
   forecasts.
2. Re-run the copula fits with the shared floor and drop every row whose
   `valid` flag is false (#8).
3. (code done, needs HPC re-run) `cohorts.py` with one loader per named cohort
   and a manifest (#1); `kfold_oos` on `hb_search/folds.py` with selection and
   scaling inside the training fold (#2). Re-run the held-out design on the
   cluster and switch the two nearmiss loaders to `cohorts`.
4. Only then run the M0-M5 comparison (#4), the LGA transfer (#6) and the
   structural tests (#5).
5. Recreate the missing table generators, or mark those tables superseded (#3).

Steps 1-3 need the data files listed in `README.md` and, for the permutations
and the LGA loop, the cluster. None of them ran here.
