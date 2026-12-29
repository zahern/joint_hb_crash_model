# Multi-seed DE convergence report

This patch adds a multi-seed convergence report for the total hard-braking (`HB_Total`, identical to `nm_total` in the year table) and crash (`ObsCrashes`) searches. It reuses `hb_search/threshold_search.py` instead of duplicating the search. The original PR description referred to `de_feature_search`; it is updated to match this report. The fixed report uses the audited `threshold_search` search with the same objective, solver and production 0.10 threshold:

- `threshold_search.covered`: an LGA label or a matched event; uncovered segments are excluded, never coded as zero HB;
- `threshold_search.search`: the published objective and solver (BIC plus 10 per covariate with p > 0.10, scipy differential evolution over inclusion masks), with a fast NB2 screening fit and a unique-mask cache; the segment-length coefficient is estimated in every model (length is in every model, no penalty);
- `threshold_search.verify`: every winner is refitted with `fit_nb_model` (metacountregressor) and marked `ACCEPT` only when both fits converge and the log-likelihoods agree within 0.5;
- `threshold_search.save_part` / `load_part`: finished seeds are saved one by one and resumed with the same `--out-dir` and settings.

The p-threshold and penalty are the production constants in `threshold_search.py` (0.10 and 10.0). The CLI does not override them.

## Packaged dependencies

The change set adds the untracked dependencies that the report and its engine import, so the PR branch is self-contained:

- `hb_search/threshold_search.py`: search, verify, part I/O, the shared `make_config`/`settings_id` helpers and a local `file_sha256` helper used by its CLI and the report;
- `mcr_provenance.py`: engine source and version recorded in the manifest;
- `scripts/verify_mcr_release.py`: fail-closed wheel check for the PBS start and end receipts;
- `test_mcr_provenance.py` and `scripts/test_verify_mcr_release.py`: their tests.

All five files are also in draft PR #17 (`audit/hb-proxy-exposure-mcr-release-gates`) and are not yet on `main`. If PR #17 lands first, keep the `make_config`/`settings_id` and local `file_sha256` additions in `hb_search/threshold_search.py` (PR #17's copy lacks them); the other four files are identical to PR #17. `hb_search/hb_vs_crash_prediction_search.py` (metacountregressor refit in `verify`) and `hb_search/cohorts.py` are already on the PR base.

## Execute

```
python -m hb_search.report_multiseed_de \
  --data data_bundle/near_miss_hb_ecf_year.csv \
  --out-dir runs/de_multiseed --seeds 42,43,44,45,46 --workers 4
```

Defaults: `maxiter=80`, `popsize=20`, `workers=4`, responses `HB_Total ObsCrashes`. The seeds, `maxiter`, `popsize`, p-threshold and penalty match the audited five-seed run in `runs/threshold_search`; that run also searched `hb_critical` and used 8 workers. Segment length is estimated, as in `threshold_search`; the fixed-offset `log_len` form in `de_feature_search` is not used.

On PBS, export `HB_DATA`, `HB_OUT`, `MCR_EXPECTED_VERSION` and `MCR_EXPECTED_SHA256`, then submit `run_de_multiseed.pbs`. The PBS job builds a job-only virtual environment, installs the pinned wheel, checks its version and SHA-256 with `scripts/verify_mcr_release.py` at the start and end (`--same-as`), guards `METACOUNT_SOURCE`, and saves `receipts/<job>/start.json`, `end.json` and `pip_freeze.txt` under `HB_OUT`.

## Outputs

- `seed_summary.csv`: one row per attempted seed, including `REJECT` and `FAILED` runs. Columns: status, rows, features, BIC, penalised BIC, log-likelihood, alpha, length elasticity, insignificant count, NB2 convergence, unique models fitted, generations since improvement, metacountregressor log-likelihood and gap, and the error text for failures. `converged` is the NB2 optimizer result; DE itself uses `tol=0`.
- `generation_trace.csv`: best penalised BIC by DE generation and seed (best-so-far incumbent, not unique evaluations).
- `selected_terms.csv`: selected fixed-effect terms with exploratory p-values from the fast NB2 screening fit; admissibility is the `ACCEPT` status from the metacountregressor refit.
- `hb_convergence.png`, `crash_convergence.png`: generation-based convergence plots.
- `manifest.json`: input path and SHA-256, cohort counts (total, covered, excluded uncovered, rows per fit, candidate list), responses, seeds, settings, settings hash, `mcr_source`, `mcr_version`, the start receipt content and wheel SHA-256 when `MCR_START_RECEIPT` is set, expected version and digest, code SHA-256 for the report/search/loader/verifier files, Git HEAD, package versions, run status counts, and SHA-256 of the output files.
- `parts/`: per-seed JSON records for resume.

## Exit status and resume

The command exits 0 only when every requested seed is `ACCEPT`. Any `REJECT` or `FAILED` seed exits 1, but all other seeds still run and `seed_summary.csv`, the plots and `manifest.json` are still written. Failed seeds are not saved under `parts/`, so rerunning with the same output directory and settings retries them. Saved seeds (including `REJECT`) are loaded as-is. The settings hash covers the data SHA-256, covered-row count, candidate list, engine source/version, maxiter, popsize, p-threshold and penalty; parts saved under other settings make resume raise an error. Seeds and responses are not in the hash: saved parts for the requested response and seed are reused, extra saved seeds are ignored, and new seeds are run. An output directory with unrelated files is refused, and a missing code file fails the manifest instead of shortening the hash list. When `MCR_START_RECEIPT` is set, the report requires a passing wheel receipt whose version and SHA-256 match the expected values and the imported wheel, and refuses a source checkout.

## Recorded full run

The full default-settings PBS run (job `31263100.aqua`) ran from a clean checkout of commit `75dd654` into `runs/de_multiseed` on 2026-12-29. It used the PBS defaults with no overrides: seeds `42,43,44,45,46`, `maxiter=80`, `popsize=20`, `workers=4`, and responses `HB_Total` and `ObsCrashes`. The job exited 0 in 00:32:09 wall time.

- All 10 runs were `ACCEPT` on 7,147 covered segments (30 candidates, 10,780 rows total); 0 runs were rejected or failed, and all 10 converged.
- `HB_Total`: all five seeds selected the same 13 covariates and penalised BIC 101151.689. `ObsCrashes`: all five seeds selected the same 10 covariates and penalised BIC 22574.240.
- Settings hash `243c65121db53658`. The 10 result rows match the archived five-seed run in `runs/threshold_search` (job `31191878`), which also searched `hb_critical` and used 8 workers.
- The start and end receipts in `runs/de_multiseed/receipts/31263100.aqua/` are identical and both record `PASS_VERSION_AND_WHEEL` for metacountregressor 1.0.231 with wheel SHA-256 `f7ef9fc87e34229906ae7cbec846bf040cd4ed55887c02f75daf0f94ddec9af8`.

## Limits

- In-sample search stability only; not held-out validation, not a random-parameter search, and no zero-inflated models.
- The search uses all covered segments; nested selection is in `hb_search/nested_search.py` and `runs/nested_search`.
- DE history is one best-so-far value per generation, not every unique evaluated model.
- `mcr_structure_search` still seeds itself (`42 + start*13`, `n_starts=1`); a true random-parameter multi-seed trace needs a seed argument and evaluator history with candidate validity. Do not call its current output independent-seed convergence.
- `fit_nb_model` uses a fallback pseudoinverse for standard errors; the `ACCEPT` check verifies convergence and log-likelihood agreement, not Hessian conditioning.
