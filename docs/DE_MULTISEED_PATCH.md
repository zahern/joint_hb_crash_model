# Production DE multi-seed reporting

This additive patch calls the existing `de_feature_search` function in `hb_search/hb_vs_crash_prediction_search.py`. It does not replace the estimator. The current function accepts `seed`, `maxiter`, `popsize`, `p_threshold` and `penalty`, and returns `(final_fit, selected_features, best_so_far_generation_history)`.

## Execute
`python -m hb_search.report_multiseed_de --data data_bundle/near_miss_hb_ecf_year.csv --out-dir runs/de_multiseed --seeds 42,43,44,45,46`

On PBS: export `HB_DATA`, `HB_OUT`, then `qsub -V run_de_multiseed.pbs` after activating a verified immutable MetaCountRegressor environment.

## Outputs
- `seed_summary.csv`: status, BIC, penalised BIC, convergence and selected terms for every attempted seed, including failures.
- `generation_trace.csv`: best penalised BIC by DE generation and seed.
- `selected_terms.csv`: selected fixed-effect terms and their exploratory p-values.
- `hb_convergence.png`, `crash_convergence.png`: generation-based convergence plots.
- `manifest.json`: input and code hashes, MCR distribution version, search settings.

## Critical limitations and next production changes
- This is fixed-effect DE only. The MCR structure-search routine currently sets `np.random.seed(42 + start*13)` and defaults to `n_starts=1`; a true RP multi-seed trace requires exposing a seed argument and evaluator/solver history with full candidate validity. Do not call its current output independent-seed convergence.
- The DE callback records one best score per generation, not every unique evaluated model. The plot is correctly labelled by generation. To support unique-spec plots, instrument `_score` with canonical binary-mask cache and evaluation counter.
- The current `fit_nb_model` uses a fallback pseudoinverse for SE and may label numerically weak models significant. Final admissibility requires independent Hessian/identification checks, not only the preliminary p-value gate.
- These runs are full-cohort descriptive search stability only. Nested held-out M1/M2 evaluation must re-run selection inside training folds and use identical test segments.
- A fully significant model is not guaranteed and should never be manufactured. No zero-inflated candidates are introduced.
