# HB-to-crash proxy validation: manuscript evidence gate

This is a revision specification, not evidence that the HPC reruns have completed.

## Primary estimand

Does **observed**, exposure-normalised HB improve held-out crash-frequency prediction over a geometry-and-traffic Negative Binomial model on the same segments? Compare paired held-out NB log scores, calibration, ranking and uncertainty. A significant in-sample LR from geometry-predicted HB is **not** proof of incremental observed-telematics information.

## First executable validation slice

`hb_search/proxy_validation.py` fits M1 (fixed geometry and traffic), M2 (M1 plus observed HB rate), and optional M3 (M1 plus observed severity-specific rates). Standardisation and NB2 estimation are training-fold only; held-out crash outcomes are used only for scoring. The input must contain one row per segment, a positive crash exposure, and exposure-normalised HB rate columns; unavailable fleet coverage must be missing, **not zero**. Rows missing any required predictor are excluded from all models together. This complete-case design is a sensitivity baseline, not a correction for non-random fleet coverage. The script does not perform fold-local feature selection, time-based crash validation, or a joint copula fit; those remain follow-up requirements in issues #12 and #13.

Example, replacing column names with the actual canonical cohort schema:

```bash
python -m hb_search.proxy_validation --input prepared_segments.csv --out runs/proxy_first_pass --segment segment_id --crash ObsCrashes --exposure segment_length_km --geometry 'AADT,SL,IP' --hb hb_per_gps_point --tiers 'candidate_per_gps_point,critical_per_gps_point,extreme_per_gps_point' --folds 5 --seed 42
```

For PBS, export `HB_PROXY_INPUT`, `HB_PROXY_OUTPUT`, `HB_PROXY_GEOMETRY`, `HB_PROXY_HB_RATE`, `HB_PROXY_CRASH_EXPOSURE` and optionally `HB_PROXY_TIERS`, then run `qsub -V run_proxy_validation.pbs`. The environment must provide numpy, pandas, scipy, scikit-learn and statsmodels. Inspect `proxy_oos_predictions.csv`, `proxy_oos_folds.csv`, and `manifest.json`. An empty output directory is required. Do not copy numbers into the paper before run review.

## Direct manuscript edits to preprint_main.tex

1. **Abstract**: replace 'improves crash-risk prediction' with a conditional claim grounded in the paired M2-M1 held-out result. Distinguish association, incremental predictive value and structural surrogacy. Keep numerical placeholders until runs finish.
2. **Data, Section 3**: report five-year crash horizon, fifteen-month HB horizon, segment coverage, unmatched events, fleet mix and GPS-point/VKT denominators. Separate no HB observations from observed zero events. Include a cohort attrition and exposure table.
3. **Methods, Section 4**: define the NB2 mean and log exposure offset for each response. Define M0 intercept-only, M1 geometry+traffic, M2 M1+observed HB rate, M3 M1+severity-specific HB rates, M4 M1+cross-fitted predicted HB, M5 optional joint dependence. State the fold-specific estimation and fixed cohort; define paired held-out log-score differences and confidence intervals. M4/M5 are not implemented by the first slice.
4. **Results, Section 5.1**: lead with held-out M2/M3 versus M1 and report per-fold variation, aggregate paired improvement, calibration and top-decile crash capture. The current LR=70.4 belongs in an explicitly labelled in-sample analysis of geometry-predicted HB, not as the primary evidence of telematics value.
5. **Section 5.2**: regenerate leave-one-LGA-out results with train-only transformations, explicitly reporting 3,633 segments without LGA and per-LGA failures. This is a follow-up run, not delivered by the first slice.
6. **Sections 5.3-5.4**: present feature overlap and coefficient proportionality as descriptive diagnostics, not formal proof of distinct generating mechanisms. Copula evidence requires matching marginal likelihoods, zero invalid floored rectangles, and reproducible joint-versus-independence comparisons. Remove contradictory pooled-null versus mixture-positive statements until rerun.
7. **Section 5.5**: report HB-only hotspot lift alongside geometry-only lift and the augmented-model lift on the same held-out sample. Distinguish exposure-normalised rates from raw counts; avoid interpreting AADT x length as measured VKT.
8. **Discussion/Conclusions**: if held-out observed HB has no consistent incremental benefit, describe it as an associative screening layer rather than a validated crash proxy. If a benefit survives, qualify it by fleet coverage, region and severity and do not claim causal surrogacy.

## Acceptance gates before publication

- Same segment cohort and offset across M1/M2/M3, with source hashes and explicit coverage.
- No crash outcome used in feature selection, scaling or predictions for its own held-out fold.
- Bootstrap or repeated spatial splits for uncertainty; no reliance on a single p-value.
- EB posterior results explicitly marked retrospective, never prospective.
- Copula likelihood identity, numerical floors and convergence checked on the actual cohort.
- Tables and figures regenerated from saved run manifests, not manually transcribed.
- The paper builds and every reported number has a matching output file.
