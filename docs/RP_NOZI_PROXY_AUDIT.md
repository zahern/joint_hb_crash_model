# RP and HB proxy audit: no zero-inflated models

## Explicit modelling decision
Use NB2 fixed/random/correlated-random parameters; **exclude zero-inflated specifications** from candidate search and manuscript claims. Zero counts remain legitimate NB2 observations. No telematics coverage is missing, not a zero.

## Current code findings
- `run_rp_check.py` calls `nearmiss_hb_analysis.fit_model` with `rdm_terms` and `rdm_cor_terms` and 200 draws, for HB and crashes. This is a real RP fitting path, not dead code.
- `copula_refresh.py` imports `HB_FEATS` and `CRASH_FEATS` from `run_rp_check.py`, so deleting that file breaks the refreshed copula pipeline.
- `copula_extensions.py`, `copula_rp_tiers.py`, `joint_hb_crash.py`, `eb_searched_rp.py` and `refit_significant.py` also reference RP fit paths. Dead RP-margin *copula branches* must be separated from live RP *marginal count models*.
- `run_rp_check.py` uses a plain chi-square LR reference for variance components at a zero boundary. That reference is not generally valid; replace with a parametric bootstrap under the fixed-effect null or an appropriate boundary-aware test before quoting p-values.
- The RP check reports SD significance counts but does not enforce convergence, finite Hessian/SE, positive dispersion, seed/draw stability or a same-cohort predictive comparison as a write gate.
- In installed `metacountregressor 1.0.227`, `build_model_from_manual_spec` is in `metacountregressor.main_hpc_lc_patch` after `_metacount_source.activate()`, not a top-level export. The contract test uses that path.

## Model C, to be estimated
Crash NB2: `log(mu_Ci) = log(E_Ci) + beta0 + x_i beta + gamma log(1 + H_i/E_Hi)`. `H_i` is observed HB, not geometry-predicted HB; `E_Hi` is the observed telematics exposure denominator and `E_Ci` is the separate crash exposure (`crash_exposure`). The existing `hb_search/prepare_proxy_validation_input.py` supplies the coverage flag (`telematics_coverage`), missing-coverage NaN handling and `log1p_hb_per_km` feature. `hb_search/hb_proxy_terms.py` only adds the feature-list contract over that preparation; it does not infer coverage from exposure. M1 excludes gamma; M2 includes gamma. Search other terms only on training folds; evaluate M1/M2 on identical held-out segments. Gamma's sign, uncertainty and held-out gain must be reported even if non-significant.

## Mandatory RP acceptance before results
1. Fit identical NB2 fixed and RP specifications on synthetic and real cohorts with verified MCR distribution version and explicit `zero_inflation=False` or equivalent documented configuration.
2. Validate RP parameter count, distribution roles, covariance positive definiteness, draw stability (e.g., 200/500/1000), independent seeds, gradient/Hessian diagnostics and finite predictions.
3. Test known zero-variance and nonzero-variance synthetic cases. Compare RP vs fixed by BIC, bootstrap LR and held-out NB log score, not naive chi-square alone.
4. Verify `MCR_VERSION`, installed distribution metadata, actual module path and SHA of wheel before every PBS run. A latest-version check alone does not prove RP functionality.
5. Preserve current outputs as historical until all checks pass. Do not delete live RP model code to remove dead RP copula branches.

## Status
This patch adds the Model C preparation contract and real fixed/random-parameter contract checks. The contract test builds NB2 specs with fixed, independent-RP and correlated-RP blocks through the installed MCR API, fits fixed and correlated-RP synthetic models (including the full production-role crash NB2 specification), and checks finite standard errors, finite positive predictions and positive-definite Cholesky covariance. It reuses the existing telematics preparation and held-out validator for Model C, including the existing validator tests, so missing telematics coverage stays missing rather than becoming zero HB. `hb_search/proxy_validation.py` now has a `validate_model_c` entry point and `--model-c` CLI mode. M1 and M2 are checked to use the same complete-case held-out segment IDs, and both use `log(crash_exposure)` as the offset. M2's raw-scale HB coefficient is reported per fold as `gamma` with its standard error, z and p, and the manifest records the paired held-out M2 minus M1 log-score gain. It does **not** claim a successful real-cohort HPC RP fit or a completed HPC RP run. Existing RP fitting scripts remain unchanged until the installed MCR API and cohort are validated.
