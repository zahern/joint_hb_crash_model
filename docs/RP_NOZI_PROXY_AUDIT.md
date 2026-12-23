# RP and HB proxy audit: no zero-inflated models

## Explicit modelling decision
Use NB2 fixed/random/correlated-random parameters; **exclude zero-inflated specifications** from candidate search and manuscript claims. Zero counts remain legitimate NB2 observations. No telematics coverage is missing rather than zero.

## Current code findings
- `run_rp_check.py` calls `nearmiss_hb_analysis.fit_model` with `rdm_terms` and `rdm_cor_terms` and 200 draws, for HB and crashes. This is a real RP fitting path, not dead code.
- `copula_refresh.py` imports `HB_FEATS` and `CRASH_FEATS` from `run_rp_check.py`, so deleting that file breaks the refreshed copula pipeline.
- `copula_extensions.py`, `copula_rp_tiers.py`, `joint_hb_crash.py`, `eb_searched_rp.py` and `refit_significant.py` also reference RP fit paths. Dead RP-margin *copula branches* must be separated from live RP *marginal count models*.
- `run_rp_check.py` uses a plain chi-square LR reference for variance components at a zero boundary. That reference is not generally valid; replace with a parametric bootstrap under the fixed-effect null or an appropriate boundary-aware test before quoting p-values.
- The RP check reports SD significance counts but does not enforce convergence, finite Hessian/SE, positive dispersion, seed/draw stability or a same-cohort predictive comparison as a write gate.

## Model C, to be estimated
Crash NB2: `log(mu_Ci) = log(E_Ci) + beta0 + x_i beta + gamma log(1 + H_i/E_Hi)`. `H_i` is observed HB, not geometry-predicted HB; `E_Hi` is measured telematics exposure, not automatically AADT. `E_Ci` is a separate crash exposure. The new helper `hb_search/hb_proxy_terms.py` constructs this covariate and flags absent coverage. It does not fit a model itself. M1 excludes gamma; M2 includes gamma. Search other terms only on training folds; evaluate M1/M2 on identical held-out segments. Gamma's sign, uncertainty and held-out gain must be reported even if non-significant.

## Mandatory RP acceptance before results
1. Fit identical NB2 fixed and RP specifications on synthetic and real cohorts with verified MCR distribution version and explicit `zero_inflation=False` or equivalent documented configuration.
2. Validate RP parameter count, distribution roles, covariance positive definiteness, draw stability (e.g., 200/500/1000), independent seeds, gradient/Hessian diagnostics and finite predictions.
3. Test known zero-variance and nonzero-variance synthetic cases. Compare RP vs fixed by BIC, bootstrap LR and held-out NB log score, not naive chi-square alone.
4. Verify `MCR_VERSION`, installed distribution metadata, actual module path and SHA of wheel before every PBS run. A latest-version check alone does not prove RP functionality.
5. Preserve current outputs as historical until all checks pass. Do not delete live RP model code to remove dead RP copula branches.

## Status
This patch adds an HB exposure helper, tests and audit; it does **not** claim a successful real MCR RP fit or a completed HPC run. Existing fitting scripts remain unchanged until the actual installed MCR API and cohort are validated.
