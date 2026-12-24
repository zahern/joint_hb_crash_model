# Manuscript-driven HB proxy audit and implementation scope

Source reviewed: `preprint_main 2.pdf`, 38 pages. This is a planning/audit PR, not a claim that empirical reruns have passed. No zero-inflated specifications are permitted.

## P0: resolve the primary scientific contradiction
The manuscript reports an in-sample LR 70.4 / delta BIC -61.1 for *geometry-predicted* HB, but observed-HB M2 has five-fold mean log-score gain -0.0000499 and leave-one-LGA-out gain -0.00168; 29 completed grouped spatial repeats have negative pooled gain. Do not call the former proof of observed-telematics value. The free-exposure result (+0.0948) may be exposure-model improvement rather than HB information.

**Required matched experiment** on one frozen covered cohort and identical folds:
- G0: geometry+traffic NB2, fixed crash exposure coefficient 1.
- G1: same, estimated crash exposure elasticity.
- H0: G0 + observed `log1p(HB / measured HB exposure)`.
- H1: G1 + observed `log1p(HB / measured HB exposure)`.
- Primary comparisons H0-G0 and H1-G1; do NOT report H1-G0 as incremental HB value.
- Train-only search, scaling and imputation; log score, calibration, hotspot capture, paired uncertainty, and per-LGA results; no zero-coverage-as-zero-HB coding.
- Sensitivity: short zero-HB segments, fleet mix, coverage propensity, HB severity tiers, crash/HB horizon mismatch.

## P0: package and HPC reproducibility
The existing `mcr_latest.sh` upgrades a shared Conda environment and permits `UNVERIFIED-OK` when PyPI is unreachable; neither guarantees latest during a reproducible run. A new `scripts/verify_mcr_release.py` performs a fail-closed exact installed-distribution check against PyPI or an explicitly supplied expected version. It does **not** install or upgrade MetaCount, and does not establish that RP APIs work. Prepare an isolated environment before PBS submission, install the resolved latest PyPI wheel, record wheel SHA256, freeze environment, then run this preflight at job start and end. Reject unverified/offline latest claims. Compare all arms with one immutable engine. Coordinate API/RP tests with `zahern/MetaCount` issue #75.

## P0: random-parameter and search acceptance
- Keep fixed, independent RP and correlated RP NB2; exclude ZI genes.
- Actual installed-wheel API integration; synthetic known-zero/nonzero RP SD recovery; 200/500/1000 draws, independent seeds, covariance PSD, convergence/Hessian/SE and finite held-out predictions.
- Use boundary-aware bootstrap for variance-component tests; no naive chi-square inference.
- Report all RP failures and REJECT statuses; a large LR is not a valid accepted RP specification.
- Multi-seed (at least five) independent structure searches for each response, with candidate/failed masks, significance thresholds, stable features, held-out comparison and exact manifest. Single-run plateau is not global optimality.

## P1: copula, spatial and EB evidence
- Keep tail-safe IFM and distinguish it from package-native joint MLE. Copula comparisons must share observations, marginal fits, offsets and independence likelihood. Do not delete `run_rp_check.py` while `copula_refresh.py` imports its features.
- Copula dependence is not prospective HB proxy validation. Retain severity margin caveats and the Extreme mixture positive delta BIC.
- Network cross-K results at 1 km and global sup-test are not significant at 0.05; report null result, not spatial proof.
- EB posterior uses own crash count: retrospective ranking only, never a forecast.

## P1: manuscript corrections (preprint_main.tex)
- Abstract, Results 5.1, Discussion and Conclusion: distinguish predicted-HB LR from observed-HB held-out negative result; make exposure-identification the primary scientific test.
- Replace PRO/CON voting with hypothesis-specific evidence; Table 21 says 8/5/1 while Table 22 says 7/4/1.
- Main Methods: add complete notation and explicit bilevel search decisions (inclusion, fixed/RP/correlated roles, distributions, offsets, significance/admissibility, nested validation). Keep full derivation in supplement.
- Reconcile 6,624 event-matched segments, 7,147 LGA-labelled/covered segments, and 3,633 uncovered/unlabelled; do not conflate coverage and geography.
- Correct claim that geometry-predicted HB 'tells the crash model how vehicles brake': a function of geometry alone cannot independently convey observed braking without out-of-fold telematics-derived information.
- Reconcile temporal/operational intervention claims with lack of timestamped crash validation.
- Regenerate tables from audited manifests, avoid manually edited statistics, inspect final PDF visually.

## Evidence gates
PASS only if source SHA256, Git commit, exact installed wheel, cohort membership, offsets, seeds, fold IDs, convergence, significance and held-out metrics are archived. Mark each test PASS/FAIL/BLOCKED/NOT_RUN. No manuscript claim should be upgraded based on a queued job, passing syntax check or in-sample likelihood improvement.
