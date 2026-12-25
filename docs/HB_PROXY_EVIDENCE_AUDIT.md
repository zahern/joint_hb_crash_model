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

## Status, 25 December 2026

All runs below are local except the release preflight, which passed on Aqua (job 31190592, 25 December 2026).

### New finding: the predicted-HB gain is an exposure correction
The predicted-HB count contains segment length, and the crash models fix the length coefficient at 1 (estimated: 0.52). `hb_search/predicted_hb_control.py` reproduces the published full-year encompassing test exactly (LR 70.43, delta BIC -61.14) and then frees length:

| Term added | LR | delta BIC | Leave-one-LGA-out delta LL per LGA |
|---|---|---|---|
| Predicted HB, length fixed at 1 | 70.4 | -61.1 | +56.8 (11/11) |
| Free length only, no HB | 2021.9 | -2012.6 | +63.1 (11/11) |
| Predicted HB, length free | 3.2 (p = 0.07) | +6.1 | -0.8 (4/11) |

The published transfer figure (+61.5, 9/11) comes from the one-month table and the MCR fits; the statsmodels refit gives +56.4 on that table (11/11) and -0.002 (7/11) with length free. On the one-month table the in-sample LR with length free is 13.9 (delta BIC -4.6), so a small in-sample term remains there with no held-out gain.

### Matched four-arm experiment (7,147 covered segments)
Held-out log-score gain per segment, `runs/proxy_four_arm`:

| Contrast | Random 5-fold (30 repeats) | LGA-grouped (29 of 30 completed) | Leave-one-LGA-out | 95% interval, resampling LGAs |
|---|---|---|---|---|
| H0-G0 | +0.0005 (27 positive) | -0.0017 (0) | -0.0017 (4/11) | -0.0047 to +0.0007 |
| H1-G1 | +0.0024 (30) | +0.0023 (27) | +0.0021 (9/11) | -0.0042 to +0.0067 |
| G1-G0 | +0.0945 (30) | +0.0976 (29) | +0.0971 (11/11) | +0.0674 to +0.1356 |

Grouped seed 63 failed the stability gate, as in PR #16. The clipped fallback was used in 168 of 1,224 fits, all in the region-held-out schemes.

### Braking threshold (exploratory)
The total is 99.6% Candidate events. `--threshold` in `hb_search/proxy_four_arm.py` swaps in one tier's rate on the same rows and folds (`runs/threshold_four_arm`). H1-G1, leave-one-LGA-out, per segment x10^-3; p is an exact sign-flip test over 11 LGAs, unadjusted:

| Rate | Gain [95%, resampling LGAs] | LGAs > 0 | p |
|---|---|---|---|
| All hard braking | +2.1 [-4.2, +6.7] | 9/11 | 0.474 |
| Critical-Likely | +5.8 [+3.2, +9.0] | 10/11 | 0.005 |
| Extreme | +5.3 [+0.6, +8.4] | 10/11 | 0.097 |
| Critical-Likely minus all hard braking | +3.7 [+0.5, +8.5] | 7/11 | 0.077 |

Critical-Likely has a held-out gain; that it beats the total is not established. With length fixed at 1, no tier gains when LGAs are held out. The comparison was made after the total's result was known.

`--crash-search runs/threshold_search/searches.csv` repeats this with the crash variables selected by the new search (`runs/threshold_searched_crash`, leave-one-LGA-out only). Critical-Likely: +5.5 [+3.1, +8.6], 10/11, p = 0.003. Total: +2.0 [-3.3, +6.2], 9/11, p = 0.433. Critical-Likely minus total: +3.4 [+0.4, +8.1], 8/11, p = 0.067. Critical-Likely on top of the total: +2.1 [-0.1, +5.4], p = 0.132. The variables were selected on all covered segments, so this is a sensitivity check, not a nested validation.

### Repeated feature search
Covered segments, length estimated, five seeds (`runs/threshold_search`, `tab_threshold_search.tex`):

| | All hard braking | Critical-Likely |
|---|---|---|
| Shared with the crash model | 7 of 16 (0.44) | 7 of 13 (0.54) |
| Its variables fitted to crashes, delta BIC | +62.7 | +99.1 |
| Crash variables fitted to it, delta BIC | +254.1 | +68.9 |

The published 0.27 is for condensed specifications. The published search winners before condensing share 7 of 17 (0.41), which is the like-for-like comparison: for the total, freeing length and dropping uncovered segments barely changes the overlap. The two measures disagree on whether Critical-Likely is structurally closer to crashes.

### Checklist
| Item | Status | Evidence |
|---|---|---|
| Four arms on one cohort and identical folds | PASS | `hb_search/proxy_four_arm.py`; H1-G0 is refused in code |
| Paired uncertainty, per-LGA results | PASS | table above; `leave_one_lga_out.csv` |
| Search and imputation inside training folds | NOT_RUN | geometry fixed in advance from a full-data search; only scaling is train-only |
| Calibration and hotspot capture for the four arms | NOT_RUN | |
| Sensitivity: severity tiers | PASS | table above |
| Sensitivity: fleet mix, coverage propensity, horizon | NOT_RUN | zero-HB and short segments: see PR #16 diagnostics |
| HB exposure from measured travel | BLOCKED | no fleet denominator in the prepared table; segment length used |
| Fail-closed version, wheel hash, start/end check | PASS | `scripts/verify_mcr_release.py`; the committed version had a placeholder PyPI host and could never reach the index |
| Isolated environment on the HPC | PASS | `run_mcr_preflight.pbs`, Aqua job 31190592, exit 0: wheel 1.0.231 verified at start and end, RP API test passed, all six SD-recovery cells accepted |
| RP API on the clean 1.0.231 wheel | PASS | `hb_search.test_hb_proxy_rp_contract`, local |
| Zero/nonzero SD recovery, 200/500/1000 draws, 5 seeds | PASS | `runs/rp_recovery`, one independent normal RP, n = 2000 |
| Recovery with a correlated RP block | NOT_RUN | |
| Bootstrap for variance components | NOT_RUN | chi-bar-square reference in `rp_boundary.py` is used instead |
| Five-seed feature searches, total and Critical-Likely HB and crashes | PASS | `runs/threshold_search`, Aqua job 31191878, exit 0: all five seeds agree for each response and all 15 winners match the metacountregressor 1.0.231 refit. Overlap with the crash model (Jaccard): total 0.44, Critical-Likely 0.54; transfer to crashes costs +62.7 and +99.1 BIC. Random-parameter roles not searched; selection uses all covered segments |
| Receipts name the code that ran | PASS for new tables | `_metacount_source.py` runs a local checkout ahead of the wheel; receipts written on the PC before today do not record this and cannot be corrected without a rerun |
| Copula dependence with length free | PASS | `runs/copula_exposure_check`; it survives. On covered segments the one-month Kimeldorf LR is 176.9 (fixed) and 264.3 (free), against 673.4 published on all segments |
| Overlap and spec transfer with length free and covered rows only | PASS | `runs/threshold_search`; full search winners, not condensed |
| Severity-tier copulas and proportionality with length free and covered rows only | NOT_RUN | stated as a limitation |
| Manuscript corrections | DRAFTED, not in this PR | predicted and observed HB separated; votes removed; counts reconciled; cross-K null stated; EB called retrospective; intervention schedule withdrawn; notation and bilevel program in Supplement S1 |

`mcr_latest.sh` still installs its pin (1.0.227) into the shared environment and still accepts `MCR_ALLOW_UNVERIFIED=1`; the production PBS jobs were not changed.
