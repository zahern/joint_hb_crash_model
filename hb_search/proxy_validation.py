"""Held-out incremental crash prediction from observed hard-braking counts.

This intentionally uses a fixed, analyst-declared geometry specification. It is
not a replacement for the repository's feature-search pipeline. All models in
one fold share the same training and test rows. No test crash count is used in
fitting or in a predictor. Run `python -m hb_search.proxy_validation --help`.

Folds come from `hb_search/folds.py` and are assigned by segment ID, so the
split is reproducible and auditable. Feature scaling uses the training fold
only. The input HB columns must be exposure-normalised rates; segments without
telematics coverage must have missing values, not zero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom
import statsmodels.api as sm

try:  # imported as part of the hb_search package
    from . import folds as F
except ImportError:  # imported flat with hb_search/ on sys.path
    import folds as F


def _hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


# Fit-stability limits. A fit that breaks these rules is rejected. If no
# ordinary fit is stable, refit with standardized predictors clipped to a
# bounded range so extreme test-only rate outliers cannot dominate a fold.
FEATURE_Z_CLIP = 5.0
MAX_TEST_Z = 10.0
MAX_COEF = 10.0
MAX_ALPHA = 1e4
MAX_PRED_RATIO = 25.0
MAX_CONDITION = 1e8


def _standardized(train, test, features):
    # Transformations are fitted on the training fold only.
    mean = train[features].astype(float).mean()
    sd = train[features].astype(float).std(ddof=0).replace(0.0, 1.0)
    ztr = ((train[features].astype(float) - mean) / sd).to_numpy(dtype=float)
    zte = ((test[features].astype(float) - mean) / sd).to_numpy(dtype=float)
    return ztr, zte


def _fit_candidates(ztr, zte, y, off_tr, off_te, limit_pred):
    # Zero-variance predictors in this training fold carry no information.
    active = np.any(ztr != 0, axis=0)
    if not active.any():
        return None, 'all predictors are constant in the training fold'
    ztr = ztr[:, active]
    zte = zte[:, active]
    xtr = sm.add_constant(ztr, has_constant='add')
    xte = sm.add_constant(zte, has_constant='add')
    model = sm.NegativeBinomial(y, xtr, loglike_method='nb2', offset=off_tr)
    # The default Poisson start can overflow on heavy-tailed crash counts.
    # Try it, then fall back to explicit moment-based starts for alpha.
    mean_y = float(np.mean(y))
    var_y = float(np.var(y))
    alpha0 = max((var_y - mean_y) / max(mean_y ** 2, 1e-12), 0.05)
    start_beta = np.zeros(xtr.shape[1])
    start_beta[0] = np.log(max(mean_y, 1e-6)) - float(np.mean(off_tr))
    candidates = [None]
    for a0 in (alpha0, 1.0, 3.0):
        candidates.append(np.r_[start_beta, a0])
    best = None
    last_reason = 'no candidate converged'
    for sp in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = model.fit(start_params=sp, disp=False, maxiter=500)
        except Exception as exc:  # singular Hessian / overflow
            last_reason = f'fit error: {exc}'
            continue
        pars = np.asarray(res.params, dtype=float)
        alpha = float(pars[-1])
        if not np.all(np.isfinite(pars)) or not np.isfinite(alpha):
            last_reason = 'non-finite parameters'
            continue
        if alpha <= 0 or alpha > MAX_ALPHA:
            last_reason = f'alpha outside stable range: {alpha}'
            continue
        if not np.isfinite(res.llf):
            last_reason = 'non-finite log likelihood'
            continue
        if not bool(res.mle_retvals.get('converged', False)):
            last_reason = 'fit did not converge'
            continue
        if np.max(np.abs(pars[1:-1])) > MAX_COEF:
            last_reason = 'standardized coefficient exceeds stability limit'
            continue
        try:
            bse = np.asarray(res.bse, dtype=float)
        except Exception:
            bse = np.array([np.nan])
        if not np.all(np.isfinite(bse)):
            last_reason = 'non-finite standard errors'
            continue
        cond = np.linalg.cond(xtr)
        if not np.isfinite(cond) or cond > MAX_CONDITION:
            last_reason = f'ill-conditioned design matrix: cond={cond}'
            continue
        mu_tr = np.asarray(res.predict(xtr, offset=off_tr), dtype=float)
        mu_te = np.asarray(res.predict(xte, offset=off_te), dtype=float)
        if (not np.all(np.isfinite(mu_tr)) or np.any(mu_tr <= 0)
                or not np.all(np.isfinite(mu_te)) or np.any(mu_te <= 0)):
            last_reason = 'non-finite or non-positive prediction'
            continue
        if float(np.max(mu_te)) > MAX_PRED_RATIO * limit_pred:
            last_reason = 'predicted mean exceeds stability limit'
            continue
        score = float(res.llf)
        if best is None or score > best[0]:
            best = (score, mu_te, alpha)
    return best, last_reason


def _fit_predict(train, test, features, ycol, offset_col):
    """Fit NB2, reject unstable fits, and return (mu_test, alpha, stabilized)."""
    ztr_raw, zte_raw = _standardized(train, test, features)
    y = train[ycol].to_numpy(dtype=float)
    off_tr = np.log(train[offset_col].to_numpy(dtype=float))
    off_te = np.log(test[offset_col].to_numpy(dtype=float))
    limit_pred = max(1.0, float(np.max(y)))
    best = None
    last_reason = 'not attempted'
    if float(np.max(np.abs(zte_raw))) <= MAX_TEST_Z:
        best, last_reason = _fit_candidates(
            ztr_raw, zte_raw, y, off_tr, off_te, limit_pred)
    else:
        last_reason = (
            'test predictor exceeds training support: max |z|='
            f'{float(np.max(np.abs(zte_raw))):.1f} > {MAX_TEST_Z:.1f}')
    stabilized = False
    if best is None:
        # Stabilized fallback: bound predictors in both fit and prediction.
        ztr = np.clip(ztr_raw, -FEATURE_Z_CLIP, FEATURE_Z_CLIP)
        zte = np.clip(zte_raw, -FEATURE_Z_CLIP, FEATURE_Z_CLIP)
        best, fallback_reason = _fit_candidates(
            ztr, zte, y, off_tr, off_te, limit_pred)
        if best is None:
            raise RuntimeError(
                'No stable Negative Binomial fit: '
                f'{last_reason}; stabilized retry: {fallback_reason}')
        stabilized = True
    return best[1], best[2], stabilized


def _score(y, mu, alpha):
    size = 1.0 / alpha
    p = size / (size + mu)
    return nbinom.logpmf(y, size, p)


def validate(df, geometry, crash, hb, tiers, exposure, segment, folds, seed):
    # A segment without telematics coverage must not be interpreted as zero HB.
    needed = [segment, crash, hb, exposure] + geometry + tiers
    if len(set(needed)) != len(needed):
        raise ValueError('Column names must be unique across roles')
    missing = sorted(set(needed) - set(df.columns))
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    data = df[needed].copy()
    for col in needed[1:]:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data[exposure] > 0) & (data[crash] >= 0) & (data[hb] >= 0)]
    for tier in tiers:
        data = data[data[tier] >= 0]
    if data[segment].isna().any() or data[segment].duplicated().any():
        raise ValueError('Each segment ID must be present exactly once')
    if not np.allclose(data[crash], np.rint(data[crash])):
        raise ValueError('Crash response must contain integer counts')
    if len(data) < folds or data[segment].nunique() < folds:
        raise ValueError('Insufficient complete segments for folds')
    if not geometry:
        raise ValueError('At least one geometry/traffic predictor is required')
    # HB exposure is a distinct denominator from the crash offset. These rates
    # are computed in the input data and must already reflect fleet coverage.
    models = {'M1_geometry': geometry, 'M2_observed_HB': geometry + [hb]}
    if tiers:
        models['M3_severity'] = geometry + tiers
    # Deterministic fold membership by segment ID (hb_search/folds.py).
    fold_tbl = F.assign_folds(data[[segment]], k=folds, seed=seed,
                              id_col=segment)
    data = data.merge(fold_tbl, on=segment, how='left', validate='one_to_one')
    if data['fold'].isna().any():
        raise ValueError('Fold assignment left segments without a fold')
    data['fold'] = data['fold'].astype(int)
    rows = []
    for fold in range(folds):
        te = data[data['fold'] == fold]
        tr = data[data['fold'] != fold]
        if len(te) == 0 or len(tr) == 0:
            raise ValueError(f'Empty train or test fold {fold}')
        y = te[crash].to_numpy(dtype=int)
        for name, cols in models.items():
            mu, alpha, stabilized = _fit_predict(tr, te, cols, crash, exposure)
            ll = _score(y, mu, alpha)
            for sid, yi, pred, score in zip(te[segment], y, mu, ll):
                rows.append({'fold': fold + 1, 'segment_id': str(sid),
                             'model': name,
                             'observed_crashes': int(yi),
                             'predicted_crashes': float(pred),
                             'log_score': float(score), 'alpha': alpha,
                             'fit_stabilized': int(stabilized)})
    pred = pd.DataFrame(rows)
    base = pred[pred.model == 'M1_geometry'][
        ['fold', 'segment_id', 'log_score']].rename(
        columns={'log_score': 'baseline_log_score'})
    paired = pred.merge(base, on=['fold', 'segment_id'], validate='many_to_one')
    paired['delta_log_score'] = paired.log_score - paired.baseline_log_score
    paired['abs_error'] = (
        paired.observed_crashes - paired.predicted_crashes).abs()
    summary = paired.groupby(['model', 'fold'], as_index=False).agg(
        n=('segment_id', 'size'),
        mean_log_score=('log_score', 'mean'),
        mean_delta_log_score=('delta_log_score', 'mean'),
        mae=('abs_error', 'mean'))
    stabilized_fits = sorted({
        f"{row['model']}:fold{row['fold']}"
        for _, row in paired[paired.fit_stabilized == 1].iterrows()})
    return paired, summary, {'rows_after_complete_case': len(data),
                             'models': models,
                             'fold_source': 'hb_search.folds.assign_folds',
                             'stabilized_fits': stabilized_fits,
                             'fit_stability': {
                                 'max_test_z': MAX_TEST_Z,
                                 'clip_z': FEATURE_Z_CLIP,
                                 'max_coef': MAX_COEF,
                                 'max_alpha': MAX_ALPHA,
                                 'max_pred_ratio': MAX_PRED_RATIO,
                                 'max_condition': MAX_CONDITION,
                                 'rule': ('Reject non-converged, non-finite, ill-conditioned, '
                                          'or extrapolating fits; if no stable fit remains, '
                                          'refit with standardized predictors clipped to '
                                          '+/-clip_z SD.'),
                             },
                             'note': 'HB columns must be exposure-normalised rates; missing coverage rows excluded'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--geometry', required=True, help='Comma-separated fixed road/traffic columns')
    ap.add_argument('--crash', default='ObsCrashes')
    ap.add_argument('--hb', required=True, help='Observed exposure-normalised HB rate column')
    ap.add_argument('--tiers', default='', help='Comma-separated exposure-normalised severity rates')
    ap.add_argument('--exposure', required=True, help='Positive crash exposure denominator, e.g. segment length')
    ap.add_argument('--segment', default='segment_id')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args(argv)
    if args.folds < 2:
        ap.error('--folds must be >=2')
    geometry = [s.strip() for s in args.geometry.split(',') if s.strip()]
    tiers = [s.strip() for s in args.tiers.split(',') if s.strip()]
    source = Path(args.input)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        ap.error('Output directory must be empty to prevent stale results')
    df = pd.read_csv(source)
    paired, summary, metadata = validate(df, geometry, args.crash, args.hb, tiers,
                                         args.exposure, args.segment, args.folds, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / 'proxy_oos_predictions.csv', index=False)
    summary.to_csv(out / 'proxy_oos_folds.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps({**metadata, 'input': str(source),
        'sha256': _hash(source), 'seed': args.seed, 'folds': args.folds,
        'crash': args.crash, 'hb': args.hb, 'tiers': tiers, 'exposure': args.exposure,
        'python': sys.version, 'pandas': pd.__version__, 'statsmodels': sm.__version__},
        indent=2), encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
