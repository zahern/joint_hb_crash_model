"""Held-out incremental crash prediction from observed hard-braking counts.

This intentionally uses a fixed, analyst-declared geometry specification. It is
not a replacement for the repository's feature-search pipeline. All models in
one fold share the same training and test rows. No test crash count is used in
fitting or in a predictor. Run `python -m hb_search.proxy_validation --help`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm


def _hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _fit_predict(train, test, features, ycol, offset_col):
    # Transformations are fitted on the training fold only.
    scaler = StandardScaler()
    xtr = scaler.fit_transform(train[features].to_numpy(dtype=float))
    xte = scaler.transform(test[features].to_numpy(dtype=float))
    xtr = sm.add_constant(xtr, has_constant='add')
    xte = sm.add_constant(xte, has_constant='add')
    result = sm.NegativeBinomial(
        train[ycol].to_numpy(dtype=float), xtr,
        loglike_method='nb2', offset=np.log(train[offset_col].to_numpy(dtype=float))
    ).fit(disp=False, maxiter=500)
    if not result.mle_retvals.get('converged', False):
        raise RuntimeError('Negative Binomial fit did not converge')
    mu = np.asarray(result.predict(xte, offset=np.log(test[offset_col].to_numpy(dtype=float))))
    alpha = float(result.params[-1])
    if not np.isfinite(alpha) or alpha <= 0 or not np.all(np.isfinite(mu)) or np.any(mu <= 0):
        raise RuntimeError('Invalid NB2 prediction or dispersion')
    return mu, alpha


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
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    data = data.iloc[order].reset_index(drop=True)
    split = GroupKFold(n_splits=folds)
    rows = []
    for fold, (it, iv) in enumerate(split.split(data, groups=data[segment]), 1):
        tr, te = data.iloc[it], data.iloc[iv]
        y = te[crash].to_numpy(dtype=int)
        for name, cols in models.items():
            mu, alpha = _fit_predict(tr, te, cols, crash, exposure)
            ll = _score(y, mu, alpha)
            for sid, yi, pred, score in zip(te[segment], y, mu, ll):
                rows.append({'fold': fold, 'segment_id': str(sid), 'model': name,
                             'observed_crashes': int(yi), 'predicted_crashes': float(pred),
                             'log_score': float(score), 'alpha': alpha})
    pred = pd.DataFrame(rows)
    base = pred[pred.model == 'M1_geometry'][['fold', 'segment_id', 'log_score']].rename(columns={'log_score': 'baseline_log_score'})
    paired = pred.merge(base, on=['fold', 'segment_id'], validate='many_to_one')
    paired['delta_log_score'] = paired.log_score - paired.baseline_log_score
    summary = paired.groupby(['model', 'fold'], as_index=False).agg(
        n=('segment_id', 'size'), mean_log_score=('log_score', 'mean'),
        mean_delta_log_score=('delta_log_score', 'mean'),
        mae=('observed_crashes', lambda s: float('nan')))
    # MAE calculated against the matched predictions, not against a fold mean.
    errors = paired.assign(abs_error=(paired.observed_crashes - paired.predicted_crashes).abs())
    mae = errors.groupby(['model', 'fold']).abs_error.mean().rename('mae').reset_index()
    summary = summary.drop(columns='mae').merge(mae, on=['model', 'fold'])
    return paired, summary, {'rows_after_complete_case': len(data), 'models': models,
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
