#!/usr/bin/env python3
"""Is the predicted-HB gain in the crash model really about hard braking?

The manuscript adds a predicted hard-braking count to a crash model whose
segment-length coefficient is fixed at 1. That prediction is a function of
geometry and segment length only, so the gain can come from two things that
are not hard braking:

  * the exposure form: the prediction carries log length, so adding it relaxes
    the fixed unit elasticity;
  * geometry: the HB specification holds variables the crash model leaves out.

This script repeats the published contrasts and then adds the same term to
a baseline that already has a free length coefficient, and compares it with
entering the HB specification's extra geometry columns directly. (Adding the
prediction on top of those columns is not identifiable: its log is then almost
an exact linear combination of the other regressors.)

  predHB | fixed exposure               the published contrast
  free exposure | fixed exposure        length alone, no HB information
  predHB | free exposure
  HB geometry | free exposure          same columns, no HB information

The held-out (leave-one-LGA-out) test uses log1p of the prediction and the
in-sample encompassing test uses the raw prediction, as published. Fits must
converge with finite estimates, but unlike hb_search.proxy_validation they are
not rejected for extreme predicted means, because the published fits were not;
max_pred_ratio reports how extreme the HB prediction is.

Usage:
  python -m hb_search.predicted_hb_control --input near_miss_hb_ecf.csv \
      --out runs/predicted_hb_control/one_month
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2
import statsmodels.api as sm

from . import proxy_validation as pv

LENGTH = 'crash_exposure'
LOG_LENGTH = 'log_crash_exposure'
PRED = 'pred_hb'
CRASH_FEATS = ['AADT', 'SL', 'IP', 'MEDSFBar', 'PSDS1T24', 'PSDSNIL',
               'IV_VL', 'RSDSDG10', 'RSDSO', 'RSDSDL5']
HB_FEATS = ['AADT', 'SL', 'NL', 'SKD_SP', 'IC', 'IP', 'PA_COM1', 'PSDSG24',
            'PSDS1T24', 'IV_VL', 'IV_M', 'RSPSDL5', 'RSDSO', 'RSDSDL5']


def models(crash_feats, hb_feats):
    """name -> (features, length coefficient fixed at 1)."""
    c = list(crash_feats)
    union = c + [f for f in hb_feats if f not in c]
    return {
        'fixed': (c, True),
        'fixed+pred': (c + [PRED], True),
        'free': (c + [LOG_LENGTH], False),
        'free+pred': (c + [LOG_LENGTH, PRED], False),
        'free+geometry': (union + [LOG_LENGTH], False),
    }


CONTRASTS = {
    'predHB | fixed exposure': ('fixed+pred', 'fixed'),
    'free exposure | fixed exposure': ('free', 'fixed'),
    'predHB | free exposure': ('free+pred', 'free'),
    'HB geometry | free exposure': ('free+geometry', 'free'),
}


def fit_nb2(df, features, ycol, offset):
    """Best converged NB2 fit over the validator's starts."""
    x = df[features].astype(float)
    mean, sd = x.mean(), x.std(ddof=0).replace(0.0, 1.0)
    design = sm.add_constant(((x - mean) / sd).to_numpy(), has_constant='add')
    y = df[ycol].to_numpy(dtype=float)
    off = _offset(df, offset)
    model = sm.NegativeBinomial(y, design, loglike_method='nb2', offset=off)
    best = None
    for start in pv.nb2_starts(design, y, off):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = model.fit(start_params=start, disp=False, maxiter=1000)
        except Exception:  # singular Hessian or overflow from this start
            continue
        if (res.mle_retvals.get('converged') and np.isfinite(res.llf)
                and np.all(np.isfinite(res.params)) and res.params[-1] > 0
                and (best is None or res.llf > best.llf)):
            best = res
    if best is None:
        raise RuntimeError(f'no converged NB2 fit for {ycol} ~ {features}')
    beta = np.asarray(best.params[:-1])
    return {'features': list(features), 'mean': mean, 'sd': sd, 'beta': beta,
            'alpha': float(best.params[-1]), 'llf': float(best.llf),
            'k': len(best.params), 'offset': offset,
            'bic': -2 * best.llf + len(best.params) * np.log(len(y)),
            'coef': dict(zip(features, beta[1:] / sd.to_numpy()))}


def _offset(df, offset):
    return (np.log(df[LENGTH].to_numpy(dtype=float)) if offset
            else np.zeros(len(df)))


def predict(fit, df):
    z = (df[fit['features']].astype(float) - fit['mean']) / fit['sd']
    eta = (fit['beta'][0] + z.to_numpy() @ fit['beta'][1:]
           + _offset(df, fit['offset']))
    return np.exp(np.clip(eta, -20, 20))


def _add_prediction(train, others, hb_feats, transform=np.log1p):
    """Fit HB on the training rows; add its prediction to every frame."""
    fit = fit_nb2(train, hb_feats, 'HB_Total', True)
    out = []
    for frame in (train, *others):
        frame = frame.copy()
        mu = predict(fit, frame)
        frame[PRED] = transform(mu)
        frame.attrs['max_pred_ratio'] = float(
            mu.max() / train['HB_Total'].max())
        out.append(frame)
    return out


def _with_log_length(df):
    df = df.copy()
    df[LOG_LENGTH] = np.log(df[LENGTH].astype(float))
    return df


def held_out(df, crash_feats, hb_feats, group='lga', return_groups=False):
    """Leave-one-group-out gains; HB and crash models see training rows only."""
    df = _with_log_length(df[df[group].notna()])
    rows = []
    for name, test in df.groupby(group):
        train = df[df[group] != name]
        train, test = _add_prediction(train, [test], hb_feats)
        y = test['ObsCrashes'].to_numpy(dtype=int)
        row = {group: name, 'n': len(test)}
        for model, (feats, offset) in models(crash_feats, hb_feats).items():
            fit = fit_nb2(train, feats, 'ObsCrashes', offset)
            mu = predict(fit, test)
            row[model] = float(pv.nb2_log_score(y, mu, fit['alpha']).sum())
        rows.append(row)
    by_group = pd.DataFrame(rows)
    out = []
    for name, (alt, base) in CONTRASTS.items():
        d = by_group[alt] - by_group[base]
        by_group[name] = d
        out.append({'contrast': name, 'groups': len(d),
                    'groups_positive': int((d > 0).sum()),
                    'mean_gain_per_group': float(d.mean()),
                    'total_gain': float(d.sum()),
                    'gain_per_segment': float(d.sum() / by_group['n'].sum())})
    out = pd.DataFrame(out)
    return (out, by_group) if return_groups else out


def in_sample(df, crash_feats, hb_feats):
    """Full-sample likelihood-ratio and BIC version of the same contrasts."""
    df, = _add_prediction(_with_log_length(df), [], hb_feats,
                          transform=np.asarray)
    fits = {m: fit_nb2(df, feats, 'ObsCrashes', offset)
            for m, (feats, offset) in models(crash_feats, hb_feats).items()}
    out = []
    for name, (alt, base) in CONTRASTS.items():
        a, b = fits[alt], fits[base]
        lr = 2 * (a['llf'] - b['llf'])
        out.append({'contrast': name, 'n': len(df), 'lr': lr,
                    'df': a['k'] - b['k'],
                    'p': float(chi2.sf(max(lr, 0), a['k'] - b['k'])),
                    'delta_bic': a['bic'] - b['bic'],
                    'pred_coef': a['coef'].get(PRED),
                    'length_elasticity': a['coef'].get(LOG_LENGTH, 1.0),
                    'max_pred_ratio': df.attrs['max_pred_ratio']})
    return pd.DataFrame(out)


def load(path):
    df = pd.read_csv(path, low_memory=False)
    for c in sorted(set(CRASH_FEATS) | set(HB_FEATS)):
        # Same convention as run_rp_check.py: absent roadside class is 0.
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
    df[LENGTH] = df['seg_len_km'].astype(float).clip(lower=0.001)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        ap.error('--out must be a new or empty directory')
    df = load(args.input)
    full = in_sample(df, CRASH_FEATS, HB_FEATS)
    oos, by_lga = held_out(df, CRASH_FEATS, HB_FEATS, return_groups=True)
    out.mkdir(parents=True, exist_ok=True)
    full.to_csv(out / 'in_sample.csv', index=False)
    oos.to_csv(out / 'leave_one_lga_out.csv', index=False)
    by_lga.to_csv(out / 'by_lga.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps({
        'input': args.input, 'input_sha256': pv.file_sha256(args.input),
        'rows_in_sample': len(df), 'rows_held_out': int(by_lga['n'].sum()),
        'crash_features': CRASH_FEATS, 'hb_features': HB_FEATS}, indent=2),
        encoding='utf-8')
    print(full.to_string(index=False))
    print(oos.to_string(index=False))


if __name__ == '__main__':
    main()
