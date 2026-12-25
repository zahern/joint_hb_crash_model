#!/usr/bin/env python3
"""Can the random-parameter fit recover a known standard deviation?

Simulates NB2 counts with one normal random coefficient whose SD is zero or
clearly positive, then fits the fixed and random models with
nearmiss_hb_analysis.fit_model, the path the paper uses. Every cell (true SD x
draws) gets a verdict; REJECT cells are reported, never dropped.

A cell is accepted only if it has at least 5 seeds, every fit converged with
finite standard errors, and
  true SD > 0:  the mean estimate is within 25% of the truth and the
                boundary-aware LR test detects it (p < 0.05) in every seed;
  true SD = 0:  the LR test rejects in at most one seed.

Usage:
  python rp_recovery_check.py --out runs/rp_recovery --workers 8
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

# Import JAX before numpy/pandas/MCR on Windows (DLL load order).
import jax  # noqa: F401
import numpy as np
import pandas as pd

MIN_SEEDS = 5
TOLERANCE = 0.25


def simulate(n, true_sd, seed, alpha=0.5):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    log_len = rng.normal(0, 0.5, n)
    beta = 0.4 + true_sd * rng.normal(size=n)
    mu = np.exp(0.7 + beta * x1 + 0.3 * x2 + log_len)
    y = rng.poisson(mu * rng.gamma(1 / alpha, alpha, n))
    return pd.DataFrame({'x1': x1, 'x2': x2, 'log_len': log_len, 'y': y})


def run_cell(job):
    n, true_sd, draws, seed = job
    from nearmiss_hb_analysis import fit_model
    from rp_boundary import rp_lr_test
    df = simulate(n, true_sd, seed)
    row = {'n': n, 'true_sd': true_sd, 'draws': draws, 'seed': seed}
    try:
        fixed = fit_model(df, ['x1', 'x2'], 'y', 'log_len', label='fixed',
                          draws_R=draws)
        rand = fit_model(df, ['x1', 'x2'], 'y', 'log_len', label='random',
                         rdm_terms=['x1:normal'], draws_R=draws)
        table = rand['coef_table']
        sd = table[table['Variable'].str.startswith('RND sd(')].iloc[0]
        test = rp_lr_test(fixed['ll'], rand['ll'], fixed['k'], rand['k'],
                          ['x1:normal'], None)
        # x1 is standardised inside fit_model; undo its sample SD.
        scale = float(df['x1'].std(ddof=0))
        # A collapsed SD sits at a flat boundary, so its own SE may not exist.
        others = np.delete(np.asarray(rand['se'], dtype=float), sd.name)
        row.update(converged=bool(fixed['converged'] and rand['converged']),
                   se_finite=bool(np.isfinite(others).all() and
                                  (true_sd == 0 or np.isfinite(sd['Std.Err']))),
                   sd_hat=float(sd['Estimate']) / scale,
                   sd_se=float(sd['Std.Err']) / scale,
                   lr=float(test['lr']), lr_p=float(test['p']), error='')
    except Exception as exc:  # recorded, and the cell is then rejected
        row.update(converged=False, se_finite=False, sd_hat=np.nan,
                   sd_se=np.nan, lr=np.nan, lr_p=np.nan, error=repr(exc))
    return row


def judge(df):
    out = []
    for (true_sd, draws), g in df.groupby(['true_sd', 'draws']):
        detected = int((g['lr_p'] < 0.05).sum())
        why = []
        if g['seed'].nunique() < MIN_SEEDS:
            why.append(f'fewer than {MIN_SEEDS} seeds')
        if not g['converged'].all():
            why.append('non-converged fit')
        if not g['se_finite'].all():
            why.append('non-finite SE')
        if true_sd > 0:
            if abs(g['sd_hat'].mean() - true_sd) > TOLERANCE * true_sd:
                why.append('SD not recovered')
            if detected < len(g):
                why.append('heterogeneity missed')
        elif detected > 1:
            why.append('heterogeneity invented')
        out.append({'true_sd': true_sd, 'draws': draws, 'seeds': len(g),
                    'mean_sd_hat': g['sd_hat'].mean(),
                    'sd_of_sd_hat': g['sd_hat'].std(ddof=1),
                    'lr_detections': detected,
                    'verdict': 'REJECT' if why else 'ACCEPT',
                    'reasons': '; '.join(why)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--true-sd', type=float, nargs='+', default=[0.0, 0.6])
    ap.add_argument('--draws', type=int, nargs='+', default=[200, 500, 1000])
    ap.add_argument('--seeds', type=int, default=MIN_SEEDS)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        ap.error('--out must be a new or empty directory')
    jobs = [(args.n, sd, r, s) for sd in args.true_sd for r in args.draws
            for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(run_cell, jobs):
            rows.append(row)
            print({k: row[k] for k in ('true_sd', 'draws', 'seed', 'sd_hat',
                                       'lr_p', 'error')}, flush=True)
    import mcr_provenance as MP
    fits = pd.DataFrame(rows)
    verdict = judge(fits)
    out.mkdir(parents=True, exist_ok=True)
    fits.to_csv(out / 'fits.csv', index=False)
    verdict.to_csv(out / 'verdict.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps(
        {**vars(args), **MP.engine()}, indent=2), encoding='utf-8')
    print(verdict.to_string(index=False))
    return 0 if (verdict['verdict'] == 'ACCEPT').all() else 1


if __name__ == '__main__':
    raise SystemExit(main())
