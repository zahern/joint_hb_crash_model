#!/usr/bin/env python3
"""Does the HB--crash copula dependence survive a free length coefficient?

Both published margins fix the segment-length coefficient at 1. If the true
elasticity is lower, both margins over-predict long segments and under-predict
short ones together, and that shared error appears as positive dependence.
This refits the same margins with length fixed and free, then fits the copula
with the tail-safe likelihood in copula_numerics.

Usage:
  python -m hb_search.copula_exposure_check --input near_miss_hb_ecf.csv \
      --out runs/copula_exposure_check/one_month.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import copula_numerics as cn
from . import predicted_hb_control as pc

# The Gaussian family is left out: its bounded search returned a likelihood
# below independence on the full-year covered cohort, so it is not reportable.
FAMILIES = {
    'Frank': (cn.frank_cop, (-30.0, 30.0), (0.5, 2.0, 5.0)),
    'Kimeldorf--Sampson': (cn.clayton_cop, (1e-4, 20.0), (0.1, 0.5, 1.5)),
}


def _mid_pit(y, mu, alpha):
    upper, lower = cn.nb_cdf(y, mu, alpha), cn.nb_cdf(y - 1, mu, alpha)
    return (upper + np.where(y > 0, lower, 0.0)) / 2


def compare(df, hb_feats, crash_feats, families=tuple(FAMILIES)):
    df = pc._with_log_length(df)
    rows = []
    for label, offset in (('fixed at 1', True), ('free', False)):
        extra = [] if offset else [pc.LOG_LENGTH]
        args, pits, elasticity = [], [], []
        for feats, col in ((hb_feats, 'HB_Total'),
                           (crash_feats, 'ObsCrashes')):
            fit = pc.fit_nb2(df, list(feats) + extra, col, offset)
            y, mu = df[col].to_numpy(dtype=float), pc.predict(fit, df)
            args.extend(cn.nb_margins(y, mu, fit['alpha']))
            pits.append(_mid_pit(y, mu, fit['alpha']))
            elasticity.append(fit['coef'].get(pc.LOG_LENGTH, 1.0))
        rho = float(spearmanr(*pits)[0])
        for name in families:
            cop, bounds, starts = FAMILIES[name]
            fit = cn.ifm_fit(*args, cop, bounds, starts)
            lr = fit['lr']
            rows.append({'length': label, 'n': len(df), 'family': name,
                         'theta': fit['theta'], 'lr': lr,
                         'delta_bic': np.log(len(df)) - lr,
                         'valid': fit['valid'], 'pit_spearman': rho,
                         'hb_length_elasticity': elasticity[0],
                         'crash_length_elasticity': elasticity[1]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    df = pc.load(args.input)
    parts = []
    for cohort, sub in (('all', df), ('covered', df[df['lga'].notna()])):
        t = compare(sub, pc.HB_FEATS, pc.CRASH_FEATS)
        t.insert(0, 'cohort', cohort)
        parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
