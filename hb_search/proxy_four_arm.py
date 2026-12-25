#!/usr/bin/env python3
"""Matched four-arm test of observed hard braking as a crash predictor.

All arms are NB2 crash models on one frozen covered cohort with the same folds:

  G0  geometry and traffic, crash-exposure coefficient fixed at 1
  G1  geometry and traffic, crash-exposure coefficient estimated
  H0  G0 + observed log1p(HB / HB exposure)
  H1  G1 + the same term

The incremental value of hard braking is H0-G0 and H1-G1 only. H1-G0 mixes in
the correction of the exposure form and is refused; G1-G0 reports that
correction on its own.

Fitting, train-only scaling and stability rules are those of
hb_search.proxy_validation. The geometry columns are fixed in advance and are
not searched again inside each fold. HB exposure is segment length, because no
fleet travel denominator is in the prepared table.

--threshold replaces total hard braking by the rate of one severity tier, i.e.
by a stricter braking threshold, on the same rows and folds. --beyond-total
also puts the total in all four arms, so H1-G1 is what the tier adds to it.

--crash-search takes the searches.csv of hb_search.threshold_search and uses
the best accepted crash model's variables instead of the published ones. That
search used all covered rows, so this is a sensitivity check of the baseline,
not a nested validation.

Usage:
  python -m hb_search.proxy_four_arm --out runs/proxy_four_arm --workers 6
  python -m hb_search.proxy_four_arm --threshold critical --out runs/threshold_four_arm/critical
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import folds as F
from . import proxy_validation as pv
from .hb_proxy_terms import CRASH_EXPOSURE, GEOMETRY, HB_FEATURE, prepare
from .proxy_spatial_stability import _load_with_groups, assign_group_folds

SEGMENT = 'segment_id'
CRASH = 'ObsCrashes'
LOG_EXPOSURE = 'log_crash_exposure'
UNIT = 'unit_exposure'
TOTAL_RATE = 'total_hb_rate'
THRESHOLDS = {'total': HB_FEATURE,
              'candidate': 'log1p_candidate_per_km',
              'critical': 'log1p_critical_per_km',
              'extreme': 'log1p_extreme_per_km'}
# arm: (exposure form, has the HB term)
ARMS = {'G0': ('fixed', False), 'G1': ('free', False),
        'H0': ('fixed', True), 'H1': ('free', True)}


def hb_contrast(alternative, baseline):
    """Validate an HB contrast: same exposure form, HB added."""
    form_a, hb_a = ARMS[alternative]
    form_b, hb_b = ARMS[baseline]
    if form_a != form_b:
        raise ValueError(
            f'{alternative}-{baseline} changes the exposure form as well as '
            'the HB term')
    if not hb_a or hb_b:
        raise ValueError(f'{alternative}-{baseline} does not add the HB term')
    return alternative, baseline


CONTRASTS = {'H0-G0': hb_contrast('H0', 'G0'),
             'H1-G1': hb_contrast('H1', 'G1'),
             'G1-G0': ('G1', 'G0')}


def with_threshold(df, geometry, threshold='total', beyond_total=False):
    """Put one tier's rate in the HB column; return (frame, base columns)."""
    if threshold not in THRESHOLDS:
        raise ValueError(f'unknown threshold {threshold!r}; '
                         f'known: {sorted(THRESHOLDS)}')
    geometry = list(geometry)
    if threshold == 'total':
        if beyond_total:
            raise ValueError('the total cannot be tested beyond the total')
        return df, geometry
    df = df.copy()
    rate = df[THRESHOLDS[threshold]]
    if beyond_total:
        df[TOTAL_RATE] = df[HB_FEATURE]
        geometry.append(TOTAL_RATE)
    df[HB_FEATURE] = rate
    return df, geometry


def searched_geometry(path):
    """Variables of the best accepted crash model in a searches.csv."""
    table = pd.read_csv(path)
    table = table[(table['response'] == CRASH)
                  & (table['status'] == 'ACCEPT')]
    if table.empty:
        raise ValueError(f'{path} has no accepted crash model')
    return table.loc[table['penalised_bic'].idxmin(), 'features'].split()


def load_raw(path, geometry):
    """Prepare the raw segment table with a chosen set of base columns."""
    raw = pd.read_csv(path, low_memory=False)
    df, _ = prepare(raw, list(geometry))
    df['lga'] = raw['lga']
    return df


def cohort(df, geometry):
    """Complete-case covered rows, shared by every arm."""
    data = pv.prepare_data(df, list(geometry), CRASH, HB_FEATURE, [],
                           CRASH_EXPOSURE, SEGMENT)
    data[LOG_EXPOSURE] = np.log(data[CRASH_EXPOSURE].astype(float))
    data[UNIT] = 1.0
    if 'lga' in df.columns:
        data['lga'] = df.loc[data.index, 'lga']
    return data


def random_folds(df, k, seed):
    return F.assign_folds(df[[SEGMENT]], k=k, seed=seed, id_col=SEGMENT)


def grouped_folds(df, group, k, seed):
    return assign_group_folds(df, group_col=group, k=k, seed=seed,
                              id_col=SEGMENT)


def run_split(df, geometry, fold_table):
    """Fit all arms on each training fold; return held-out scores by row."""
    data = cohort(df, geometry)
    fold_of = dict(zip(fold_table[SEGMENT], fold_table['fold']))
    fold = data[SEGMENT].map(fold_of)
    if fold.isna().any():
        raise ValueError('fold table does not cover the cohort')
    out = []
    for f in sorted(fold.unique()):
        train, test = data[fold != f], data[fold == f]
        for arm, (form, has_hb) in ARMS.items():
            cols = list(geometry)
            if form == 'free':
                cols.append(LOG_EXPOSURE)
            if has_hb:
                cols.append(HB_FEATURE)
            mu, alpha, stabilized, coefs = pv._fit_predict(
                train, test, cols, CRASH,
                UNIT if form == 'free' else CRASH_EXPOSURE, return_coef=True)
            hb = coefs.get(HB_FEATURE, {}) if has_hb else {}
            y = test[CRASH].to_numpy(dtype=int)
            out.append(pd.DataFrame({
                'arm': arm, 'fold': int(f), SEGMENT: test[SEGMENT].to_numpy(),
                'lga': (test['lga'].to_numpy() if 'lga' in test else None),
                'log_score': pv.nb2_log_score(y, np.asarray(mu), alpha),
                'abs_error': np.abs(y - np.asarray(mu)),
                'gamma': hb.get('estimate', np.nan),
                'gamma_se': hb.get('std_err', np.nan),
                'exposure_elasticity': (
                    coefs[LOG_EXPOSURE]['estimate'] if form == 'free'
                    else 1.0),
                'stabilized': bool(stabilized)}))
    pred = pd.concat(out, ignore_index=True)
    ids = pred.groupby('arm')[SEGMENT].agg(lambda s: tuple(sorted(s)))
    if ids.nunique() != 1:
        raise RuntimeError('arms were not scored on identical rows')
    return pred


def contrasts(pred):
    """Mean paired held-out log-score gain per segment."""
    wide = pred.pivot(index=SEGMENT, columns='arm', values='log_score')
    fold = pred.drop_duplicates(SEGMENT).set_index(SEGMENT)['fold']
    rows = []
    for name, (alt, base) in CONTRASTS.items():
        delta = wide[alt] - wide[base]
        by_fold = delta.groupby(fold).mean()
        rows.append({'contrast': name, 'n': int(len(delta)),
                     'mean_gain': float(delta.mean()),
                     'total_gain': float(delta.sum()),
                     'folds_positive': int((by_fold > 0).sum()),
                     'folds': int(len(by_fold)),
                     'fold_min': float(by_fold.min()),
                     'fold_max': float(by_fold.max())})
    return pd.DataFrame(rows)


def _one_split(job):
    scheme, seed, data, geometry, k = job
    if scheme == 'random':
        folds = random_folds(data, k, seed)
    elif scheme == 'lga_grouped':
        folds = grouped_folds(data, 'lga', k, seed)
    else:
        folds = F.lga_folds(data, group_col='lga', id_col=SEGMENT)
    try:
        pred = run_split(data, geometry, folds)
    except RuntimeError as exc:
        return {'scheme': scheme, 'seed': seed, 'error': str(exc)}, None, None
    con = contrasts(pred)
    fits = pred.drop_duplicates(['arm', 'fold']).drop(
        columns=[SEGMENT, 'log_score', 'abs_error'])
    if scheme != 'leave_one_lga_out':
        fits = fits.drop(columns='lga')
    for frame in (con, fits):
        frame.insert(0, 'seed', seed)
        frame.insert(0, 'scheme', scheme)
    if scheme == 'leave_one_lga_out':
        wide = pred.pivot(index=[SEGMENT, 'lga'], columns='arm',
                          values='log_score').reset_index()
        for name, (alt, base) in CONTRASTS.items():
            wide[name] = wide[alt] - wide[base]
        by_lga = wide.groupby('lga')[list(CONTRASTS)].mean()
        by_lga.insert(0, 'n', wide.groupby('lga').size())
        return None, (con, fits), by_lga.reset_index()
    return None, (con, fits), None


def summarise(con):
    """Across-split summary; splits reuse the same rows, so no p-values."""
    g = con.groupby(['scheme', 'contrast'])
    out = g['mean_gain'].agg(['size', 'mean', 'min', 'max']).rename(
        columns={'size': 'splits'})
    out['splits_positive'] = g['mean_gain'].agg(lambda s: int((s > 0).sum()))
    return out.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', default='prepared_segments.csv')
    ap.add_argument('--group-source', default='near_miss_hb_ecf_year.csv')
    ap.add_argument('--out', required=True)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=30)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threshold', choices=list(THRESHOLDS), default='total')
    ap.add_argument('--beyond-total', action='store_true')
    ap.add_argument('--crash-search', metavar='SEARCHES_CSV',
                    help='read --group-source and use the searched crash '
                         'variables; --input is not read')
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        ap.error('--out must be a new or empty directory')
    if args.crash_search:
        args.input = args.group_source
        base = searched_geometry(args.crash_search)
        df = load_raw(args.group_source, base)
    else:
        base = GEOMETRY
        df = _load_with_groups(args.input, args.group_source, 'lga', SEGMENT)
    df, geometry = with_threshold(df, base, args.threshold,
                                  args.beyond_total)
    data = cohort(df, geometry)
    jobs = [('leave_one_lga_out', args.seed, data, geometry, None)]
    for i in range(args.repeats):
        for scheme in ('random', 'lga_grouped'):
            jobs.append((scheme, args.seed + i, data, geometry, args.folds))
    # One thread per worker: the processes already use the cores.
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[var] = '1'
    failed, cons, fits, by_lga = [], [], [], None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (err, ok, lga) in enumerate(pool.map(_one_split, jobs), 1):
            if err:
                failed.append(err)
            else:
                cons.append(ok[0])
                fits.append(ok[1])
            if lga is not None:
                by_lga = lga
            print(f'{done}/{len(jobs)} splits, {len(failed)} failed',
                  flush=True)
    if not cons:
        raise SystemExit('every split failed')
    con, fit = pd.concat(cons), pd.concat(fits)
    summary = summarise(con)
    out.mkdir(parents=True, exist_ok=True)
    con.to_csv(out / 'split_contrasts.csv', index=False)
    fit.to_csv(out / 'fold_fits.csv', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    if by_lga is not None:
        by_lga.to_csv(out / 'leave_one_lga_out.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps({
        'input': args.input, 'input_sha256': pv.file_sha256(args.input),
        'group_source': args.group_source,
        'group_source_sha256': pv.file_sha256(args.group_source),
        'rows': int(len(data)), 'geometry': geometry,
        'crash_search': args.crash_search,
        'crash_search_sha256': (pv.file_sha256(args.crash_search)
                                if args.crash_search else None),
        'threshold': args.threshold, 'beyond_total': args.beyond_total,
        'hb_feature': THRESHOLDS[args.threshold], 'hb_exposure': 'segment length (km)',
        'crash_exposure': CRASH_EXPOSURE, 'arms': ARMS,
        'folds': args.folds, 'repeats': args.repeats, 'seed': args.seed,
        'failed_splits': failed,
        'stabilized_fits': int(fit['stabilized'].sum()),
        'total_fits': int(len(fit)),
    }, indent=2), encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
