#!/usr/bin/env python3
"""Repeated spatial splits and leave-one-region-out checks for Model C.

This checks whether the held-out M2 minus M1 log-score gain and the M2 HB
coefficient (gamma) stay stable when whole spatial regions are held out
together. It uses the same Model C contract and complete-case rows as
hb_search.proxy_validation.

Spatial splits group rows by a region column (LGA for the canonical cohort).
Each repeat assigns whole regions to k folds with assign_group_folds in this
module. The leave-one-region-out check holds out each region once.

Usage:
  python -m hb_search.proxy_spatial_stability \
      --input prepared_segments.csv \
      --group-source near_miss_hb_ecf_year.csv \
      --group-col lga \
      --out runs/proxy_model_c_spatial_stability \
      --folds 5 --repeats 30 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # imported as part of the hb_search package
    from . import folds as F
    from . import proxy_validation as pv
    from .hb_proxy_terms import CRASH_EXPOSURE, GEOMETRY, HB_FEATURE
except ImportError:  # imported flat with hb_search/ on sys.path
    import folds as F
    import proxy_validation as pv
    from hb_proxy_terms import CRASH_EXPOSURE, GEOMETRY, HB_FEATURE


def _load_with_groups(input_path, group_source, group_col, segment):
    """Read the prepared input and attach a spatial group column."""
    df = pd.read_csv(input_path, low_memory=False)
    if group_col in df.columns:
        return df
    if not group_source:
        raise ValueError(
            f'input has no {group_col!r} column; pass --group-source')
    groups = pd.read_csv(
        group_source, low_memory=False, usecols=[segment, group_col])
    keys = groups[segment].astype(str)
    if keys.duplicated().any():
        raise ValueError('group source has duplicate segment IDs')
    input_keys = df[segment].astype(str)
    mapping = dict(zip(keys, groups[group_col]))
    missing = sorted(set(input_keys) - set(mapping))
    if missing:
        raise ValueError(
            f'group source is missing {len(missing)} input segment IDs')
    df[group_col] = [mapping[k] for k in input_keys]
    return df


def assign_group_folds(df, group_col='lga', k=5, seed=42,
                       id_col='segment_id'):
    """Assign whole groups to one of k folds. Returns segment_id, fold."""
    if id_col not in df.columns:
        raise F.FoldError(f'missing id column {id_col!r}')
    if group_col not in df.columns:
        raise F.FoldError(f'missing group column {group_col!r}')
    sub = df[[id_col, group_col]]
    if sub[group_col].isna().any():
        raise F.FoldError('group column contains missing values')
    if sub[id_col].duplicated().any():
        raise F.FoldError('a segment appears more than once')
    groups = sorted(pd.unique(sub[group_col]))
    if len(groups) < k:
        raise F.FoldError(f'{len(groups)} groups cannot fill {k} folds')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    group_fold = {groups[idx]: rank % k for rank, idx in enumerate(order)}
    out = pd.DataFrame({
        id_col: sub[id_col].to_numpy(),
        'fold': [group_fold[g] for g in sub[group_col].to_numpy()],
    })
    F.check_partition(out, k=k, id_col=id_col)
    return out.sort_values(id_col).reset_index(drop=True)


def _summary_stats(values):
    s = pd.Series(values, dtype=float).dropna()
    if s.empty:
        return {
            'n': 0, 'mean': None, 'median': None, 'sd': None,
            'min': None, 'max': None, 'p05': None, 'p95': None,
            'fraction_negative': None, 'fraction_positive': None,
        }
    return {
        'n': int(len(s)),
        'mean': float(s.mean()),
        'median': float(s.median()),
        'sd': float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        'min': float(s.min()),
        'max': float(s.max()),
        'p05': float(s.quantile(0.05)),
        'p95': float(s.quantile(0.95)),
        'fraction_negative': float((s < 0).mean()),
        'fraction_positive': float((s > 0).mean()),
    }


def _fraction(values, predicate):
    s = pd.Series(values, dtype=float).dropna()
    if s.empty:
        return None
    return float(predicate(s).mean())


def _fold_table_with_sizes(summary, total_rows, repeat_no, split_seed):
    out = summary.copy()
    out.insert(0, 'split_seed', int(split_seed))
    out.insert(0, 'repeat', int(repeat_no))
    out['n_train'] = int(total_rows) - out['n'].astype(int)
    return out


def _add_heldout_groups(fold_summary, fold_tbl, spatial_data, segment,
                        group_col):
    mapping = fold_tbl.merge(
        spatial_data[[segment, group_col]], on=segment, how='left',
        validate='one_to_one')
    # Validation summary fold labels are one-based; fold tables are zero-based.
    mapping['fold_label'] = mapping['fold'].astype(int) + 1
    labels = mapping.groupby('fold_label')[group_col].agg(
        lambda s: ';'.join(sorted(str(x) for x in s.unique())))
    out = fold_summary.copy()
    out['heldout_groups'] = out['fold'].map(labels)
    return out


def _unstabilized_gain(paired):
    """Return (n_rows, mean paired log-score gain) for ordinary fits only."""
    m1 = paired.loc[
        paired.model == 'M1_geometry',
        ['fold', 'segment_id', 'log_score', 'fit_stabilized']]
    m2 = paired.loc[
        paired.model == 'M2_observed_HB',
        ['fold', 'segment_id', 'log_score', 'fit_stabilized']]
    both = m1.merge(
        m2, on=['fold', 'segment_id'], how='inner',
        suffixes=('_M1', '_M2'), validate='one_to_one')
    mask = (both.fit_stabilized_M1 == 0) & (both.fit_stabilized_M2 == 0)
    if not mask.any():
        return 0, None
    delta = both.loc[mask, 'log_score_M2'] - both.loc[mask, 'log_score_M1']
    return int(mask.sum()), float(delta.mean())


def run_spatial_stability(df, geometry, group_col, crash='ObsCrashes',
                          tiers=(), segment='segment_id', folds=5,
                          repeats=30, seed=42, leave_one_group_out=True,
                          progress=True):
    """Run repeated grouped spatial splits and leave-one-group-out checks."""
    if folds < 2:
        raise ValueError('folds must be at least 2')
    if repeats < 1:
        raise ValueError('repeats must be at least 1')
    geometry = list(geometry)
    tiers = list(tiers)
    if group_col == segment:
        raise ValueError('group_col must differ from segment ID column')
    if group_col in geometry or group_col in tiers:
        raise ValueError('group_col must not be a model predictor')
    complete = pv.prepare_data(
        df, geometry, crash, HB_FEATURE, tiers, CRASH_EXPOSURE, segment)
    group_map = dict(zip(df[segment].astype(str), df[group_col]))
    spatial_data = complete[[segment]].copy()
    spatial_data[group_col] = [
        group_map[str(sid)] for sid in spatial_data[segment]]
    missing_groups = int(spatial_data[group_col].isna().sum())
    if missing_groups:
        raise ValueError(
            f'group column has {missing_groups} missing complete-case rows')
    groups = sorted(pd.unique(spatial_data[group_col]))
    if len(groups) < folds:
        raise ValueError(f'{len(groups)} groups cannot fill {folds} folds')
    total_rows = len(spatial_data)
    repeat_seeds = [int(seed) + i for i in range(int(repeats))]
    repeat_files = []
    repeat_rows = []
    failed_repeats = []
    all_stabilized = []
    all_identical = True
    for i, split_seed in enumerate(repeat_seeds):
        try:
            fold_tbl = assign_group_folds(
                spatial_data, group_col=group_col, k=folds, seed=split_seed,
                id_col=segment)
            paired, summary, meta = pv.validate_model_c(
                df, geometry, crash=crash, tiers=tiers, segment=segment,
                folds=folds, seed=split_seed, fold_table=fold_tbl,
                fold_source=(
                    'hb_search.proxy_spatial_stability.assign_group_folds'))
        except RuntimeError as exc:
            failed_repeats.append({
                'repeat': i + 1, 'seed': split_seed, 'error': str(exc)})
            if progress:
                print(
                    f'repeat {i + 1}/{repeats} seed={split_seed} '
                    f'failed: {exc}', flush=True)
            continue
        if not meta['identical_rows_all_models']:
            all_identical = False
        all_stabilized.extend(
            f'repeat{i + 1}:{item}' for item in meta['stabilized_fits'])
        fold_tbl_out = _fold_table_with_sizes(
            summary, meta['rows_after_complete_case'], i + 1, split_seed)
        fold_tbl_out = _add_heldout_groups(
            fold_tbl_out, fold_tbl, spatial_data, segment, group_col)
        repeat_files.append(fold_tbl_out)
        m2 = summary[summary.model == 'M2_observed_HB'].sort_values('fold')
        gamma = m2['gamma'].dropna()
        n_unstab, gain_unstab = _unstabilized_gain(paired)
        repeat_rows.append({
            'repeat': i + 1,
            'seed': split_seed,
            'rows': int(meta['rows_after_complete_case']),
            'gain': float(meta['heldout_summary'][
                'M2_observed_HB']['mean_delta_log_score']),
            'mean_log_score_M1': float(meta['heldout_summary'][
                'M1_geometry']['mean_log_score']),
            'mean_log_score_M2': float(meta['heldout_summary'][
                'M2_observed_HB']['mean_log_score']),
            'mae_M1': float(meta['heldout_summary'][
                'M1_geometry']['mae']),
            'mae_M2': float(meta['heldout_summary'][
                'M2_observed_HB']['mae']),
            'gamma_mean': float(gamma.mean()) if len(gamma) else np.nan,
            'gamma_min': float(gamma.min()) if len(gamma) else np.nan,
            'gamma_max': float(gamma.max()) if len(gamma) else np.nan,
            'n_folds_with_gamma': int(len(gamma)),
            'n_negative_gamma': int((gamma < 0).sum()),
            'n_rows_both_unstabilized': n_unstab,
            'gain_both_unstabilized': (
                np.nan if gain_unstab is None else gain_unstab),
            'n_stabilized_fits': len(meta['stabilized_fits']),
            'stabilized_fits': ';'.join(meta['stabilized_fits']),
            'identical_rows_all_models': meta['identical_rows_all_models'],
        })
        if progress:
            print(
                f'repeat {i + 1}/{repeats} seed={split_seed} '
                f'gain={repeat_rows[-1]["gain"]:.6g} '
                f'gamma_mean={repeat_rows[-1]["gamma_mean"]:.6g} '
                f'stabilized={len(meta["stabilized_fits"])}',
                flush=True,
            )
    repeat_summary = pd.DataFrame(repeat_rows)
    if repeat_files:
        fold_summary = pd.concat(repeat_files, ignore_index=True)
    else:
        fold_summary = pd.DataFrame(columns=[
            'repeat', 'split_seed', 'model', 'fold', 'n',
            'mean_log_score', 'mean_delta_log_score', 'mae',
            'fit_stabilized', 'gamma', 'gamma_se', 'gamma_z', 'gamma_p',
            'n_train', 'heldout_groups'])
    repeat_stabilized = sorted(all_stabilized)
    m2_all = (fold_summary.loc[fold_summary['model'] == 'M2_observed_HB']
              if not fold_summary.empty else pd.DataFrame(
                  columns=['gamma', 'gamma_p', 'fit_stabilized']))
    m2_unstab = m2_all.loc[m2_all['fit_stabilized'] == 0]
    loo_folds_out = None
    loo_pred = None
    loo = None
    if leave_one_group_out:
        try:
            loo_table = F.lga_folds(
                spatial_data, group_col=group_col, id_col=segment)
            loo_pred, loo_summary, loo_meta = pv.validate_model_c(
                df, geometry, crash=crash, tiers=tiers, segment=segment,
                folds=len(groups), seed=seed, fold_table=loo_table,
                fold_source='hb_search.folds.lga_folds')
        except RuntimeError as exc:
            loo = {
                'n_groups': int(len(groups)),
                'rows': int(total_rows),
                'error': str(exc),
            }
            if progress:
                print(f'leave-one-group-out failed: {exc}', flush=True)
        else:
            if not loo_meta['identical_rows_all_models']:
                all_identical = False
            all_stabilized.extend(
                f'leave_one_group_out:{item}'
                for item in loo_meta['stabilized_fits'])
            loo_map = loo_table.merge(
                spatial_data[[segment, group_col]], on=segment, how='left',
                validate='one_to_one')
            loo_map['fold_label'] = loo_map['fold'].astype(int) + 1
            fold_group = loo_map.groupby('fold_label')[group_col].agg(
                lambda s: ';'.join(sorted(str(x) for x in s.unique())))
            loo_folds = _fold_table_with_sizes(
                loo_summary, loo_meta['rows_after_complete_case'], 0, seed)
            loo_folds = loo_folds.drop(columns=['repeat', 'split_seed'])
            loo_folds['heldout_groups'] = loo_folds['fold'].map(fold_group)
            loo_gamma = loo_folds[
                loo_folds.model == 'M2_observed_HB'].sort_values('fold')
            loo_gamma_unstab = loo_gamma[loo_gamma.fit_stabilized == 0]
            loo_folds_out = loo_folds[[
                'heldout_groups', 'model', 'fold', 'n_train', 'n',
                'mean_log_score', 'mean_delta_log_score', 'mae',
                'fit_stabilized', 'gamma', 'gamma_se', 'gamma_z',
                'gamma_p']]
            n_unstab, gain_unstab = _unstabilized_gain(loo_pred)
            if progress:
                print(
                    'leave-one-group-out: '
                    f'gain={loo_meta["heldout_summary"]["M2_observed_HB"]["mean_delta_log_score"]:.6g} '
                    f'gamma_mean={loo_gamma.gamma.mean():.6g}',
                    flush=True,
                )
            loo = {
                'n_groups': int(len(groups)),
                'rows': int(loo_meta['rows_after_complete_case']),
                'gain': float(loo_meta['heldout_summary'][
                    'M2_observed_HB']['mean_delta_log_score']),
                'mean_log_score_M1': float(loo_meta['heldout_summary'][
                    'M1_geometry']['mean_log_score']),
                'mean_log_score_M2': float(loo_meta['heldout_summary'][
                    'M2_observed_HB']['mean_log_score']),
                'mae_M1': float(loo_meta['heldout_summary'][
                    'M1_geometry']['mae']),
                'mae_M2': float(loo_meta['heldout_summary'][
                    'M2_observed_HB']['mae']),
                'n_rows_both_unstabilized': n_unstab,
                'gain_both_unstabilized': gain_unstab,
                'gain_by_group': {
                    str(row.heldout_groups): float(row.mean_delta_log_score)
                    for row in loo_gamma.itertuples()
                },
                'gamma_by_group': {
                    str(row.heldout_groups): float(row.gamma)
                    for row in loo_gamma.itertuples()
                },
                'gamma_summary': _summary_stats(loo_gamma['gamma']),
                'gamma_summary_unstabilized': _summary_stats(
                    loo_gamma_unstab['gamma']),
                'n_negative_gamma_folds': int(
                    (loo_gamma['gamma'] < 0).sum()),
                'n_significant_negative_gamma_folds': int(
                    ((loo_gamma['gamma'] < 0) &
                     (loo_gamma['gamma_p'] < 0.05)).sum()),
                'n_stabilized_fits': int(len(loo_meta['stabilized_fits'])),
                'n_stabilized_m2_folds': int(
                    (loo_gamma['fit_stabilized'] == 1).sum()),
                'stabilized_fits': loo_meta['stabilized_fits'],
                'identical_rows_all_models': loo_meta[
                    'identical_rows_all_models'],
            }
    sig_neg = int(((m2_all['gamma'] < 0) &
                   (m2_all['gamma_p'] < 0.05)).sum()) if len(m2_all) else 0
    gain_col = (repeat_summary['gain'] if 'gain' in repeat_summary
                else pd.Series(dtype=float))
    gamma_col = (repeat_summary['gamma_mean']
                 if 'gamma_mean' in repeat_summary else pd.Series(dtype=float))
    gain_unstab_col = (
        repeat_summary['gain_both_unstabilized']
        if 'gain_both_unstabilized' in repeat_summary
        else pd.Series(dtype=float))
    repeat_m2_stabilized = (
        int((m2_all['fit_stabilized'] == 1).sum()) if len(m2_all) else 0)
    loo_m2_stabilized = (
        int(loo.get('n_stabilized_m2_folds', 0))
        if isinstance(loo, dict) else 0)
    stats = {
        'rows': int(total_rows),
        'n_groups': int(len(groups)),
        'groups': [str(g) for g in groups],
        'folds': int(folds),
        'repeats_requested': int(repeats),
        'repeats_completed': int(len(repeat_rows)),
        'failed_repeats': failed_repeats,
        'base_seed': int(seed),
        'seeds_requested': repeat_seeds,
        'seeds_completed': [int(r['seed']) for r in repeat_rows],
        'total_fold_fits': int(len(fold_summary)),
        'total_m2_gamma_folds': int(len(m2_all)),
        'gain_summary': _summary_stats(gain_col),
        'gain_both_unstabilized_summary': _summary_stats(gain_unstab_col),
        'repeat_mean_gamma_summary': _summary_stats(gamma_col),
        'fold_gamma_summary': _summary_stats(m2_all['gamma']),
        'fold_gamma_summary_unstabilized': _summary_stats(
            m2_unstab['gamma']),
        'fraction_repeats_positive_gain': _fraction(
            gain_col, lambda s: s > 0),
        'fraction_repeats_negative_mean_gamma': _fraction(
            gamma_col, lambda s: s < 0),
        'fraction_folds_negative_gamma': _fraction(
            m2_all['gamma'], lambda s: s < 0),
        'n_significant_negative_gamma_folds': sig_neg,
        'fraction_folds_significant_negative_gamma': float(
            sig_neg / len(m2_all)) if len(m2_all) else None,
        'n_stabilized_fits': int(len(repeat_stabilized)),
        'n_stabilized_m2_folds': repeat_m2_stabilized,
        'stabilized_fits': repeat_stabilized,
        'n_stabilized_fits_combined': int(len(all_stabilized)),
        'n_stabilized_m2_folds_combined': (
            repeat_m2_stabilized + loo_m2_stabilized),
        'stabilized_fits_combined': sorted(all_stabilized),
        'identical_rows_all_models': all_identical,
    }
    return {
        'repeat_summary': repeat_summary,
        'repeat_folds': fold_summary,
        'leave_one_group_out': loo,
        'leave_one_group_out_folds': loo_folds_out,
        'leave_one_group_out_predictions': loo_pred,
        'metadata': stats,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', default='prepared_segments.csv')
    ap.add_argument('--out', required=True)
    ap.add_argument('--group-source', default=None,
                    help='CSV with segment ID and spatial group columns')
    ap.add_argument('--group-col', default='lga')
    ap.add_argument('--geometry', default=','.join(GEOMETRY))
    ap.add_argument('--crash', default='ObsCrashes')
    ap.add_argument('--tiers', default='')
    ap.add_argument('--segment', default='segment_id')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=30)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-leave-one-group-out', action='store_true')
    args = ap.parse_args(argv)
    if args.folds < 2:
        ap.error('--folds must be >=2')
    if args.repeats < 1:
        ap.error('--repeats must be >=1')
    source = Path(args.input)
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error('Output path must be an empty or new directory')
    geometry = [s.strip() for s in args.geometry.split(',') if s.strip()]
    tiers = [s.strip() for s in args.tiers.split(',') if s.strip()]
    df = _load_with_groups(
        source, args.group_source, args.group_col, args.segment)
    result = run_spatial_stability(
        df, geometry, args.group_col, crash=args.crash, tiers=tiers,
        segment=args.segment, folds=args.folds, repeats=args.repeats,
        seed=args.seed,
        leave_one_group_out=not args.skip_leave_one_group_out)
    out.mkdir(parents=True, exist_ok=True)
    result['repeat_summary'].to_csv(
        out / 'spatial_repeat_summary.csv', index=False)
    result['repeat_folds'].to_csv(
        out / 'spatial_repeat_folds.csv', index=False)
    if result['leave_one_group_out_folds'] is not None:
        result['leave_one_group_out_folds'].to_csv(
            out / 'spatial_leave_one_group_out_folds.csv', index=False)
    if result['leave_one_group_out_predictions'] is not None:
        result['leave_one_group_out_predictions'].to_csv(
            out / 'spatial_leave_one_group_out_predictions.csv', index=False)
    manifest = {
        'entry_point': 'hb_search.proxy_spatial_stability',
        'input': str(source),
        'sha256': pv.file_sha256(source),
        'group_source': args.group_source,
        'group_source_sha256': (
            pv.file_sha256(Path(args.group_source))
            if args.group_source and Path(args.group_source).exists() else None),
        'group_col': args.group_col,
        'geometry': geometry,
        'hb_feature': HB_FEATURE,
        'exposure': CRASH_EXPOSURE,
        'crash': args.crash,
        'tiers': tiers,
        'segment': args.segment,
        'leave_one_group_out': result['leave_one_group_out'],
        'repeated_spatial': result['metadata'],
    }
    (out / 'manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(result['metadata'], indent=2))


if __name__ == '__main__':
    main()
