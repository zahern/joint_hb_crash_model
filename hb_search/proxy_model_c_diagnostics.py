#!/usr/bin/env python3
"""Diagnose the sign and size of the canonical Model C gamma.

This fits full-sample NB2 models on the canonical covered cohort to separate
coverage, exposure, zero-HB and geometry-control effects. It does not change
the held-out Model C contract; its full-sample fits are explanatory checks.

Usage:
  python -m hb_search.proxy_model_c_diagnostics \
      --input prepared_segments.csv \
      --group-source near_miss_hb_ecf_year.csv \
      --out runs/proxy_model_c_diagnostics
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm

try:  # imported as part of the hb_search package
    from . import folds as F
    from . import proxy_validation as pv
    from .hb_proxy_terms import CRASH_EXPOSURE, GEOMETRY, HB_FEATURE
except ImportError:  # imported flat with hb_search/ on sys.path
    import folds as F
    import proxy_validation as pv
    from hb_proxy_terms import CRASH_EXPOSURE, GEOMETRY, HB_FEATURE


def fit_nb2(df, features, offset=True, ycol='ObsCrashes',
            exposure=CRASH_EXPOSURE):
    """Fit one full-sample NB2 model and return raw-scale HB/length terms."""
    features = list(features)
    y = df[ycol].to_numpy(dtype=float)
    xraw = df[features].astype(float)
    mean = xraw.mean()
    sd = xraw.std(ddof=0)
    active = sd > 0
    if not active.any():
        raise RuntimeError('all predictors are constant')
    names = [name for name, keep in zip(features, active) if keep]
    x = (xraw.loc[:, active] - mean[active]) / sd[active]
    xtr = sm.add_constant(x.to_numpy(dtype=float), has_constant='add')
    cond = np.linalg.cond(xtr)
    if not np.isfinite(cond) or cond > pv.MAX_CONDITION:
        raise RuntimeError(
            'No stable Negative Binomial fit: ill-conditioned design matrix: '
            f'cond={cond}')
    off = (np.log(df[exposure].to_numpy(dtype=float)) if offset
           else np.zeros(len(df)))
    model = sm.NegativeBinomial(y, xtr, loglike_method='nb2', offset=off)
    best = None
    last_reason = 'no candidate converged'
    for start in pv.nb2_starts(xtr, y, off):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = model.fit(start_params=start, disp=False, maxiter=500)
        except Exception as exc:
            last_reason = str(exc)
            continue
        try:
            pars = np.asarray(res.params, dtype=float)
            bse = np.asarray(res.bse, dtype=float)
        except Exception as exc:
            last_reason = str(exc)
            continue
        if (not np.all(np.isfinite(pars)) or not np.isfinite(res.llf)
                or not bool(res.mle_retvals.get('converged', False))
                or not np.all(np.isfinite(bse))):
            last_reason = 'non-finite or non-converged fit'
            continue
        alpha = float(pars[-1])
        if alpha <= 0 or alpha > pv.MAX_ALPHA:
            last_reason = f'alpha outside range: {alpha}'
            continue
        if np.max(np.abs(pars[1:-1])) > pv.MAX_COEF:
            last_reason = 'standardized coefficient exceeds stability limit'
            continue
        mu = np.asarray(res.predict(xtr, offset=off), dtype=float)
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            last_reason = 'non-finite or non-positive prediction'
            continue
        if float(np.max(mu)) > pv.MAX_PRED_RATIO * max(1.0, float(np.max(y))):
            last_reason = 'predicted mean exceeds stability limit'
            continue
        if best is None or float(res.llf) > best['llf']:
            coefs = {}
            for i, (name, scale) in enumerate(zip(names, sd[active].to_numpy())):
                raw_coef = float(pars[1 + i] / scale)
                raw_se = float(bse[1 + i] / scale)
                z = raw_coef / raw_se if raw_se > 1e-12 else np.nan
                p = (float(2.0 * (1.0 - norm.cdf(abs(z))))
                     if np.isfinite(z) else np.nan)
                coefs[name] = {
                    'estimate': raw_coef, 'std_err': raw_se,
                    'z': float(z), 'p': p,
                }
            best = {
                'coefs': coefs, 'alpha': alpha, 'llf': float(res.llf),
                'n': int(len(y)), 'k_params': int(len(pars)),
                'drop_constant': [f for f, keep in zip(features, active)
                                  if not keep],
                'params': pars,
                'mean': mean[active].to_numpy(dtype=float),
                'sd': sd[active].to_numpy(dtype=float),
                'active_names': names,
            }
    if best is None:
        raise RuntimeError(f'No stable Negative Binomial fit: {last_reason}')
    best['bic'] = float(-2.0 * best['llf']
                        + best['k_params'] * np.log(best['n']))
    return best


def predict_nb2(fit, df, offset=True, exposure=CRASH_EXPOSURE):
    """Predict the NB2 mean with the training-fold scaling."""
    names = fit['active_names']
    x = df[names].astype(float).to_numpy(dtype=float)
    z = (x - fit['mean']) / fit['sd']
    xtr = np.column_stack([np.ones(len(df)), z])
    off = (np.log(df[exposure].to_numpy(dtype=float)) if offset
           else np.zeros(len(df)))
    beta = fit['params'][:-1]
    mu = np.exp(xtr @ beta + off)
    if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
        raise RuntimeError('non-finite or non-positive prediction')
    return mu


def _spec_row(name, df, features, offset, hb_term, subset, note=''):
    try:
        fit = fit_nb2(df, features, offset=offset)
    except RuntimeError as exc:
        return {
            'spec': name, 'subset': subset, 'note': note,
            'n': int(len(df)), 'offset': (
                f'log({CRASH_EXPOSURE})' if offset else 'none'),
            'hb_term': hb_term, 'hb_coef': np.nan, 'hb_se': np.nan,
            'hb_z': np.nan, 'hb_p': np.nan, 'length_coef': np.nan,
            'alpha': np.nan, 'llf': np.nan, 'bic': np.nan,
            'error': str(exc),
        }
    coefs = fit['coefs']
    hb = coefs.get(hb_term, {})
    if 'log_crash_exposure' in coefs:
        length_coef = coefs['log_crash_exposure']['estimate']
    elif offset:
        length_coef = 1.0
    else:
        length_coef = 0.0
    return {
        'spec': name,
        'subset': subset,
        'note': note,
        'n': fit['n'],
        'offset': f'log({CRASH_EXPOSURE})' if offset else 'none',
        'hb_term': hb_term,
        'hb_coef': hb.get('estimate', np.nan),
        'hb_se': hb.get('std_err', np.nan),
        'hb_z': hb.get('z', np.nan),
        'hb_p': hb.get('p', np.nan),
        'length_coef': float(length_coef),
        'alpha': fit['alpha'],
        'llf': fit['llf'],
        'bic': fit['bic'],
        'drop_constant': ';'.join(fit['drop_constant']),
        'error': '',
    }


def _summarize_group(label, df):
    exp = df[CRASH_EXPOSURE].to_numpy(dtype=float)
    crashes = df['ObsCrashes'].to_numpy(dtype=float)
    row = {
        'group': label,
        'n': int(len(df)),
        'crash_sum': float(crashes.sum()),
        'crash_mean': float(crashes.mean()),
        'exposure_mean': float(exp.mean()),
        'exposure_median': float(np.median(exp)),
        'crash_per_km': float(crashes.sum() / exp.sum()),
        'aadt_mean': float(df['AADT'].mean()),
        'speed_mean': float(df['SL'].mean()),
    }
    if HB_FEATURE in df.columns:
        hb_obs = df[HB_FEATURE].notna()
    else:
        hb_obs = pd.Series(False, index=df.index)
    row['n_hb_observed'] = int(hb_obs.sum())
    if 'hb_zero_observed' in df.columns and hb_obs.any():
        row['zero_hb_share'] = float(
            df.loc[hb_obs, 'hb_zero_observed'].mean())
    else:
        row['zero_hb_share'] = np.nan
    row['mean_log1p_hb'] = (
        float(df.loc[hb_obs, HB_FEATURE].mean()) if hb_obs.any()
        else np.nan)
    return row


def _load_data(input_path, group_source, segment):
    prep = pd.read_csv(input_path, low_memory=False)
    raw = pd.read_csv(
        group_source, low_memory=False,
        usecols=[segment, 'lga', 'HB_Total', 'seg_len_km'])
    prep[segment] = prep[segment].astype(str)
    raw[segment] = raw[segment].astype(str)
    merged = prep.merge(raw, on=segment, how='left', validate='one_to_one')
    geometry = list(GEOMETRY)
    complete = pv.prepare_data(
        merged, geometry, 'ObsCrashes', HB_FEATURE, [], CRASH_EXPOSURE,
        segment)
    extras = merged[[
        segment, 'lga', 'telematics_coverage', 'hb_zero_observed',
        'hb_per_km', 'HB_Total', 'seg_len_km']]
    data = complete.merge(extras, on=segment, how='left',
                          validate='one_to_one')
    if data['lga'].isna().any():
        raise ValueError('complete-case rows have missing LGA')
    if data['HB_Total'].isna().any():
        raise ValueError('complete-case rows have missing HB_Total')
    data['log_crash_exposure'] = np.log(
        data[CRASH_EXPOSURE].astype(float))
    data['log1p_hb_count'] = np.log1p(data['HB_Total'].astype(float))
    data['log_hb_rate_zero'] = np.log(
        data['hb_per_km'].where(data['hb_per_km'] > 0, 1.0))
    data['hb_log_winsor'] = data[HB_FEATURE].clip(
        upper=float(data[HB_FEATURE].quantile(0.99)))
    data['exposure_quartile'] = pd.qcut(
        data[CRASH_EXPOSURE], 4,
        labels=['Q1_shortest', 'Q2', 'Q3', 'Q4_longest'])
    lga_dummies = pd.get_dummies(
        data['lga'], prefix='lga', drop_first=True, dtype=float)
    for col in lga_dummies.columns:
        data[col] = lga_dummies[col]
    return merged, data, geometry, list(lga_dummies.columns)


def cv_diagnostics(data, geometry, segment='segment_id', folds=5, seed=42):
    """Held-out NB2 comparison for canonical and exposure-flexible specs."""
    specs = [
        ('canonical_M1', geometry, True),
        ('canonical_M2', geometry + [HB_FEATURE], True),
        ('free_M1', geometry + ['log_crash_exposure'], False),
        ('free_M2', geometry + ['log_crash_exposure', HB_FEATURE], False),
        ('zero_M2', geometry + [HB_FEATURE, 'hb_zero_observed'], True),
        ('free_zero_M2',
         geometry + ['log_crash_exposure', HB_FEATURE, 'hb_zero_observed'],
         False),
    ]
    fold_tbl = F.assign_folds(
        data[[segment]], k=folds, seed=seed, id_col=segment)
    rows = []
    for fold in range(folds):
        train_ids, test_ids = F.split(fold_tbl, fold, id_col=segment)
        train = data[data[segment].isin(train_ids)]
        test = data[data[segment].isin(test_ids)]
        y = test['ObsCrashes'].to_numpy(dtype=int)
        for name, features, offset in specs:
            fit = fit_nb2(train, features, offset=offset)
            mu = predict_nb2(fit, test, offset=offset)
            ll = pv.nb2_log_score(y, mu, fit['alpha'])
            for sid, yi, yhat, score in zip(
                    test[segment], y, mu, ll):
                rows.append({
                    'model': name, 'fold': fold + 1,
                    'segment_id': str(sid), 'observed_crashes': int(yi),
                    'predicted_crashes': float(yhat),
                    'log_score': float(score), 'alpha': fit['alpha'],
                })
    pred = pd.DataFrame(rows)
    pred['abs_error'] = (
        pred['observed_crashes'] - pred['predicted_crashes']).abs()
    model_scores = pred.groupby('model', as_index=False).agg(
        n=('segment_id', 'size'),
        mean_log_score=('log_score', 'mean'),
        mae=('abs_error', 'mean'))
    fold_scores = pred.groupby(['model', 'fold'], as_index=False).agg(
        n=('segment_id', 'size'),
        mean_log_score=('log_score', 'mean'))
    pairs = [
        ('canonical_HB_gain', 'canonical_M1', 'canonical_M2'),
        ('free_length_HB_gain', 'free_M1', 'free_M2'),
        ('zero_M2_vs_canonical_M1', 'canonical_M1', 'zero_M2'),
        ('free_zero_M2_vs_free_M1', 'free_M1', 'free_zero_M2'),
        ('free_M1_vs_canonical_M1', 'canonical_M1', 'free_M1'),
        ('free_M2_vs_canonical_M2', 'canonical_M2', 'free_M2'),
        ('zero_M2_vs_canonical_M2', 'canonical_M2', 'zero_M2'),
    ]
    contrasts = []
    for label, base_name, alt_name in pairs:
        base = pred[pred.model == base_name][
            ['fold', 'segment_id', 'log_score']].rename(
            columns={'log_score': 'base_score'})
        alt = pred[pred.model == alt_name][
            ['fold', 'segment_id', 'log_score']]
        paired = alt.merge(base, on=['fold', 'segment_id'],
                           validate='one_to_one')
        paired['delta'] = paired['log_score'] - paired['base_score']
        fold_means = paired.groupby('fold')['delta'].mean()
        contrasts.append({
            'contrast': label,
            'baseline': base_name,
            'alternative': alt_name,
            'n': int(len(paired)),
            'mean_delta_log_score': float(paired['delta'].mean()),
            'fold_mean_delta': float(fold_means.mean()),
            'fold_sd_delta': float(fold_means.std(ddof=1)),
            'fold_min_delta': float(fold_means.min()),
            'fold_max_delta': float(fold_means.max()),
            'n_positive_folds': int((fold_means > 0).sum()),
            'fold_deltas': ';'.join(
                f'{f}:{v:.8g}' for f, v in fold_means.items()),
        })
    return model_scores, fold_scores, pd.DataFrame(contrasts)


def run_diagnostics(input_path, group_source, segment='segment_id'):
    merged, data, geometry, lga_cols = _load_data(
        input_path, group_source, segment)

    coverage_rows = [
        _summarize_group('all_segments', merged),
        _summarize_group('covered',
                         merged[merged.telematics_coverage == 1]),
        _summarize_group('uncovered',
                         merged[merged.telematics_coverage == 0]),
        _summarize_group('covered_zero_hb',
                         data[data.hb_zero_observed == 1]),
        _summarize_group('covered_positive_hb',
                         data[data.hb_per_km > 0]),
        _summarize_group('covered_len_lt_0.05',
                         data[data[CRASH_EXPOSURE] < 0.05]),
        _summarize_group('covered_len_ge_0.05',
                         data[data[CRASH_EXPOSURE] >= 0.05]),
    ]
    coverage = pd.DataFrame(coverage_rows)

    quartiles = data.groupby('exposure_quartile', observed=True).apply(
        lambda g: pd.Series({
            'n': int(len(g)),
            'zero_hb_share': float(g.hb_zero_observed.mean()),
            'mean_log1p_hb': float(g[HB_FEATURE].mean()),
            'median_log1p_hb': float(g[HB_FEATURE].median()),
            'crash_mean': float(g.ObsCrashes.mean()),
            'crash_per_km': float(
                g.ObsCrashes.sum() / g[CRASH_EXPOSURE].sum()),
            'exposure_mean': float(g[CRASH_EXPOSURE].mean()),
            'exposure_median': float(g[CRASH_EXPOSURE].median()),
            'aadt_mean': float(g.AADT.mean()),
        }), include_groups=False).reset_index()

    lga_summary = data.groupby('lga').apply(
        lambda g: pd.Series({
            'n': int(len(g)),
            'exposure_mean': float(g[CRASH_EXPOSURE].mean()),
            'exposure_median': float(g[CRASH_EXPOSURE].median()),
            'crash_sum': float(g.ObsCrashes.sum()),
            'crash_mean': float(g.ObsCrashes.mean()),
            'crash_per_km': float(
                g.ObsCrashes.sum() / g[CRASH_EXPOSURE].sum()),
            'zero_hb_share': float(g.hb_zero_observed.mean()),
            'mean_log1p_hb': float(g[HB_FEATURE].mean()),
            'median_hb_per_km': float(g.hb_per_km.median()),
            'aadt_mean': float(g.AADT.mean()),
        }), include_groups=False).reset_index()

    corr_rows = []
    for target in [CRASH_EXPOSURE, 'log_crash_exposure'] + geometry:
        corr_rows.append({
            'variable': target,
            'pearson_with_hb_feature': float(
                data[[HB_FEATURE, target]].corr().iloc[0, 1]),
            'spearman_with_hb_feature': float(
                data[[HB_FEATURE, target]].corr(method='spearman').iloc[0, 1]),
            'pearson_with_crashes': float(
                data[['ObsCrashes', target]].corr().iloc[0, 1]),
        })
    correlations = pd.DataFrame(corr_rows)

    specs = []

    def add(name, frame, features, offset=True, hb_term=HB_FEATURE,
            subset='covered_all', note=''):
        specs.append(_spec_row(
            name, frame, features, offset, hb_term, subset, note))

    add('M1_geometry', data, geometry, True, HB_FEATURE, note=
        'geometry only, fixed log exposure offset')
    add('HB_only', data, [HB_FEATURE], True, note=
        'HB rate only, no geometry controls')
    for col in geometry:
        add(f'HB_plus_{col}', data, [HB_FEATURE, col], True,
            note=f'HB plus {col} only')
    for col in geometry:
        add(f'M2_drop_{col}', data,
            [HB_FEATURE] + [x for x in geometry if x != col], True,
            note=f'canonical M2 without {col}')
    for col in geometry:
        add(f'HB_plus_{col}_free_length', data,
            [HB_FEATURE, col, 'log_crash_exposure'], False,
            note=f'HB plus {col} only, free log exposure')
    for col in geometry:
        add(f'M2_drop_{col}_free_length', data,
            [HB_FEATURE] + [x for x in geometry if x != col]
            + ['log_crash_exposure'], False,
            note=f'free-length M2 without {col}')
    add('M2_canonical', data, geometry + [HB_FEATURE], True, note=
        'canonical full-sample fit')
    add('M1_geometry_free_length', data,
        geometry + ['log_crash_exposure'], False, HB_FEATURE,
        note='geometry and free log exposure')
    add('M2_free_length', data,
        geometry + [HB_FEATURE, 'log_crash_exposure'], False,
        note='canonical features with free log exposure')
    add('M1_geometry_lga_fe', data, geometry + lga_cols, True,
        HB_FEATURE, note='geometry plus LGA fixed effects, fixed offset')
    add('M2_lga_fe_free_length', data,
        geometry + [HB_FEATURE] + lga_cols + ['log_crash_exposure'], False,
        note='canonical features plus LGA FE and free log exposure')
    add('HB_only_free_length', data,
        [HB_FEATURE, 'log_crash_exposure'], False,
        note='HB only with free log exposure')
    add('M2_no_length_control', data, geometry + [HB_FEATURE], False,
        note='canonical features with no exposure term')
    add('M2_hb_count_fixed_offset', data,
        geometry + ['log1p_hb_count'], True, hb_term='log1p_hb_count',
        note='HB count instead of HB rate, fixed log exposure offset')
    add('M2_hb_count_free_length', data,
        geometry + ['log1p_hb_count', 'log_crash_exposure'], False,
        hb_term='log1p_hb_count',
        note='HB count with free log exposure')
    add('M2_positive_hb_only', data[data.hb_per_km > 0],
        geometry + [HB_FEATURE], True, subset='positive_hb_only')
    add('M2_positive_len_ge_0.05',
        data[(data.hb_per_km > 0) & (data[CRASH_EXPOSURE] >= 0.05)],
        geometry + [HB_FEATURE], True,
        subset='positive_hb_and_len_ge_0.05_km')
    add('M2_positive_log_rate', data[data.hb_per_km > 0],
        geometry + ['log_hb_rate_zero'], True, hb_term='log_hb_rate_zero',
        subset='positive_hb_only')
    add('M2_positive_free_length', data[data.hb_per_km > 0],
        geometry + [HB_FEATURE, 'log_crash_exposure'], False,
        subset='positive_hb_only')
    add('M2_zero_indicator', data,
        geometry + [HB_FEATURE, 'hb_zero_observed'], True,
        note='canonical HB plus separate observed-zero indicator')
    add('M2_log_rate_zero_indicator', data,
        geometry + ['log_hb_rate_zero', 'hb_zero_observed'], True,
        hb_term='log_hb_rate_zero',
        note='log rate for positive HB plus separate zero indicator')
    add('M2_lga_fe', data, geometry + [HB_FEATURE] + lga_cols, True,
        note='canonical HB plus LGA fixed effects')
    add('M2_winsor_99', data, geometry + ['hb_log_winsor'], True,
        hb_term='hb_log_winsor', note='HB feature clipped at 99th percentile')
    for cutoff in (0.05, 0.1, 0.2):
        label = f'{cutoff:g}'
        add(f'M2_len_ge_{label}', data[data[CRASH_EXPOSURE] >= cutoff],
            geometry + [HB_FEATURE], True, subset=f'exposure_ge_{label}_km')
    for q in ['Q1_shortest', 'Q2', 'Q3', 'Q4_longest']:
        add(f'M2_exp_{q}', data[data.exposure_quartile == q],
            geometry + [HB_FEATURE], True, subset=f'exposure_quartile_{q}')
    spec_df = pd.DataFrame(specs)
    cv_models, cv_folds, cv_contrasts = cv_diagnostics(
        data, geometry, segment=segment)

    key_specs = spec_df.set_index('spec')
    manifest = {
        'input': str(input_path),
        'input_sha256': pv.file_sha256(input_path),
        'group_source': str(group_source),
        'group_source_sha256': pv.file_sha256(group_source),
        'rows_all': int(len(merged)),
        'rows_covered': int((merged.telematics_coverage == 1).sum()),
        'rows_uncovered': int((merged.telematics_coverage == 0).sum()),
        'rows_complete_case': int(len(data)),
        'coverage_note': (
            'Covered means telematics_coverage=1; uncovered rows lack LGA '
            'label and matched HB events, so HB is missing, not zero.'),
        'geometry': geometry,
        'hb_feature': HB_FEATURE,
        'exposure': CRASH_EXPOSURE,
        'canonical_full_fit': key_specs.loc['M2_canonical'].to_dict(),
        'key_specs': {
            name: key_specs.loc[name].to_dict()
            for name in [
                'HB_only', 'M1_geometry', 'M2_canonical',
                'M2_free_length', 'M2_hb_count_fixed_offset',
                'M2_positive_hb_only', 'M2_positive_log_rate',
                'M2_zero_indicator', 'M2_lga_fe',
                'M2_lga_fe_free_length',
                'M2_positive_len_ge_0.05'
            ]
        },
        'cv_model_scores': cv_models.to_dict(orient='records'),
        'cv_contrasts': cv_contrasts.to_dict(orient='records'),
    }
    return {
        'model_specs': spec_df,
        'coverage_summary': coverage,
        'exposure_quartiles': quartiles,
        'lga_summary': lga_summary,
        'correlations': correlations,
        'cv_model_scores': cv_models,
        'cv_folds': cv_folds,
        'cv_contrasts': cv_contrasts,
        'manifest': manifest,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', default='prepared_segments.csv')
    ap.add_argument('--group-source', default='near_miss_hb_ecf_year.csv')
    ap.add_argument('--out', required=True)
    ap.add_argument('--segment', default='segment_id')
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error('Output path must be an empty or new directory')
    source = Path(args.input)
    groups = Path(args.group_source)
    result = run_diagnostics(source, groups, segment=args.segment)
    out.mkdir(parents=True, exist_ok=True)
    result['model_specs'].to_csv(out / 'model_specs.csv', index=False)
    result['coverage_summary'].to_csv(
        out / 'coverage_summary.csv', index=False)
    result['exposure_quartiles'].to_csv(
        out / 'exposure_quartiles.csv', index=False)
    result['lga_summary'].to_csv(out / 'lga_summary.csv', index=False)
    result['correlations'].to_csv(out / 'correlations.csv', index=False)
    result['cv_model_scores'].to_csv(
        out / 'cv_model_scores.csv', index=False)
    result['cv_folds'].to_csv(out / 'cv_folds.csv', index=False)
    result['cv_contrasts'].to_csv(
        out / 'cv_contrasts.csv', index=False)
    (out / 'manifest.json').write_text(
        json.dumps(result['manifest'], indent=2), encoding='utf-8')
    print(result['coverage_summary'].to_string(index=False))
    print(result['cv_contrasts'].to_string(index=False))
    show = result['model_specs'][[
        'spec', 'subset', 'n', 'hb_term', 'hb_coef', 'hb_se', 'hb_p',
        'length_coef', 'bic']].copy()
    print(show.to_string(index=False))


if __name__ == '__main__':
    main()
