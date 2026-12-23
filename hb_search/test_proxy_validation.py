"""Synthetic tests for the held-out NB2 validation path.

Run: python hb_search/test_proxy_validation.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hb_search.proxy_validation as pv  # noqa: E402
from hb_search.prepare_proxy_validation_input import prepare  # noqa: E402
from hb_search.proxy_spatial_stability import (  # noqa: E402
    assign_group_folds, run_spatial_stability)
from hb_search.proxy_model_c_diagnostics import (  # noqa: E402
    cv_diagnostics, fit_nb2, predict_nb2)


def _synthetic_frame(rng, n, include_tiers=False):
    aadt = rng.normal(size=n)
    length = rng.uniform(0.2, 2.0, size=n)
    hb_rate = np.exp(0.3 * aadt + rng.normal(scale=0.5, size=n))
    mu = length * np.exp(-0.5 + 0.6 * aadt + 0.5 * np.log(hb_rate))
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    data = {'segment_id': np.arange(n), 'ObsCrashes': y,
            'length': length, 'AADT': aadt, 'hb_rate': hb_rate}
    if include_tiers:
        data['crit_rate'] = hb_rate * rng.uniform(0.1, 0.5, size=n)
    return pd.DataFrame(data)


def test_heldout_and_missing_coverage():
    rng = np.random.default_rng(17)
    n = 240
    df = _synthetic_frame(rng, n, include_tiers=True)
    df.loc[0, ['hb_rate', 'crit_rate']] = np.nan  # no coverage, not a zero
    df.loc[1, ['hb_rate', 'crit_rate']] = 0.0      # observed zero
    kwargs = (['AADT'], 'ObsCrashes', 'hb_rate', ['crit_rate'],
              'length', 'segment_id', 5, 42)
    pred, folds, meta = pv.validate(df, *kwargs)
    assert meta['rows_after_complete_case'] == n - 1
    assert set(pred.model) == {
        'M1_geometry', 'M2_observed_HB', 'M3_severity'}
    assert len(pred) == 3 * (n - 1)
    assert str(0) not in set(pred.segment_id)
    assert str(1) in set(pred.segment_id)
    assert pred.groupby(['model', 'segment_id']).size().eq(1).all()
    assert pred.groupby('segment_id').fold.nunique().eq(1).all()
    m1 = pred[pred.model == 'M1_geometry'].sort_values(['fold', 'segment_id'])
    m2 = pred[pred.model == 'M2_observed_HB'].sort_values(['fold', 'segment_id'])
    assert m1[['fold', 'segment_id', 'observed_crashes']].reset_index(
        drop=True).equals(
        m2[['fold', 'segment_id', 'observed_crashes']].reset_index(drop=True))
    assert meta['identical_rows_all_models'] is True
    assert meta['offset_col'] == 'length'
    assert np.isfinite(pred.log_score).all()
    assert pred.alpha.gt(0).all() and np.isfinite(pred.alpha).all()
    assert pred.fit_stabilized.isin([0, 1]).all()
    assert np.isfinite(folds.mean_delta_log_score).all()
    assert folds.loc[folds.model == 'M1_geometry',
                     'mean_delta_log_score'].abs().max() < 1e-10
    expected_stabilized = sorted({
        f'{row.model}:fold{int(row.fold)}'
        for row in pred[pred.fit_stabilized == 1].itertuples()})
    assert meta['stabilized_fits'] == expected_stabilized
    pred2, _, _ = pv.validate(df, *kwargs)
    assert np.allclose(pred.log_score, pred2.log_score)
    assert pred[['fold', 'segment_id', 'model']].equals(
        pred2[['fold', 'segment_id', 'model']])


def test_fold_isolation_and_test_outcome_independence():
    rng = np.random.default_rng(29)
    df = _synthetic_frame(rng, 120, include_tiers=True)
    kwargs = (['AADT'], 'ObsCrashes', 'hb_rate', ['crit_rate'],
              'length', 'segment_id', 3, 7)
    calls = []
    real_fit = pv._fit_predict

    def spy(train, test, features, ycol, offset_col, **kwargs):
        calls.append((set(train.segment_id.astype(str)),
                      set(test.segment_id.astype(str))))
        return real_fit(train, test, features, ycol, offset_col, **kwargs)

    pv._fit_predict = spy
    try:
        pred, _, _ = pv.validate(df, *kwargs)
    finally:
        pv._fit_predict = real_fit
    all_ids = set(df.segment_id.astype(str))
    assert len(calls) == 3 * 3
    for train_ids, test_ids in calls:
        assert train_ids.isdisjoint(test_ids)
        assert train_ids | test_ids == all_ids
        assert test_ids

    # Change only fold-1 outcomes. Fold-1 predictions must not change.
    fold_ids = set(pred.loc[pred.fold == 1, 'segment_id'].astype(str))
    df_alt = df.copy()
    df_alt.loc[df_alt.segment_id.astype(str).isin(fold_ids),
               'ObsCrashes'] = 999
    pred_alt, _, _ = pv.validate(df_alt, *kwargs)
    left = pred[pred.fold == 1].sort_values(['model', 'segment_id'])
    right = pred_alt[pred_alt.fold == 1].sort_values(
        ['model', 'segment_id'])
    assert np.allclose(left.predicted_crashes.to_numpy(),
                       right.predicted_crashes.to_numpy())


def test_constant_feature_is_dropped_before_extrapolation_check():
    rng = np.random.default_rng(31)
    train = _synthetic_frame(rng, 200)
    test = _synthetic_frame(rng, 40)
    train['const_rate'] = 1.0
    test['const_rate'] = 1e6
    mu, alpha, stabilized = pv._fit_predict(
        train, test, ['AADT', 'const_rate'], 'ObsCrashes', 'length')
    mu_plain, alpha_plain, stabilized_plain = pv._fit_predict(
        train, test, ['AADT'], 'ObsCrashes', 'length')
    assert stabilized is False and stabilized_plain is False
    assert np.allclose(mu, mu_plain)
    assert np.isclose(alpha, alpha_plain)
    try:
        pv._fit_predict(train, test, ['const_rate'],
                        'ObsCrashes', 'length')
    except RuntimeError as exc:
        assert 'No stable Negative Binomial fit' in str(exc)
    else:
        raise AssertionError('constant-only design must be rejected')


def test_nb2_default_start_failure_uses_explicit_start():
    rng = np.random.default_rng(37)
    train = _synthetic_frame(rng, 200)
    test = _synthetic_frame(rng, 40)
    real_fit = pv.sm.NegativeBinomial.fit
    seen = []

    def fake_fit(self, *args, **kwargs):
        start = kwargs.get('start_params', args[0] if args else None)
        seen.append(start)
        if start is None:
            raise RuntimeError('simulated default-start overflow')
        return real_fit(self, *args, **kwargs)

    nb2_class = pv.sm.NegativeBinomial
    nb2_class.fit = fake_fit
    try:
        mu, alpha, stabilized = pv._fit_predict(
            train, test, ['AADT'], 'ObsCrashes', 'length')
    finally:
        nb2_class.fit = real_fit
    assert seen[0] is None
    assert any(start is not None for start in seen)
    assert np.isfinite(alpha) and alpha > 0
    assert np.all(np.isfinite(mu)) and np.all(mu > 0)
    assert stabilized is False


def test_unstable_m3_fit_is_stabilized():
    rng = np.random.default_rng(23)

    def make(n, extreme=False):
        aadt = rng.normal(size=n)
        length = rng.uniform(0.2, 2.0, size=n)
        cand = np.exp(rng.normal(scale=0.4, size=n))
        crit = np.exp(rng.normal(scale=0.4, size=n))
        ext = np.exp(rng.normal(scale=0.4, size=n))
        mu = length * np.exp(-1.0 + 0.4 * aadt + 0.25 * np.log1p(ext))
        y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
        frame = pd.DataFrame({'ObsCrashes': y, 'length': length,
                              'AADT': aadt, 'cand_rate': cand,
                              'crit_rate': crit, 'ext_rate': ext})
        if extreme:
            frame.loc[0, 'ext_rate'] = 1e9
        return frame

    train = make(300)
    test = make(60, extreme=True)
    mu, alpha, stabilized = pv._fit_predict(
        train, test, ['AADT', 'cand_rate', 'crit_rate', 'ext_rate'],
        'ObsCrashes', 'length')
    assert stabilized is True
    assert np.isfinite(alpha) and alpha > 0
    assert np.all(np.isfinite(mu)) and np.all(mu > 0)
    assert float(mu.max()) < 25.0 * max(1.0, float(train.ObsCrashes.max()))


def test_model_c_gamma_identical_rows_and_crash_offset():
    rng = np.random.default_rng(41)
    n = 600
    exposure = rng.uniform(0.2, 2.0, size=n)
    aadt = rng.normal(size=n)
    hb = rng.uniform(0.0, 3.0, size=n)
    mu = exposure * np.exp(-0.5 + 0.4 * aadt + 0.6 * hb)
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    df = pd.DataFrame({
        'segment_id': np.arange(n),
        'ObsCrashes': y,
        'crash_exposure': exposure,
        'AADT': aadt,
        'log1p_hb_per_km': hb,
    })
    pred, folds, meta = pv.validate_model_c(
        df, ['AADT'], folds=3, seed=13)
    m1 = pred[pred.model == 'M1_geometry'].sort_values(['fold', 'segment_id'])
    m2 = pred[pred.model == 'M2_observed_HB'].sort_values(['fold', 'segment_id'])
    assert m1[['fold', 'segment_id', 'observed_crashes']].reset_index(
        drop=True).equals(
        m2[['fold', 'segment_id', 'observed_crashes']].reset_index(drop=True))
    assert meta['identical_rows_all_models'] is True
    assert meta['offset_col'] == 'crash_exposure'
    m2_folds = folds[folds.model == 'M2_observed_HB'].sort_values('fold')
    assert np.isfinite(m2_folds.gamma).all()
    assert (m2_folds.gamma_se > 0).all()
    assert abs(float(m2_folds.gamma.mean()) - 0.6) < 0.25
    assert folds.loc[folds.model == 'M1_geometry', 'gamma'].isna().all()
    # Both models use the crash exposure offset. Double exposure only for
    # fold-1 held-out segments; their fold-1 training rows are unchanged, so
    # fold-1 predictions for M1 and M2 must double and gamma must stay fixed.
    fold1_ids = set(pred.loc[pred.fold == 1, 'segment_id'].astype(str))
    df2 = df.copy()
    mask = df2['segment_id'].astype(str).isin(fold1_ids)
    df2.loc[mask, 'crash_exposure'] *= 2.0
    pred2, folds2, _ = pv.validate_model_c(df2, ['AADT'], folds=3, seed=13)
    for model in ('M1_geometry', 'M2_observed_HB'):
        a = pred[(pred.fold == 1) & (pred.model == model)].sort_values(
            'segment_id')
        b = pred2[(pred2.fold == 1) & (pred2.model == model)].sort_values(
            'segment_id')
        assert np.allclose(b.predicted_crashes,
                           2.0 * a.predicted_crashes, rtol=1e-5)
    g1 = folds[(folds.model == 'M2_observed_HB') &
               (folds.fold == 1)].gamma.iloc[0]
    g2 = folds2[(folds2.model == 'M2_observed_HB') &
                (folds2.fold == 1)].gamma.iloc[0]
    assert np.isclose(g1, g2)
    gain = float(m2.delta_log_score.mean())
    assert np.isfinite(gain) and gain > 0.0


def test_spatial_group_folds_are_intact_and_fold_table_is_checked():
    rng = np.random.default_rng(43)
    n = 180
    df = _synthetic_frame(rng, n)
    df['lga'] = rng.choice(['A', 'B', 'C', 'D', 'E', 'F'], size=n)
    fold_tbl = assign_group_folds(df, group_col='lga', k=3, seed=11)
    merged = df.merge(fold_tbl, on='segment_id', validate='one_to_one')
    assert merged.groupby('lga').fold.nunique().max() == 1
    fold_tbl2 = assign_group_folds(df, group_col='lga', k=3, seed=11)
    assert fold_tbl.equals(fold_tbl2)
    kwargs = (['AADT'], 'ObsCrashes', 'hb_rate', [],
              'length', 'segment_id', 3, 11)
    pred, _, meta = pv.validate(
        df, *kwargs, fold_table=fold_tbl, fold_source='grouped test folds')
    assert meta['fold_source'] == 'grouped test folds'
    assert meta['identical_rows_all_models'] is True
    assert set(pred.fold) == {1, 2, 3}
    assert pred.groupby('model').size().eq(n).all()
    for _, row in fold_tbl.iterrows():
        fold = int(row.fold) + 1
        model_fold = pred[(pred.fold == fold) &
                          (pred.model == 'M1_geometry')]
        assert len(model_fold) >= 1
    bad = fold_tbl.copy()
    bad.loc[0, 'fold'] = 99
    try:
        pv.validate(df, *kwargs, fold_table=bad)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid fold labels accepted')
    missing = fold_tbl.iloc[1:].copy()
    try:
        pv.validate(df, *kwargs, fold_table=missing)
    except ValueError:
        pass
    else:
        raise AssertionError('fold table with missing segments accepted')


def test_spatial_stability_repeats_and_loo_report_heldout_groups():
    rng = np.random.default_rng(47)
    n = 360
    exposure = rng.uniform(0.2, 2.0, size=n)
    aadt = rng.normal(size=n)
    hb = rng.uniform(0.0, 3.0, size=n)
    mu = exposure * np.exp(-0.5 + 0.4 * aadt + 0.5 * hb)
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    groups = np.array([f'G{k}' for k in range(6)])
    group_sizes = [120, 90, 60, 45, 30, 15]
    lga = np.repeat(groups, group_sizes)
    rng.shuffle(lga)
    df = pd.DataFrame({
        'segment_id': np.arange(n),
        'ObsCrashes': y,
        'crash_exposure': exposure,
        'AADT': aadt,
        'log1p_hb_per_km': hb,
        'lga': lga,
    })
    sizes = pd.Series(lga).value_counts()
    result = run_spatial_stability(
        df, ['AADT'], 'lga', folds=3, repeats=2, seed=5, progress=False)
    meta = result['metadata']
    assert meta['rows'] == n
    assert meta['n_groups'] == 6
    assert meta['repeats_completed'] == 2
    assert meta['gain_summary']['n'] == 2
    assert meta['fold_gamma_summary']['n'] == 6
    assert meta['identical_rows_all_models'] is True
    for _, sub in result['repeat_folds'].groupby('repeat'):
        m2_sub = sub[sub.model == 'M2_observed_HB']
        held = []
        for row in m2_sub.itertuples():
            labels = str(row.heldout_groups).split(';')
            assert row.n == sum(int(sizes[g]) for g in labels)
            held.extend(labels)
        assert sorted(held) == sorted(groups)
    loo = result['leave_one_group_out_folds']
    loo_m2 = loo[loo.model == 'M2_observed_HB']
    for row in loo_m2.itertuples():
        assert row.n == int(sizes[row.heldout_groups])
    assert sorted(loo_m2.heldout_groups) == sorted(groups)
    assert sorted(result['leave_one_group_out']['gain_by_group']) == sorted(
        groups)
    repeat_folds = result['repeat_folds']
    assert meta['n_stabilized_fits'] == int(
        (repeat_folds.fit_stabilized == 1).sum())
    assert meta['n_stabilized_fits_combined'] == (
        meta['n_stabilized_fits']
        + result['leave_one_group_out']['n_stabilized_fits'])
    repeat_m2_stabilized = int((
        repeat_folds.loc[repeat_folds.model == 'M2_observed_HB',
                         'fit_stabilized'] == 1).sum())
    assert meta['n_stabilized_m2_folds'] == repeat_m2_stabilized
    assert meta['n_stabilized_m2_folds_combined'] == (
        repeat_m2_stabilized
        + result['leave_one_group_out']['n_stabilized_m2_folds'])
    assert len(meta['stabilized_fits']) == meta['n_stabilized_fits']
    assert len(meta['stabilized_fits_combined']) == meta[
        'n_stabilized_fits_combined']


def test_diagnostics_nb2_fit_predict_and_score():
    rng = np.random.default_rng(53)
    n = 400
    exposure = rng.uniform(0.2, 2.0, size=n)
    aadt = rng.normal(size=n)
    hb = rng.uniform(0.0, 3.0, size=n)
    mu = exposure * np.exp(-0.5 + 0.4 * aadt + 0.6 * hb)
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    df = pd.DataFrame({
        'ObsCrashes': y,
        'crash_exposure': exposure,
        'log_crash_exposure': np.log(exposure),
        'AADT': aadt,
        'log1p_hb_per_km': hb,
    })
    fit = fit_nb2(
        df, ['AADT', 'log_crash_exposure', 'log1p_hb_per_km'],
        offset=False)
    assert abs(fit['coefs']['log_crash_exposure']['estimate'] - 1.0) < 0.3
    assert abs(fit['coefs']['log1p_hb_per_km']['estimate'] - 0.6) < 0.3
    pred = predict_nb2(fit, df, offset=False)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)
    scores = pv.nb2_log_score(y, pred, fit['alpha'])
    assert np.all(np.isfinite(scores))
    assert float(scores.mean()) > -5.0


def test_diagnostics_cv_contrasts_and_scores():
    rng = np.random.default_rng(59)
    n = 240
    exposure = rng.uniform(0.2, 2.0, size=n)
    aadt = rng.normal(size=n)
    hb = rng.uniform(0.0, 3.0, size=n)
    zero = (rng.uniform(size=n) < 0.2).astype(float)
    hb = hb * (1.0 - zero)
    mu = exposure * np.exp(-0.5 + 0.4 * aadt + 0.3 * hb + 0.2 * zero)
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    data = pd.DataFrame({
        'segment_id': np.arange(n),
        'ObsCrashes': y,
        'crash_exposure': exposure,
        'log_crash_exposure': np.log(exposure),
        'AADT': aadt,
        'log1p_hb_per_km': hb,
        'hb_zero_observed': zero,
    })
    scores, folds, contrasts = cv_diagnostics(
        data, ['AADT'], folds=2, seed=7)
    assert set(scores['model']) == {
        'canonical_M1', 'canonical_M2', 'free_M1', 'free_M2',
        'zero_M2', 'free_zero_M2'}
    assert (scores['n'] == n).all()
    assert np.isfinite(scores['mean_log_score']).all()
    assert set(folds['fold']) == {1, 2}
    assert (contrasts['n'] == n).all()
    assert np.isfinite(contrasts['mean_delta_log_score']).all()
    by_name = contrasts.set_index('contrast')
    assert set(by_name.index) == {
        'canonical_HB_gain', 'free_length_HB_gain',
        'zero_M2_vs_canonical_M1', 'free_zero_M2_vs_free_M1',
        'free_M1_vs_canonical_M1', 'free_M2_vs_canonical_M2',
        'zero_M2_vs_canonical_M2'}
    score_by_model = scores.set_index('model')['mean_log_score']
    assert np.isclose(
        float(by_name.loc['canonical_HB_gain', 'mean_delta_log_score']),
        float(score_by_model['canonical_M2']
              - score_by_model['canonical_M1']))


def test_prepare_input_separates_missing_and_zero_coverage():
    df = pd.DataFrame({
        'segment_id': ['missing', 'zero', 'positive'],
        'ObsCrashes': [0, 1, 2],
        'seg_len_km': [1.0, 2.0, 0.5],
        'lga': [np.nan, 'Brisbane', 'Brisbane'],
        'AADT': [1000.0, 2000.0, np.nan],
        'HB_Total': [0, 0, 10],
        'hb_candidate': [0, 0, 8],
        'hb_critical': [0, 0, 2],
        'hb_extreme': [0, 0, 0],
    })
    out, summary = prepare(df, geometry=['AADT'])
    assert summary['rows'] == 3
    assert summary['covered_rows'] == 2
    assert summary['missing_coverage_rows'] == 1
    assert summary['observed_zero_hb_rows'] == 1
    assert summary['positive_hb_rows'] == 1
    row = out.set_index('segment_id')
    assert row.loc['missing', 'telematics_coverage'] == 0
    assert np.isnan(row.loc['missing', 'hb_per_km'])
    assert np.isnan(row.loc['missing', 'log1p_hb_per_km'])
    assert row.loc['zero', 'telematics_coverage'] == 1
    assert row.loc['zero', 'hb_per_km'] == 0.0
    assert row.loc['zero', 'hb_zero_observed'] == 1
    assert row.loc['positive', 'hb_per_km'] == 20.0
    assert row.loc['positive', 'AADT'] == 0.0


if __name__ == '__main__':
    test_heldout_and_missing_coverage()
    test_fold_isolation_and_test_outcome_independence()
    test_constant_feature_is_dropped_before_extrapolation_check()
    test_nb2_default_start_failure_uses_explicit_start()
    test_unstable_m3_fit_is_stabilized()
    test_model_c_gamma_identical_rows_and_crash_offset()
    test_spatial_group_folds_are_intact_and_fold_table_is_checked()
    test_spatial_stability_repeats_and_loo_report_heldout_groups()
    test_diagnostics_nb2_fit_predict_and_score()
    test_diagnostics_cv_contrasts_and_scores()
    test_prepare_input_separates_missing_and_zero_coverage()
    print('proxy validation tests passed')
