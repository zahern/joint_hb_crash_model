"""Synthetic tests for the matched four-arm crash comparison.

Run: python -m pytest hb_search/test_proxy_four_arm.py
"""
import numpy as np
import pandas as pd
import pytest

from hb_search import proxy_four_arm as fa

GEOM = ['g1', 'g2']


def make(n=1500, gamma=0.0, elasticity=0.5, seed=0):
    """NB2 crashes with known HB effect and known exposure elasticity."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(n, 2))
    exposure = np.exp(rng.normal(0, 1, n))
    hb = np.abs(rng.normal(2, 1, n))
    mu = np.exp(0.3 + 0.3 * g[:, 0] + gamma * hb
                + elasticity * np.log(exposure))
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    return pd.DataFrame({
        'segment_id': [f's{i:05d}' for i in range(n)],
        'lga': [f'L{i % 6}' for i in range(n)],
        'g1': g[:, 0], 'g2': g[:, 1], 'ObsCrashes': y,
        'crash_exposure': exposure, 'log1p_hb_per_km': hb})


def gains(df, **kw):
    pred = fa.run_split(df, GEOM, fa.random_folds(df, 5, 42), **kw)
    return pred, fa.contrasts(pred).set_index('contrast')['mean_gain']


def test_all_arms_score_identical_rows_once():
    df = make(400)
    pred, _ = gains(df)
    assert set(pred.arm) == {'G0', 'G1', 'H0', 'H1'}
    for _, sub in pred.groupby('arm'):
        assert sorted(sub.segment_id) == sorted(df.segment_id)


def test_rows_without_hb_coverage_are_dropped_from_every_arm():
    df = make(400)
    df.loc[:49, 'log1p_hb_per_km'] = np.nan
    data = fa.cohort(df, GEOM)
    assert len(data) == 350
    assert data['log1p_hb_per_km'].notna().all()


def test_known_hb_signal_is_detected_against_the_matched_baseline():
    _, g = gains(make(gamma=0.5))
    assert g['H1-G1'] > 0.02


def test_no_hb_signal_gives_no_material_gain():
    _, g = gains(make(gamma=0.0))
    assert abs(g['H1-G1']) < 0.005


def test_exposure_misspecification_is_not_credited_to_hb():
    """Elasticity 0.5, no HB effect: G1-G0 is large, H1-G1 is not."""
    _, g = gains(make(gamma=0.0, elasticity=0.5))
    assert g['G1-G0'] > 0.02
    assert abs(g['H1-G1']) < 0.005


def test_mismatched_h1_minus_g0_is_never_reported():
    pred, g = gains(make(400))
    assert set(g.index) == {'H0-G0', 'H1-G1', 'G1-G0'}
    with pytest.raises(ValueError, match='exposure'):
        fa.hb_contrast('H1', 'G0')


def test_free_arm_recovers_the_exposure_elasticity():
    pred, _ = gains(make(3000, elasticity=0.5))
    e = pred.loc[pred.arm == 'G1', 'exposure_elasticity'].unique()
    assert np.allclose(e, 0.5, atol=0.08)
    assert (pred.loc[pred.arm == 'G0', 'exposure_elasticity'] == 1.0).all()


def test_grouped_folds_keep_each_region_whole():
    df = make(600)
    folds = fa.grouped_folds(df, 'lga', 3, 1)
    merged = df.merge(folds, on='segment_id')
    assert (merged.groupby('lga')['fold'].nunique() == 1).all()


def with_tiers(df, seed=1):
    """Add a rare-event rate that is unrelated to crashes, and one that is."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df['log1p_critical_per_km'] = df['log1p_hb_per_km']
    df['log1p_hb_per_km'] = np.abs(rng.normal(2, 1, len(df)))
    df['log1p_extreme_per_km'] = np.abs(rng.normal(2, 1, len(df)))
    return df


def threshold_gain(df, name, beyond_total=False):
    data, geom = fa.with_threshold(df, GEOM, name, beyond_total)
    pred = fa.run_split(data, geom, fa.random_folds(data, 5, 42))
    return fa.contrasts(pred).set_index('contrast')['mean_gain']['H1-G1']


def test_threshold_selects_the_rate_that_enters_the_hb_arms():
    df = with_tiers(make(gamma=0.5))
    assert threshold_gain(df, 'critical') > 0.02
    assert abs(threshold_gain(df, 'total')) < 0.005
    assert abs(threshold_gain(df, 'extreme')) < 0.005


def test_total_threshold_leaves_the_published_arms_unchanged():
    df = with_tiers(make(400))
    data, geom = fa.with_threshold(df, GEOM, 'total')
    assert geom == GEOM
    pd.testing.assert_frame_equal(data, df)


def test_beyond_total_puts_the_total_in_every_arm():
    """A tier that copies the total has nothing left to add beyond it."""
    df = with_tiers(make(gamma=0.5))
    df['log1p_hb_per_km'] = (df['log1p_critical_per_km']
                             + np.random.default_rng(3).normal(0, .01, len(df)))
    assert threshold_gain(df, 'critical') > 0.02
    assert abs(threshold_gain(df, 'critical', beyond_total=True)) < 0.005
    with pytest.raises(ValueError, match='total'):
        fa.with_threshold(df, GEOM, 'total', beyond_total=True)


def test_unknown_or_missing_threshold_is_refused():
    with pytest.raises(ValueError, match='threshold'):
        fa.with_threshold(make(50), GEOM, 'severe')
    with pytest.raises(KeyError, match='log1p_candidate_per_km'):
        fa.with_threshold(make(50), GEOM, 'candidate')


def search_table():
    return pd.DataFrame({
        'response': ['ObsCrashes', 'ObsCrashes', 'ObsCrashes', 'HB_Total'],
        'features': ['AADT SL', 'AADT IP', 'AADT NL', 'SL NL'],
        'penalised_bic': [120.0, 110.0, 90.0, 10.0],
        'status': ['ACCEPT', 'ACCEPT', 'REJECT', 'ACCEPT']})


def test_searched_geometry_is_the_best_accepted_crash_model(tmp_path):
    path = tmp_path / 'searches.csv'
    search_table().to_csv(path, index=False)
    assert fa.searched_geometry(path) == ['AADT', 'IP']


def test_searched_geometry_refuses_a_search_with_no_accepted_model(tmp_path):
    path = tmp_path / 'searches.csv'
    table = search_table()
    table['status'] = 'REJECT'
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match='accepted'):
        fa.searched_geometry(path)


def test_raw_table_is_prepared_with_the_searched_geometry(tmp_path):
    """Uncovered rows stay missing, and the searched columns are carried."""
    raw = pd.DataFrame({
        'segment_id': ['a', 'b', 'c'], 'lga': ['X', 'Y', None],
        'seg_len_km': [1.0, 2.0, 1.0], 'ObsCrashes': [1, 0, 2],
        'HB_Total': [3, 0, 0], 'hb_candidate': [2, 0, 0],
        'hb_critical': [1, 0, 0], 'hb_extreme': [0, 0, 0],
        'AADT': [1.0, 2.0, 3.0], 'NL': [2.0, 2.0, 4.0]})
    path = tmp_path / 'raw.csv'
    raw.to_csv(path, index=False)
    df = fa.load_raw(path, ['AADT', 'NL'])
    assert list(df['NL']) == [2.0, 2.0, 4.0]
    assert list(df['lga'][:2]) == ['X', 'Y']
    assert df['log1p_critical_per_km'].isna().tolist() == [False, False, True]
    assert len(fa.cohort(df, ['AADT', 'NL'])) == 2
