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
