"""Synthetic tests for the predicted-HB exposure control.

Run: python -m pytest hb_search/test_predicted_hb_control.py
"""
import numpy as np
import pandas as pd
import pytest

from hb_search import predicted_hb_control as pc

CRASH = ['g1']
HB = ['g1', 'g2']


def make(n=2400, elasticity=0.5, g2_crash=0.0, seed=3):
    """Crashes depend on g1 and length^elasticity; HB on g1, g2 and length."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(n, 2))
    length = np.exp(rng.normal(0, 1, n))
    hb_mu = length * np.exp(2 + 0.4 * g[:, 0] + 0.8 * g[:, 1])
    mu = np.exp(0.5 + 0.3 * g[:, 0] + g2_crash * g[:, 1]
                + elasticity * np.log(length))
    return pd.DataFrame({
        'segment_id': np.arange(n).astype(str),
        'lga': [f'L{i % 4}' for i in range(n)],
        'g1': g[:, 0], 'g2': g[:, 1], 'crash_exposure': length,
        'HB_Total': rng.negative_binomial(2.0, 2.0 / (2.0 + hb_mu)),
        'ObsCrashes': rng.negative_binomial(2.0, 2.0 / (2.0 + mu))})


@pytest.fixture(scope='module')
def exposure_only():
    return pc.held_out(make(), CRASH, HB).set_index('contrast')


def test_predicted_hb_gains_when_only_the_exposure_form_is_wrong(exposure_only):
    """HB has no crash effect here, yet the published contrast is positive."""
    assert exposure_only.loc['predHB | fixed exposure', 'total_gain'] > 20


def test_that_gain_vanishes_once_exposure_is_free(exposure_only):
    assert abs(exposure_only.loc['predHB | free exposure', 'total_gain']) < 5


def test_omitted_geometry_explains_a_gain_without_hb():
    """g2 affects crashes but is left out of the crash model. The predicted-HB
    term picks that up, and so does g2 itself, with no HB data at all."""
    g = pc.held_out(make(g2_crash=0.4), CRASH, HB).set_index('contrast')
    assert g.loc['predHB | free exposure', 'total_gain'] > 20
    assert (g.loc['HB geometry | free exposure', 'total_gain']
            > g.loc['predHB | free exposure', 'total_gain'] - 5)


def test_in_sample_lr_has_the_same_controls():
    t = pc.in_sample(make(), CRASH, HB).set_index('contrast')
    assert t.loc['predHB | fixed exposure', 'lr'] > 40
    assert t.loc['predHB | free exposure', 'lr'] < 11
