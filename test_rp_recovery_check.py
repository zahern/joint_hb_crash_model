"""Run: python -m pytest test_rp_recovery_check.py"""
import pandas as pd

import rp_recovery_check as rc


def _rows(**kw):
    base = {'true_sd': 0.6, 'draws': 200, 'seed': 0, 'converged': True,
            'se_finite': True, 'sd_hat': 0.6, 'sd_se': 0.1, 'lr_p': 1e-6}
    return [{**base, **kw, 'seed': s} for s in range(5)]


def test_good_recovery_is_accepted():
    df = pd.DataFrame(_rows() + _rows(true_sd=0.0, sd_hat=0.05, lr_p=0.5))
    assert set(rc.judge(df)['verdict']) == {'ACCEPT'}


def test_missed_or_invented_heterogeneity_is_rejected():
    df = pd.DataFrame(_rows(sd_hat=0.1, lr_p=0.4)
                      + _rows(true_sd=0.0, sd_hat=0.4))
    assert set(rc.judge(df)['verdict']) == {'REJECT'}


def test_non_converged_fit_or_too_few_seeds_is_rejected():
    bad = pd.DataFrame(_rows())
    bad.loc[0, 'converged'] = False
    assert rc.judge(bad)['verdict'].tolist() == ['REJECT']
    assert rc.judge(pd.DataFrame(_rows()[:2]))['verdict'].tolist() == [
        'REJECT']


def test_simulated_data_has_the_requested_heterogeneity():
    a, b = rc.simulate(4000, 0.0, 1), rc.simulate(4000, 0.8, 1)
    assert a['x1'].equals(b['x1'])
    assert b['y'].var() > a['y'].var()
