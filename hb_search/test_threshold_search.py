"""Run: python -m pytest hb_search/test_threshold_search.py"""
import json

import numpy as np
import pandas as pd
import pytest

from hb_search import predicted_hb_control as pc
from hb_search import threshold_search as ts


def make(n=1500, seed=0):
    """Counts driven by a and b only; length elasticity 0.6; c, d are noise."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 4)), columns=list('abcd'))
    x['log_len'] = rng.normal(0, 1, n)
    mu = np.exp(1 + 0.5 * x.a - 0.4 * x.b + 0.6 * x.log_len)
    x['y'] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    return x


def test_fast_fit_matches_the_statsmodels_optimum():
    df = make()
    fast = ts.fit_nb2(df[['a', 'b', 'log_len']].to_numpy(), df['y'].to_numpy())
    df['crash_exposure'] = 1.0
    ref = pc.fit_nb2(df, ['a', 'b', 'log_len'], 'y', False)
    assert fast['converged']
    assert fast['ll'] == pytest.approx(ref['llf'], abs=1e-3)
    assert fast['alpha'] == pytest.approx(ref['alpha'], rel=1e-2)


def test_p_values_match_statsmodels():
    import statsmodels.api as sm
    df = make()
    x = df[['a', 'b', 'c', 'log_len']].to_numpy()
    fast = ts.fit_nb2(x, df['y'].to_numpy())
    z = (x - x.mean(0)) / x.std(0)
    ref = sm.NegativeBinomial(df['y'], sm.add_constant(z)).fit(
        disp=False, maxiter=500)
    assert np.allclose(fast['p'], np.asarray(ref.pvalues)[1:-1], atol=1e-3)


def test_search_finds_the_true_drivers_and_always_keeps_length():
    out = ts.search(make(), list('abcd'), 'y', seed=1, maxiter=8, popsize=6)
    assert out['features'] == ['a', 'b']
    assert out['length_elasticity'] == pytest.approx(0.6, abs=0.08)


def test_search_is_reproducible_for_a_seed():
    kw = dict(seed=3, maxiter=3, popsize=5)
    assert (ts.search(make(400), list('abcd'), 'y', **kw)
            == ts.search(make(400), list('abcd'), 'y', **kw))


def test_uncovered_segments_never_enter_the_search():
    df = pd.DataFrame({'lga': ['A', None, ' ', None], 'HB_Total': [0, 0, 0, 3]})
    assert ts.covered(df).tolist() == [True, False, False, True]


def test_summary_reports_stability_overlap_and_transfer():
    df = make()
    df['z'] = make(seed=9)['y'].to_numpy()
    parts = [{'response': r, 'seed': s, 'features': f, 'penalised_bic': b,
              'status': 'ACCEPT'}
             for r, s, f, b in [('y', 1, ['a', 'b'], 10.0),
                                ('y', 2, ['a'], 12.0),
                                ('z', 1, ['c'], 5.0), ('z', 2, ['c'], 5.0)]]
    freq, overlap, transfer = ts.summarise(df, parts)
    freq = freq.set_index(['response', 'feature'])['share']
    assert freq['y', 'a'] == 1.0 and freq['y', 'b'] == 0.5
    pair = overlap.set_index(['response_a', 'response_b'])
    assert pair.loc[('y', 'y'), 'mean_jaccard_across_seeds'] == 0.5
    assert pair.loc[('z', 'z'), 'mean_jaccard_across_seeds'] == 1.0
    assert pair.loc[('y', 'z'), 'best_spec_jaccard'] == 0.0
    t = transfer.set_index(['specification', 'fitted_to'])['delta_bic']
    assert t['y', 'y'] == 0.0
    assert t['z', 'y'] > 100  # c does not explain y


def test_rejected_searches_are_kept_out_of_the_best_specification():
    parts = [{'response': 'y', 'seed': 1, 'features': ['d'],
              'penalised_bic': 1.0, 'status': 'REJECT'},
             {'response': 'y', 'seed': 2, 'features': ['a'],
              'penalised_bic': 9.0, 'status': 'ACCEPT'}]
    assert ts.best(parts, 'y')['features'] == ['a']


def test_resume_refuses_parts_from_other_settings(tmp_path):
    ts.save_part(tmp_path, {'response': 'y', 'seed': 1}, 'settings-1')
    assert ts.load_part(tmp_path, 'y', 1, 'settings-1')['seed'] == 1
    assert ts.load_part(tmp_path, 'y', 2, 'settings-1') is None
    with pytest.raises(ValueError, match='different settings'):
        ts.load_part(tmp_path, 'y', 1, 'settings-2')
    assert json.loads((tmp_path / 'y_seed1.json').read_text())
