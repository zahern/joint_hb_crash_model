"""Run: python -m pytest hb_search/test_copula_exposure_check.py"""
import numpy as np
import pandas as pd

from hb_search import copula_exposure_check as ce


def test_shared_exposure_error_looks_like_dependence_until_length_is_free():
    """Independent counts, both with length elasticity 0.4."""
    rng = np.random.default_rng(5)
    n = 2500
    length = np.exp(rng.normal(0, 1.2, n))
    x = rng.normal(size=n)

    def draw(b):
        mu = np.exp(1.5 + b * x + 0.4 * np.log(length))
        return rng.negative_binomial(2.0, 2.0 / (2.0 + mu))

    df = pd.DataFrame({'x': x, 'crash_exposure': length,
                       'HB_Total': draw(0.3), 'ObsCrashes': draw(0.2)})
    t = ce.compare(df, ['x'], ['x'], families=('Frank',)).set_index('length')
    assert t.loc['fixed at 1', 'lr'] > 50
    assert t.loc['free', 'lr'] < 11
