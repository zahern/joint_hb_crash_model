"""Synthetic smoke test for the real held-out NB2 validation path.
Run: python -m hb_search.test_proxy_validation
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hb_search.proxy_validation import _fit_predict, validate  # noqa: E402


def test_heldout_and_missing_coverage():
    rng = np.random.default_rng(17)
    n = 240
    aadt = rng.normal(size=n)
    length = rng.uniform(0.2, 2.0, size=n)
    hb_rate = np.exp(0.3 * aadt + rng.normal(scale=0.5, size=n))
    mu = length * np.exp(-0.5 + 0.6 * aadt + 0.5 * np.log(hb_rate))
    y = rng.negative_binomial(1.0, 1.0 / (1.0 + mu))
    df = pd.DataFrame({'segment_id': np.arange(n), 'ObsCrashes': y,
                       'length': length, 'AADT': aadt, 'hb_rate': hb_rate})
    df.loc[0, 'hb_rate'] = np.nan  # no coverage, not a zero
    pred, folds, meta = validate(df, ['AADT'], 'ObsCrashes', 'hb_rate', [],
                                 'length', 'segment_id', 5, 42)
    assert meta['rows_after_complete_case'] == n - 1
    assert set(pred.model) == {'M1_geometry', 'M2_observed_HB'}
    assert len(pred) == 2 * (n - 1)
    assert pred.groupby(['model', 'segment_id']).size().eq(1).all()
    assert np.isfinite(pred.log_score).all()
    assert np.isfinite(folds.mean_delta_log_score).all()
    assert folds.loc[folds.model == 'M1_geometry', 'mean_delta_log_score'].abs().max() < 1e-10
    # Same seed must give the same fold membership; test segments must never
    # appear in their own training fold (fold assignment is by segment).
    pred2, _, _ = validate(df, ['AADT'], 'ObsCrashes', 'hb_rate', [],
                           'length', 'segment_id', 5, 42)
    assert pred[['fold', 'segment_id', 'model']].equals(
        pred2[['fold', 'segment_id', 'model']])
    for f in sorted(pred.fold.unique()):
        test_ids = set(pred.loc[pred.fold == f, 'segment_id'])
        train_ids = set(pred.loc[pred.fold != f, 'segment_id'])
        assert not (test_ids & train_ids)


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
    mu, alpha, stabilized = _fit_predict(
        train, test, ['AADT', 'cand_rate', 'crit_rate', 'ext_rate'],
        'ObsCrashes', 'length')
    assert stabilized is True
    assert np.isfinite(alpha) and alpha > 0
    assert np.all(np.isfinite(mu)) and np.all(mu > 0)
    assert float(mu.max()) < 25.0 * max(1.0, float(train.ObsCrashes.max()))


if __name__ == '__main__':
    test_heldout_and_missing_coverage()
    test_unstable_m3_fit_is_stabilized()
    print('proxy validation smoke test passed')
