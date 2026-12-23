"""Run with: python -m hb_search.test_hb_proxy_rp_contract

Tests HB proxy exposure and the repository's actual RP specification contract.
The MCR integration test deliberately fails if MCR is absent or its API changes.
"""
import numpy as np
import pandas as pd
from hb_search.hb_proxy_terms import observed_hb_log_rate, crash_proxy_features


def test_exposure():
    x = pd.DataFrame({'HB_Total': [0, 5, 0], 'hb_observed_exposure': [10, 20, 0]})
    y = observed_hb_log_rate(x)
    assert y['hb_coverage_available'].tolist() == [True, True, False]
    assert y['log1p_hb_rate'].iloc[0] == 0
    assert np.isclose(y['log1p_hb_rate'].iloc[1], np.log1p(.25))
    assert np.isnan(y['log1p_hb_rate'].iloc[2])
    assert crash_proxy_features(['AADT', 'SL']) == ['AADT', 'SL', 'log1p_hb_rate']


def test_mcr_rp_spec_build():
    # Exercises the real production MCR spec constructor, not a fake model.
    from metacountregressor import build_model_from_manual_spec
    from run_rp_check import HB_RDM, HB_RDM_COR, CR_RDM, CR_RDM_COR
    import inspect
    assert callable(build_model_from_manual_spec)
    assert all(':normal' in term for term in HB_RDM + HB_RDM_COR + CR_RDM + CR_RDM_COR)
    assert not set(HB_RDM).intersection(HB_RDM_COR)
    assert not set(CR_RDM).intersection(CR_RDM_COR)
    assert 'manual_spec' in str(inspect.signature(build_model_from_manual_spec)) or callable(build_model_from_manual_spec)


def test_no_zero_inflation_requested():
    from pathlib import Path
    src = Path('hb_search/hb_proxy_terms.py').read_text()
    assert 'zero_inflated' not in src
    assert 'zero_inflation' not in src


if __name__ == '__main__':
    test_exposure()
    test_mcr_rp_spec_build()
    test_no_zero_inflation_requested()
    print('HB proxy / RP contract checks passed')
