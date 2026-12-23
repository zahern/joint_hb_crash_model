"""Observed-HB predictor for NB2 crash models, without zero inflation.

The HB exposure must measure *observed telematics coverage*; crash exposure
is a separate offset. No coverage is missing, not a measured zero event count.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def observed_hb_log_rate(frame: pd.DataFrame, *, hb_col: str = 'HB_Total',
                         hb_exposure_col: str = 'hb_observed_exposure',
                         output_col: str = 'log1p_hb_rate') -> pd.DataFrame:
    if hb_col not in frame or hb_exposure_col not in frame:
        raise KeyError(f'Required columns: {hb_col}, {hb_exposure_col}')
    out = frame.copy()
    hb = pd.to_numeric(out[hb_col], errors='coerce').to_numpy(dtype=float)
    exposure = pd.to_numeric(out[hb_exposure_col], errors='coerce').to_numpy(dtype=float)
    invalid = (~np.isfinite(hb) | ~np.isfinite(exposure) |
               (hb < 0) | (exposure < 0) |
               ((exposure == 0) & (hb > 0)))
    if np.any(invalid):
        raise ValueError('Invalid HB count or telematics exposure')
    rate = np.full(len(out), np.nan)
    covered = exposure > 0
    rate[covered] = np.log1p(hb[covered] / exposure[covered])
    out[output_col] = rate
    out['hb_coverage_available'] = covered
    return out


def crash_proxy_features(geometry_features, *, hb_feature='log1p_hb_rate'):
    """Fixed-effect candidate universe for M2, preserving HB as testable term."""
    if hb_feature in geometry_features:
        raise ValueError('HB term already in geometry-only baseline')
    return list(geometry_features) + [hb_feature]
