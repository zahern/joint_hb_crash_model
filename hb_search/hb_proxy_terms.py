"""Model C observed-HB feature contract, without zero inflation.

Telematics coverage and exposure-normalised rates come from the existing
hb_search.prepare_proxy_validation_input module: missing coverage is NaN, not
an observed zero, and observed zeros stay log1p(0)=0. Crash exposure is the
separate ``crash_exposure`` column.
"""
from __future__ import annotations

try:
    from .prepare_proxy_validation_input import GEOMETRY, prepare
except ImportError:  # imported flat with hb_search/ on sys.path
    from prepare_proxy_validation_input import GEOMETRY, prepare

HB_FEATURE = "log1p_hb_per_km"
CRASH_EXPOSURE = "crash_exposure"
COVERAGE_COL = "telematics_coverage"


def crash_proxy_features(geometry_features, *, hb_feature=HB_FEATURE):
    """Fixed-effect candidate universe for Model C, preserving HB as a term."""
    if hb_feature in geometry_features:
        raise ValueError("HB term already in geometry-only baseline")
    return list(geometry_features) + [hb_feature]
