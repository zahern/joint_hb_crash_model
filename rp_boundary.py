"""Boundary-aware likelihood-ratio tests for random-parameter variance components.

Random-parameter variance and covariance parameters are constrained at zero
under the fixed-effect null, so the usual chi-square reference is not valid.
This module uses a chi-bar-square binomial-mixture reference for boundary
parameters: with ``n_boundary`` constrained parameters and
``dfree - n_boundary`` interior parameters, the reference is a mixture of
chi-square distributions on ``dfree - n_boundary + j`` degrees of freedom
with binomial weights ``C(n, j) / 2**n``. The mixture is exact for
independent one-sided variance components. For a correlated covariance block
it is a boundary-aware approximation. A documented Gaussian working-model
simulation on the benchmark design (``rp_boundary_sim.py``; checked by
``test_rp_boundary.py``) gives empirical size at the nominal 5% critical value
of 4.7% for hard braking and 3.6% for crashes (conservative), with simulated
null LR 99th percentiles of 14.5 and 10.4, far below the observed benchmark
statistics.
"""
from math import comb

from scipy.stats import chi2


def count_boundary_params(rdm_terms=None, rdm_cor_terms=None):
    """Return the number of variance/covariance parameters at the boundary."""
    n_ind = len(rdm_terms or ())
    m_cor = len(rdm_cor_terms or ())
    return n_ind + m_cor * (m_cor + 1) // 2


def boundary_lr_pvalue(lr, dfree, n_boundary):
    """P-value for a likelihood-ratio test with boundary-constrained parameters."""
    lr = max(float(lr), 0.0)
    dfree = int(dfree)
    n_boundary = int(n_boundary)
    if dfree < 1:
        raise ValueError("dfree must be at least 1")
    if n_boundary < 1:
        raise ValueError("n_boundary must be at least 1")
    if n_boundary > dfree:
        raise ValueError("n_boundary cannot exceed dfree")

    interior_df = dfree - n_boundary
    p = 0.0
    for j in range(n_boundary + 1):
        weight = comb(n_boundary, j) / float(2 ** n_boundary)
        df = interior_df + j
        if df == 0:
            survival = 1.0 if lr <= 0.0 else 0.0
        else:
            survival = float(chi2.sf(lr, df))
        p += weight * survival
    return float(min(max(p, 0.0), 1.0))


def rp_lr_test(ll_fixed, ll_random, k_fixed, k_random,
               rdm_terms=None, rdm_cor_terms=None):
    """Return a boundary-aware fixed-vs-random likelihood-ratio test."""
    lr = max(2.0 * (float(ll_random) - float(ll_fixed)), 0.0)
    dfree = int(k_random) - int(k_fixed)
    n_boundary = count_boundary_params(rdm_terms, rdm_cor_terms)
    p = boundary_lr_pvalue(lr, dfree, n_boundary)
    return {
        "lr": lr,
        "df": dfree,
        "n_boundary": n_boundary,
        "p": p,
        "method": "boundary_chi_bar_square",
    }
