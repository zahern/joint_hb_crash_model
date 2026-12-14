"""Shared numerics for the discrete copula fits.

Issue #8 in the repository: the independence baseline and the copula
likelihood used different floors (1e-10 vs 1e-300). A single floored row then
cost -23.03 in the independence log-likelihood but -690.78 in the copula
log-likelihood, which manufactures a large negative likelihood ratio even
when the copula is nested inside independence.

This module holds one floor constant and one rectangle-pmf implementation so
both likelihoods are computed on the same footing. `test_copula_numerics.py`
checks the identity, normalisation, non-negativity and the sign of the
likelihood ratio.

Nothing here imports MetaCount, so the tests run without the model package.
"""
import numpy as np
from scipy import stats as sps

# One floor for every likelihood in the copula code. Do not use a different
# value for the independence baseline: that is the bug this module fixes.
FLOOR = 1e-300
# CDF arguments are clipped away from 0 and 1 to keep the copula CDFs finite.
CDF_EPS = 1e-10


def nb_cdf(y, mu, alpha):
    """NB2 CDF, P(Y <= y | mu, alpha), with Var = mu + alpha * mu^2."""
    r = 1.0 / np.asarray(alpha, dtype=float)
    p = 1.0 / (1.0 + np.asarray(alpha, dtype=float) * np.asarray(mu, dtype=float))
    return sps.nbinom.cdf(y, r, p)


def nb_pmf(y, mu, alpha):
    """NB2 pmf, same parameterisation as `nb_cdf`."""
    r = 1.0 / np.asarray(alpha, dtype=float)
    p = 1.0 / (1.0 + np.asarray(alpha, dtype=float) * np.asarray(mu, dtype=float))
    return sps.nbinom.pmf(y, r, p)


def frank_cop(u, v, theta):
    denom = np.expm1(-theta)
    if abs(denom) < FLOOR:
        return u * v
    return -np.log1p(np.expm1(-theta * u) * np.expm1(-theta * v) / denom) / theta


def normal_cop(u, v, rho):
    if abs(rho) < 1e-8:
        return u * v
    from scipy.stats import norm, multivariate_normal
    u = np.clip(u, CDF_EPS, 1 - CDF_EPS)
    v = np.clip(v, CDF_EPS, 1 - CDF_EPS)
    pts = np.column_stack([norm.ppf(u), norm.ppf(v)])
    return multivariate_normal.cdf(pts, mean=[0, 0], cov=[[1, rho], [rho, 1]])


def clayton_cop(u, v, theta):
    if theta < 1e-6:
        return u * v
    a = np.maximum(u ** (-theta) + v ** (-theta) - 1.0, FLOOR)
    return a ** (-1.0 / theta)


def joe_cop(u, v, theta):
    if float(np.min(theta) if np.ndim(theta) else theta) < 1.0 + 1e-8:
        return u * v
    th = theta
    a = (1.0 - u) ** th + (1.0 - v) ** th - ((1.0 - u) * (1.0 - v)) ** th
    return 1.0 - np.maximum(a, FLOOR) ** (1.0 / th)


def rectangle_pmf(u1c, u1p, u2c, u2p, cop_fn, theta):
    """Raw rectangle probability, no floor applied.

    P(Y1=y1, Y2=y2) = C(u1c,u2c) - C(u1c,u2p) - C(u1p,u2c) + C(u1p,u2p).
    A negative value means the finite difference cancelled; callers must count
    it, not hide it.
    """
    return (cop_fn(u1c, u2c, theta) - cop_fn(u1c, u2p, theta)
            - cop_fn(u1p, u2c, theta) + cop_fn(u1p, u2p, theta))


def log_pmf(pmf):
    """Log of a pmf with the shared floor."""
    return np.log(np.maximum(pmf, FLOOR))


def n_floored(pmf):
    """How many entries sit on the floor."""
    return int((np.asarray(pmf) <= FLOOR * 1.000001).sum())


def independence_loglik(u1c, u1p, u2c, u2p):
    """Independence log-likelihood on the same floor as the copula fit."""
    return float(np.sum(log_pmf(rectangle_pmf(u1c, u1p, u2c, u2p,
                                              lambda u, v, t: u * v, 0.0))))


def fit_is_valid(nclip_copula, nclip_indep):
    """A likelihood ratio is only reportable when neither side hit the floor."""
    return int(nclip_copula) == 0 and int(nclip_indep) == 0


def gate_or_exit(rows, where, name_key="model"):
    """Stop the run when any fitted row hit the floor (issue #8).

    Called immediately before a table is written, so an uninterpretable
    likelihood ratio cannot reach a CSV or a .tex file.
    """
    bad = [r for r in rows if not bool(r.get("valid", True))]
    if bad:
        for r in bad:
            print(f"  REJECTED {r.get(name_key)}: nclip={r.get('nclip')} "
                  f"nclip_indep={r.get('nclip_indep')}")
        raise SystemExit(
            f"{where}: floored rectangle probabilities, so the likelihood "
            "ratio is not reportable; no table written (issue #8)")
    return True
