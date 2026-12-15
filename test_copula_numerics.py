"""Numeric checks for the discrete copula rectangle likelihood (issue #8).

Run: python test_copula_numerics.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copula_numerics as cn  # noqa: E402

FAMILIES = [
    ("frank", cn.frank_cop, 2.0),
    ("normal", cn.normal_cop, 0.4),
    ("clayton", cn.clayton_cop, 1.5),
    ("joe", cn.joe_cop, 2.0),
]


def margins(y1, y2, mu1, a1, mu2, a2):
    u1c = np.clip(cn.nb_cdf(y1, mu1, a1), cn.CDF_EPS, 1 - cn.CDF_EPS)
    u1p = np.where(y1 > 0,
                   np.clip(cn.nb_cdf(y1 - 1, mu1, a1), 0.0, 1 - cn.CDF_EPS), 0.0)
    u2c = np.clip(cn.nb_cdf(y2, mu2, a2), cn.CDF_EPS, 1 - cn.CDF_EPS)
    u2p = np.where(y2 > 0,
                   np.clip(cn.nb_cdf(y2 - 1, mu2, a2), 0.0, 1 - cn.CDF_EPS), 0.0)
    return u1c, u1p, u2c, u2p


def test_independence_identity():
    mu1, a1, mu2, a2 = 3.0, 0.8, 0.7, 1.2
    y1 = np.array([0, 1, 2, 5, 12], dtype=float)
    y2 = np.array([0, 0, 3, 1, 9], dtype=float)
    u = margins(y1, y2, mu1, a1, mu2, a2)
    rect = cn.rectangle_pmf(*u, lambda x, z, t: x * z, 0.0)
    exact = cn.nb_pmf(y1, mu1, a1) * cn.nb_pmf(y2, mu2, a2)
    rel = np.abs(rect - exact) / np.maximum(exact, 1e-300)
    assert np.all(rel < 1e-8), f"identity broken, worst rel={rel.max():.2e}"
    print(f"  identity: worst relative gap {rel.max():.2e} (tiny rows included)")


def test_nonnegative_without_floor():
    grid = np.arange(0, 9, dtype=float)
    y1, y2 = np.meshgrid(grid, grid)
    u = margins(y1.ravel(), y2.ravel(), 2.0, 0.6, 0.9, 1.0)
    for name, fn, th in FAMILIES:
        raw = cn.rectangle_pmf(*u, fn, th)
        neg = int((raw < -1e-14).sum())
        assert neg == 0, f"{name}: {neg} negative rectangles at theta={th}"
        print(f"  {name}: no negative rectangles at theta={th}")


def test_normalisation():
    grid = np.arange(0, 60, dtype=float)
    y1, y2 = np.meshgrid(grid, grid)
    u = margins(y1.ravel(), y2.ravel(), 2.0, 0.6, 0.9, 1.0)
    for name, fn, th in FAMILIES:
        total = cn.rectangle_pmf(*u, fn, th).sum()
        assert abs(total - 1.0) < 1e-6, f"{name}: mass {total:.8f} at theta={th}"
        print(f"  {name}: mass {total:.8f} at theta={th}")


def test_likelihood_ratio_sign():
    """Independence is nested at the boundary, so the maximised LR must be
    positive. The large negative LRs in copula_tiers.csv came from the floor
    mismatch, not from the data."""
    rng = np.random.default_rng(7)
    n = 400
    mu1 = np.exp(rng.normal(0.0, 0.5, n))
    mu2 = np.exp(rng.normal(0.0, 0.5, n))
    y1 = rng.poisson(mu1).astype(float)
    y2 = rng.poisson(mu2).astype(float)
    u = margins(y1, y2, mu1, 0.3, mu2, 0.3)
    ll_ind = cn.independence_loglik(*u)
    grids = {"frank": (0.0, [0.0, 0.5, 1.0, 2.0, 4.0]),
             "normal": (0.0, [0.0, 0.2, 0.4, 0.6]),
             "clayton": (0.0, [0.0, 0.5, 1.0, 2.0]),
             "joe": (1.0, [1.0, 1.5, 2.0, 3.0])}
    for name, fn, _ in FAMILIES:
        th0, grid = grids[name]
        lr0 = 2 * (float(np.sum(cn.log_pmf(cn.rectangle_pmf(*u, fn, th0)))) - ll_ind)
        assert abs(lr0) < 1e-6, f"{name}: LR={lr0:.6f} at the independence value"
        best = max(2 * (float(np.sum(cn.log_pmf(cn.rectangle_pmf(*u, fn, t)))) - ll_ind)
                   for t in grid)
        assert best >= -1e-9, f"{name}: best LR {best:.3f} is negative"
        print(f"  {name}: LR={lr0:.1e} at independence, best over grid {best:+.3f}")


def test_single_floor():
    assert cn.FLOOR == 1e-300
    zero = np.array([0.0])
    assert np.isclose(cn.log_pmf(zero)[0], np.log(cn.FLOOR))
    # One independent cell: 0.6*0.4 - 0.6*0.3 - 0.5*0.4 + 0.5*0.3 = 0.01
    u = (np.array([0.6]), np.array([0.5]), np.array([0.4]), np.array([0.3]))
    assert np.isclose(cn.independence_loglik(*u), np.log(0.01))
    assert cn.fit_is_valid(0, 0) and not cn.fit_is_valid(1, 0) and not cn.fit_is_valid(0, 2)
    print("  floor: one constant for both likelihoods, gate rejects any floor")


def test_ifm_fit_reports_floor_counts():
    y1 = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    y2 = np.array([1, 0, 3, 2, 5, 4], dtype=float)
    mu1 = np.full(6, 2.0)
    mu2 = np.full(6, 2.5)
    u1c, u1p = cn.nb_margins(y1, mu1, 0.5)
    u2c, u2p = cn.nb_margins(y2, mu2, 0.7)
    fit = cn.ifm_fit(u1c, u1p, u2c, u2p, cn.frank_cop,
                     cn.COPULA_BOUNDS["frank"], cn.COPULA_STARTS["frank"])
    assert fit["valid"] is True
    assert fit["nclip"] == 0 and fit["nclip_indep"] == 0
    assert fit["ll"] >= fit["ll_indep"] - 1e-8
    assert np.isclose(fit["lr"], 2.0 * (fit["ll"] - fit["ll_indep"]))
    # A rectangle that underflows must be flagged as invalid on both sides.
    ones = np.ones(1) * (1.0 - cn.CDF_EPS)
    bad = cn.ifm_fit(ones, ones, ones, ones, cn.frank_cop,
                     cn.COPULA_BOUNDS["frank"], [1.0])
    assert bad["nclip"] == 1 and bad["nclip_indep"] == 1
    assert bad["valid"] is False
    print("  IFM fit: shared floor, nclip/nclip_indep counts, valid flag")


if __name__ == "__main__":
    for fn in [test_single_floor, test_independence_identity, test_nonnegative_without_floor,
               test_normalisation, test_likelihood_ratio_sign,
               test_ifm_fit_reports_floor_counts]:
        print(fn.__name__)
        fn()
    print("PASSED test_copula_numerics")
