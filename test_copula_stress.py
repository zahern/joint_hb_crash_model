"""Synthetic known-parameter stress tests for the discrete copula fits (issue #8).

The issue asks for checks on synthetic data where the copula parameter is known:
independence, weak, moderate and strong dependence, tail events, high and low
dispersion, large counts, parameter recovery, and the multistart bounds. Each
sample is drawn from a copula with negative-binomial margins, then the copula
parameter is fitted through the same `copula_numerics.ifm_fit` path the
scripts use.

Run: python test_copula_stress.py
"""
import os
import sys

import numpy as np
from scipy import stats as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copula_numerics as cn  # noqa: E402

FAMILIES = ["frank", "normal", "clayton", "joe"]
# True dependence values used for each level. Kendall tau is similar across
# families for a given label (about 0.1, 0.3 and 0.5-0.6).
THETAS = {
    "frank": {"weak": 0.7, "moderate": 2.2, "strong": 6.0},
    "normal": {"weak": 0.15, "moderate": 0.45, "strong": 0.80},
    "clayton": {"weak": 0.22, "moderate": 0.86, "strong": 3.0},
    "joe": {"weak": 1.5, "moderate": 2.5, "strong": 4.5},
}
INDEP = {"frank": 0.0, "normal": 0.0, "clayton": 0.0, "joe": 1.0}

# (mu1, alpha1, mu2, alpha2)
REGIMES = {
    "low_dispersion": (6.0, 0.05, 4.0, 0.05),
    "base": (4.0, 0.5, 3.0, 0.6),
    "high_dispersion": (1.5, 3.0, 1.0, 4.0),
    "large_counts": (200.0, 0.4, 150.0, 0.5),
    "tail_events": (0.35, 1.0, 0.25, 1.2),
}


def _cond_cdf(family):
    """P(U <= u | V = v) for each copula family."""
    if family == "frank":
        def cond(u, v, theta):
            if abs(theta) < 1e-6:
                return u
            a = np.expm1(-theta * u)
            b = np.expm1(-theta * v)
            d = np.expm1(-theta)
            return a * np.exp(-theta * v) / (d + a * b)
    elif family == "normal":
        from scipy.stats import norm

        def cond(u, v, rho):
            if abs(rho) < 1e-8:
                return u
            z = norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12))
            w = norm.ppf(np.clip(v, 1e-12, 1.0 - 1e-12))
            return norm.cdf((z - rho * w) / np.sqrt(1.0 - rho * rho))
    elif family in ("clayton", "kimeldorf"):
        def cond(u, v, theta):
            u = np.clip(u, 1e-12, 1.0)
            v = np.clip(v, 1e-12, 1.0)
            s = u ** (-theta) + v ** (-theta) - 1.0
            return s ** (-1.0 / theta - 1.0) * v ** (-theta - 1.0)
    elif family == "joe":
        def cond(u, v, theta):
            if theta <= 1.0 + 1e-8:
                return u
            u = np.clip(u, 0.0, 1.0 - 1e-12)
            v = np.clip(v, 0.0, 1.0 - 1e-12)
            a = (1.0 - u) ** theta
            b = (1.0 - v) ** theta
            s = a + b - a * b
            return (s ** (1.0 / theta - 1.0)
                    * (1.0 - v) ** (theta - 1.0) * (1.0 - a))
    else:
        raise ValueError(family)
    return cond


def _invert_cond(target, v, cond, theta, iters=60):
    """Solve cond(u, v, theta) = target for u by bisection on (0, 1)."""
    lo = np.zeros_like(target)
    hi = np.ones_like(target)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = cond(mid, v, theta) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def simulate(family, theta, n, mu1, a1, mu2, a2, seed):
    """Draw NB margins joined by the given copula (or independence)."""
    rng = np.random.default_rng(seed)
    p1 = 1.0 / (1.0 + a1 * mu1)
    p2 = 1.0 / (1.0 + a2 * mu2)
    if family == "independence":
        y1 = sps.nbinom.rvs(1.0 / a1, p1, size=n, random_state=rng)
        y2 = sps.nbinom.rvs(1.0 / a2, p2, size=n, random_state=rng)
        return y1.astype(float), y2.astype(float)
    rng2 = np.random.default_rng(seed + 1)
    # A second stream keeps the U(0, 1) draws independent of the first.
    v = rng.random(n)
    target = rng2.random(n)
    u = _invert_cond(target, v, _cond_cdf(family), float(theta))
    lo, hi = cn.CDF_EPS, 1.0 - cn.CDF_EPS
    y1 = sps.nbinom.ppf(np.clip(u, lo, hi), 1.0 / a1, p1)
    y2 = sps.nbinom.ppf(np.clip(v, lo, hi), 1.0 / a2, p2)
    return y1.astype(float), y2.astype(float)


def fit_sample(family, y1, y2, mu1, a1, mu2, a2, starts=None):
    u1c, u1p = cn.nb_margins(y1, np.full(len(y1), mu1), a1)
    u2c, u2p = cn.nb_margins(y2, np.full(len(y2), mu2), a2)
    return cn.ifm_fit(u1c, u1p, u2c, u2p, cn.COPULA_FUNCS[family],
                      cn.COPULA_BOUNDS[family],
                      cn.COPULA_STARTS[family] if starts is None else starts)


def _tol(family, level, regime):
    base = {
        "frank": {"independence": 0.40, "weak": 0.25, "moderate": 0.40, "strong": 0.80},
        "normal": {"independence": 0.07, "weak": 0.07, "moderate": 0.06, "strong": 0.05},
        "clayton": {"independence": 0.10, "weak": 0.12, "moderate": 0.22, "strong": 0.50},
        "joe": {"independence": 0.20, "weak": 0.25, "moderate": 0.40, "strong": 0.80},
    }[family][level]
    factor = {"low_dispersion": 1.2, "base": 1.0, "high_dispersion": 2.5,
              "large_counts": 0.8, "tail_events": 3.0}[regime]
    return base * factor


def test_starts_within_bounds():
    """Every multistart point must lie inside the declared bounds."""
    for family in FAMILIES:
        lo, hi = cn.COPULA_BOUNDS[family]
        starts = cn.COPULA_STARTS[family]
        assert lo < hi, f"{family}: inverted bounds"
        assert len(starts) >= 2, f"{family}: fewer than two starts"
        for s in starts:
            assert lo <= s <= hi, f"{family}: start {s} outside [{lo}, {hi}]"
        print(f"  {family}: bounds [{lo}, {hi}], starts {starts}")


def test_simulation_moments_and_dependence():
    """The simulated margins keep the NB moments and the copula keeps its sign."""
    n = 4000
    mu1, a1, mu2, a2 = REGIMES["base"]
    for family in FAMILIES:
        theta = THETAS[family]["moderate"]
        y1, y2 = simulate(family, theta, n, mu1, a1, mu2, a2, seed=11)
        mean1 = y1.mean()
        mean2 = y2.mean()
        var1 = y1.var()
        exp_mean1 = mu1
        exp_var1 = mu1 + a1 * mu1 * mu1
        assert abs(mean1 - exp_mean1) < 0.15 * exp_mean1, (family, mean1, exp_mean1)
        assert abs(mean2 - mu2) < 0.15 * mu2, (family, mean2, mu2)
        assert abs(var1 - exp_var1) < 0.30 * exp_var1, (family, var1, exp_var1)
        tau = sps.kendalltau(y1, y2).statistic
        assert tau > 0.15, f"{family}: simulated tau {tau:.3f} is too small"
        print(f"  {family}: mean1={mean1:.2f} (mu {mu1}), "
              f"mean2={mean2:.2f} (mu {mu2}), tau={tau:.3f}")


def test_parameter_recovery():
    """Independence, weak, moderate and strong dependence recover the truth
    across the dispersion, large-count and tail regimes for every family."""
    n = 1500
    worst = []
    for family in FAMILIES:
        for regime, (mu1, a1, mu2, a2) in REGIMES.items():
            levels = [("independence", INDEP[family]), ("weak", THETAS[family]["weak"]),
                      ("moderate", THETAS[family]["moderate"]),
                      ("strong", THETAS[family]["strong"])]
            for li, (level, theta) in enumerate(levels):
                seed = 1000 + 10 * FAMILIES.index(family) + li + 100 * list(REGIMES).index(regime)
                if level == "independence":
                    y1, y2 = simulate("independence", 0.0, n, mu1, a1, mu2, a2, seed)
                else:
                    y1, y2 = simulate(family, theta, n, mu1, a1, mu2, a2, seed)
                fit = fit_sample(family, y1, y2, mu1, a1, mu2, a2)
                assert fit["valid"], (f"{family}/{regime}/{level}: floored row "
                                      f"nclip={fit['nclip']} nclip_indep={fit['nclip_indep']}")
                assert fit["nclip"] == 0 and fit["nclip_indep"] == 0
                est = fit["theta"]
                lo, hi = cn.COPULA_BOUNDS[family]
                assert lo <= est <= hi, f"{family}: fit {est} outside bounds"
                if level == "independence":
                    gap = abs(est - theta)
                else:
                    gap = abs(est - theta)
                tol = _tol(family, level, regime)
                worst.append((gap / tol, family, regime, level, theta, est, gap, tol))
                print(f"  {family:7s} {regime:15s} {level:12s} "
                      f"true={theta:6.2f} fit={est:6.2f} gap={gap:.3f} "
                      f"tol={tol:.2f} nclip={fit['nclip']}")
    bad = [w for w in worst if w[0] > 1.0]
    worst.sort(reverse=True)
    w = worst[0]
    print(f"  worst gap/tol: {w[0]:.2f} ({w[1]}/{w[2]}/{w[3]}, "
          f"true {w[4]}, fit {w[5]:.3f}, gap {w[6]:.3f}, tol {w[7]:.3f})")
    assert not bad, "recovery outside tolerance: " + "; ".join(
        f"{b[1]}/{b[2]}/{b[3]} gap {b[6]:.3f} > {b[7]:.3f}" for b in bad)


def test_multistart_agreement():
    """Each declared start must reach the same optimum inside the bounds."""
    n = 1500
    mu1, a1, mu2, a2 = REGIMES["base"]
    for family in FAMILIES:
        theta = THETAS[family]["moderate"]
        y1, y2 = simulate(family, theta, n, mu1, a1, mu2, a2, seed=77)
        full = fit_sample(family, y1, y2, mu1, a1, mu2, a2)
        lo, hi = cn.COPULA_BOUNDS[family]
        for s in cn.COPULA_STARTS[family]:
            one = fit_sample(family, y1, y2, mu1, a1, mu2, a2, starts=[s])
            assert one["valid"] and one["nclip"] == 0
            assert lo <= one["theta"] <= hi, f"{family}: start {s} left bounds"
            spread = abs(one["theta"] - full["theta"])
            tol = 0.05 if family != "normal" else 0.01
            assert spread <= tol, (
                f"{family}: start {s} gave {one['theta']:.3f}, "
                f"multistart gave {full['theta']:.3f}, spread {spread:.3f}")
            print(f"  {family:7s} start {s:5.2f} -> {one['theta']:6.3f} "
                  f"(multistart {full['theta']:6.3f})")


def test_extreme_parameters_stay_in_bounds():
    """A near-boundary truth must stay inside the declared bounds."""
    n = 1500
    mu1, a1, mu2, a2 = REGIMES["base"]
    extremes = {"frank": 20.0, "normal": 0.95, "clayton": 12.0, "joe": 12.0}
    for family in FAMILIES:
        y1, y2 = simulate(family, extremes[family], n, mu1, a1, mu2, a2, seed=91)
        fit = fit_sample(family, y1, y2, mu1, a1, mu2, a2)
        lo, hi = cn.COPULA_BOUNDS[family]
        assert fit["valid"], f"{family}: extreme fit floored"
        assert lo <= fit["theta"] <= hi, f"{family}: {fit['theta']} outside bounds"
        # The estimate must move toward the strong dependence, not to zero.
        assert fit["theta"] > THETAS[family]["moderate"], (
            f"{family}: extreme truth {extremes[family]} gave {fit['theta']}")
        print(f"  {family:7s} extreme truth {extremes[family]:5.2f} "
              f"-> fit {fit['theta']:6.3f} (bounds [{lo}, {hi}])")


def test_tail_rows_are_valid():
    """Fits on only the rare upper-tail rows must keep a positive probability
    and must not hit the shared floor."""
    n = 4000
    mu1, a1, mu2, a2 = REGIMES["tail_events"]
    for family in FAMILIES:
        theta = THETAS[family]["strong"]
        y1, y2 = simulate(family, theta, n, mu1, a1, mu2, a2, seed=123)
        keep = (y1 >= 2) | (y2 >= 2)
        ntail = int(keep.sum())
        assert ntail >= 200, f"{family}: only {ntail} tail rows"
        fit = fit_sample(family, y1[keep], y2[keep], mu1, a1, mu2, a2)
        assert fit["valid"], (f"{family}: tail fit floored "
                              f"nclip={fit['nclip']} nclip_indep={fit['nclip_indep']}")
        assert fit["nclip"] == 0 and fit["nclip_indep"] == 0
        lo, hi = cn.COPULA_BOUNDS[family]
        assert lo <= fit["theta"] <= hi
        print(f"  {family:7s} tail rows={ntail:4d} max(y1)={y1[keep].max():.0f} "
              f"fit={fit['theta']:6.2f} nclip={fit['nclip']}")


if __name__ == "__main__":
    for fn in [test_starts_within_bounds, test_simulation_moments_and_dependence,
               test_parameter_recovery, test_multistart_agreement,
               test_extreme_parameters_stay_in_bounds, test_tail_rows_are_valid]:
        print(fn.__name__)
        fn()
    print("PASSED test_copula_stress")
