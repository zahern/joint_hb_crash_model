"""Leakage tests for the empirical-Bayes code (issue #7).

Run: python test_eb_leakage.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trb_empirical_bayes as eb  # noqa: E402


def test_prospective_ignores_target():
    lam = np.array([0.5, 2.0, 4.0])
    w = np.array([0.2, 0.6, 0.9])
    base = eb.prospective_eb(lam, w)
    rng = np.random.default_rng(1)
    for _ in range(3):
        assert np.allclose(eb.prospective_eb(lam, w), base)
    assert eb.assert_no_target_leakage(lambda y: eb.prospective_eb(lam, w),
                                       rng.poisson(2.0, 3), rng)
    print("  prior-only prediction is invariant to the target")


def test_retrospective_flagged():
    lam = np.array([0.5, 2.0, 4.0])
    w = np.array([0.2, 0.6, 0.9])
    y = np.array([0.0, 3.0, 1.0])
    try:
        eb.assert_no_target_leakage(lambda yy: eb.retrospective_eb(lam, w, yy), y)
    except eb.LeakageError:
        print("  retrospective EB is caught by the leakage guard")
        return
    raise AssertionError("guard missed a posterior that uses the target")


def test_prospective_mode_rejects_target():
    lam = np.array([1.0])
    w = np.array([0.5])
    try:
        eb.eb_posterior(lam, w, np.array([2.0]), mode="prospective")
    except eb.LeakageError:
        print("  mode='prospective' refuses the target vector")
        return
    raise AssertionError("prospective mode accepted the target")


def test_modes_differ():
    lam = np.array([1.0, 2.0])
    w = np.array([0.5, 0.5])
    y = np.array([0.0, 8.0])
    assert not np.allclose(eb.eb_posterior(lam, w, y, mode="retrospective"),
                           eb.eb_posterior(lam, w, mode="prospective"))
    print("  retrospective and prospective estimates differ, as they should")


if __name__ == "__main__":
    for fn in [test_prospective_ignores_target, test_retrospective_flagged,
               test_prospective_mode_rejects_target, test_modes_differ]:
        print(fn.__name__)
        fn()
    print("PASSED test_eb_leakage")
