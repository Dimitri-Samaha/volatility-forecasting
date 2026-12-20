"""Tests of the Diebold-Mariano test: hand computed cases and behaviour under known truths."""

import numpy as np
import pandas as pd
import pytest

from volforecast.significance import diebold_mariano, long_run_variance


def test_long_run_variance_hand_computed():
    d = np.array([1.0, -1.0, 1.0, -1.0])           # mean 0, g0 = 1, g1 = -3/4
    assert long_run_variance(d, 0) == pytest.approx(1.0)
    assert long_run_variance(d, 1) == pytest.approx(1.0 + 2 * 0.5 * (-0.75))   # Bartlett weight 1 - 1/2


def test_horizon_one_is_the_plain_t_statistic():
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1.0, 200)
    r = diebold_mariano(pd.Series(d), pd.Series(np.zeros(200)), 1, small_sample=False)
    assert r["dm"] == pytest.approx(d.mean() / (d.std(ddof=0) / np.sqrt(200)))


def test_sign_and_detection_of_a_better_model():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(1.0, 0.5, 500)); b = pd.Series(rng.normal(1.3, 0.5, 500))
    r = diebold_mariano(a, b, 1)
    assert r["dm"] < 0 and r["p_value"] < 0.001      # A has the lower loss and the difference is clear


def test_overlap_correction_reduces_false_rejections():
    # overlapping errors (moving sum of h = 5 noises): the naive test over-rejects, the Newey-West one should not
    rng = np.random.default_rng(2)
    h, n, rejects, naive = 5, 600, 0, 0
    for _ in range(300):
        e = rng.normal(size=n + h)
        d = pd.Series(np.convolve(e, np.ones(h), "valid")[:n])      # autocorrelated up to lag h - 1, mean 0
        rejects += diebold_mariano(d, pd.Series(np.zeros(n)), h)["p_value"] < 0.05
        naive += diebold_mariano(d, pd.Series(np.zeros(n)), 1)["p_value"] < 0.05
    # about 11% in this extreme design (flat MA weights, which the Bartlett weights underestimate), against 37% naive
    assert rejects / 300 < 0.15
    assert naive / 300 > 0.25                         # ignoring the overlap makes the test far too optimistic


def test_too_few_dates_refused():
    with pytest.raises(ValueError):
        diebold_mariano(pd.Series([1.0, 2.0, 3.0]), pd.Series([0.0, 0.0, 0.0]), 5)
