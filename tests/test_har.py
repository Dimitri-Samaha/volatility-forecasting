"""Tests of the HAR model and of the walk forward calendar."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from volforecast.har import har_features, har_walk_forward
from volforecast.walkforward import last_trainable_row, refit_schedule


def _variance_series(n, seed=0):
    """A persistent positive series: exponential of an AR(1)."""
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = 0.95 * z[t - 1] + 0.3 * rng.standard_normal()
    return pd.Series(np.exp(z - 9), index=pd.bdate_range("2000-01-03", periods=n))


def test_refit_schedule_and_embargo_by_hand():
    # 10 rows, first estimation at the end of row 3 (4 rows known), then every 3 rows
    assert refit_schedule(10, 4, 3) == [(3, 6), (6, 9)]    # the last row is never an estimation row
    with pytest.raises(ValueError):
        refit_schedule(10, 10, 3)
    # a target looking 5 days ahead is complete at row 20 only for the rows up to 15
    assert last_trainable_row(20, 5) == 15 and last_trainable_row(20, 1) == 19


def test_har_features_hand_computed():
    v = pd.Series(np.arange(1.0, 31.0))
    f = har_features(v)
    assert f["d"].iloc[29] == 30
    assert f["w"].iloc[29] == pytest.approx(np.mean(v.iloc[25:30]))     # last 5 days, day t included
    assert f["m"].iloc[29] == pytest.approx(np.mean(v.iloc[8:30]))      # last 22 days
    assert f["m"].iloc[:21].isna().all() and f["m"].iloc[21:].notna().all()


def test_regression_matches_an_independent_ols_on_the_allowed_rows():
    v = _variance_series(600)
    h, first_train = 5, 400
    forecasts, params = har_walk_forward(v, horizons=(h,), first_train=first_train, refit_every=50)
    pos = first_train - 1
    # rebuild by hand: rows t <= pos - h, features d, w, m, target = mean of the next h days
    f = har_features(v)
    y = pd.Series([v.iloc[t + 1 : t + 1 + h].mean() for t in range(len(v) - h)], index=v.index[: len(v) - h])
    rows = [t for t in range(21, pos - h + 1)]
    X = sm.add_constant(f.iloc[rows])
    expected = sm.OLS(y.iloc[rows], X).fit().params
    got = params.loc[(v.index[pos], h)]
    assert got["const"] == pytest.approx(expected["const"]) and got["beta_m"] == pytest.approx(expected["m"])
    assert got["n_train"] == len(rows)
    # the forecast at the estimation date is h times the fitted value
    x0 = sm.add_constant(f, has_constant="add").iloc[pos]
    assert forecasts.loc[v.index[pos], h] == pytest.approx(h * (x0 @ expected))


def test_no_leakage_changing_the_future_does_not_change_past_forecasts():
    v = _variance_series(700)
    kwargs = dict(horizons=(1, 5, 22), first_train=400, refit_every=50)
    base, _ = har_walk_forward(v, **kwargs)
    p = 550
    changed = v.copy()
    changed.iloc[p + 1 :] *= 7.0
    other, _ = har_walk_forward(changed, **kwargs)
    pd.testing.assert_frame_equal(base.loc[: v.index[p]], other.loc[: v.index[p]])
    assert not np.allclose(base.loc[v.index[p + 60]], other.loc[v.index[p + 60]])


def test_longer_horizon_means_fewer_training_rows_by_exactly_the_embargo():
    v = _variance_series(700)
    _, params = har_walk_forward(v, horizons=(1, 5, 22), first_train=400, refit_every=50)
    date = v.index[399]
    n1, n5, n22 = (params.loc[(date, h), "n_train"] for h in (1, 5, 22))
    assert n1 - n5 == 4 and n1 - n22 == 21        # h - 1 rows less: the embargo of the longer targets


def test_forecasts_are_positive_and_floored_when_needed():
    v = _variance_series(800)
    forecasts, params = har_walk_forward(v, horizons=(1, 22), first_train=500, refit_every=50)
    assert (forecasts.to_numpy() > 0).all()
    assert (params["n_floored"] >= 0).all()
