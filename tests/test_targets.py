"""Tests of the volatility targets. Small tables where the answer is computed by hand."""

import numpy as np
import pandas as pd
import pytest

from volforecast.targets import daily_variance, forward_realized_variance


def _prices(closes, spread=0.01):
    """Table with Open = previous Close, High/Low = Close times exp(+-spread)."""
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range("2020-01-01", periods=len(closes))
    opens = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame(
        {"Open": opens, "High": closes * np.exp(spread), "Low": closes * np.exp(-spread), "Close": closes},
        index=idx,
    )


def test_forward_variance_hand_computed():
    # daily variances 1, 2, 3, ..., 10 on ten consecutive days
    v = pd.Series(np.arange(1.0, 11.0), name="v")
    # horizon 1: target at day t is the variance of day t+1
    assert forward_realized_variance(v, 1).iloc[:9].tolist() == [2, 3, 4, 5, 6, 7, 8, 9, 10]
    # horizon 3: target at the first day is 2 + 3 + 4 = 9; at the second 3 + 4 + 5 = 12
    f3 = forward_realized_variance(v, 3)
    assert f3.iloc[0] == 9 and f3.iloc[1] == 12 and f3.iloc[6] == 8 + 9 + 10
    # the last 3 days have no complete future
    assert f3.iloc[-3:].isna().all() and f3.iloc[:-3].notna().all()


def test_no_leakage_target_ignores_the_past_and_the_present():
    v = pd.Series(np.arange(1.0, 21.0))
    base = forward_realized_variance(v, 5)
    t = 10
    # changing a value at or before day t must not change the target of day t
    v_past = v.copy()
    v_past.iloc[t] = 1000.0
    v_past.iloc[3] = 1000.0
    assert forward_realized_variance(v_past, 5).iloc[t] == base.iloc[t]
    # changing a value inside the window t+1..t+5 must change it
    v_future = v.copy()
    v_future.iloc[t + 3] = 1000.0
    assert forward_realized_variance(v_future, 5).iloc[t] != base.iloc[t]
    # changing a value after the window must not change it
    v_after = v.copy()
    v_after.iloc[t + 6] = 1000.0
    assert forward_realized_variance(v_after, 5).iloc[t] == base.iloc[t]


def test_parkinson_hand_computed():
    df = _prices([100.0, 100.0, 100.0], spread=0.01)
    # ln(H/L) = 0.02, so Parkinson = 0.02^2 / (4 ln 2)
    expected = 0.02**2 / (4 * np.log(2))
    assert daily_variance(df, "parkinson").iloc[1] == pytest.approx(expected)


def test_squared_return_and_overnight_hand_computed():
    df = _prices([100.0, 110.0])
    df.loc[df.index[1], "Open"] = 105.0  # the day opens at 105 after a close at 100
    assert daily_variance(df, "squared_return").iloc[1] == pytest.approx(np.log(110 / 100) ** 2)
    overnight = np.log(105 / 100) ** 2
    parkinson = np.log(df["High"].iloc[1] / df["Low"].iloc[1]) ** 2 / (4 * np.log(2))
    assert daily_variance(df, "parkinson_overnight").iloc[1] == pytest.approx(overnight + parkinson)
    # the first day has no previous close: squared return and overnight variants are NaN
    assert np.isnan(daily_variance(df, "squared_return").iloc[0])
    assert np.isnan(daily_variance(df, "parkinson_overnight").iloc[0])


def test_scale_invariance():
    # multiplying all prices by 10 must not change any variance proxy
    df = _prices([100.0, 103.0, 99.0, 104.0])
    for method in ("squared_return", "parkinson", "garman_klass", "parkinson_overnight"):
        pd.testing.assert_series_equal(daily_variance(df, method), daily_variance(df * 10, method))


def test_invalid_arguments():
    df = _prices([100.0, 101.0])
    with pytest.raises(ValueError):
        daily_variance(df, "nonsense")
    with pytest.raises(ValueError):
        forward_realized_variance(daily_variance(df, "parkinson"), 0)
