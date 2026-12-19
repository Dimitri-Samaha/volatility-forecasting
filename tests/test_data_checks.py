"""Tests of the extreme wick detection, on a small synthetic table."""

import numpy as np
import pandas as pd
import pytest

from volforecast.data import apply_known_corrections, find_extreme_wicks


def _table(n=80):
    idx = pd.bdate_range("2020-01-01", periods=n)
    close = pd.Series(100.0, index=idx)
    return pd.DataFrame(
        {"Open": close, "High": close * 1.005, "Low": close * 0.995, "Close": close, "Volume": 1_000_000.0}
    )


def test_normal_days_are_not_flagged():
    assert find_extreme_wicks(_table()).empty


def test_a_spike_is_found_with_its_wick_and_volume_ratio():
    df = _table()
    day = df.index[70]
    df.loc[day, "Low"] = 100.0 * np.exp(-0.20)  # the price dived by 20% and came back to 100
    df.loc[day, "Volume"] = 3_000_000.0
    found = find_extreme_wicks(df, threshold_pct=8.0)
    assert list(found.index) == [day]
    assert found.loc[day, "wick_dn_pct"] == pytest.approx(20.0)
    assert found.loc[day, "wick_up_pct"] == pytest.approx(100 * np.log(1.005))
    assert found.loc[day, "volume_ratio"] == pytest.approx(3.0)


def test_wick_is_measured_from_the_body_not_from_the_close():
    df = _table()
    day = df.index[70]
    df.loc[day, ["Open", "Close"]] = [90.0, 110.0]   # big move open to close, no extreme beyond it
    df.loc[day, "High"], df.loc[day, "Low"] = 110.0, 90.0
    assert find_extreme_wicks(df, threshold_pct=0.0).loc[day, "wick_pct"] == pytest.approx(0.0)


def test_known_correction_touches_only_the_listed_day_and_not_the_input():
    df = _table()
    df.index = pd.bdate_range("2008-10-01", periods=len(df))
    day = pd.Timestamp("2008-11-25")
    df.loc[day, "Low"] = 60.0
    fixed = apply_known_corrections("PG", df)
    assert fixed.loc[day, "Low"] == 100.0 and fixed.loc[day, "High"] == 100.0   # body of the day: Open = Close = 100
    assert df.loc[day, "Low"] == 60.0                                          # the input is not modified
    other = df.index[0]
    assert fixed.loc[other, "Low"] == df.loc[other, "Low"]                      # other days untouched
    pd.testing.assert_frame_equal(apply_known_corrections("SPY", df), df)       # other tickers untouched
