"""Tests of the boosting model: the gamma loss is the QLIKE, the inputs have no unit, and there is no look ahead."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_gamma_deviance

from volforecast.boosting import boosting_inputs, boosting_walk_forward, gamma_glm_walk_forward, HAR_COLUMNS
from volforecast.har import har_walk_forward
from volforecast.targets import daily_variance


def _ohlcv(n, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    open_ = close * np.exp(0.003 * rng.standard_normal(n))
    high = np.maximum(open_, close) * (1 + 0.01 * rng.random(n))
    low = np.minimum(open_, close) * (1 - 0.01 * rng.random(n))
    volume = rng.integers(1_000, 2_000, n).astype(float)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                        index=pd.bdate_range("2000-01-03", periods=n))


def test_gamma_deviance_is_twice_the_qlike():
    rng = np.random.default_rng(0)
    y, f = rng.gamma(2.0, 1.0, 500), rng.gamma(2.0, 1.0, 500) + 0.1
    qlike = np.mean(y / f - np.log(y / f) - 1)
    assert mean_gamma_deviance(y, f) == pytest.approx(2 * qlike)


def test_inputs_have_no_unit():
    df = _ohlcv(150)
    x, m = boosting_inputs(df)
    scaled = df.copy()
    scaled[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]] * 7.0     # a different price level
    scaled["Volume"] = df["Volume"] * 1000.0                                                    # a different volume unit
    x2, _ = boosting_inputs(scaled)
    pd.testing.assert_frame_equal(x, x2, check_exact=False, rtol=1e-9)
    v = daily_variance(df, "parkinson_overnight")
    assert x["v_lag0"].iloc[80] == pytest.approx(v.iloc[80] / v.iloc[59:81].mean())
    assert x["log_m"].iloc[80] == pytest.approx(np.log(v.iloc[59:81].mean()))


def test_variance_scale_changes_only_the_level_input():
    # a path whose log returns are doubled has 4 times the variance: only log_m moves, by ln 4
    df = _ohlcv(150)
    logs = np.log(df[["Open", "High", "Low", "Close"]])
    doubled = np.exp(2 * logs).assign(Volume=df["Volume"])
    x, _ = boosting_inputs(df); x2, _ = boosting_inputs(doubled)
    same = [c for c in x.columns if c not in ("log_m",) and not c.startswith("ret_lag")]
    pd.testing.assert_frame_equal(x[same], x2[same], check_exact=False, rtol=1e-8)
    assert (x2["log_m"] - x["log_m"]).dropna().iloc[10] == pytest.approx(np.log(4), rel=1e-6)


SETTINGS = dict(horizons=(1, 5), first_train=200, refit_every=20, validation_rows=60, depths=(2,), max_iter=15, min_leaf=20)


def test_no_look_ahead_in_forecasts():
    df = _ohlcv(400)
    base, _ = boosting_walk_forward(df, **SETTINGS)
    cut = 300
    changed = df.copy()
    changed.iloc[cut + 1 :] = changed.iloc[cut + 1 :] * 3.0 + 7.0
    new, _ = boosting_walk_forward(changed, **SETTINGS)
    before = base.index[base.index <= df.index[cut]]
    assert len(before) > 50
    pd.testing.assert_frame_equal(base.loc[before], new.loc[before])
    assert not base.loc[base.index > df.index[cut]].equals(new.loc[new.index > df.index[cut]])


def test_forecasts_are_positive_on_the_har_dates_and_trees_are_in_range():
    df = _ohlcv(400)
    f, params = boosting_walk_forward(df, **SETTINGS)
    har, _ = har_walk_forward(daily_variance(df, "parkinson_overnight"), (1, 5), first_train=200, refit_every=20)
    assert (f > 0).all().all() and f.index.equals(har.index)
    assert params["n_trees"].between(1, SETTINGS["max_iter"]).all() and set(params["depth"]) == {2}


def test_linear_control_has_no_look_ahead_and_is_positive():
    df = _ohlcv(400)
    kw = dict(horizons=(1, 5), first_train=200, refit_every=20, validation_rows=60, alphas=(1e-3, 1.0))
    base, _ = gamma_glm_walk_forward(df, **kw)
    changed = df.copy()
    changed.iloc[301:] = changed.iloc[301:] * 3.0 + 7.0
    new, _ = gamma_glm_walk_forward(changed, **kw)
    before = base.index[base.index <= df.index[300]]
    pd.testing.assert_frame_equal(base.loc[before], new.loc[before])
    assert (base > 0).all().all()


def test_har_columns_control_uses_only_the_three_har_variables():
    df = _ohlcv(400)
    kw = dict(horizons=(1,), first_train=200, refit_every=20, validation_rows=60, alphas=(1e-2,))
    narrow, _ = gamma_glm_walk_forward(df, columns=HAR_COLUMNS, **kw)
    full, _ = gamma_glm_walk_forward(df, **kw)
    assert (narrow > 0).all().all() and narrow.index.equals(full.index)
    assert not np.allclose(narrow[1], full[1])                # fewer inputs, different forecasts
    changed = df.copy()                                        # the narrow model ignores the volume entirely
    changed["Volume"] = changed["Volume"] * np.linspace(1, 5, len(df))
    same, _ = gamma_glm_walk_forward(changed, columns=HAR_COLUMNS, **kw)
    np.testing.assert_allclose(narrow[1], same[1], rtol=1e-9)
