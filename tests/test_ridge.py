"""Tests of the ridge model: the closed form, the scaling, the validation split and the absence of look ahead."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from volforecast.ridge import fit_ridge_path, ridge_features, ridge_walk_forward, validation_split


def _ohlcv(n, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    open_ = close * np.exp(0.003 * rng.standard_normal(n))
    high = np.maximum(open_, close) * (1 + 0.01 * rng.random(n))
    low = np.minimum(open_, close) * (1 - 0.01 * rng.random(n))
    volume = rng.integers(1_000, 2_000, n).astype(float)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                        index=pd.bdate_range("2000-01-03", periods=n))


def test_closed_form_matches_scikit_learn_on_scaled_data():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200, 5)) * [1, 10, 100, 0.1, 5] + 3
    y = x @ [1, 0.1, 0.01, 2, -0.3] + rng.standard_normal(200)
    lam = 0.05
    ours = fit_ridge_path(x, y, [lam])[0]
    z = StandardScaler().fit_transform(x)
    ref = Ridge(alpha=len(y) * lam).fit(z, (y - y.mean()) / y.std())   # same objective, the intercept is not penalised
    np.testing.assert_allclose(ours.coef, ref.coef_, atol=1e-10)
    np.testing.assert_allclose(ours.predict(x), y.mean() + y.std() * ref.predict(z), atol=1e-10)


def test_lambda_zero_is_ols_and_large_lambda_predicts_the_mean():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((300, 3)); y = 1 + x @ [1.0, -2.0, 0.5] + 0.1 * rng.standard_normal(300)
    ols = np.linalg.lstsq(np.c_[np.ones(300), x], y, rcond=None)[0]
    zero, huge = fit_ridge_path(x, y, [1e-12, 1e9])
    np.testing.assert_allclose(zero.predict(x), np.c_[np.ones(300), x] @ ols, atol=1e-6)
    np.testing.assert_allclose(huge.predict(x), y.mean(), atol=1e-6)
    assert np.abs(huge.coef).max() < 1e-6


def test_a_constant_column_does_not_break_the_fit():
    rng = np.random.default_rng(3)
    x = np.c_[rng.standard_normal(50), np.ones(50)]
    assert np.isfinite(fit_ridge_path(x, rng.standard_normal(50), [0.1])[0].coef).all()


def test_scaling_uses_the_training_rows_only():
    rng = np.random.default_rng(4)
    x, y = rng.standard_normal((100, 2)), rng.standard_normal(100)
    fit = fit_ridge_path(x, y, [0.1])[0]
    np.testing.assert_allclose(fit.mean_x, x.mean(axis=0))
    far = np.array([[1000.0, 1000.0]])                 # predicting far away must not change the stored scaling
    fit.predict(far)
    np.testing.assert_allclose(fit.mean_x, x.mean(axis=0))


def test_validation_split_keeps_the_targets_apart():
    last_fit, first_val = validation_split(last_row=1000, horizon=5, validation_rows=252)
    assert first_val == 749
    assert last_fit + 5 < first_val                    # the target of the last fitting row ends before validation starts
    assert validation_split(1000, 22, 252) == (726, 749)


def test_features_by_hand():
    df = _ohlcv(120)
    f = ridge_features(df)
    v = (np.log(df["Open"]) - np.log(df["Close"]).shift(1)) ** 2 + (np.log(df["High"]) - np.log(df["Low"])) ** 2 / (4 * np.log(2))
    assert f["v_lag0"].iloc[50] == pytest.approx(v.iloc[50]) and f["v_lag3"].iloc[50] == pytest.approx(v.iloc[47])
    assert f["w"].iloc[50] == pytest.approx(v.iloc[46:51].mean()) and f["m"].iloc[50] == pytest.approx(v.iloc[29:51].mean())
    assert f["ret_lag1"].iloc[50] == pytest.approx(np.log(df["Close"].iloc[49] / df["Close"].iloc[48]))
    # the median is over the 60 days BEFORE day t (rows 20 to 79 for t = 80), day t excluded
    assert f["log_volume"].iloc[80] == pytest.approx(np.log(df["Volume"].iloc[80] / df["Volume"].iloc[20:80].median()))


SETTINGS = dict(horizons=(1, 5), first_train=200, refit_every=20, validation_rows=60, lambdas=(1e-3, 1e-1, 10.0))


def test_no_look_ahead_in_forecasts():
    df = _ohlcv(400)
    base, _ = ridge_walk_forward(df, **SETTINGS)
    cut = 300
    changed = df.copy()
    changed.iloc[cut + 1 :] = changed.iloc[cut + 1 :] * 3.0 + 7.0     # change every price and volume after the cut
    new, _ = ridge_walk_forward(changed, **SETTINGS)
    before = base.index[base.index <= df.index[cut]]
    assert len(before) > 50
    pd.testing.assert_frame_equal(base.loc[before], new.loc[before])
    assert not base.loc[base.index > df.index[cut]].equals(new.loc[new.index > df.index[cut]])


def test_forecasts_are_positive_and_on_the_har_dates():
    from volforecast.har import har_walk_forward
    from volforecast.targets import daily_variance
    df = _ohlcv(400)
    r, params = ridge_walk_forward(df, **SETTINGS)
    h, _ = har_walk_forward(daily_variance(df, "parkinson_overnight"), (1, 5), first_train=200, refit_every=20)
    assert (r > 0).all().all()
    assert r.index.equals(h.index)
    assert set(params["lambda"]) <= set(SETTINGS["lambdas"])
