"""Tests of the walk forward GARCH, on simulated GARCH(1,1) returns (so the true answer is known)."""

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from volforecast.garch import garch_for_assets, garch_horizon_sum, garch_walk_forward


def _simulate(n, omega=0.02, alpha=0.08, beta=0.90, seed=0):
    """Returns in decimal, simulated from a GARCH(1,1) written in percent."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    s2 = np.empty(n)
    r = np.empty(n)
    s2[0] = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2[t]) * z[t]
        if t + 1 < n:
            s2[t + 1] = omega + alpha * r[t] ** 2 + beta * s2[t]
    return pd.Series(r / 100, index=pd.bdate_range("2000-01-03", periods=n))


def test_closed_form_matches_the_library_forecast():
    r = 100 * _simulate(1500)
    res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    fc = res.forecast(horizon=22, reindex=False).variance.iloc[-1]       # forecast made at the last date
    omega, alpha, beta = res.params["omega"], res.params["alpha[1]"], res.params["beta[1]"]
    for h in (1, 5, 22):
        assert garch_horizon_sum(omega, alpha, beta, fc.iloc[0], h) == pytest.approx(fc.iloc[:h].sum(), rel=1e-9)


def test_flat_when_persistence_is_one_and_pulled_to_the_mean_otherwise():
    # alpha + beta close to 1: the forecast is almost flat, horizon * next variance
    assert garch_horizon_sum(1e-8, 0.06, 0.94 - 1e-9, 2.0, 10) == pytest.approx(20.0, rel=1e-3)
    # next variance twice the long run one: the sum is below a flat forecast
    vbar = 1.0
    assert garch_horizon_sum(vbar * (1 - 0.97), 0.08, 0.89, 2 * vbar, 22) < 22 * 2 * vbar


def test_shape_index_and_parameter_recovery():
    r = _simulate(4000)
    forecasts, params = garch_walk_forward(r, first_train=1000, refit_every=100, max_horizon=5)
    assert list(forecasts.columns) == [1, 2, 3, 4, 5]
    assert forecasts.index[0] == r.index[999] and forecasts.index.is_unique
    assert (forecasts.to_numpy() > 0).all()
    assert (forecasts[5] > forecasts[1]).all()                           # sums over more days are larger
    assert params["persistence"].mean() == pytest.approx(0.98, abs=0.03)  # true value: 0.08 + 0.90


def test_no_leakage_changing_the_future_does_not_change_past_forecasts():
    r = _simulate(1500)
    kwargs = dict(first_train=500, refit_every=100, max_horizon=5)
    base, _ = garch_walk_forward(r, **kwargs)
    p = 800                                                              # position of the last day left untouched
    changed = r.copy()
    changed.iloc[p + 1 :] *= 4.0
    other, _ = garch_walk_forward(changed, **kwargs)
    upto = r.index[p]
    pd.testing.assert_frame_equal(base.loc[:upto], other.loc[:upto])
    assert not np.allclose(base.loc[r.index[p + 150]], other.loc[r.index[p + 150]])   # but later dates do change


def test_parallel_run_equals_direct_run_and_second_call_reads_the_cache(tmp_path):
    returns = {"A": _simulate(900, seed=1), "B": _simulate(900, seed=2)}
    kwargs = dict(first_train=500, refit_every=100, max_horizon=5)
    forecasts, params = garch_for_assets(returns, tmp_path, max_workers=2, **kwargs)
    direct, _ = garch_walk_forward(returns["B"], **kwargs)
    pd.testing.assert_frame_equal(forecasts["B"], direct)
    assert list(forecasts) == ["A", "B"] and len(list(tmp_path.glob("garch_*.pkl"))) == 2
    stamps = {f: f.stat().st_mtime_ns for f in tmp_path.glob("garch_*.pkl")}
    again, _ = garch_for_assets(returns, tmp_path, max_workers=2, **kwargs)           # read from the files
    pd.testing.assert_frame_equal(again["A"], forecasts["A"])
    assert stamps == {f: f.stat().st_mtime_ns for f in tmp_path.glob("garch_*.pkl")}   # nothing was rewritten
    changed = {"A": returns["A"] * 1.01, "B": returns["B"]}
    garch_for_assets(changed, tmp_path, max_workers=2, **kwargs)                       # other returns: a new file for A only
    assert len(list(tmp_path.glob("garch_*.pkl"))) == 3
