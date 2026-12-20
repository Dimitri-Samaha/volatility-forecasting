"""Tests of the baselines and of the evaluation harness, on small cases computed by hand."""

import numpy as np
import pandas as pd
import pytest

from volforecast.baselines import ewma_level, historical_level, variance_forecast
from volforecast.evaluation import evaluate_models, qlike_loss, squared_error
from volforecast.targets import forward_realized_variance


def test_historical_level_hand_computed_and_day_t_included():
    v = pd.Series([1.0, 4.0, 1.0, 1.0, 2.0, 6.0])
    level = historical_level(v, 5)
    assert level.iloc[:4].isna().all()                  # not enough history
    assert level.iloc[4] == pytest.approx(1.8)          # (1 + 4 + 1 + 1 + 2) / 5
    assert level.iloc[5] == pytest.approx(2.8)          # (4 + 1 + 1 + 2 + 6) / 5: the new day enters, the oldest leaves
    assert variance_forecast(level, 2).iloc[4] == pytest.approx(3.6)   # example of the lesson: 2 * 1.8


def test_ewma_matches_the_explicit_recursion_and_the_example():
    v = pd.Series(np.r_[np.ones(10), 100.0, np.ones(5)])
    lam = 0.94
    expected = [v.iloc[0]]
    for x in v.iloc[1:]:
        expected.append(lam * expected[-1] + (1 - lam) * x)
    level = ewma_level(v, lam, burn_in=0)
    np.testing.assert_allclose(level.to_numpy(), expected)
    # a shock of 100 after a level of 1: 0.94 * 1 + 0.06 * 100 = 6.94
    assert level.iloc[10] == pytest.approx(0.94 + 6.0)


def test_ewma_burn_in_and_weights_sum_to_one():
    v = pd.Series(np.full(100, 3.0))
    level = ewma_level(v, 0.94, burn_in=60)
    assert level.iloc[:60].isna().all() and level.iloc[60:].notna().all()
    assert level.iloc[60:].tolist() == pytest.approx([3.0] * 40)   # weights sum to 1: a constant stays a constant


def test_baselines_never_use_the_future():
    v = pd.Series(np.arange(1.0, 101.0))
    t = 80
    for build in (lambda s: historical_level(s, 22), lambda s: ewma_level(s, 0.94, burn_in=0)):
        base = build(v)
        changed = v.copy()
        changed.iloc[t + 1 :] = 999.0                    # change everything after t
        assert build(changed).iloc[t] == pytest.approx(base.iloc[t])
        changed = v.copy()
        changed.iloc[t] = 999.0                          # change day t itself: it IS known at the close of t
        assert build(changed).iloc[t] != base.iloc[t]


def test_nan_inside_the_series_is_refused_but_leading_nan_is_fine():
    v = pd.Series([np.nan, 1.0, 2.0, 3.0])
    assert historical_level(v, 2).iloc[-1] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        historical_level(pd.Series([1.0, np.nan, 2.0]), 2)


def test_losses_hand_computed():
    y, f = pd.Series([8.0]), pd.Series([3.6])
    assert squared_error(y, f).iloc[0] == pytest.approx(19.36)
    assert qlike_loss(y, f).iloc[0] == pytest.approx(8 / 3.6 - np.log(8 / 3.6) - 1)
    assert qlike_loss(pd.Series([2.0]), pd.Series([2.0])).iloc[0] == pytest.approx(0.0)
    # under forecasting by a factor 2 costs more than over forecasting by a factor 2
    assert qlike_loss(pd.Series([2.0]), pd.Series([1.0])).iloc[0] > qlike_loss(pd.Series([1.0]), pd.Series([2.0])).iloc[0]
    with pytest.raises(ValueError):
        qlike_loss(pd.Series([0.0]), pd.Series([1.0]))


def test_evaluate_models_uses_the_same_dates_for_every_model_and_a_perfect_model_scores_zero():
    idx = pd.RangeIndex(10)
    target = pd.Series(np.arange(1.0, 11.0), index=idx)
    short_history = target.copy()
    short_history.iloc[:5] = np.nan                                  # a model with a longer warm up
    table = evaluate_models({"perfect": target, "late": short_history * 1.1}, target)
    assert table.loc["perfect", "n"] == 5 and table.loc["late", "n"] == 5    # both scored on the 5 common dates
    assert table.loc["perfect", "mse"] == 0 and table.loc["perfect", "qlike"] == pytest.approx(0.0)
    assert table.loc["late", "mse"] > 0 and table.loc["late", "qlike"] > 0


def test_zero_target_raises_unless_asked_to_drop_it():
    target = pd.Series([0.0, 1.0, 2.0])
    forecast = pd.Series([1.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        evaluate_models({"m": forecast}, target)
    table = evaluate_models({"m": forecast}, target, drop_nonpositive_target=True)
    assert table.loc["m", "n"] == 2


def test_end_to_end_alignment_with_the_target():
    # constant daily variance 2: after the warm up, the forecast of the sum over 5 days is exactly the target
    v = pd.Series(np.full(300, 2.0))
    target = forward_realized_variance(v, 5)
    forecast = variance_forecast(historical_level(v, 22), 5)
    table = evaluate_models({"hist": forecast}, target)
    assert table.loc["hist", "mse"] == pytest.approx(0.0) and table.loc["hist", "qlike"] == pytest.approx(0.0)


def test_standard_samples_and_scoring_protocol():
    from volforecast.evaluation import ratio_to_reference, score_assets, standard_samples

    idx = pd.to_datetime(["2008-06-02", "2008-10-01", "2009-06-01", "2020-03-02", "2021-01-04"])
    s = standard_samples(idx)
    assert s["all"] is None
    assert s["crises"].tolist() == [False, True, False, True, False]
    assert s["outside crises"].tolist() == [True, False, True, False, True]
    assert s["crisis 2008-09"].tolist() == [False, True, False, False, False]
    assert s["crisis 2020"].tolist() == [False, False, False, True, False]
    assert s["2010 onwards"].tolist() == [False, False, False, True, True]

    # a tiny universe: model "b" forecasts twice the target, "a" is perfect
    dates = pd.bdate_range("2012-01-02", periods=30)
    target = pd.Series(np.linspace(1.0, 2.0, 30), index=dates)
    built = {"X": {1: {"forecasts": {"a": target.copy(), "b": 2 * target}, "main": target, "r2": target}}}
    res = score_assets(built)
    assert set(res["sample"]) == set(standard_samples(dates)) and set(res["model"]) == {"a", "b"}
    r = ratio_to_reference(res[res["target"] == "main"], "mse", ["a", "b"], "b")
    assert (r["a"] == 0).all() and (r["b"] == 1).all()
