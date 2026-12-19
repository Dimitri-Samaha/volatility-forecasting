"""Baseline forecasts of the variance: historical average and EWMA.

Both follow the same two steps:

1. estimate the CURRENT level of the daily variance from the past, ``level_t``, using the daily
   variances ``v_t, v_{t-1}, ...`` (day t included: it is known at the close of day t);
2. assume this level stays constant, so the forecast of the variance summed over the next
   ``horizon`` days is ``horizon * level_t``.

The forecast stored at row t never uses a value dated after t.
"""

import pandas as pd


def _check_series(daily_var: pd.Series) -> pd.Series:
    """Drop the leading NaN (the first day has no previous close) and refuse any other missing value,
    because a hole would silently shift the windows."""
    clean = daily_var.loc[daily_var.first_valid_index():]
    if clean.isna().any():
        raise ValueError("daily variance has missing values after the first valid one")
    return clean


def historical_level(daily_var: pd.Series, window: int) -> pd.Series:
    """Simple average of the last ``window`` daily variances (day t included).

    The first ``window - 1`` rows are NaN: there is not enough history yet.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    return _check_series(daily_var).rolling(window=window).mean().rename(f"historical_{window}")


def ewma_level(daily_var: pd.Series, lam: float = 0.94, burn_in: int = 60) -> pd.Series:
    """Exponentially weighted average: level_t = lam * level_{t-1} + (1 - lam) * v_t.

    Unrolled, the day k days ago has the weight (1 - lam) * lam**k, and the weights sum to 1.
    The recursion needs a starting value: we take the first variance. Its influence decays like
    lam**t, so the first ``burn_in`` rows (2% of the influence left with lam=0.94 and 60 days)
    are set to NaN and must not be evaluated.

    ``ewm(alpha=1-lam, adjust=False)`` is exactly this recursion.
    """
    if not 0 < lam < 1:
        raise ValueError("lam must be strictly between 0 and 1")
    level = _check_series(daily_var).ewm(alpha=1 - lam, adjust=False).mean()
    level.iloc[:burn_in] = float("nan")
    return level.rename(f"ewma_{lam}")


def variance_forecast(level: pd.Series, horizon: int) -> pd.Series:
    """Forecast at date t of the sum of the daily variances of days t+1, ..., t+horizon.

    A flat forecast: the same daily level for each of the ``horizon`` days. Neither baseline has
    mean reversion, which is what GARCH will add.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    return (horizon * level).rename(f"{level.name}_h{horizon}")
