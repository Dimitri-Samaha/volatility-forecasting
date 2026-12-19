"""Volatility targets: what the models will have to predict.

Two steps, kept separate on purpose:

1. ``daily_variance``: a proxy of the variance of ONE day, built from that day's prices.
2. ``forward_realized_variance``: the sum of these daily proxies over the NEXT ``horizon`` days,
   indexed at the date where the forecast is made.

Convention used everywhere in the project: a row dated ``t`` describes the end of day ``t``.
Whatever is stored at row ``t`` must be computable with the information available at the close
of day ``t``, except the target, which is by definition about days ``t+1, ..., t+h``.
"""

import numpy as np
import pandas as pd

DAILY_METHODS = ("squared_return", "parkinson", "garman_klass", "parkinson_overnight")

_LOG2 = np.log(2.0)


def daily_variance(df: pd.DataFrame, method: str = "parkinson_overnight") -> pd.Series:
    """Proxy of the variance of each day, from a table with Open, High, Low, Close columns.

    All formulas use log prices, so they are unaffected by the scale of the price.

    - ``squared_return``: (ln C_t - ln C_{t-1})^2. Close to close, captures the night, very noisy.
    - ``parkinson``: (ln H - ln L)^2 / (4 ln 2). Uses the range of the session only, so it
      ignores the jump between yesterday's close and today's open.
    - ``garman_klass``: 0.5 (ln H - ln L)^2 - (2 ln 2 - 1) (ln C - ln O)^2. Session only too.
    - ``parkinson_overnight``: (ln O_t - ln C_{t-1})^2 + Parkinson. Session plus the night, so it
      measures the variance of the whole close to close day with less noise than the squared return.
    """
    if method not in DAILY_METHODS:
        raise ValueError(f"unknown method {method!r}, choose among {DAILY_METHODS}")

    log_o, log_h, log_l, log_c = (np.log(df[col]) for col in ("Open", "High", "Low", "Close"))
    session_range = log_h - log_l

    if method == "squared_return":
        var = log_c.diff() ** 2
    elif method == "parkinson":
        var = session_range**2 / (4 * _LOG2)
    elif method == "garman_klass":
        var = 0.5 * session_range**2 - (2 * _LOG2 - 1) * (log_c - log_o) ** 2
    else:  # parkinson_overnight
        overnight_gap = log_o - log_c.shift(1)
        var = overnight_gap**2 + session_range**2 / (4 * _LOG2)

    return var.rename(method)


def forward_realized_variance(daily_var: pd.Series, horizon: int) -> pd.Series:
    """Target at date t: the sum of the daily variances of days t+1, ..., t+horizon.

    Log returns add over time, so over ``horizon`` days the variances add too (the daily returns
    are close to uncorrelated, see section 5 of the exploration notebook).

    How the shift works, step by step:
    - ``rolling(horizon).sum()`` at row s is the sum of rows s-horizon+1, ..., s (a PAST window ending at s).
    - ``shift(-horizon)`` moves the value found at row s = t + horizon back to row t.
      Row t then holds the sum of rows t+1, ..., t+horizon: the FUTURE window.

    The last ``horizon`` rows are NaN, because their future is not observed yet. They must be
    dropped, never filled.

    Rows are trading days, so ``horizon`` days means ``horizon`` rows. This is correct only if no
    trading day is missing in the table (``validate_data`` checks the gaps).
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    future_sum = daily_var.rolling(window=horizon).sum().shift(-horizon)
    return future_sum.rename(f"{daily_var.name}_fwd{horizon}")
