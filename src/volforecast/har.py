"""HAR forecasts of the variance (Heterogeneous AutoRegressive model, Corsi 2009), in walk forward.

At the end of day t, three averages of the past daily variances v are built, with day t included:

    d_t = v_t                        (one day)
    w_t = mean(v_{t-4}, ..., v_t)    (one week, 5 days)
    m_t = mean(v_{t-21}, ..., v_t)   (one month, 22 days)

and the mean daily variance of the next ``horizon`` days is regressed on them:

    mean(v_{t+1}, ..., v_{t+h}) = b0 + bd * d_t + bw * w_t + bm * m_t + error

The forecast of the variance SUMMED over the next h days is h times the fitted value, which is what the
evaluation harness compares with the target. One regression per horizon, estimated by ordinary least
squares.

Walk forward: see ``volforecast.walkforward``. At an estimation date T only the rows t <= T - h are used
for training, because the target of row t needs the days t+1..t+h. Without this embargo the regression
would be trained with variances that are dated after T.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from volforecast.walkforward import last_trainable_row, refit_schedule


def har_features(daily_var: pd.Series) -> pd.DataFrame:
    """Columns d, w, m at each date. The first 21 rows are NaN (not enough history)."""
    return pd.DataFrame(
        {"d": daily_var, "w": daily_var.rolling(5).mean(), "m": daily_var.rolling(22).mean()}
    )


def har_walk_forward(
    daily_var: pd.Series,
    horizons: tuple[int, ...] = (1, 5, 22),
    first_train: int = 756,
    refit_every: int = 22,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward HAR forecasts.

    Returns two tables:
    - forecasts: indexed by date t, one column per horizon h = forecast of the variance summed over days
      t+1..t+h (same units as the targets);
    - params: one row per (estimation date, horizon) with the coefficients, the number of training rows
      and the number of forecasts that had to be raised to the floor.

    A linear model can predict a negative variance, which QLIKE cannot score. Forecasts are therefore never
    allowed below the smallest mean daily variance seen in the training rows (the floor); the number of
    times this happens is returned in ``params`` so that it is visible.
    """
    v = daily_var.loc[daily_var.first_valid_index():]
    if v.isna().any():
        raise ValueError("daily variance has missing values after the first valid one")
    features = har_features(v)
    x = sm.add_constant(features, has_constant="add")
    # mean daily variance of the next h days, known h rows later: row t holds mean(v_{t+1..t+h})
    targets = {h: v.rolling(h).mean().shift(-h) for h in horizons}

    pieces = {h: [] for h in horizons}
    records = []
    for pos, end in refit_schedule(len(v), first_train, refit_every):
        for h in horizons:
            last_row = last_trainable_row(pos, h)
            train_x = x.iloc[: last_row + 1]
            train_y = targets[h].iloc[: last_row + 1]
            ok = train_x.notna().all(axis=1) & train_y.notna()
            fit = sm.OLS(train_y[ok], train_x[ok]).fit()
            floor = train_y[ok].min()
            raw = h * (x.iloc[pos:end] @ fit.params)
            forecast = raw.clip(lower=h * floor)
            pieces[h].append(forecast)
            records.append({"last_training_day": v.index[pos], "horizon": h, "const": fit.params["const"],
                            "beta_d": fit.params["d"], "beta_w": fit.params["w"], "beta_m": fit.params["m"],
                            "n_train": int(ok.sum()), "n_floored": int((raw < h * floor).sum())})
    forecasts = pd.DataFrame({h: pd.concat(pieces[h]) for h in horizons})
    return forecasts, pd.DataFrame(records).set_index(["last_training_day", "horizon"])
