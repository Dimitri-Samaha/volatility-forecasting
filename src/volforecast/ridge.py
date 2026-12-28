"""Ridge regression forecasts of the variance, in walk forward, using only the history of the asset itself.

The model is the HAR regression with many more inputs and a penalty on the size of the coefficients:

    mean(v_{t+1}, ..., v_{t+h}) = b0 + b' x_t + error,    b = argmin ||y - X b||^2 + lambda ||b||^2.

``x_t`` (see ``ridge_features``) contains everything known at the close of day t. The forecast of the variance
SUMMED over the next h days is h times the fitted value, as for HAR.

Three details that keep the procedure free of look ahead:

- every variable is centred and scaled with the mean and standard deviation of the TRAINING rows only, and
  so is the target; the penalty then does not depend on the units, and lambda is a pure number;
- lambda is chosen by validation inside each training window, never on the period that is scored. The last
  ``validation_rows`` allowed rows are kept for validation, with an embargo of h rows between them and the rows
  used to fit, so that their targets do not overlap (see ``validation_split``);
- the final fit uses all the allowed rows (the rows t <= T - h, as for HAR) with the chosen lambda.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volforecast.targets import daily_variance
from volforecast.walkforward import last_trainable_row, refit_schedule

LAMBDAS = tuple(np.logspace(-4, 1, 12))
LAGS = 22


def ridge_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables known at the close of day t, from a table with Open, High, Low, Close, Volume.

    - ``v_lag0 ... v_lag21``: the daily variance (main proxy) of days t, t-1, ..., t-21, one by one;
    - ``w``, ``m``: the means over 5 and 22 days (the HAR variables, so that HAR is contained in the model);
    - ``night``, ``intraday``: the two parts of the variance of day t (overnight gap squared, Parkinson range),
      and their 5 day means ``night_w``, ``intraday_w``;
    - ``ret_lag0 ... ret_lag4``: the signed log returns of the last 5 days (a fall raises volatility more than a rise);
    - ``log_volume``: log of the volume of day t over the median volume of the previous 60 days.
    """
    v = daily_variance(df, "parkinson_overnight")
    night = (np.log(df["Open"]) - np.log(df["Close"]).shift(1)) ** 2
    intraday = (np.log(df["High"]) - np.log(df["Low"])) ** 2 / (4 * np.log(2.0))
    ret = np.log(df["Close"]).diff()
    cols = {f"v_lag{k}": v.shift(k) for k in range(LAGS)}
    cols["w"], cols["m"] = v.rolling(5).mean(), v.rolling(22).mean()
    cols["night"], cols["intraday"] = night, intraday
    cols["night_w"], cols["intraday_w"] = night.rolling(5).mean(), intraday.rolling(5).mean()
    cols.update({f"ret_lag{k}": ret.shift(k) for k in range(5)})
    volume = df["Volume"].where(df["Volume"] > 0)
    cols["log_volume"] = np.log(volume / volume.shift(1).rolling(60).median())
    return pd.DataFrame(cols, index=df.index)


@dataclass
class RidgeFit:
    """A fitted ridge: everything needed to predict, with the scaling of the training rows."""
    mean_x: np.ndarray
    std_x: np.ndarray
    mean_y: float
    std_y: float
    coef: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.mean_y + self.std_y * ((x - self.mean_x) / self.std_x) @ self.coef


def fit_ridge_path(x: np.ndarray, y: np.ndarray, lambdas) -> list[RidgeFit]:
    """One ridge per lambda on the same data. Closed form: b = (Z'Z + n lambda I)^-1 Z'y with Z, y centred and scaled.

    The objective is (1/n) ||y - Z b||^2 + lambda ||b||^2 (y scaled too), so lambda does not depend on the number
    of rows or on the units. The intercept is not penalised: centring Z and y removes it from the problem.
    """
    n, p = x.shape
    mean_x, std_x = x.mean(axis=0), x.std(axis=0)
    std_x = np.where(std_x > 0, std_x, 1.0)
    mean_y, std_y = y.mean(), y.std() if y.std() > 0 else 1.0
    z, t = (x - mean_x) / std_x, (y - mean_y) / std_y
    gram, zy = z.T @ z, z.T @ t
    return [RidgeFit(mean_x, std_x, mean_y, std_y, np.linalg.solve(gram + n * lam * np.eye(p), zy)) for lam in lambdas]


def validation_split(last_row: int, horizon: int, validation_rows: int) -> tuple[int, int]:
    """(last row used to fit, first validation row) inside a training window whose last allowed row is ``last_row``.

    The validation rows are the last ``validation_rows`` allowed rows. The target of a fitting row t uses the days
    up to t + h, so the last fitting row is h + 1 rows before the first validation row: no validation day is
    inside a fitting target.
    """
    first_validation = last_row - validation_rows + 1
    return first_validation - 1 - horizon, first_validation


def _qlike(y: np.ndarray, f: np.ndarray) -> float:
    ratio = y / f
    return float(np.mean(ratio - np.log(ratio) - 1))


def ridge_walk_forward(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 22),
    first_train: int = 756,
    refit_every: int = 22,
    lambdas=LAMBDAS,
    validation_rows: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward ridge forecasts, on the same dates as ``har_walk_forward``.

    Returns the forecasts (one column per horizon, variance summed over the next h days) and one row per
    (estimation date, horizon) with the chosen lambda, whether it sits at an edge of the grid, the number of
    training rows and the number of forecasts raised to the floor (the smallest training target, as for HAR).
    """
    v = daily_variance(df, "parkinson_overnight")
    start = v.first_valid_index()
    x = ridge_features(df).loc[start:]
    v = v.loc[start:]
    xv = x.to_numpy()
    targets = {h: v.rolling(h).mean().shift(-h).to_numpy() for h in horizons}
    lambdas = list(lambdas)

    pieces = {h: [] for h in horizons}
    records = []
    for pos, end in refit_schedule(len(v), first_train, refit_every):
        for h in horizons:
            y = targets[h]
            last_row = last_trainable_row(pos, h)
            usable = np.isfinite(xv).all(axis=1) & np.isfinite(y)
            usable[last_row + 1 :] = False
            rows = np.flatnonzero(usable)

            inner_last, first_val = validation_split(last_row, h, validation_rows)
            fit_rows, val_rows = rows[rows <= inner_last], rows[rows >= first_val]
            floor = y[fit_rows].min()
            scores = []
            for fit in fit_ridge_path(xv[fit_rows], y[fit_rows], lambdas):
                pred = np.maximum(fit.predict(xv[val_rows]), floor)
                keep = y[val_rows] > 0
                scores.append(_qlike(y[val_rows][keep], pred[keep]))
            best = int(np.argmin(scores))

            final = fit_ridge_path(xv[rows], y[rows], [lambdas[best]])[0]
            floor = y[rows].min()
            raw = final.predict(xv[pos:end])
            forecast = pd.Series(h * np.maximum(raw, floor), index=v.index[pos:end])
            pieces[h].append(forecast)
            records.append({"last_training_day": v.index[pos], "horizon": h, "lambda": lambdas[best],
                            "at_grid_edge": best in (0, len(lambdas) - 1), "n_train": len(rows),
                            "n_floored": int((raw < floor).sum())})
    forecasts = pd.DataFrame({h: pd.concat(pieces[h]) for h in horizons})
    return forecasts, pd.DataFrame(records).set_index(["last_training_day", "horizon"])
