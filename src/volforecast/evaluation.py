"""Evaluation harness: one place where every model is scored, so that all are compared in the same way.

Losses, with y the target (realized variance over the horizon) and f the forecast:

- squared error: (y - f)^2
- QLIKE: y / f - ln(y / f) - 1. Zero when y = f, it measures the error in proportion to the level,
  so a crisis day does not dominate the average. Under-forecasting costs more than over-forecasting.
"""

import numpy as np
import pandas as pd


def squared_error(y: pd.Series, f: pd.Series) -> pd.Series:
    """Squared error at each date."""
    return (y - f) ** 2


def qlike_loss(y: pd.Series, f: pd.Series) -> pd.Series:
    """QLIKE at each date. Both the target and the forecast must be strictly positive."""
    if (y <= 0).any() or (f <= 0).any():
        raise ValueError("QLIKE needs a strictly positive target and forecast")
    ratio = y / f
    return ratio - np.log(ratio) - 1


def evaluate_models(
    forecasts: dict[str, pd.Series],
    target: pd.Series,
    mask: pd.Series | None = None,
    drop_nonpositive_target: bool = False,
) -> pd.DataFrame:
    """Mean losses of each model on the SAME dates.

    - Only the dates where the target and every forecast exist are kept, so that a model with a longer
      warm up does not get an easier sample than another.
    - ``mask`` (boolean series on dates) restricts the sample further, for example to exclude crises.
    - ``drop_nonpositive_target``: QLIKE is infinite when the target is 0 (this happens with a squared
      return on a day when the close is unchanged). By default this raises an error; with True those
      dates are dropped for all models and all losses.

    Returns one row per model with the number of dates, the MSE and the QLIKE.
    """
    table = pd.concat([target.rename("__target__")] + [f.rename(name) for name, f in forecasts.items()], axis=1).dropna()
    if mask is not None:
        table = table[mask.reindex(table.index).fillna(False).astype(bool)]
    if drop_nonpositive_target:
        table = table[table["__target__"] > 0]
    y = table["__target__"]
    rows = {}
    for name in forecasts:
        rows[name] = {
            "n": len(table),
            "mse": squared_error(y, table[name]).mean(),
            "qlike": qlike_loss(y, table[name]).mean(),
        }
    return pd.DataFrame(rows).T
