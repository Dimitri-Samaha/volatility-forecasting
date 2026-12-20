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


# ---------------------------------------------------------------------------------------------------------
# The standard evaluation protocol of the project: the same samples and the same summaries for every model.
# ---------------------------------------------------------------------------------------------------------

CRISES = {"crisis 2008-09": ("2008-09-15", "2009-03-09"), "crisis 2020": ("2020-02-20", "2020-04-30")}


def standard_samples(index: pd.DatetimeIndex) -> dict[str, pd.Series | None]:
    """Boolean masks (on the forecast date) of the samples in which every model is scored.

    - ``all``: no restriction (None);
    - ``crises``, ``outside crises``: the two crisis windows together, and the rest;
    - ``crisis 2008-09`` and ``crisis 2020``: each window alone;
    - ``2010 onwards``: from 2010, when every model has at least five years of history behind it.
    """
    windows = {name: pd.Series((index >= pd.Timestamp(a)) & (index <= pd.Timestamp(b)), index=index)
               for name, (a, b) in CRISES.items()}
    in_crisis = pd.Series(False, index=index)
    for mask in windows.values():
        in_crisis |= mask
    return {"all": None, "outside crises": ~in_crisis, "crises": in_crisis, **windows,
            "2010 onwards": pd.Series(index >= pd.Timestamp("2010-01-01"), index=index)}


def score_assets(built: dict) -> pd.DataFrame:
    """Score every model of every asset, horizon, target and standard sample.

    ``built[ticker][horizon]`` is a dict with ``forecasts`` (model name -> forecast series), ``main`` (the main
    target) and ``r2`` (the robustness target). The squared return is exactly 0 on some days, which makes QLIKE
    infinite, so those dates are dropped for the robustness target (for all models).
    """
    rows = []
    for ticker, per_h in built.items():
        for h, b in per_h.items():
            for target_name in ("main", "r2"):
                target = b[target_name]
                for sample, mask in standard_samples(target.index).items():
                    table = evaluate_models(b["forecasts"], target, mask=mask, drop_nonpositive_target=(target_name == "r2"))
                    for model, r in table.iterrows():
                        rows.append({"asset": ticker, "h": h, "target": target_name, "sample": sample, "model": model,
                                     "n": int(r["n"]), "mse": r["mse"], "qlike": r["qlike"]})
    return pd.DataFrame(rows)


def ratio_to_reference(results: pd.DataFrame, metric: str, models: list[str], reference: str) -> pd.DataFrame:
    """Loss of each model divided by the loss of the reference model, on the same asset, horizon, target and sample.
    Below 1 means better than the reference."""
    table = results.pivot_table(index=["asset", "h", "target", "sample"], columns="model", values=metric)[models]
    return table.div(table[reference], axis=0)


def summary_table(results: pd.DataFrame, models: list[str], reference: str, target: str = "main", assets=None) -> pd.DataFrame:
    """Mean over the assets of the ratios to the reference, for QLIKE and MSE, by horizon and sample."""
    sub = results[results["target"] == target]
    if assets is not None:
        sub = sub[sub["asset"].isin(assets)]
    parts = {m: ratio_to_reference(sub, m, models, reference).groupby(level=["h", "sample"]).mean() for m in ("qlike", "mse")}
    return pd.concat(parts, axis=1).round(3)
