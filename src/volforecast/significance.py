"""Diebold-Mariano test: is the difference between the losses of two models larger than chance?

Let d_t = L_A,t - L_B,t be the loss differential of two models on the same dates. If the two models are equally
good, d has mean 0. The test statistic is

    DM = mean(d) / sqrt(LRV / T)

where T is the number of dates and LRV the long run variance of d. A forecast of the sum over the next h days
makes the errors of consecutive days overlap (they share h - 1 days), so d is autocorrelated up to lag h - 1 and
the ordinary variance of the mean would be too small. The long run variance adds the autocovariances with
Bartlett weights (Newey-West):

    LRV = g_0 + 2 * sum_{k=1}^{h-1} (1 - k / h) * g_k,      g_k = autocovariance of d at lag k.

The Bartlett weights keep LRV >= 0. With ``small_sample=True`` the statistic gets the correction of Harvey,
Leybourne and Newbold (1997) and is compared with a Student t distribution with T - 1 degrees of freedom.

DM < 0 means that model A has the lower loss.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from volforecast.evaluation import qlike_loss, squared_error, standard_samples

LOSSES = {"qlike": qlike_loss, "mse": squared_error}


def long_run_variance(d: np.ndarray, lags: int) -> float:
    """Variance of the sum of d divided by T, with Bartlett weights up to ``lags`` lags (lags = h - 1)."""
    d = np.asarray(d, dtype=float)
    t = len(d)
    centred = d - d.mean()
    lrv = centred @ centred / t
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (centred[k:] @ centred[:-k]) / t
    return lrv


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int, small_sample: bool = True) -> dict:
    """Test of equal expected loss. Returns the mean differential, the statistic, the two sided p value and T."""
    d = (loss_a - loss_b).dropna().to_numpy()
    t = len(d)
    if t <= 2 * horizon:
        raise ValueError("not enough dates for this horizon")
    lrv = long_run_variance(d, horizon - 1)
    if lrv <= 0:
        return {"mean_diff": d.mean(), "dm": np.nan, "p_value": np.nan, "n": t}
    dm = d.mean() / np.sqrt(lrv / t)
    if small_sample:
        dm *= np.sqrt((t + 1 - 2 * horizon + horizon * (horizon - 1) / t) / t)
        p = 2 * stats.t.sf(abs(dm), df=t - 1)
    else:
        p = 2 * stats.norm.sf(abs(dm))
    return {"mean_diff": d.mean(), "dm": dm, "p_value": p, "n": t}


def dm_assets(built: dict, model: str, reference: str, loss: str = "qlike", sample: str = "all",
              target: str = "main") -> pd.DataFrame:
    """DM test of ``model`` against ``reference`` for every asset and horizon, on the standard sample.

    One row per (asset, horizon): the loss ratio, the statistic and the p value, and a Holm adjusted p value
    that accounts for the number of assets tested at the same horizon (9 tests: some small p values appear by chance).
    """
    rows = []
    for ticker, per_h in built.items():
        for h, b in per_h.items():
            y = b[target]
            table = pd.concat([y.rename("y"), b["forecasts"][model].rename("a"), b["forecasts"][reference].rename("b")], axis=1).dropna()
            mask = standard_samples(table.index)[sample]
            if mask is not None:
                table = table[mask.to_numpy()]
            if target == "r2":
                table = table[table["y"] > 0]
            la, lb = LOSSES[loss](table["y"], table["a"]), LOSSES[loss](table["y"], table["b"])
            r = diebold_mariano(la, lb, h)
            rows.append({"asset": ticker, "h": h, "ratio": la.mean() / lb.mean(), **r})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for h, idx in out.groupby("h").groups.items():
        out.loc[idx, "p_holm"] = multipletests(out.loc[idx, "p_value"], method="holm")[1]
    return out
