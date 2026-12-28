"""Gradient boosting forecasts of the variance, in walk forward, using only the history of the asset itself.

The model adds up many small decision trees, each one correcting the errors of the sum of the previous ones, so it
can learn thresholds and interactions that HAR and ridge cannot express.

Two choices make it suited to a variance:

- **The target is a ratio without unit**: y_t / m_t, where y_t is the mean daily variance of the next h days and m_t the
  mean of the last 22 daily variances. A tree predicts an average of values seen in training and cannot go above them,
  so a level of variance never seen before (a crisis) would be capped. A ratio stays in the same range in calm and in
  turbulent periods. The forecast of the variance summed over h days is h * m_t * (predicted ratio). The inputs are made
  without unit in the same way (see ``boosting_inputs``).
- **The loss is the gamma deviance with a log link**, 2 * (y/mu - ln(y/mu) - 1), which is exactly twice the QLIKE:
  the model is fitted on the loss it is judged on, and its forecasts are positive by construction (no floor needed).

Walk forward as for ridge: the allowed rows are t <= T - h, the last ``validation_rows`` of them are a validation block
separated by an embargo (``validation_split``), and the depth of the trees and the number of trees are chosen by the
QLIKE on that block. The final model is refitted on all the allowed rows.
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from volforecast.ridge import ridge_features, validation_split
from volforecast.targets import daily_variance
from volforecast.walkforward import last_trainable_row, refit_schedule

CACHE_VERSION = 1


def boosting_inputs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Inputs without unit, and the level ``m`` (mean of the last 22 daily variances) used to scale them.

    The variances (daily lags, 5 day mean, overnight and intraday parts) are divided by ``m``; the returns are divided
    by ``sqrt(m)``; ``log_volume`` already has no unit; ``log_m`` keeps the level of volatility as an input, on a log
    scale (a tree can use it to tell calm from turbulent regimes, and it cannot be extrapolated anyway).
    """
    f = ridge_features(df)
    m = f["m"]
    out = {}
    for col in f.columns:
        if col.startswith(("v_lag", "night", "intraday")) or col == "w":
            out[col] = f[col] / m
        elif col.startswith("ret_lag"):
            out[col] = f[col] / np.sqrt(m)
        elif col == "log_volume":
            out[col] = f[col]
    out["log_m"] = np.log(m)
    return pd.DataFrame(out, index=df.index), m


def _qlike(y: np.ndarray, f: np.ndarray) -> float:
    ratio = y / f
    return float(np.mean(ratio - np.log(ratio) - 1))


def _model(depth: int, max_iter: int, learning_rate: float, min_leaf: int, l2: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="gamma", learning_rate=learning_rate, max_iter=max_iter, max_depth=depth,
                                         min_samples_leaf=min_leaf, l2_regularization=l2, early_stopping=False, random_state=0)


def boosting_walk_forward(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 22),
    first_train: int = 756,
    refit_every: int = 22,
    depths: tuple[int, ...] = (2, 3),
    max_iter: int = 300,
    learning_rate: float = 0.05,
    min_leaf: int = 100,
    l2: float = 1.0,
    validation_rows: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward gradient boosting, on the same dates as ``har_walk_forward``.

    Returns the forecasts (one column per horizon, variance summed over the next h days) and one row per
    (estimation date, horizon) with the chosen depth and number of trees, whether that number reached the cap
    ``max_iter``, and the number of training rows.
    """
    v = daily_variance(df, "parkinson_overnight")
    start = v.first_valid_index()
    x, m = boosting_inputs(df)
    x, m, v = x.loc[start:], m.loc[start:], v.loc[start:]
    xv, mv = x.to_numpy(), m.to_numpy()
    ratios = {h: (v.rolling(h).mean().shift(-h) / m).to_numpy() for h in horizons}

    pieces = {h: [] for h in horizons}
    records = []
    with threadpool_limits(limits=1):
        for pos, end in refit_schedule(len(v), first_train, refit_every):
            for h in horizons:
                y = ratios[h]
                last_row = last_trainable_row(pos, h)
                usable = np.isfinite(xv).all(axis=1) & np.isfinite(y) & (y > 0)
                usable[last_row + 1 :] = False
                rows = np.flatnonzero(usable)
                inner_last, first_val = validation_split(last_row, h, validation_rows)
                fit_rows, val_rows = rows[rows <= inner_last], rows[rows >= first_val]

                best = (np.inf, None, None)
                for depth in depths:
                    model = _model(depth, max_iter, learning_rate, min_leaf, l2).fit(xv[fit_rows], y[fit_rows])
                    scores = [_qlike(y[val_rows], p) for p in model.staged_predict(xv[val_rows])]
                    k = int(np.argmin(scores))
                    if scores[k] < best[0]:
                        best = (scores[k], depth, k + 1)
                _, depth, n_trees = best

                final = _model(depth, n_trees, learning_rate, min_leaf, l2).fit(xv[rows], y[rows])
                ratio = final.predict(xv[pos:end])
                pieces[h].append(pd.Series(h * mv[pos:end] * ratio, index=v.index[pos:end]))
                records.append({"last_training_day": v.index[pos], "horizon": h, "depth": depth, "n_trees": n_trees,
                                "at_tree_cap": n_trees == max_iter, "n_train": len(rows)})
    forecasts = pd.DataFrame({h: pd.concat(pieces[h]) for h in horizons})
    return forecasts, pd.DataFrame(records).set_index(["last_training_day", "horizon"])


ALPHAS = tuple(np.logspace(-4, 1, 6))
HAR_COLUMNS = ("v_lag0", "w", "log_m")


def gamma_glm_walk_forward(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 22),
    first_train: int = 756,
    refit_every: int = 22,
    alphas=ALPHAS,
    validation_rows: int = 252,
    columns: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The LINEAR control of the boosting model: same inputs, same ratio target, same gamma loss (log link), same
    walk forward and validation, but the log of the predicted ratio is a linear function of the (scaled) inputs and not
    a sum of trees. A penalty ``alpha`` (ridge type) is chosen on the validation block by QLIKE.

    ``columns`` restricts the inputs (default: all). With ``columns=HAR_COLUMNS`` the model is the HAR regression in the
    same ratio form with the same loss: the day, the week and the month (divided by the month) and the log level.

    Comparing it with the boosting separates what comes from the target and the loss (shared) from what comes from
    the non linearity (boosting only).
    """
    v = daily_variance(df, "parkinson_overnight")
    start = v.first_valid_index()
    x, m = boosting_inputs(df)
    if columns is not None:
        x = x[list(columns)]
    x, m, v = x.loc[start:], m.loc[start:], v.loc[start:]
    xv, mv = x.to_numpy(), m.to_numpy()
    ratios = {h: (v.rolling(h).mean().shift(-h) / m).to_numpy() for h in horizons}
    alphas = list(alphas)

    def fit(rows, y, alpha):
        scaler = StandardScaler().fit(xv[rows])
        model = GammaRegressor(alpha=alpha, max_iter=500).fit(scaler.transform(xv[rows]), y[rows])
        return lambda idx: model.predict(scaler.transform(xv[idx]))

    pieces = {h: [] for h in horizons}
    records = []
    for pos, end in refit_schedule(len(v), first_train, refit_every):
        for h in horizons:
            y = ratios[h]
            last_row = last_trainable_row(pos, h)
            usable = np.isfinite(xv).all(axis=1) & np.isfinite(y) & (y > 0)
            usable[last_row + 1 :] = False
            rows = np.flatnonzero(usable)
            inner_last, first_val = validation_split(last_row, h, validation_rows)
            fit_rows, val_rows = rows[rows <= inner_last], rows[rows >= first_val]
            scores = [_qlike(y[val_rows], fit(fit_rows, y, a)(val_rows)) for a in alphas]
            best = int(np.argmin(scores))
            ratio = fit(rows, y, alphas[best])(np.arange(pos, end))
            pieces[h].append(pd.Series(h * mv[pos:end] * ratio, index=v.index[pos:end]))
            records.append({"last_training_day": v.index[pos], "horizon": h, "alpha": alphas[best], "n_train": len(rows)})
    forecasts = pd.DataFrame({h: pd.concat(pieces[h]) for h in horizons})
    return forecasts, pd.DataFrame(records).set_index(["last_training_day", "horizon"])


def _cache_path(cache_dir: Path, ticker: str, df: pd.DataFrame, kind: str = "boosting", **kwargs) -> Path:
    prefix = "" if kind == "boosting" else f"{kind}|"
    payload = f"{prefix}{CACHE_VERSION}|{len(df)}|{df.index[0]}|{df.index[-1]}|{df['Close'].sum():.10f}|{df['Volume'].sum():.0f}|{sorted(kwargs.items())}"
    return cache_dir / f"{kind}_{ticker}_{hashlib.md5(payload.encode()).hexdigest()[:12]}.pkl"


def boosting_for_assets(frames: dict[str, pd.DataFrame], cache_dir: Path, horizons: tuple[int, ...] = (1, 5, 22),
                        max_workers: int | None = None, kind: str = "boosting", **kwargs):
    """``boosting_walk_forward`` for several assets, in parallel and saved on disk, as for GARCH.

    The work is split by asset AND horizon (the estimations are independent), so that all the cores are used; each
    process is limited to one thread so that they do not compete. A result is saved under a name that depends on the
    data and the settings (``kind`` is "boosting" or "gamma_glm", the linear control), so running again with the same inputs reads the files (the cache is a local folder written
    by this function only)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    done, todo = {}, {}
    for ticker, df in frames.items():
        for h in horizons:
            path = _cache_path(cache_dir, ticker, df, kind=kind, horizon=h, **kwargs)
            if path.exists():
                done[ticker, h] = pd.read_pickle(path)
            else:
                todo[ticker, h] = (df, path)
    if todo:
        with ProcessPoolExecutor(max_workers=max_workers or min(len(todo), 20)) as pool:
            futures = {pool.submit(gamma_glm_walk_forward if kind == "gamma_glm" else boosting_walk_forward, df, horizons=(h,), **kwargs): (key, path)
                       for key, (df, path) in todo.items() for h in [key[1]]}
            for future in as_completed(futures):
                key, path = futures[future]
                done[key] = future.result()
                pd.to_pickle(done[key], path)
    forecasts = {t: pd.concat([done[t, h][0] for h in horizons], axis=1) for t in frames}
    params = {t: pd.concat([done[t, h][1] for h in horizons]).sort_index() for t in frames}
    return forecasts, params
