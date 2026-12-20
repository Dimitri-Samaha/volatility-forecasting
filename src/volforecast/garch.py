"""GARCH(1,1) forecasts, estimated in walk forward.

The model (returns r_t, conditional variance s2_t):

    r_t = sqrt(s2_t) * z_t,        s2_{t+1} = omega + alpha * r_t^2 + beta * s2_t

The three parameters are estimated by (quasi) maximum likelihood by the ``arch`` library. We use a
zero mean (the mean return, about 0.04% a day, is negligible against a volatility of 1.2%), and
returns in percent, which keeps the optimisation numerically well behaved.

Walk forward, to forecast without ever using the future:
- the parameters are estimated on all returns up to day t (expanding window), at the end of a first
  training period and then every ``refit_every`` days;
- between two estimations the parameters stay fixed, but the conditional variance is updated each day
  with the new return, so the forecast of day t uses the returns up to t.

Only returns are used (no High, Low, Open): this is the information set of a classical GARCH.
"""

import numpy as np
import pandas as pd
from arch import arch_model


def garch_horizon_sum(omega: float, alpha: float, beta: float, next_variance: float, horizon: int) -> float:
    """Closed form forecast of the variance summed over days t+1, ..., t+horizon.

    With persistence p = alpha + beta and long run variance vbar = omega / (1 - p), the expected variance
    k days ahead is vbar + p**(k-1) * (next_variance - vbar), where ``next_variance`` is the variance of
    day t+1 given the information at t. Summing over k = 1..horizon:

        horizon * vbar + (next_variance - vbar) * (1 - p**horizon) / (1 - p)
    """
    p = alpha + beta
    vbar = omega / (1 - p)
    return horizon * vbar + (next_variance - vbar) * (1 - p**horizon) / (1 - p)


def _best_fit(model, r: pd.Series, pos: int):
    """Estimate on positions 0..pos with three starting points and keep the highest likelihood.

    The likelihood of a GARCH is nearly flat on some samples, and the optimiser can stop at a local
    optimum: on CAT in 2008 the default start gave persistence 0.01 while another start gave a higher
    likelihood with persistence 0.99. ``last_obs`` is exclusive in arch: passing the date after ``pos``
    trains on positions 0..pos included.
    """
    last_obs = r.index[pos + 1]
    variance = r.iloc[: pos + 1].var()
    starts = [None, np.array([0.02 * variance, 0.08, 0.90]), np.array([0.05 * variance, 0.05, 0.93])]
    fits = []
    for start in starts:
        res = model.fit(last_obs=last_obs, disp="off", starting_values=start)
        if res.convergence_flag == 0:
            fits.append(res)
    if not fits:
        raise RuntimeError(f"GARCH estimation did not converge for the training period ending {r.index[pos]:%Y-%m-%d}")
    return max(fits, key=lambda res: res.loglikelihood)


def garch_walk_forward(
    returns: pd.Series, first_train: int = 756, refit_every: int = 22, max_horizon: int = 22
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward GARCH(1,1) forecasts from daily log returns (decimal, not percent).

    Returns two tables:
    - forecasts: indexed by date t, column h = forecast of the variance summed over days t+1..t+h
      (decimal units, same as the targets), for h = 1..max_horizon. The first date is the end of the
      first training period (``first_train`` returns).
    - params: one row per estimation, with the date of its last training day, omega, alpha, beta
      (omega in decimal units), the persistence alpha + beta and the long run daily variance.
    """
    r = 100 * returns.dropna()
    n = len(r)
    if first_train >= n:
        raise ValueError("first_train is not smaller than the number of returns")
    model = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)

    pieces, records = [], []
    for pos in range(first_train - 1, n - 1, refit_every):
        res = _best_fit(model, r, pos)
        variance = res.forecast(horizon=max_horizon, start=r.index[pos], reindex=False).variance
        block = variance.iloc[:refit_every].cumsum(axis=1) / 1e4          # percent^2 -> decimal, summed over the horizon
        block.columns = range(1, max_horizon + 1)
        pieces.append(block)

        omega, alpha, beta = res.params["omega"], res.params["alpha[1]"], res.params["beta[1]"]
        records.append({"last_training_day": r.index[pos], "omega": omega / 1e4, "alpha": alpha, "beta": beta,
                        "persistence": alpha + beta,
                        # no long run level exists when the persistence reaches 1 (the model is then an IGARCH)
                        "long_run_variance": omega / (1 - alpha - beta) / 1e4 if alpha + beta < 1 else np.nan})

    forecasts = pd.concat(pieces)
    forecasts = forecasts[~forecasts.index.duplicated(keep="first")]
    return forecasts, pd.DataFrame(records).set_index("last_training_day")
