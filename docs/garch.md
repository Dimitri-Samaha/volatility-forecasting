# GARCH(1,1)

[Documentation index](README.md) | [Project README](../README.md)

The classical model with a return to a long run level and parameters estimated on data.

Code: [`src/volforecast/garch.py`](../src/volforecast/garch.py). Notebook: [`05_garch.ipynb`](../notebooks/05_garch.ipynb). Tests: [`tests/test_garch.py`](../tests/test_garch.py). Estimation calendar: [walk-forward.md](walk-forward.md).

## What it adds to the EWMA

The EWMA forecasts a flat variance. In reality volatility returns to a long run level after a spike. GARCH adds this return, and estimates its parameters instead of fixing $\lambda = 0.94$ by convention.

## The model

With $r_t = \sigma_t z_t$ ($z_t$ a noise of mean 0 and variance 1) and $\sigma_t^2$ the variance conditional on the past,

$$\sigma_{t+1}^2 = \omega + \alpha\, r_t^2 + \beta\, \sigma_t^2,\qquad \omega>0,\ \alpha,\beta \ge 0,\ \alpha+\beta<1.$$

- $\alpha$ is the reaction to the shock of the day, $\beta$ the persistence, $\omega$ anchors the level.
- Taking expectations ($E[r_t^2] = E[\sigma_t^2]$) gives the **long run variance** $\bar\sigma^2 = \omega/(1-\alpha-\beta)$, and the model rewrites as
$\sigma_{t+1}^2 - \bar\sigma^2 = \alpha(r_t^2 - \bar\sigma^2) + \beta(\sigma_t^2 - \bar\sigma^2)$.
- **EWMA is the special case** $\omega=0$, $\alpha = 1-\lambda$, $\beta = \lambda$ (persistence 1, no long run level).

### Forecast at horizon $h$

For $k \ge 2$, $E[\sigma_{t+k}^2 \mid \text{past}] - \bar\sigma^2 = (\alpha+\beta)^{k-1}(\sigma_{t+1}^2 - \bar\sigma^2)$: the gap to the long run level decays geometrically. Summed over $h$ days (the target):

$$f_t = h\,\bar\sigma^2 + (\sigma_{t+1}^2 - \bar\sigma^2)\,\frac{1-(\alpha+\beta)^h}{1-\alpha-\beta}.$$

If $\alpha+\beta \to 1$ this is the flat EWMA forecast; for a large $h$ it tends to $h\bar\sigma^2$. The function `garch_horizon_sum` implements it, and a test checks it against the forecast of the `arch` library to 9 digits.

## Estimation

By (quasi) maximum likelihood. With a Gaussian $z_t$ the log likelihood is $-\tfrac12\sum_t[\ln\sigma_t^2 + r_t^2/\sigma_t^2]$ plus a constant: it rewards variances that are small when the return is small and large when it is large, and penalizes variances that are too large. Real returns are not Gaussian (kurtosis 17.6 for SPY) but the estimator remains consistent for the parameters of the variance. The optimization is done by the `arch` library, which also produces the multi step forecasts.

Choices, **fixed before the results**: GARCH(1,1) (one lag of each); **zero mean** (the mean return, 0.04% a day, is negligible against a volatility of 1.2%, and one parameter less); returns in percent (better numerical behaviour); an **expanding window** of all returns up to $t$; a first estimation after **756 returns** (3 years); a **re-estimation every 22 days**, with the parameters fixed in between while the variance is updated every day with the new return. See [walk-forward.md](walk-forward.md).

Two technical points:

- **`last_obs` is exclusive in `arch`.** A test showed that changing the return at the date passed as `last_obs` does not change the parameters, so the date after the last training day is passed, to train on every row up to $t$.
- **Three starting points.** The likelihood is nearly flat on some samples and the default optimization stopped in a local optimum (CAT in 2008: persistence 0.01, while another start gave a higher likelihood and persistence 0.99). Three starting points are tried and the best likelihood is kept. This was added **after seeing an anomaly in the first results** and applies to every estimation.

### Speed

1,953 estimations (217 per asset) with three starts each take about 2 minutes. The 9 assets are independent, so they run in parallel (`garch_for_assets`), and results are saved in `data/processed/` under a name that depends on the returns and the settings. A run takes under a minute, and an unchanged re-run reads the files.

## Information set

GARCH sees **only returns**. The baselines of [baselines.md](baselines.md) are fed with the Parkinson plus overnight measure, which uses High, Low and Open. To tell apart what is due to the model and what is due to the information, the EWMA fed with squared returns (`ewma94_r2`) is added, so that three comparisons are possible:

- `ewma94_r2` against `ewma94`: same model, different information (what High, Low and Open are worth);
- `garch` against `ewma94_r2`: same information, different model (what the return to the mean and the fitted parameters are worth);
- `garch` against `ewma94`: the overall comparison.

## Results (notebook 05)

All models scored on the same dates, from 2008-01-04, 9 assets, main target. Ratios to `ewma94`, QLIKE, below 1 is better.

| | Horizon 1 | Horizon 5 | Horizon 22 |
|---|---|---|---|
| GARCH, whole sample | 1.01 | 1.02 | 0.93 |
| GARCH, from 2010 | 0.98 | 0.96 | 0.84 |
| GARCH, crisis 2008-09 | 1.76 | 2.42 | 2.93 |
| GARCH, crisis 2020 | 0.75 | 0.76 | 0.83 |

- **Information**: the EWMA fed with squared returns is worse than the one fed with the Parkinson measure for every asset and horizon (mean ratios 1.08, 1.15, 1.20). High, Low and Open are worth 8% to 20% of QLIKE.
- **Model**: at equal information GARCH beats the EWMA for 8 assets out of 9 at horizons 1 and 5 and for all 9 at 22 days (5% to 11% at horizon 1, 3% to 36% at 22 days).
- **Overall**: the two effects have a similar size and **cancel at short horizons**: GARCH beats the EWMA of the Parkinson measure for only 3 assets out of 9 at horizon 1, and 7 out of 9 at 22 days. Since 2010 it beats it at every horizon.
- **GARCH fails in 2008-09 and is the best in 2020.** A plausible explanation, **not proven**: in 2008 the parameters came from three calm years, and the model treated the regime change as a passing shock; in 2020 it had fifteen years including 2008. It is consistent with the 24 estimations of AAPL, PG and CAT, all before November 2008, whose persistence is below 0.9: a calm window has too few volatility clusters for the likelihood to identify the persistence (for PG and AAPL every starting point gives the same answer, so this is a real weakness and not a bug).
- With squared returns as target, the direction is the same and gaps are smaller. Without PG, conclusions are unchanged.

The subsamples "2010 onwards", "crisis 2008-09" and "crisis 2020" were chosen after the first results ([evaluation.md](evaluation.md)).

## Limits

- GARCH(1,1) is symmetric: a good and a bad piece of news of the same size raise the variance equally, while falls raise volatility more than rises (leverage effect). GJR and EGARCH correct this; they are out of scope.
- The Gaussian likelihood ignores fat tails; Student-t errors were not tested.
- Parameters are estimated on 3 years or more with an expanding window; a rolling window was not tested.
