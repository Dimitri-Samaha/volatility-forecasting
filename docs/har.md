# HAR (Heterogeneous AutoRegressive model)

[Documentation index](README.md) | [Project README](../README.md)

A linear regression of future variance on three averages of past variance, after Corsi (2009).

Code: [`src/volforecast/har.py`](../src/volforecast/har.py). Notebook: [`06_har.ipynb`](../notebooks/06_har.ipynb). Tests: [`tests/test_har.py`](../tests/test_har.py). Calendar and embargo: [walk-forward.md](walk-forward.md).

## Idea

Market participants act on different horizons (day traders, weekly rebalancing, monthly allocation), and volatility is persistent at each of these scales. HAR keeps this in a simple form: the future variance depends on the variance of the last day, the last week and the last month. It is the standard benchmark for realized variance forecasting: few parameters, estimated by least squares, hard to beat.

## The model

With $v_t$ the daily variance proxy (main target, see [targets.md](targets.md)):

$$d_t = v_t,\qquad w_t = \tfrac15\sum_{k=0}^{4} v_{t-k},\qquad m_t = \tfrac1{22}\sum_{k=0}^{21} v_{t-k}.$$

For each horizon $h \in \{1, 5, 22\}$ a separate regression:

$$\frac1h\sum_{j=1}^{h} v_{t+j} = b_0 + b_d\, d_t + b_w\, w_t + b_m\, m_t + \varepsilon_t.$$

The forecast of the sum used by the evaluation harness is $h \times$ the fitted value. Estimation is ordinary least squares (`statsmodels.api.OLS`, chosen because it gives the coefficients directly and exactly equals the textbook formula $(X^\top X)^{-1}X^\top y$, which a test checks against an independent computation).

The model is in **levels** of variance, not in logs: the target of the project is a variance and the losses are on variances, so a regression in logs would need a bias correction on return. This is a choice; the log version is also common in the literature and was not tested.

Relation to the baselines: if $b_0 = 0$ and $b_d + b_w + b_m = 1$ the forecast is a weighted average of past variances, like a long window EWMA. Here the coefficients are **estimated**, so the sum can be below 1 (return to a mean through $b_0$, as in GARCH) without any structure imposed.

## Walk forward, embargo

Same calendar as GARCH (756 rows, refit every 22 days, expanding window) with one difference: the regression needs a target, so at estimation date $T$ only the rows $t \le T-h$ are used (the **embargo**, [walk-forward.md](walk-forward.md)). Parameters are fixed between two estimations and the features are updated every day.

## A technical point: negative forecasts

A linear model can predict a negative variance, and QLIKE cannot score it. A **floor** is applied: a forecast is never lower than the smallest mean daily variance seen in the training rows, times $h$. The number of times it acts is recorded (`n_floored`): **it never acted** (0 out of 42,912 forecasts per horizon), so it has no influence on the results. It is a safety, not a correction.

## Results (notebook 06)

Common sample from 2008-01-04, 9 assets, main target, ratios to `ewma94` (below 1 is better).

| QLIKE | Horizon 1 | Horizon 5 | Horizon 22 |
|---|---|---|---|
| HAR, whole sample | 0.93 | 0.93 | 0.91 |
| HAR, from 2010 | 0.92 | 0.91 | 0.83 |
| GARCH, whole sample | 1.01 | 1.02 | 0.93 |
| GARCH, from 2010 | 0.98 | 0.96 | 0.84 |
| HAR, crisis 2008-09 | 0.96 | 1.49 | 2.48 |
| HAR, crisis 2020 | 0.67 | 0.69 | 0.71 |

- **HAR is the best of the classical models on the main target**, by 7% to 9% of QLIKE against the EWMA over the whole sample and up to 17% at 22 days since 2010. For MSE the gain is smaller and not uniform (0.97, 1.20, 1.01 over the whole sample: MSE is dominated by a few crisis days).
- **Per asset**, HAR beats the EWMA for 8 assets out of 9 at each horizon (the exception is PG at horizons 1 and 5, XOM at 22 days). It beats GARCH for 8 out of 9 at horizons 1 (not PG) and 5 (not AAPL), and 7 out of 9 at 22 days (not AAPL, not XOM).
- **It fails in 2008-09 like GARCH** (QLIKE ratios 0.96, 1.49, 2.48): a model trained on three calm years does not anticipate a regime change. It does well in 2020 (0.67 to 0.71).
- **Coefficients** are not constant: for SPY at 22 days the sum $b_d+b_w+b_m$ is 0.69 and for shorter horizons it is higher (0.89 at $h=1$); it is stable around 0.71 from 2009 to 2020, jumps to 1.86 in November 2008 (the sample then contains a few extreme days) and falls to 0.57 after the Covid period. For PG the sums are small (0.13 to 0.23): the flash crash of 2010 distorts the regression (see below).

### The important caveat: the robustness target

With **squared returns as target** the advantage of HAR **disappears**: QLIKE ratios 0.99, 1.00, 1.02 over the whole sample (0.99, 0.99, 0.95 since 2010), against 1.01, 1.01, 0.97 for GARCH. Two explanations, which this experiment cannot separate:

1. in the main case HAR is **trained on the same proxy it is scored on** (Parkinson plus overnight), while GARCH is fed with returns: part of the advantage may come from this match;
2. the squared return is so noisy that it hides differences between models.

A related experiment helps: in notebook 06, HAR **fed with squared returns** (`har_r2`) and scored on the main target is at 1.12, 1.07 and 1.00 times the EWMA, worse than GARCH fed with the same returns (1.01, 1.02, 0.93). So the advantage of HAR over GARCH on the main target comes from its better input (the Parkinson measure), not from the HAR structure itself.

The correct statement is therefore: HAR with a precise proxy as input does well when scored on that proxy; its ranking against the EWMA and GARCH is not robust to the choice of the proxy used for scoring.

### PG

Without PG, HAR's ratios are 0.91, 0.92, 0.92 (whole sample) and 0.91, 0.89, 0.84 (since 2010): the conclusion holds. PG itself is the weakest asset for HAR because one day (2010-05-06) pulls the regression. See [data-checks.md](data-checks.md).

## Limits

- Significance: see [significance.md](significance.md). HAR is significantly better than EWMA and GARCH at 1 day for most assets, but not at 22 days over the whole sample.
- HAR uses only the three averages and the variance proxy; extra inputs such as signed returns are used by the later models ([ridge.md](ridge.md), [boosting.md](boosting.md)).
- Coefficients are re-estimated on an expanding window; no robust estimation, so extreme days weigh a lot in OLS.
