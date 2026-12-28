# The volatility target

[Documentation index](README.md) | [Project README](../README.md)

What the models have to predict, and how it is built.

Code: [`src/volforecast/targets.py`](../src/volforecast/targets.py). Notebooks: [`02_target.ipynb`](../notebooks/02_target.ipynb) (SPY) and [`03_data_checks.ipynb`](../notebooks/03_data_checks.ipynb) (the 9 assets).

## The problem: variance is never observed

The variance of a day is the dispersion of the returns that were possible that day, and only one return occurs. We therefore need a **proxy**: a quantity computed from prices that stands in for the unobserved variance. A good proxy has two properties:

- **no bias**: on average it equals the true variance;
- **little noise**: it stays close to it on each day.

The squared return $r_t^2$ is unbiased but very noisy (with $r_t=\sigma_t z_t$, $r_t^2=\sigma_t^2 z_t^2$ and $z^2$ is close to 0 half of the time and above 4 one time in twenty). Using the daily High and Low gives more information about the path of the price during the day.

A proxy with no bias is enough to rank models correctly in expectation (Patton, 2011), but a noisy one makes the ranking less precise.

## The four proxies compared

Notation: $O, H, L, C$ for open, high, low, close of day $t$. All formulas use log prices.

| Name | Formula | What it sees |
|---|---|---|
| `squared_return` | $(\ln C_t - \ln C_{t-1})^2$ | close to close, so the night, but only two prices |
| `parkinson` | $(\ln H_t - \ln L_t)^2 / (4 \ln 2)$ | the range of the session, not the night |
| `garman_klass` | $\tfrac12(\ln H - \ln L)^2 - (2\ln 2 - 1)(\ln C - \ln O)^2$ | the session, slightly more efficient |
| `parkinson_overnight` | $(\ln O_t - \ln C_{t-1})^2 + $ Parkinson | session plus night: the whole close to close day |

The range estimators assume a price without jumps inside the session, which is why they miss the jump between yesterday's close and today's open.

### What the data shows (SPY, 2005 to 2026)

| | Annualized volatility | Lag 1 autocorrelation |
|---|---|---|
| `squared_return` | 18.9% | 0.27 |
| `parkinson` | 15.2% | 0.67 |
| `garman_klass` | 15.4% | 0.64 |
| `parkinson_overnight` | 19.0% | 0.59 |

- **The night carries a third of the variance.** The overnight gap accounts for 36% of the squared return of SPY, and between 25% and 39% on the 9 assets. A session only proxy measures about two thirds of the close to close variance.
- **The proxies using High and Low are much less noisy.** True variance is persistent and measurement noise is not, so a less noisy proxy has a higher autocorrelation. This is an indication, not a proof, because the proxies also measure slightly different things.
- `parkinson_overnight` is a little noisier than `parkinson` because the night term is itself a squared return. This is the price of measuring the whole day. Garman-Klass brings no gain over Parkinson here.
- On the 9 assets, `parkinson_overnight` has the same level as the squared return (ratio between 0.95 and 1.12, and 1.24 for PG before the correction of one wrong print, see [data-checks.md](data-checks.md)), and a higher autocorrelation for 8 assets out of 9.

## The two targets of the project

**Main target: `parkinson_overnight`.**
1. It measures the variance of the whole close to close day.
2. It has the same level as the squared return, so models of the close to close variance (EWMA, GARCH) are not biased against it by construction.
3. It is much less noisy, so model comparisons are more precise and machine learning models learn from a cleaner signal.
4. It is never exactly zero.

Costs: it depends on High and Low, so one extreme print can dominate a day; it assumes a continuous price inside the session.

**Robustness target: `squared_return`.**
1. Closing prices only, so it is immune to a wrong High or Low.
2. The classical definition behind GARCH and EWMA, comparable with the literature.
3. Unbiased by construction.

Cost: noise. It is also exactly 0 on 11 to 50 days per asset (the close is unchanged), which makes QLIKE infinite; see [evaluation.md](evaluation.md).

**Use.** Models are fed and fitted with the main proxy (except GARCH, which uses returns, and the controls `ewma94_r2` and `har_r2`) and scored on the main target. The scoring is then repeated on the robustness target, and a ranking that changes is reported as it is. The choice was made before any model was fitted, so that it could not be tuned to favour one.

Parkinson and Garman-Klass alone are not kept as targets, to keep the scope under control.

## From a daily proxy to the target at horizon h

Log returns add over time, so over $h$ days the variances add too (the returns are close to uncorrelated). With $v_t$ the daily proxy, the target of the forecast made at the end of day $t$ is

$$y_t^{(h)} = \sum_{j=1}^{h} v_{t+j}.$$

A row dated $t$ describes the end of day $t$. Model inputs at row $t$ use data up to and including $t$. The **target at row $t$ looks forward**: days $t+1$ to $t+h$. In `pandas`, this is `rolling(h).sum().shift(-h)`: the rolling sum at row $s$ covers rows $s-h+1,\dots,s$, and the shift brings the value found at $s=t+h$ back to row $t$. The last $h$ rows have no target and must be dropped, never filled.

The same formula on the window $t-h+1,\dots,t$ is a legitimate **input** (HAR uses it), but taking it as a target would let a model "predict" what it already knows.

Tests ([`tests/test_targets.py`](../tests/test_targets.py)): values computed by hand on ten days, a leakage test (changing a day at or before $t$ leaves the target of $t$ unchanged, changing a day inside the window changes it, changing a day after the window leaves it unchanged), and invariance to the scale of the prices.

## From variance to volatility

Volatility is the square root of the variance, read in the same unit as returns. Over $h$ days the annualized volatility of a target $V_h$ is $\sqrt{252/h \cdot V_h}$, where 252 is the number of trading days in a year. Models and losses work on **variances**, which add; volatilities are used for reading and figures only. The square root of an unbiased variance forecast is biased downward (Jensen's inequality), another reason to evaluate on variances.
