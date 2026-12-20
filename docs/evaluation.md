# Evaluation protocol

[Documentation index](README.md) | [Project README](../README.md)

How every model is scored, so that all are compared in exactly the same way.

Code: [`src/volforecast/evaluation.py`](../src/volforecast/evaluation.py). Tests: [`tests/test_baselines.py`](../tests/test_baselines.py).

## Losses

With $y$ the target (realized variance over the horizon) and $f$ the forecast:

- **Squared error**: $(y - f)^2$.
- **QLIKE**: $\dfrac{y}{f} - \ln\dfrac{y}{f} - 1$. It is 0 when $y = f$ and positive otherwise.

**Why two losses.** Write $f = y(1+\varepsilon)$ with $\varepsilon$ the relative error. Then the squared error is $y^2\varepsilon^2$: for the same relative error it grows with the square of the variance level. SPY's crisis windows are 3% of the days but about a third of the sum of squared returns, and the variance is about 14 times higher there, so a crisis day weighs about 200 times more than a calm day in the squared error. QLIKE depends only on $\varepsilon$:

$$L(cy, cf) = \frac{cy}{cf} - \ln\frac{cy}{cf} - 1 = L(y, f),$$

it is **scale invariant**: an error of 40% costs the same in a calm period and in a crisis. QLIKE is also asymmetric: under-forecasting the variance costs more than over-forecasting it by the same factor. The two losses answer different questions, and a conclusion that holds for both is more solid. Both are known to rank models correctly with an unbiased proxy of the variance (Patton, 2011).

A toy example where the ranking reverses: 950 calm days (variance 1) and 50 crisis days (variance 25), one model good in crises and mediocre in calm times, another the opposite. The squared error prefers the first by a factor of 17, QLIKE prefers the second by a factor of 9.

## The harness

`evaluate_models(forecasts, target, ...)` scores several models at once.

- **Same dates for every model.** Only the dates where the target and **every** forecast exist are kept. A model with a longer warm up (a 252 day average needs 252 days) does not get an easier sample than another.
- **Zero target.** QLIKE is infinite when the target is 0. This happens with the squared return on days when the close is unchanged (11 to 50 days per asset). By default the harness raises an error; `drop_nonpositive_target=True` drops these dates for all models and all losses. The main target is never 0.
- The harness returns, per model, the number of dates, the MSE and the QLIKE.

## The standard samples

`standard_samples` defines the subsets in which every model is scored, by the date of the forecast:

| Sample | Meaning |
|---|---|
| `all` | the whole scored period |
| `crises` / `outside crises` | the two windows below together, and the rest |
| `crisis 2008-09` | 2008-09-15 to 2009-03-09 |
| `crisis 2020` | 2020-02-20 to 2020-04-30 |
| `2010 onwards` | from 2010-01-01 |

The crisis windows and the split `crises` / `outside crises` were defined before the first results. **The samples `crisis 2008-09`, `crisis 2020` and `2010 onwards` were added after seeing the first GARCH results**, to understand why GARCH did badly in crises on average. They help to explain the whole sample comparison, which remains the main result, but they do not prove anything on their own.

## Reporting

Losses are reported as **ratios to a reference model** (`ewma94`) on the same asset, horizon, target and sample, then averaged over the assets: below 1 means better than the reference. Absolute values of QLIKE (0.2 to 0.6) mean nothing alone. Each comparison is shown for the **main target** and the **robustness target** (squared returns), and for the 8 assets without PG, whose flash crash can flip a conclusion (see [data-checks.md](data-checks.md)).

## What is not done yet

The mean ratios alone do not say whether a ratio of 0.96 is noise. That is the job of the Diebold-Mariano test, with a Newey-West variance for the overlapping targets: see [significance.md](significance.md).
