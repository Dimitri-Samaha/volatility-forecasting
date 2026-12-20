# Baselines: historical volatility and EWMA

[Documentation index](README.md) | [Project README](../README.md)

The simple models every later model has to beat.

Code: [`src/volforecast/baselines.py`](../src/volforecast/baselines.py). Notebook: [`04_baselines.ipynb`](../notebooks/04_baselines.ipynb). Tests: [`tests/test_baselines.py`](../tests/test_baselines.py).

## Why baselines

A model has an error, always. A number alone ("QLIKE of 0.4") means nothing: it only means something against a simple reference. If a sophisticated model does not beat an EWMA that fits in three lines, its complexity buys nothing. The baselines are the floor of the comparison, and the evaluation harness was tested on them first: a harness that gives absurd results on rules this simple has a bug.

## The common frame

At the end of day $t$ the known daily variances are $v_t, v_{t-1}, \dots$ (the main proxy, see [targets.md](targets.md)). Both models do two steps:

1. estimate the **current level** of the daily variance, $\hat s_t$, from the past (day $t$ included, it is known at the close);
2. assume the level **stays flat** over the horizon: the forecast of the variance summed over the next $h$ days is $f_t = h\,\hat s_t$.

The forecast at row $t$ never uses a value dated after $t$ (tested by changing everything after $t$). The two models differ only in the weights given to the past.

## Historical volatility

$$\hat s_t = \frac1N \sum_{k=0}^{N-1} v_{t-k}.$$

Equal weights on the last $N$ days. Windows of **22 days** (a month) and **252 days** (a year) are used. A short window reacts fast and is noisy (the noise of an average falls like $1/\sqrt N$); a long window is stable and slow. Defect: when an extreme day enters the window the level jumps, and it jumps back $N$ days later when the day leaves, with no economic content.

## EWMA

$$\hat s_t = \lambda\,\hat s_{t-1} + (1-\lambda)\,v_t.$$

Unrolled, the day $k$ days ago has weight $(1-\lambda)\lambda^k$, and the weights sum to 1 (geometric series), so the estimate is a true average. With $\lambda = 0.94$, the RiskMetrics convention for daily data: today weighs 6.0%, yesterday 5.6%; the last 22 days carry 74% of the weight and the last 60 days 98%; the half life is $\ln 0.5/\ln 0.94 \approx 11$ days; the mean age of an observation is $\lambda/(1-\lambda) \approx 16$ days, which is the mean age of a simple average on about 32 days, without the jumps.

The recursion needs a start value (the first variance). Its influence decays like $\lambda^t$, so the first 60 rows (about 2% of the influence left) are set to NaN and never scored. `pandas.Series.ewm(alpha=1-lam, adjust=False)` is exactly this recursion; a test checks it against the explicit loop.

**EWMA is GARCH(1,1) with $\omega = 0$, $\alpha = 1-\lambda$, $\beta = \lambda$**: persistence $\alpha+\beta = 1$, so no long run level and no return to a mean. See [garch.md](garch.md).

## Common limit: flat forecast

Neither model returns to a long run level: after a spike, a flat forecast at 22 days overshoots. GARCH and HAR add this.

## Parameters

$N = 22$, $N = 252$ and $\lambda = 0.94$ are **conventions fixed beforehand and not optimized**. Nothing is fitted on data, so scoring on the whole sample leaks nothing. Another $\lambda$ may do better; it was not tested.

## An input question: two EWMA

The main EWMA (`ewma94`) is fed with the Parkinson plus overnight measure. A second one, `ewma94_r2`, is fed with squared returns (the classical version). Comparing them isolates the value of the information (High, Low, Open), and comparing `ewma94_r2` with GARCH isolates the value of the model. This control is used in [garch.md](garch.md).

## Results (notebook 04: 9 assets, from 2006, main target)

Mean over the 9 assets of the loss of the model divided by the loss of `ewma94`; below 1 is better.

| Horizon | 22 day average, QLIKE | 252 day average, QLIKE | 252 day average, QLIKE in crises |
|---|---|---|---|
| 1 | 1.06 | 1.38 | 4.07 |
| 5 | 1.10 | 1.53 | 4.22 |
| 22 | 1.11 | 1.32 | 2.39 |

- **EWMA is the best of the three** on both losses and at every horizon over the whole sample. It has the lowest QLIKE for every asset at horizons 1 and 5, and for 8 assets out of 9 at horizon 22.
- **The long window fails in crises**: it needs months to notice a change of regime.
- At horizon 22 the 252 day average has a lower MSE than the 22 day one: over a month the target is smoother and a stable level hurts less.
- **The ranking is the same with the robustness target** (squared returns), but gaps are smaller (6.3% for the 22 day average at horizon 1 against 1.6%): the noise of the squared return adds an error common to all models, which hides differences. This is a concrete reason for the choice of the main target.

### PG and the flash crash

With the flash crash of 2010-05-06, PG looks like an exception: the 252 day average beats EWMA at horizon 22 (QLIKE ratio 0.83). **Without that single day the exception disappears** (1.20), and PG's QLIKE at horizon 22 is halved (0.56 to 0.28). One brief event flips the conclusion for one asset; the mechanism was not studied. PG is reported both ways, see [data-checks.md](data-checks.md).

Later notebooks score all models on the dates where GARCH exists (from 2008), so their numbers are not comparable with this table.
