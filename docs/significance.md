# Diebold-Mariano test

[Documentation index](README.md) | [Project README](../README.md)

Is the difference between two models larger than what chance would produce?

Code: [`src/volforecast/significance.py`](../src/volforecast/significance.py). Notebook: [`07_significance.ipynb`](../notebooks/07_significance.ipynb). Tests: [`tests/test_significance.py`](../tests/test_significance.py).

## Why a test

A mean loss of 0.93 against 1.00 can come from the model or from the particular history that was observed. The test answers: if the two models were equally good in expectation, how often would a gap this large appear?

## The statistic

For two models A and B scored on the same dates, with $L_{A,t}$ and $L_{B,t}$ their losses (QLIKE or squared error), define the loss differential $d_t = L_{A,t} - L_{B,t}$. Under the null hypothesis of equal expected loss, $E[d_t]=0$. With $T$ dates,

$$DM = \frac{\bar d}{\sqrt{\widehat{LRV}/T}},\qquad \bar d = \frac1T\sum_t d_t.$$

A negative $DM$ means A has the lower loss. $DM$ is approximately standard normal under the null.

## Why a long run variance (Newey-West)

If the $d_t$ were independent, $\widehat{LRV}$ would be their ordinary variance. They are not: the forecast made at $t$ covers days $t+1,\dots,t+h$, and the one made at $t+1$ covers $t+2,\dots,t+h+1$. The two targets share $h-1$ days, so $d_t$ and $d_{t+k}$ are correlated for $k \le h-1$. Ignoring it makes the variance of $\bar d$ too small, the statistic too large and the test too eager to reject.

The long run variance adds the autocovariances $\gamma_k$ of $d$:

$$\widehat{LRV} = \gamma_0 + 2\sum_{k=1}^{h-1}\Bigl(1-\frac kh\Bigr)\gamma_k.$$

The weights $1-k/h$ (Bartlett) make the estimate nonnegative, which a simple truncated sum does not guarantee. At $h=1$ there is no overlap and the test reduces to the plain t statistic (tested).

**Small sample correction.** The Harvey, Leybourne and Newbold (1997) factor $\sqrt{(T+1-2h+h(h-1)/T)/T}$ multiplies the statistic, and the p value comes from a Student t distribution with $T-1$ degrees of freedom. It matters for $h=22$.

## What the tests check

- the long run variance by hand on a four point example;
- $h=1$ equals the textbook t statistic;
- a clearly better model is detected with the right sign;
- a simulation with overlapping errors and no true difference: the naive test (ignoring the overlap) rejects 37% of the time at the 5% level, the corrected one about 11%. **The correction helps a lot but does not fully restore 5%**: Bartlett weights underestimate the variance when the overlap is as strong as in that design. P values near 0.05 at $h=22$ should be read with this in mind.

## How it is used here

`dm_assets(built, model, reference, loss, sample, target)` runs the test for every asset and horizon on the same dates as the scoring harness ([evaluation.md](evaluation.md)) and adds a **Holm adjusted** p value: with 9 assets at each horizon, a few p values below 5% appear by chance, and Holm controls the probability of at least one false positive among the 9. Results are reported as counts of assets ("better for 7 out of 9") and not as isolated p values.

## Results

See [07_significance.ipynb](../notebooks/07_significance.ipynb). In short, on the main target and QLIKE:

- HAR beats EWMA significantly at horizon 1 for 7 assets out of 9 over the whole sample (4 after Holm) and 8 since 2010; at 5 days for 4 (5 since 2010); at 22 days for none over the whole sample (4 since 2010). It is never significantly worse.
- HAR beats GARCH significantly for 8 assets out of 9 at horizon 1 (after Holm too). At 22 days there is no winner: one asset favours HAR, two favour GARCH.
- GARCH against EWMA: significant for 2 assets at each horizon (SPY, AAPL) over the whole sample.
- With the MSE or with the squared return as target, almost nothing is significant: the HAR advantage depends on the proxy ([har.md](har.md)).

The tests for ridge, boosting and the linear controls are in [ridge.md](ridge.md) and [boosting.md](boosting.md). Boosting against HAR survives the Holm correction for 5 assets at horizon 1 and 2 at horizon 5.

## Limits

- **Assets are correlated.** The 9 tests are not independent; Holm is conservative for independent tests and still does not give a joint test. No pooled test across assets was done.
- **Power.** 18 years contain only about 200 non overlapping 22 day windows; a real but modest gain at 22 days may go undetected. A non significant result is not a proof of equality.
- **The test compares forecasts, not models.** It is conditional on the estimation scheme and the sample ([walk-forward.md](walk-forward.md)).
- **Choices after seeing results** (the sample "2010 onwards") are marked as exploratory in [decisions.md](decisions.md).
