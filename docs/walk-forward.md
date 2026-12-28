# Walk forward validation

[Documentation index](README.md) | [Project README](../README.md)

How every model is estimated and scored without ever using the future.

Code: [`src/volforecast/walkforward.py`](../src/volforecast/walkforward.py) (calendar), used by [`garch.py`](../src/volforecast/garch.py), [`har.py`](../src/volforecast/har.py), [`ridge.py`](../src/volforecast/ridge.py) and [`boosting.py`](../src/volforecast/boosting.py). Tests: [`tests/test_har.py`](../tests/test_har.py), [`tests/test_garch.py`](../tests/test_garch.py).

## Why not a random split

A random train/test split (or ordinary cross validation) puts days of 2020 in the training set and days of 2019 in the test set. The model then learns from the future of the days it is scored on, and volatility is so persistent that neighbouring days are nearly copies of each other. Scores come out too good and mean nothing. A forecast is only honest if, at date $T$, the model has seen nothing dated after $T$.

## The procedure

Rows are numbered $0, 1, \dots, n-1$ (trading days). The settings are `first_train = 756` (3 years) and `refit_every = 22` (about a month), fixed beforehand.

1. At the end of row $T_0 = 755$, 756 rows are known. Estimate the model on them.
2. For each row $T_0, T_0+1, \dots, T_0+21$, produce a forecast with the **parameters of step 1** but with **the data updated every day** (the variance level, the features $d, w, m$ are recomputed with the newest observation).
3. At $T_1 = T_0 + 22$, estimate again on all rows up to $T_1$ (**expanding window**: the start never moves, the sample grows). Forecast the next 22 rows. And so on until the end.

```
row:        0 ........ 755 | 756 ... 777 | 778 ... 799 | ...
estimation:           T0   |      T1     |      T2     |
forecasts:        rows T0 .. T0+21 use params(T0); rows T1 .. T1+21 use params(T1); ...
```

`refit_schedule(n, first_train, refit_every)` returns the list of (estimation row, end row). Example from the tests: `n=10, first_train=4, refit_every=3` gives `[(3, 6), (6, 9)]`: estimate at the end of row 3, forecast rows 3 to 5; estimate at the end of row 6, forecast rows 6 to 8. The last row is never an estimation row (it has no target anyway). Because forecast row $t$ is made with information up to the end of day $t$, it is a forecast of days $t+1, \dots, t+h$.

### Two things that move at different speeds

- **Parameters** (GARCH $\omega,\alpha,\beta$; HAR coefficients) change only every 22 days. Estimating every day would cost 22 times more for a change that is tiny between two consecutive days.
- **Data** enters every day. A forecast on day $t$ uses the return or variance of day $t$.

## The embargo (HAR, ridge, boosting)

Training a HAR needs a **target**: the realized variance of the next $h$ days. The target of row $t$ is $y_t^{(h)} = \sum_{j=1}^{h} v_{t+j}$.

At estimation date $T$, only the rows whose target is completely known may be trained on: $t + h \le T$, that is $t \le T-h$. Rows $T-h+1, \dots, T$ have a target that reaches into the future, after $T$. Using them would put days $T+1, \dots$ into the estimation. This gap of $h$ rows is the **embargo** (`last_trainable_row(pos, h) = pos - h`).

Example for $h = 5$ and $T = 100$: the last training row is 95, whose target is $v_{96} + \dots + v_{100}$, all known. Row 96 would need $v_{101}$, which is not known at $T$.

Consequences, both tested: the training set is $h$ rows shorter (21 rows fewer at $h=22$ than at $h=1$, 4 fewer at $h=5$), and changing all data after $T$ leaves the estimation unchanged.

**GARCH has no embargo** because it is estimated on returns only, with no target at all: the likelihood of day $t$ uses the return of day $t$ and the variance recursion on the past.

The forecast itself uses the features of row $T$ (known at $T$); the embargo concerns only the training rows.

## What the tests check

- the calendar by hand (small example above);
- **no leakage**: modify every value dated after $T$ and verify that estimations and forecasts up to $T$ do not change;
- the number of training rows with the embargo;
- the HAR regression equals an independent OLS computed on the allowed rows;
- GARCH forecasts after the refactoring onto `refit_schedule` are identical to the ones before (np.allclose on SPY).

## Choices

| Choice | Value | Fixed |
|---|---|---|
| Window | expanding | before the results |
| First estimation | 756 rows | before the results |
| Re-estimation | every 22 rows | before the results |
| Embargo | $h$ rows | by construction (not a choice) |

An expanding window uses all history and gives stable estimates; a rolling window adapts better to regime changes but uses less data. A rolling window was not tested.

## What it does not solve

- **Hyperparameters.** For ridge and boosting, the penalty or the depth must be chosen without looking at the test period. It is done by an inner validation inside the training window, see [ridge.md](ridge.md) and [boosting.md](boosting.md).
- **Overlapping targets.** For $h > 1$ the targets of consecutive days share $h-1$ days, so forecast errors are autocorrelated. Standard errors of a loss difference must then use a Newey-West variance in the Diebold-Mariano test, see [significance.md](significance.md).
- **Look-ahead in choices.** Walk forward protects the parameters, not the decisions of the analyst. Items decided after seeing results are listed in [decisions.md](decisions.md).
- **Start of the sample.** The first 756 rows have no forecast, so scores start in 2008, and the 2008 crisis is scored with a model estimated on three calm years.
