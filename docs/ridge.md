# Ridge regression

The first machine learning model: a linear model with many inputs and a penalty on the size of the coefficients.

[Documentation index](README.md) | [Project README](../README.md)

Code: [`src/volforecast/ridge.py`](../src/volforecast/ridge.py). Notebook: [`08_ridge.ipynb`](../notebooks/08_ridge.ipynb). Tests: [`tests/test_ridge.py`](../tests/test_ridge.py). Calendar and embargo: [walk-forward.md](walk-forward.md).

## What machine learning means here

The model is chosen **from the data inside a family of functions**, with the goal of predicting well out of sample, instead of being fixed by theory with a few parameters estimated (HAR, GARCH). The main danger is overfitting, and the main tool against it is a hyperparameter chosen by validation on data that were not used to fit.

## The model

For each horizon $h$, the mean daily variance of the next $h$ days is regressed on a vector $x_t$ of inputs known at the close of day $t$:

$$\hat b_\lambda = \arg\min_b\ \tfrac1n\|y - Zb\|^2 + \lambda\|b\|^2 \quad\Longleftrightarrow\quad \hat b_\lambda = (Z^\top Z + n\lambda I)^{-1}Z^\top y,$$

with $Z$ and $y$ centred and scaled. For $\lambda>0$ the matrix $Z^\top Z+n\lambda I$ is positive definite, so the solution exists and is unique (a regression with collinear inputs would not be solvable by plain OLS). In the singular value decomposition $Z=UDV^\top$, each principal direction $i$ is multiplied by $d_i^2/(d_i^2+n\lambda)$: directions that carry little information are shrunk the most. The forecast of the variance summed over $h$ days is $h$ times the fitted value, as for HAR. `scikit-learn` is used only in the tests, to check the closed form.

### The inputs (34, all from the asset's own history)

| Group | Variables |
|---|---|
| Daily variances, one by one | $v_t, v_{t-1},\dots,v_{t-21}$ (22) |
| HAR means | 5 day and 22 day means (2): HAR is contained in the model |
| Parts of the variance | overnight gap squared and Parkinson range of day $t$, and their 5 day means (4) |
| Signed returns | last 5 log returns (5): a fall raises volatility more than a rise |
| Volume | log of volume over the median of the previous 60 days (1) |

External signals (VIX, other assets) are not included yet, so that the effect of the model can be separated from the effect of the information.

### Technical points

- **Scaling with the training rows only.** Means and standard deviations (of the inputs and of the target) come from the training window. Using the whole series would put the volatility level of the future into the scale. Tested.
- **The intercept is not penalized**: centring removes it from the problem. Penalizing it would pull forecasts toward 0 instead of toward the average level.
- **With scaling, $\lambda$ is a pure number**, independent of the units and of the number of rows (the objective is divided by $n$).
- **Floor** against negative forecasts, the same as for HAR (the smallest training target). It acted for less than 0.25% of the forecasts.

## Choosing $\lambda$ without looking at the future

$\lambda$ cannot be chosen on the training loss (it is lowest for $\lambda=0$), nor on the scored period. At each estimation date $T$ ([walk-forward.md](walk-forward.md)):

1. the allowed rows are $t\le T-h$ (embargo);
2. the last 252 allowed rows form a **validation block**; the rows used to fit stop $h+1$ rows before it (`validation_split`), so that no validation day is inside the target of a fitting row;
3. for each of 12 values of $\lambda$ (log scale from $10^{-4}$ to $10$) the model is fitted on the fitting rows and scored by **QLIKE** on the validation block;
4. the best $\lambda$ is kept and the model is **refitted on all the allowed rows**.

Limit: the validation block is a single year, so the chosen $\lambda$ may reflect one regime.

## Results (notebook 08)

Same sample as notebooks 05 to 07 (from 2008), 9 assets, main target. QLIKE ratios to `ewma94`, below 1 is better.

| | Horizon 1 | Horizon 5 | Horizon 22 |
|---|---|---|---|
| Ridge, whole sample | 1.02 | 0.99 | 0.93 |
| HAR, whole sample | 0.93 | 0.93 | 0.91 |
| Ridge, from 2010 | 0.94 | 0.91 | 0.85 |
| HAR, from 2010 | 0.92 | 0.91 | 0.83 |
| Ridge, crisis 2020 | 0.57 | 0.63 | 0.66 |
| HAR, crisis 2020 | 0.67 | 0.69 | 0.71 |

- **Ridge does not beat HAR on QLIKE.** Against HAR it is significantly worse for 4, 3 and 1 assets (horizons 1, 5, 22) over the whole sample ([significance.md](significance.md)).
- **On MSE it is better**: 0.95, 1.09, 0.95 against 0.97, 1.20, 1.01 for HAR, significantly better for 3, 1 and 2 assets and never significantly worse.
- **In 2020 it beats every earlier model** (boosting and the linear control later do better at 1 day), and it is better than HAR in 2008-09 at horizons 5 and 22, but not at horizon 1 (QLIKE 1.91 against 0.96).
- The chosen $\lambda$ is large (median about 1.2): for most assets the validation wants a very constrained model. At horizon 22 it sits at an edge of the grid in 42% of estimations (for AAPL and PG at the lowest value, almost no penalty). A wider grid on the upper side (exploratory, decided after seeing this) does not improve the results.
- With the squared return as target the QLIKE advantage of HAR disappears and ridge's MSE advantage remains.

A plausible explanation, **not proven**: a regression in levels fitted by least squares is dominated by the highest variance days, which helps MSE and crises but not the calm days where QLIKE is most sensitive; also, the penalty is chosen by QLIKE while the fit minimizes a squared error.

## Limits

- Linear: no interaction or non linearity (see [boosting.md](boosting.md)).
- A single validation block for $\lambda$; no repeated blocks.
- Fitted in levels of variance; a version in logarithms was not tested.
- Only the asset's own history is used.
- The inputs did not help ridge, but notebook 09 shows that similar inputs do help once the target is a ratio and the loss is of the QLIKE type ([boosting.md](boosting.md)).
