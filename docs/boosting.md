# Gradient boosting

A non linear model built from many small decision trees, and a control that shows where its gain comes from.

[Documentation index](README.md) | [Project README](../README.md)

Code: [`src/volforecast/boosting.py`](../src/volforecast/boosting.py). Notebook: [`09_boosting.ipynb`](../notebooks/09_boosting.ipynb). Tests: [`tests/test_boosting.py`](../tests/test_boosting.py). Previous model: [ridge.md](ridge.md). Calendar and embargo: [walk-forward.md](walk-forward.md).

## The idea

A **decision tree** asks yes/no questions about the inputs ("is yesterday's return below -1%?") and returns one number per answer. Alone it is a crude rule. **Gradient boosting** builds a sum of many small trees, each one fitted to the errors that the sum of the previous ones still makes:

$$F_m = F_{m-1} + \nu\,h_m,\qquad h_m \approx -\frac{\partial L(y, F)}{\partial F}\Big|_{F=F_{m-1}},$$

where $\nu$ is a small learning rate. It is a gradient descent in the space of functions. The non linearity comes from the thresholds (a tree reacts only beyond a cut) and from nested questions (an effect that exists only when two conditions hold together: an interaction). A sum of many thresholds draws smooth curves. The risk is overfitting, which is limited by shallow trees, a small step, a minimum size of the leaves and a number of trees chosen on validation data.

## Design

| Element | Choice | Why |
|---|---|---|
| Library | `HistGradientBoostingRegressor` (scikit-learn) | already a dependency, fast, has the gamma loss |
| Target | ratio $y_t/m_t$, with $m_t$ the mean of the last 22 daily variances | trees cannot predict above what they saw in training; a ratio stays in the same range in calm and turbulent periods |
| Forecast | $h\cdot m_t\cdot$ predicted ratio | back to the variance summed over $h$ days |
| Loss | gamma deviance, log link | equals twice the QLIKE (tested): the model is fitted on the loss it is judged on; forecasts are positive without a floor |
| Inputs | the 35 inputs of [ridge](ridge.md) without unit (variances over $m_t$, returns over $\sqrt{m_t}$) and $\ln m_t$ | a tree cannot extrapolate a level never seen |
| Fixed beforehand | learning rate 0.05, at least 100 rows per leaf, L2 regularization 1 | |
| Chosen by validation | depth in {2, 3}, number of trees up to 300 | QLIKE on the last 252 allowed rows, with an embargo ([ridge.md](ridge.md#choosing-lambda-without-looking-at-the-future)) |
| Walk forward | as HAR: 756 rows, refit every 22 rows, embargo of $h$ rows | |

The gamma loss and QLIKE: for a gamma distribution with mean $\mu$, the deviance is $2[(y-\mu)/\mu - \ln(y/\mu)] = 2[y/\mu - \ln(y/\mu) - 1]$, which is twice the QLIKE of [evaluation.md](evaluation.md).

Computation: about 12,000 fits of up to 300 trees. The estimations are independent, so the 27 (asset, horizon) pairs run in parallel with one thread each (about 9 minutes) and are cached in `data/processed/` (not committed).

## The linear control

The first results were good, but three things differed from ridge at once: the model (trees), the target (ratio) and the loss (QLIKE). To say where the gain comes from, a **linear control** was added, `gamma_glm_walk_forward`: the same inputs, the same ratio target, the same gamma loss, the same walk forward and validation, but the log of the predicted ratio is a linear function of the scaled inputs (a gamma regression with a ridge type penalty). **It was added after seeing the boosting results**, so it is exploratory ([decisions.md](decisions.md)).

## Results (notebook 09)

Same sample as notebooks 05 to 08, 9 assets, main target. QLIKE ratios to `ewma94`, below 1 is better.

| QLIKE, whole sample | Horizon 1 | Horizon 5 | Horizon 22 |
|---|---|---|---|
| HAR | 0.93 | 0.93 | 0.91 |
| Ridge | 1.02 | 0.99 | 0.93 |
| Linear control (ratio, gamma loss) | 0.87 | 0.86 | 0.87 |
| Boosting | 0.86 | 0.87 | 0.90 |

- **Boosting beats HAR at 1 and 5 days**: significantly for 6 and 3 assets out of 9 over the whole sample, 5 and 2 since 2010, never significantly worse ([significance.md](significance.md)). Robust to the squared return target (QLIKE 0.97, 0.93, 0.95, where HAR is at 0.99, 1.00, 1.02).
- **It is the only model that holds up in 2008-09 at short horizons** (0.76 and 0.83 at 1 and 5 days, against 0.96 and 1.49 for HAR). At 22 days every model fails.
- **At 22 days there is no gain** over HAR (0.90 against 0.91 whole sample; HAR is better since 2010).
- **The gain does not come from the non linearity.** The linear control gets 0.87, 0.86, 0.87 and is even better than boosting at 22 days. Boosting is significantly better than it for only 1 asset at horizon 1 and none at 5 and 22. What HAR and ridge lacked was **a target and a loss suited to a variance**, not flexibility.
- **QLIKE and MSE disagree.** The MSE of boosting at 22 days is 1.34 times the EWMA's, and that of the linear control is 1.1 to 1.6: models fitted on a QLIKE type loss overshoot on days of extreme variance.

## Limits

- The two ingredients of the gain (ratio target and gamma loss) are not separated from each other.
- HAR itself was not fitted in the ratio form with the gamma loss; a HAR with only its three variables in this form is the fairest comparison and was not done.
- Hyperparameters other than the depth and the number of trees were fixed in advance and not tuned.
- Only the asset's own history is used; the 9 assets are correlated.
