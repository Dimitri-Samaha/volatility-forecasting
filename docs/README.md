# Documentation index

One page per step, choice and technicality. The pages follow the order of the work, so reading them top to bottom tells the story of the project. Each page starts with links to its code, its notebook and its tests.

[Project README](../README.md)

## Reading paths

- **In 10 minutes**: the [project README](../README.md), then [decisions](decisions.md).
- **To judge the methodology**: [targets](targets.md), [evaluation](evaluation.md), [walk forward](walk-forward.md), [significance](significance.md).
- **To judge the models**: [baselines](baselines.md), [GARCH](garch.md), [HAR](har.md), [ridge](ridge.md), [boosting](boosting.md).
- **To check the data**: [data](data.md), [data checks](data-checks.md).

## The pages

| Stage | Page | Question it answers | Notebook |
|---|---|---|---|
| 1. Data | [data.md](data.md) | What data, from where, how is it checked, what are its limits? | [01](../notebooks/01_exploration.ipynb) |
| 2. Target | [targets.md](targets.md) | What exactly do the models predict, given that daily variance is not observed? | [02](../notebooks/02_target.ipynb) |
| 2. Target | [data-checks.md](data-checks.md) | Can a wrong High or Low distort the target? What was decided? | [03](../notebooks/03_data_checks.ipynb) |
| 3. Scoring | [evaluation.md](evaluation.md) | How are models scored (MSE, QLIKE, samples, reference)? | 04 to 06 |
| 4. Validation | [walk-forward.md](walk-forward.md) | How are models estimated without using the future? | 05, 06 |
| 5. Models | [baselines.md](baselines.md) | Historical volatility and EWMA: the floor to beat | [04](../notebooks/04_baselines.ipynb) |
| 5. Models | [garch.md](garch.md) | What do a fitted model and a return to the mean add? | [05](../notebooks/05_garch.ipynb) |
| 5. Models | [har.md](har.md) | What does a regression on three horizons add? | [06](../notebooks/06_har.ipynb) |
| 5. Models | [ridge.md](ridge.md) | Do more inputs and a penalty beat HAR? | [08](../notebooks/08_ridge.ipynb) |
| 5. Models | [boosting.md](boosting.md) | Do trees add something, and where does the gain come from? | [09](../notebooks/09_boosting.ipynb) |
| 6. Inference | [significance.md](significance.md) | Are the differences between models real? | [07](../notebooks/07_significance.ipynb) |
| Summary | [project README](../README.md) | The results in three figures | [10](../notebooks/10_summary_figures.ipynb) |
| Across | [decisions.md](decisions.md) | Every choice, and was it made before or after seeing results? | all |
| Across | [PLAN.md](PLAN.md) | Scope and progress | none |

## Conventions used in all pages

- **Variance proxy** $v_t$: the daily variance measure (main: Parkinson plus overnight; robustness: squared return).
- **Target** $y_t^{(h)}$: the sum of $v$ over the next $h$ days. **Forecast** $f_t$: the prediction of that sum, made at the close of day $t$.
- **Ratios** are always a loss divided by the loss of `ewma94`; below 1 is better.
- Sample names: `all`, `2010 onwards`, `crisis 2008-09`, `crisis 2020` ([evaluation.md](evaluation.md)).
