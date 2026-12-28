# Notebooks

Run them in order: each one uses the code of `src/volforecast/` and the conclusions of the previous one. Install the package first (`pip install -e ".[dev]"`) and download the data (`python -m volforecast.data`), see the [project README](../README.md#reproduce).

| Notebook | Question | Documentation |
|---|---|---|
| [01_exploration](01_exploration.ipynb) | What do returns of SPY look like (distribution, autocorrelation, largest moves)? | [data](../docs/data.md) |
| [02_target](02_target.ipynb) | How should the unobserved daily variance be measured? (SPY) | [targets](../docs/targets.md) |
| [03_data_checks](03_data_checks.ipynb) | Are there wrong extreme prices in the 9 assets? | [data checks](../docs/data-checks.md) |
| [04_baselines](04_baselines.ipynb) | How good are historical volatility and EWMA? | [baselines](../docs/baselines.md) |
| [05_garch](05_garch.ipynb) | Does GARCH(1,1) beat the EWMA, and is it the model or the information? | [GARCH](../docs/garch.md) |
| [06_har](06_har.ipynb) | Does HAR beat both? | [HAR](../docs/har.md) |
| [07_significance](07_significance.ipynb) | Which differences are statistically significant? | [significance](../docs/significance.md) |
| [08_ridge](08_ridge.ipynb) | Does a penalized regression with 34 inputs beat HAR? | [ridge](../docs/ridge.md) |
| [09_boosting](09_boosting.ipynb) | Does gradient boosting beat HAR, and where does the gain come from? | [boosting](../docs/boosting.md) |
| [10_summary_figures](10_summary_figures.ipynb) | The three summary figures used in the README | none |

Notes:

- Notebooks are committed **with their outputs**, so they can be read on GitHub without running anything.
- Notebooks 05 to 09 estimate GARCH and boosting on 9 assets. The estimations run in parallel and are cached in `data/processed/` (not committed): the first run of notebook 05 takes about a minute and that of notebook 09 about 10 minutes, later runs a few seconds.
- Figures and tables are produced inside the notebooks; nothing is written outside `data/processed/`.
