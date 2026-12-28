# Decision log

[Documentation index](README.md) | [Project README](../README.md)

Every choice made in the project, what was considered, and **whether it was fixed before or after seeing results**. A choice made after looking at results is less trustworthy (it can fit the sample), so these are marked and reported as exploratory.

| Decision | Alternatives | Choice | Fixed | Details |
|---|---|---|---|---|
| Universe | one asset; many stocks | SPY + 8 large caps from 8 sectors | before | [data.md](data.md) |
| Period | shorter | 2005 to today (includes 2008 and 2020) | before | [data.md](data.md) |
| Horizons | 1 day only | 1, 5, 22 days | before | [targets.md](targets.md) |
| Variance proxy (main) | squared return, Garman-Klass | Parkinson plus overnight gap | before (after a study of the proxies on SPY) | [targets.md](targets.md) |
| Robustness proxy | none | squared return | before | [targets.md](targets.md) |
| Extreme High and Low | keep all; drop all | keep 23 of 24, correct PG 2008-11-25 | after a check of the 24 flagged days (threshold 8% beyond the body, chosen before) | [data-checks.md](data-checks.md) |
| PG flash crash 2010-05-06 | drop | keep, report PG with and without | after seeing it flips a conclusion | [data-checks.md](data-checks.md) |
| Losses | MAE, other | MSE and QLIKE | before | [evaluation.md](evaluation.md) |
| Reference model | none | EWMA(0.94) | before | [evaluation.md](evaluation.md) |
| Baseline parameters | optimized | 22 and 252 days, $\lambda=0.94$ (conventions, not tuned) | before | [baselines.md](baselines.md) |
| Control for information | none | EWMA fed with squared returns | after the first GARCH question (why compare on a different input) | [garch.md](garch.md) |
| GARCH specification | GJR, EGARCH, Student-t | (1,1), zero mean, Gaussian QMLE | before | [garch.md](garch.md) |
| Walk forward | rolling window, random split | expanding, 756 first rows, refit every 22 | before | [walk-forward.md](walk-forward.md) |
| GARCH starting points | one start | three starts, best likelihood | **after** an anomaly in the first results (CAT) | [garch.md](garch.md) |
| Model of HAR | log variance, other lags | levels, lags 1, 5, 22 | before | [har.md](har.md) |
| HAR floor | none | smallest training mean variance, never triggered | before | [har.md](har.md) |
| Ridge inputs | add external signals at once; fewer inputs | 34 inputs from the asset's own history | before | [ridge.md](ridge.md) |
| Ridge penalty | fixed lambda; cross validation on shuffled folds | lambda chosen by QLIKE on the last 252 allowed rows, with embargo, grid of 12 values | before | [ridge.md](ridge.md) |
| Wider lambda grid (16 values up to 1000) | | added as a sensitivity check | **after** seeing the grid edge chosen often, exploratory | [ridge.md](ridge.md) |
| Boosting target and loss | level target, squared error | ratio $y/m$, gamma loss (= QLIKE) | before | [boosting.md](boosting.md) |
| Boosting hyperparameters | tune all | rate 0.05, leaf 100, L2 1 fixed; depth {2, 3} and trees by validation | before | [boosting.md](boosting.md) |
| Two linear controls (34 inputs, and HAR's 3 inputs, with the ratio target and the gamma loss) | none | added | **after** seeing the boosting results, exploratory | [boosting.md](boosting.md) |
| Significance test | none; bootstrap | Diebold-Mariano, Bartlett lags h-1, HLN correction, Holm over 9 assets | before | [significance.md](significance.md) |
| Standard scoring samples: whole, outside crises, crises | | | before | [evaluation.md](evaluation.md) |
| Samples "from 2010", "crisis 2008-09", "crisis 2020" | | added | **after** seeing the first GARCH results, so exploratory | [evaluation.md](evaluation.md) |

## Known weaknesses of the procedure

- The universe is 9 assets, all large and liquid US stocks: results may not extend to small caps or other markets.
- The Diebold-Mariano test is run per asset on correlated assets, and its overlap correction is imperfect at 22 days ([significance.md](significance.md)).
- The main target and HAR share the same proxy, which may favour HAR ([har.md](har.md)).
- The ratio target and the gamma loss were introduced together, so their separate contributions are not known ([boosting.md](boosting.md)).
- Several comparisons are made (3 horizons, 9 assets, several samples). Without a correction for multiple testing, a few "wins" are expected by chance.
