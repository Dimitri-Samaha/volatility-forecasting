# Project plan

[Documentation index](README.md) | [Project README](../README.md)

The project is focused on one question, answered carefully: **which models forecast volatility best, how much of the gain is real, and where does it come from?** The goal is to show that the methods were understood and handled correctly, not to cover every model.

## Done

| Step | Page |
|---|---|
| Data pipeline and checks | [data.md](data.md), [data-checks.md](data-checks.md) |
| Volatility target (proxy, forward sum) | [targets.md](targets.md) |
| Evaluation protocol (MSE, QLIKE, samples) | [evaluation.md](evaluation.md) |
| Walk forward with embargo | [walk-forward.md](walk-forward.md) |
| Baselines: historical volatility, EWMA | [baselines.md](baselines.md) |
| GARCH(1,1), HAR | [garch.md](garch.md), [har.md](har.md) |
| Diebold-Mariano test | [significance.md](significance.md) |
| Ridge, gradient boosting, linear controls | [ridge.md](ridge.md), [boosting.md](boosting.md) |

## Finishing

| Step | What | Why it matters |
|---|---|---|
| 1. One control (done) | HAR fitted on the ratio target with the gamma loss (same form as the boosting), added to notebook 09 | It split the gain into form, extra inputs and trees: the trees are not the main part. |
| 2. Three figures (done) | A forecast against the target during a crisis, QLIKE ratios by model and horizon, number of assets with a significant gain | A reader should see the result without reading tables. Saved as images and used in the README. |
| 3. README final (done) | A conclusion, a short "what I learned" and "what I would do next", a check that the reproduce steps work from a clean copy | The README is the entry point of the repository. |
| 4. Cleanup (done) | Run the tests from a clean environment, remove unused code, check that no file contains personal data or keys | The repository must run on another machine. |
| 5. Publication | Make the repository public and add it to the CV | The owner's decision. |

## Deliberately left out (listed as future work in the README)

- **External information** (VIX, other assets): a new data source to document and check, for a question that goes beyond the main one.
- **Neural network**: the linear control showed that non linearity was not what was missing, so the expected gain is small and the number of choices to justify is large.
- **GJR or EGARCH, HAR in logarithms, rolling window, pooled test across assets**: variants of models already covered.
