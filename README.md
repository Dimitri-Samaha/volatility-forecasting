# Volatility forecasting

Walk-forward forecasting of daily volatility: classical baselines (historical volatility, EWMA, GARCH(1,1), HAR) against machine learning models (ridge regression, gradient boosting), compared with QLIKE and MSE and a Diebold-Mariano test.

**Status: complete for its scope.** Data pipeline, volatility targets, evaluation harness, baselines, GARCH(1,1), HAR, ridge regression, gradient boosting, linear controls and the Diebold-Mariano test. Details of every step live in [docs/](docs/); this page gives the summary and the links.

## Key findings so far

Everything below is on 9 US assets, main target, out of sample, ratios of the QLIKE loss to an EWMA baseline.

1. **The proxy matters.** Variance is not observed. Using the daily range and the overnight gap instead of the squared return gives a much less noisy target, and changes which differences between models can be seen ([targets](docs/targets.md)).
2. **EWMA is a hard baseline.** It beats historical averages of 22 and 252 days, and a GARCH(1,1) fed only with returns does not clearly beat it at short horizons ([baselines](docs/baselines.md), [GARCH](docs/garch.md)).
3. **HAR is the best classical model** at 1 day (7% better QLIKE, significant for 7 assets out of 9), but at 22 days no model is a significant winner, and the HAR advantage disappears when the target is the squared return ([HAR](docs/har.md), [significance](docs/significance.md)).
4. **Ridge regression with 34 inputs does not beat HAR on QLIKE.** It is better on MSE and in the 2020 crisis, and significantly worse than HAR for several assets at short horizons ([ridge](docs/ridge.md)).
5. **Gradient boosting has the best QLIKE at 1 and 5 days** (7% below HAR, significantly better for 6 and 3 assets out of 9, never worse) and is the best model in 2008-09 at 1 and 5 days. But two **linear controls** show that the trees are not the main source of the gain: a linear model with the same inputs and the same QLIKE type loss does as well, and HAR rewritten in that form already gets a small part of it. The gain comes from the form of the model and its extra inputs, not from non linearity ([boosting](docs/boosting.md)).
6. **At 22 days no gain over HAR is demonstrated**, and in the 2008 crisis every fitted model does worse than the simple EWMA at that horizon.

## Repository layout

```
src/volforecast/   code: data, targets, baselines, garch, har, ridge, boosting, walkforward, evaluation, significance
tests/             unit tests (hand computed cases, no leakage checks)
notebooks/         ten notebooks with outputs, one per step (see notebooks/README.md)
docs/              one page per step and decision (see docs/README.md)
data/              raw and processed data, not committed
```

## Problem

Forecast the volatility of a stock over the next 1, 5 and 22 trading days from its own past prices, and measure honestly which model does best. Everything is evaluated out of sample with a walk forward procedure (no use of the future), with two losses (MSE and QLIKE). Out of scope: trading strategies, PnL, intraday data.

## Data

| | |
|---|---|
| Source | Yahoo Finance, through the `yfinance` library (free, unofficial) |
| Universe | SPY (S&P 500 ETF), AAPL, MSFT, JPM, XOM, JNJ, PG, CAT, NEE |
| Frequency | Daily open, high, low, close, volume |
| Period | 2005-01-03 to 2026-12-16 (5,524 trading days per asset) |
| Prices | Adjusted for splits and dividends (`auto_adjust=True`) |
| **Downloaded on** | **2026-12-17** |

Each asset is stored as one CSV file in `data/raw/` (not committed, see "Reproduce"). Every table is checked before it is saved: no missing or non positive prices, High and Low consistent with Open and Close, sorted and unique dates, no calendar hole longer than 7 days, and a plausible number of trading days per year. A table that fails a check is not saved.

## Method

- **Target**: variance of the next $h$ days, measured with a proxy built from daily Open, High, Low, Close (Parkinson range plus overnight gap; squared return as robustness check). See [targets](docs/targets.md).
- **Models**: historical volatility (22 and 252 days), EWMA ($\lambda=0.94$), GARCH(1,1), HAR, ridge regression, gradient boosting (with two linear controls).
- **Validation**: walk forward, expanding window, re-estimation every 22 days, an embargo for models trained on a forward target. See [walk forward](docs/walk-forward.md).
- **Losses**: MSE and QLIKE, reported as ratios to the EWMA. See [evaluation](docs/evaluation.md).
- **Significance**: Diebold-Mariano test with Newey-West variance for overlapping targets. See [significance](docs/significance.md).

## Results

Mean over the 9 assets of the QLIKE ratio to EWMA(0.94), main target, 2008 to 2026 (below 1 is better). Significance per asset (Diebold-Mariano) is in [docs/significance.md](docs/significance.md): HAR is significantly better than EWMA at 1 day for 7 assets out of 9; at 22 days the counts are small (0 for HAR, 2 for boosting).

| Model | h = 1 | h = 5 | h = 22 |
|---|---|---|---|
| GARCH(1,1) | 1.01 | 1.02 | 0.93 |
| HAR | 0.93 | 0.93 | 0.91 |
| Ridge | 1.02 | 0.99 | 0.93 |
| HAR in the ratio form (3 inputs) | 0.92 | 0.91 | 0.87 |
| Linear, 34 inputs, same form | 0.87 | 0.86 | 0.87 |
| Gradient boosting | 0.86 | 0.87 | 0.90 |
| GARCH(1,1), from 2010 | 0.98 | 0.96 | 0.84 |
| HAR, from 2010 | 0.92 | 0.91 | 0.83 |
| Ridge, from 2010 | 0.94 | 0.91 | 0.85 |
| Gradient boosting, from 2010 | 0.86 | 0.86 | 0.86 |

![QLIKE of each model relative to the EWMA](docs/figures/qlike_by_model.png)

![Number of assets with a significant gain over HAR](docs/figures/significant_gains_vs_har.png)

What these numbers do not say: with squared returns as target HAR's advantage disappears; GARCH and ridge (and HAR beyond 1 day) do much worse than EWMA in the 2008 crisis; PG changes conclusions because of one day (the 2010 flash crash). Read [HAR](docs/har.md) and [GARCH](docs/garch.md) before quoting any figure.

## Conclusion

- **The EWMA is a hard baseline.** Historical averages and a GARCH(1,1) fed with returns do not beat it clearly.
- **A model with a good form and a good loss beats it.** HAR gains about 7% of QLIKE at 1 and 5 days. Writing HAR as a ratio to the recent level and fitting it with a QLIKE type loss (the gamma deviance) gains a few percent more on average (significant for only 1 asset in 9 at each horizon). Adding extra inputs in that form gains another 5% at 1 and 5 days (significant for most assets). Trees add nothing that can be shown.
- **At one month (22 days) no gain over HAR is demonstrated.** In the 2008 crisis every fitted model does worse than the EWMA at that horizon; a likely reason, not proven, is that it was estimated on three calm years.
- **The loss changes the verdict.** Models fitted on a QLIKE type loss are good on QLIKE and can be poor on the MSE (the linear control at 5 and 22 days, boosting at 22); ridge, fitted by least squares, is the reverse.
- **Statistical caution matters.** With 9 correlated assets, 3 horizons and overlapping targets, most differences of a few percent are not significant; the Diebold-Mariano counts are the safer reading than mean ratios.

## What I learned

- A volatility forecast is judged against a **proxy**, and the choice of the proxy and of the loss decides which differences can be seen at all.
- **Walk forward with an embargo** is not optional for models trained on a forward target, and a leakage test (change the future, check that the past forecasts do not move) is cheap and catches real mistakes.
- A good result needs **controls**: the linear models showed that the trees were not the source of the gain, which the first table alone would have hidden.
- Decisions made after seeing results (a second sample, a control model) are listed as such in [docs/decisions.md](docs/decisions.md), so that the reader can weigh them.

## What I would do next

Not done here, to keep the project focused: information from outside the asset (the VIX, other assets), asymmetric GARCH models (GJR, EGARCH), HAR in logarithms, a rolling estimation window, a test pooled across assets, and a neural network (the controls suggest a small expected gain).

## Documentation

Every step, choice and technicality has its own page; [docs/README.md](docs/README.md) gives the reading order and [notebooks/README.md](notebooks/README.md) the notebooks.

| Page | Content |
|---|---|
| [docs/data.md](docs/data.md) | Source, universe, download, validation checks |
| [docs/targets.md](docs/targets.md) | Variance proxies, forward target, annualization |
| [docs/data-checks.md](docs/data-checks.md) | Extreme High and Low prices, the PG correction and the flash crash |
| [docs/evaluation.md](docs/evaluation.md) | MSE, QLIKE, scoring samples, reference model |
| [docs/baselines.md](docs/baselines.md) | Historical volatility and EWMA |
| [docs/garch.md](docs/garch.md) | GARCH(1,1), estimation, information control, results |
| [docs/har.md](docs/har.md) | HAR, embargo, floor, results and caveats |
| [docs/ridge.md](docs/ridge.md) | Ridge regression, choice of the penalty, results |
| [docs/boosting.md](docs/boosting.md) | Gradient boosting, the linear control, results |
| [docs/significance.md](docs/significance.md) | Diebold-Mariano test with Newey-West variance, Holm correction, results |
| [docs/walk-forward.md](docs/walk-forward.md) | The estimation calendar and the embargo |
| [docs/decisions.md](docs/decisions.md) | Every decision and whether it was made before or after seeing results |
| [docs/PLAN.md](docs/PLAN.md) | Scope and plan |

Notebooks (run in order): [01 exploration](notebooks/01_exploration.ipynb), [02 target](notebooks/02_target.ipynb), [03 data checks](notebooks/03_data_checks.ipynb), [04 baselines](notebooks/04_baselines.ipynb), [05 GARCH](notebooks/05_garch.ipynb), [06 HAR](notebooks/06_har.ipynb), [07 significance](notebooks/07_significance.ipynb), [08 ridge](notebooks/08_ridge.ipynb), [09 boosting](notebooks/09_boosting.ipynb), [10 summary figures](notebooks/10_summary_figures.ipynb).

Code in [src/volforecast/](src/volforecast/): `data.py`, `targets.py`, `baselines.py`, `evaluation.py`, `garch.py`, `har.py`, `walkforward.py`, `significance.py`, `ridge.py`, `boosting.py`. Tests in [tests/](tests/).

## Limitations

Summary here, full discussion in [data](docs/data.md) and [data checks](docs/data-checks.md). The statistical limits of the comparison are in [decisions](docs/decisions.md).

### The data is a snapshot, and re-downloading gives slightly different numbers

Adjusted prices are not fixed values. Every time one of these companies pays a dividend, Yahoo recomputes the adjustment factor and **rewrites the whole price history before that date**. The most recent price is the real one, and older prices are scaled so that the series has no artificial jump on the day a dividend is paid. This is what we want for returns, but it means that the same date gets a slightly different price from one download to the next.

A concrete example from this project: the SPY close of 2005-01-03 was `80.973534` in the first download (2026-12-06) and `80.973526` in the second (2026-12-17). Nothing happened in 2005. A dividend was paid in between, and the whole history was rescaled by about one part in ten million.

Consequences:

- **Returns and volatility are essentially unaffected.** A rescaling of the whole past multiplies all prices by the same factor, and a return is a ratio of two prices. The differences appear far beyond the precision that matters here.
- **Exact reproducibility is not guaranteed.** Running the pipeline again will not give bit for bit identical files, so the third decimal of a result could in principle move.
- **We do not hide it.** The date of download is recorded in the table above, all results are reported for that snapshot, and the date must be updated whenever the data is downloaded again.

A paid data provider with versioned history would remove this limitation. It is out of scope for a project built on free data.

### Only daily prices, so the volatility target is a proxy

The variance of a day is never observed, only prices are. The target is a proxy built from daily Open, High, Low and Close (no intraday data, which would give a much more precise measure). The **main target** is the Parkinson range estimator plus the squared overnight gap, which measures the whole close to close day with less noise than the squared return. The **robustness target** is the squared return, which uses closing prices only. The main comparisons are repeated on both. The reasons are in `notebooks/02_target.ipynb`.

### Extreme High and Low prices

The Parkinson part squares the range of the day, so one wrong extreme price would distort the target. All days where the High or the Low lies 8% or more beyond the Open and Close were checked against news and volume (`notebooks/03_data_checks.ipynb`): 24 asset days on 15 dates.

- 23 fall on dates with a documented or plausible market event and a high volume. They are kept: they are what a volatility model has to face.
- **One is treated as a wrong print and corrected**: PG on 2008-11-25 (no event found, normal volume, flat market). Its High and Low are replaced by the top and bottom of the day's body, on a copy of the data. This is a judgement on the balance of the evidence, not a proof.
- **PG remains fragile.** The flash crash of 2010-05-06 (PG fell about 37% in minutes) is a real event but a very brief one, and it weighs 8.6% of PG's total variance in the main target. It is kept. Its effect is measured by removing that day for the baselines, and by removing PG from the averages for the models ([boosting](docs/boosting.md)).

### SPY is an ETF, not the S&P 500 index

In late 2008 some SPY daily returns differ from the index by up to about 3 points (for example 2008-10-13: +14.5% for SPY against +11.6% for the index). The cause is not established. The target studied for SPY is the volatility of the ETF.

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m volforecast.data      # downloads the prices into data/raw (not committed)
pytest                          # all tests
```

Then run the notebooks 01 to 10 in order. Prices come from Yahoo Finance and are rewritten over time (see above), so a new download will not reproduce the numbers bit for bit. GARCH and boosting estimations are cached in `data/processed/` (not committed); on a multi core machine the first run of notebook 05 takes about a minute and that of notebook 09 about 10 minutes.

## License

MIT, see [LICENSE](LICENSE).
