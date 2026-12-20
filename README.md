# Volatility forecasting

Walk-forward forecasting of daily volatility: classical baselines (historical volatility, EWMA, GARCH(1,1), HAR) against machine learning models (ridge regression, gradient boosting), compared with QLIKE and MSE and a Diebold-Mariano test.

**Status: work in progress.** The data pipeline, the volatility targets, the evaluation harness, the baselines (historical volatility, EWMA) and a walk forward GARCH(1,1) are done. The sections marked "to be written" are filled in as the project advances.

## Problem

To be written.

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

To be written.

## Results

To be written.

## Limitations

### The data is a snapshot, and re-downloading gives slightly different numbers

Adjusted prices are not fixed values. Every time one of these companies pays a dividend, Yahoo recomputes the adjustment factor and **rewrites the whole price history before that date**. The most recent price is the real one, and older prices are scaled so that the series has no artificial jump on the day a dividend is paid. This is what we want for returns, but it means that the same date gets a slightly different price from one download to the next.

A concrete example from this project: the SPY close of 2005-01-03 was `80.973534` in the first download (2026-12-06) and `80.973526` in the second (2026-12-17). Nothing happened in 2005. A dividend was paid in between, and the whole history was rescaled by about one part in ten million.

Consequences:

- **Returns and volatility are essentially unaffected.** A rescaling of the whole past multiplies all prices by the same factor, and a return is a ratio of two prices. The differences appear far beyond the precision that matters here.
- **Exact reproducibility is not guaranteed.** Running the pipeline again will not give bit for bit identical files, so the third decimal of a result could in principle move.
- **We do not hide it.** The date of download is recorded in the table above, all results are reported for that snapshot, and the date must be updated whenever the data is downloaded again.

A paid data provider with versioned history would remove this limitation. It is out of scope for a project built on free data.

### Only daily prices, so the volatility target is a proxy

The variance of a day is never observed, only prices are. The target is a proxy built from daily Open, High, Low and Close (no intraday data, which would give a much more precise measure). The **main target** is the Parkinson range estimator plus the squared overnight gap, which measures the whole close to close day with less noise than the squared return. The **robustness target** is the squared return, which uses closing prices only. Every result is reported on both. The reasons are in `notebooks/02_target.ipynb`.

### Extreme High and Low prices

The Parkinson part squares the range of the day, so one wrong extreme price would distort the target. All days where the High or the Low lies 8% or more beyond the Open and Close were checked against news and volume (`notebooks/03_data_checks.ipynb`): 24 asset days on 15 dates.

- 23 fall on dates with a documented or plausible market event and a high volume. They are kept: they are what a volatility model has to face.
- **One is treated as a wrong print and corrected**: PG on 2008-11-25 (no event found, normal volume, flat market). Its High and Low are replaced by the top and bottom of the day's body, on a copy of the data. This is a judgement on the balance of the evidence, not a proof.
- **PG remains fragile.** The flash crash of 2010-05-06 (PG fell about 37% in minutes) is a real event but a very brief one, and it weighs 8.6% of PG's total variance in the main target. It is kept, and results on PG will be reported with and without that day.

### SPY is an ETF, not the S&P 500 index

In late 2008 some SPY daily returns differ from the index by up to about 3 points (for example 2008-10-13: +14.5% for SPY against +11.6% for the index). The cause is not established. The target studied for SPY is the volatility of the ETF.

## Reproduce

To be written (environment setup, data download, how to run the experiments).

## License

MIT, see [LICENSE](LICENSE).
