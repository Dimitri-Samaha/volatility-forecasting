# Data

[Documentation index](README.md) | [Project README](../README.md)

What data the project uses, how it is downloaded and checked, and what its limits are.

Code: [`src/volforecast/data.py`](../src/volforecast/data.py). Notebook: [`01_exploration.ipynb`](../notebooks/01_exploration.ipynb).

## Source and universe

| | |
|---|---|
| Source | Yahoo Finance through the `yfinance` library (free and unofficial) |
| Universe | SPY (S&P 500 ETF), AAPL, MSFT, JPM, XOM, JNJ, PG, CAT, NEE |
| Frequency | Daily open, high, low, close, volume |
| Period | 2005-01-03 to 2026-12-16 (5,524 trading days per asset) |
| Prices | Adjusted for splits and dividends (`auto_adjust=True`) |
| Downloaded on | 2026-12-17 |

**Why this universe.** One broad index ETF and eight large companies from eight sectors (technology, banks, energy, health care, consumer staples, industrials, utilities). The aim is a variety of volatility levels and behaviours, not a full market. All of them have traded without interruption since 2005, which includes the 2008 crisis and the 2020 crash.

**Why 2005.** It leaves three years of calm before the 2008 crisis for a first training period, and covers two major crises.

**Horizons.** 1, 5 and 22 trading days (a day, a week, a month).

## Format and storage

One CSV file per asset in `data/raw/` (git ignored), with the dates as the index and the columns `Open, High, Low, Close, Volume`. No ticker level in the columns: the file name carries it. CSV was chosen over JSON because the data is a plain table, and over a binary format because it can be read anywhere. Computed results go to `data/processed/` (also git ignored).

`yfinance` returns a two level column index (price, ticker) even for a single asset. `load_data` removes the ticker level.

## Download policy

`yfinance` does not raise an exception when a download fails: it returns an **empty table**. The pipeline therefore treats an empty table as a failure.

- Each asset is retried up to 3 times, with a wait that doubles after each failure (2 s, 4 s).
- If all attempts fail, an exception states the reason.
- A table that fails validation is **never saved**. The other assets continue, and one error listing every failing asset is raised at the end.

## Validation

Every table is checked by `validate_data` before being saved. It returns the list of problems found:

- the table is empty, a required column is missing, or the index is not a date index;
- duplicated or unsorted dates;
- missing, zero or negative prices; negative volume;
- High or Low not bounding Open and Close (with a relative tolerance of 1e-9, which absorbs the floating point noise created by the price adjustment);
- a calendar hole longer than 7 days;
- a year (the first and last excluded) with fewer than 245 or more than 256 trading days.

Real data passes all of these. Extreme but valid prices are a different question, handled in [data-checks.md](data-checks.md).

## Adjusted prices

With `auto_adjust=True` all four prices (Open, High, Low, Close) are adjusted by the same factor on a given day, so ratios within a day (High over Low, Close over Open) are unaffected. The factor is constant between two ex-dividend dates. Yahoo's `Close` is already adjusted for splits; only dividends change between the raw and the adjusted close. Raw and adjusted columns must never be mixed in one formula.

## Limitations

### The data is a snapshot, and re-downloading gives slightly different numbers

Every time one of these companies pays a dividend, Yahoo recomputes the adjustment factor and **rewrites the whole price history before that date**. A concrete case: the SPY close of 2005-01-03 was `80.973534` in a download of 2026-12-06 and `80.973526` on 2026-12-17.

- Returns and volatility are essentially unaffected (a rescaling of the whole past multiplies every price by the same factor, and a return is a ratio).
- Exact reproducibility is not guaranteed: running the pipeline again will not give bit for bit identical files.
- The download date is recorded above, and must be updated whenever the data is downloaded again.

A paid provider with versioned history would remove this limitation.

### SPY is an ETF, not the S&P 500 index

In late 2008 some SPY daily returns differ from the index by up to about 3 points (for example 2008-10-13: +14.5% for SPY against +11.6% for the index). The adjustment factor is constant over the period, so the gap is in the raw closes. The cause is not established. The series studied is the volatility of the ETF.

### Daily data only

No intraday data, so the volatility target is a proxy built from daily prices, see [targets.md](targets.md).
