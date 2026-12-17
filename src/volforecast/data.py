import logging
import time
import pandas as pd
from pathlib import Path
import yfinance as yf

logger = logging.getLogger(__name__)

TICKERS = ["SPY", "AAPL", "MSFT", "JPM", "XOM", "JNJ", "PG", "CAT", "NEE"]
START_DATE = "2005-01-01"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]


def load_data(ticker: str, start_date: str, end_date=None, adjust=True) -> pd.DataFrame:
    """Return the yfinance table for a specific ticker and drops the multiindex colums
    """
    df = yf.download(tickers=ticker,start=start_date, end=end_date, auto_adjust=adjust)
    df.columns = df.columns.droplevel("Ticker")
    return df


def validate_data(df: pd.DataFrame, max_gap_days: int = 7) -> list[str]:
    """Return the list of problems found in a price table (empty list means OK).

    The function only reports, it never raises: the caller decides what to do.
    """
    if df.empty:
        return ["table is empty"]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]

    if not isinstance(df.index, pd.DatetimeIndex):
        return ["index is not a DatetimeIndex"]

    problems = []

    # Dates
    if df.index.has_duplicates:
        problems.append(f"{int(df.index.duplicated().sum())} duplicated dates")
    if not df.index.is_monotonic_increasing:
        problems.append("dates are not sorted")

    # Values
    prices = df[[c for c in PRICE_COLUMNS if c in df.columns]]
    n_nan = int(prices.isna().sum().sum())
    if n_nan:
        problems.append(f"{n_nan} missing price values")
    if (prices <= 0).any().any():
        problems.append("non positive prices")
    if (df["Volume"] < 0).any():
        problems.append("negative volume")

    # High must be the largest of the day and Low the smallest. A tiny relative
    # tolerance absorbs the floating point noise left by the adjustment factor.
    ohlc = df[["Open", "High", "Low", "Close"]]
    tol = 1e-9
    n_bad = int(
        (
            (df["High"] < ohlc.max(axis=1) * (1 - tol))
            | (df["Low"] > ohlc.min(axis=1) * (1 + tol))
        ).sum()
    )
    if n_bad:
        problems.append(f"{n_bad} days where High/Low do not bound Open/Close")

    # Calendar: long holes, and number of trading days in each complete year
    gaps = df.index.to_series().diff().dt.days
    long_gaps = gaps[gaps > max_gap_days]
    if len(long_gaps):
        problems.append(
            f"{len(long_gaps)} gaps longer than {max_gap_days} days, first ending on {long_gaps.index[0].date()}"
        )
    per_year = df.groupby(df.index.year).size().iloc[1:-1]  # first and last years are partial
    odd_years = per_year[(per_year < 245) | (per_year > 256)]
    if len(odd_years):
        problems.append(f"unusual number of trading days in years: {odd_years.to_dict()}")

    return problems


def save_data(ticker: str, df: pd.DataFrame) -> Path:
    """Save a price table to data/raw/<ticker>.csv and return the file path."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RAW_DIR / f"{ticker}.csv"
    df.to_csv(csv_path)
    return csv_path


def read_data(ticker: str) -> pd.DataFrame:
    """Read data/raw/<ticker>.csv back as a table indexed by trading date."""
    csv_path = RAW_DIR / f"{ticker}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found: run download_universe first")
    return pd.read_csv(csv_path, index_col="Date", parse_dates=True)


def _fetch_with_retries(ticker, start_date, end_date, max_attempts, wait_seconds) -> pd.DataFrame:
    """Download one ticker, retrying with a growing pause (wait, 2*wait, 4*wait...).

    yfinance does not raise on most failures: it returns an empty table, so an
    empty table is treated as a failure too.
    """
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            df = load_data(ticker, start_date, end_date)
            if df.empty:
                raise ValueError("yfinance returned an empty table")
            return df
        except Exception as exc:  # deliberately broad: network, rate limit, parsing...
            last_error = exc
            logger.warning("%s: attempt %d/%d failed: %s", ticker, attempt, max_attempts, exc)
            if attempt < max_attempts:
                time.sleep(wait_seconds * 2 ** (attempt - 1))
    raise RuntimeError(f"{ticker}: download failed after {max_attempts} attempts ({last_error})")


def download_universe(
    tickers: list[str],
    start_date: str,
    end_date=None,
    max_attempts: int = 3,
    wait_seconds: float = 2.0,
) -> dict[str, Path]:
    """Download, validate and save every ticker; return {ticker: csv path}.

    A ticker that fails (download or validation) is never saved. The other
    tickers are still processed, and one RuntimeError listing every failure
    is raised at the end.
    """
    saved, failures = {}, {}
    for ticker in tickers:
        try:
            df = _fetch_with_retries(ticker, start_date, end_date, max_attempts, wait_seconds)
            problems = validate_data(df)
            if problems:
                raise ValueError(f"{ticker}: validation failed: {problems}")
            saved[ticker] = save_data(ticker, df)
            logger.info("%s: %d rows saved to %s", ticker, len(df), saved[ticker])
        except (RuntimeError, ValueError) as exc:
            failures[ticker] = str(exc)
            logger.error("%s", exc)
    if failures:
        raise RuntimeError(f"{len(failures)} of {len(tickers)} tickers failed: {failures}")
    return saved


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_universe(TICKERS, START_DATE)

