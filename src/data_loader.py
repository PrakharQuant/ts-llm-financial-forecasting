"""
Data loading, caching, and chronological splitting for financial time series.

Uses yfinance (free, no API key) with local CSV caching so the pipeline
runs offline after the first successful fetch.
"""

import os
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Tuple

# Default configuration
DEFAULT_TICKER = "SPY"
DEFAULT_YEARS = 5
CACHE_PATH = "data/cached_prices.csv"


def fetch_or_load_prices(
    ticker: str = DEFAULT_TICKER,
    years: int = DEFAULT_YEARS,
    cache_path: str = CACHE_PATH,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch daily closing prices from Yahoo Finance or load from local cache.

    Handles:
    - Business-day indexing (trading days only)
    - Missing values
    - Local CSV caching for offline reproducibility
    """
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if os.path.exists(cache_path) and not force_refresh:
        print(f"[data_loader] Loading cached data from {cache_path}")
        df = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
        return df

    print(f"[data_loader] Fetching {ticker} daily closes for last {years} years via yfinance...")
    end = datetime.today()
    start = end - timedelta(days=years * 365 + 30)  # buffer for weekends/holidays

    # Download
    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}. Check ticker symbol or internet connection.")

    # Keep only Close, ensure business-day index
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.droplevel(1, axis=1)  # drop ticker level if present
    df = raw[["Close"]].copy()
    df.index = pd.to_datetime(df.index)
    df = df.asfreq("B")  # Business day frequency; introduces NaNs on holidays
    df = df.ffill().dropna()  # Forward-fill rare gaps, drop remaining

    df = df.rename(columns={"Close": "close"})
    df.to_csv(cache_path)
    print(f"[data_loader] Cached {len(df)} trading days to {cache_path}")
    return df


def chronological_split(
    df: pd.DataFrame,
    test_size: int = 60,
    target_col: str = "close",
) -> Tuple[pd.Series, pd.Series]:
    """
    Strict chronological train/test split (no look-ahead bias).

    Returns:
        train_series, test_series (both pd.Series of the target column)
    """
    if len(df) <= test_size + 50:
        raise ValueError("Not enough data for the requested test size.")

    train = df[target_col].iloc[:-test_size]
    test = df[target_col].iloc[-test_size:]
    print(f"[data_loader] Train: {len(train)} days | Test: {len(test)} days")
    return train, test


def to_returns(series: pd.Series) -> pd.Series:
    """Convert price series to percentage returns (optional preprocessing)."""
    return series.pct_change().dropna()


if __name__ == "__main__":
    # Quick sanity check
    prices = fetch_or_load_prices()
    train, test = chronological_split(prices)
    print(train.tail(3))
    print(test.head(3))
