"""
Data collection: download daily stock prices from Yahoo Finance and cache them.

Key ideas
---------
* We use the free `yfinance` library to download daily OHLCV data
  (Open, High, Low, Close, Adjusted Close, Volume).
* Every download is saved to `data/raw/<TICKER>.csv`. If a recent copy already
  exists we load that instead of downloading again (faster, and kinder to Yahoo).
* If a download fails we NEVER invent data. We either fall back to an older
  cached file (with a warning) or raise a clear `DataDownloadError`.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import Settings

logger = logging.getLogger(__name__)

# Columns we keep, in this order.
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Valid Yahoo symbols: letters, digits and . - ^ =   (e.g. BRK-B, ^GSPC, EMAAR.AE)
_TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-\^=]{1,20}$")


class DataDownloadError(RuntimeError):
    """Raised when stock data cannot be downloaded or loaded."""


def normalise_ticker(ticker: str) -> str:
    """Clean a ticker typed by a user (' aapl ' -> 'AAPL') and check it looks valid."""
    cleaned = str(ticker).strip().upper()
    if not _TICKER_PATTERN.match(cleaned):
        raise ValueError(f"'{ticker}' does not look like a valid ticker symbol.")
    return cleaned


def raw_csv_path(ticker: str, settings: Settings) -> Path:
    """Where the raw CSV for a ticker is stored."""
    return settings.raw_dir / f"{normalise_ticker(ticker)}.csv"


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make the yfinance output predictable: flat column names, naive Date index."""
    df = df.copy()

    # yfinance sometimes returns two-level columns like ('Close', 'AAPL').
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Make sure the dates are the index and are plain (timezone-free) dates.
    if "Date" in df.columns:
        df = df.set_index("Date")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "Date"

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataDownloadError(f"Downloaded data is missing columns: {missing}")

    keep = [c for c in PRICE_COLUMNS if c in df.columns]
    if "Adj Close" not in keep:
        logger.warning("'Adj Close' not provided by the data source; continuing without it.")
    return df[keep]


def download_from_yahoo(ticker: str, years: int, retries: int = 3,
                        pause_seconds: float = 2.0) -> pd.DataFrame:
    """
    Download `years` of daily data for one ticker from Yahoo Finance.

    Retries a few times because free data sources occasionally time out.
    Raises DataDownloadError if nothing usable comes back.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise DataDownloadError(
            "The 'yfinance' package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    ticker = normalise_ticker(ticker)
    end = datetime.today() + timedelta(days=1)          # include today's bar if available
    start = end - timedelta(days=int(round(years * 365.25)) + 1)

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            logger.info("Downloading %s from Yahoo Finance (attempt %d/%d)...",
                        ticker, attempt, retries)
            df = yf.download(
                ticker,
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                interval="1d",
                auto_adjust=False,   # keep both 'Close' and 'Adj Close'
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                raise DataDownloadError(
                    f"Yahoo Finance returned no data for '{ticker}'. "
                    "Check the symbol is correct and that you are online."
                )
            return _standardise_columns(df)
        except Exception as exc:  # network errors, rate limits, empty data...
            last_error = exc
            logger.warning("Download attempt %d for %s failed: %s", attempt, ticker, exc)
            if attempt < retries:
                time.sleep(pause_seconds * attempt)

    raise DataDownloadError(
        f"Could not download data for '{ticker}' after {retries} attempts. "
        f"Last error: {last_error}. Check your internet connection and retry later."
    )


def load_cached_csv(path: Path) -> pd.DataFrame:
    """Read a raw CSV previously saved by this module."""
    df = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
    return _standardise_columns(df)


def _cache_age_hours(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 3600.0


def load_stock_data(
    ticker: str,
    settings: Settings,
    refresh: bool = False,
    downloader: Callable[[str, int], pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Return (dataframe, source) for a ticker, where source is one of
    'cache', 'download' or 'stale-cache'.

    Order of preference:
      1. A fresh cached CSV (unless refresh=True).
      2. A new download (saved to the cache).
      3. An older cached CSV, if the download failed (a warning is logged).
    Otherwise a DataDownloadError is raised.

    `downloader` can be swapped out (the automated tests use this to run offline).
    """
    ticker = normalise_ticker(ticker)
    settings.ensure_dirs()
    path = raw_csv_path(ticker, settings)
    downloader = downloader or download_from_yahoo

    if path.exists() and not refresh and _cache_age_hours(path) < settings.cache_max_age_hours:
        logger.info("Using cached data for %s (%s).", ticker, path.name)
        return load_cached_csv(path), "cache"

    try:
        df = downloader(ticker, settings.years)
        df = _standardise_columns(df)
        df.to_csv(path)
        logger.info("Saved %d rows for %s to %s", len(df), ticker, path)
        return df, "download"
    except Exception as exc:
        if path.exists():
            logger.warning(
                "Download failed for %s (%s). Falling back to the older cached file %s.",
                ticker, exc, path.name,
            )
            return load_cached_csv(path), "stale-cache"
        if isinstance(exc, DataDownloadError):
            raise
        raise DataDownloadError(f"Could not obtain data for '{ticker}': {exc}") from exc
