"""
Shared test fixtures.

The tests run completely OFFLINE using SYNTHETIC price data generated below
(a random walk). This synthetic data exists only to check that the code works;
it is never saved into the project and never presented as real market data.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_synthetic_ohlcv(n_days: int = 1260, start_price: float = 100.0,
                         seed: int = 0, drift: float = 0.0006,
                         vol: float = 0.018) -> pd.DataFrame:
    """Random-walk OHLCV data shaped like a yfinance download (TEST USE ONLY)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days, name="Date")
    returns = rng.normal(drift, vol, n_days)
    close = start_price * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0, 0.004, n_days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n_days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n_days)))
    volume = rng.lognormal(17, 0.35, n_days).round()
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Adj Close": close * 0.99, "Volume": volume}, index=dates)


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_synthetic_ohlcv()


@pytest.fixture
def fake_downloader():
    """A drop-in replacement for the Yahoo downloader that works offline."""
    seeds = {}

    def _download(ticker: str, years: int) -> pd.DataFrame:
        seed = seeds.setdefault(ticker, len(seeds) + 1)
        return make_synthetic_ohlcv(n_days=int(years * 252), start_price=50 + 40 * seed, seed=seed)

    return _download
