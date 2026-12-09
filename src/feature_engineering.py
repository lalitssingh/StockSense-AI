"""
Feature engineering: turn a clean price table into model inputs (features)
and the value we want to predict (the target).

The golden rule (no data leakage)
---------------------------------
Each row is one trading day, t. We pretend it is the market close on day t:
  * FEATURES may only use information known at or before the close of day t.
    -> we only use .shift(k) with k >= 0, rolling windows that END at t,
       and exponential averages that only look backwards.
  * The TARGET is the closing price of the NEXT trading day, t+1.
    -> created with .shift(-1). It is the only place a negative shift is allowed.

Two feature sets
----------------
* PRICE_MODE_FEATURES: raw dollar levels (lags, moving averages) + indicators.
  Used when models predict the price directly.
* RETURN_MODE_FEATURES: scale-free versions (% momentum, % distance from moving
  averages, ...). Used when models predict the next-day return. These features
  look similar whether Apple trades at $100 or $250, which lets tree-based
  models generalise to price levels they never saw during training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAG_DAYS = [1, 2, 5, 10, 20]
SMA_WINDOWS = [5, 10, 20, 50]
VOLATILITY_WINDOWS = [10, 20]
RSI_WINDOW = 14

TARGET_PRICE = "target_close"     # next trading day's close (what we evaluate)
TARGET_RETURN = "target_return"   # next trading day's % return

PRICE_MODE_FEATURES = (
    ["close"]
    + [f"close_lag_{k}" for k in LAG_DAYS]
    + [f"sma_{w}" for w in SMA_WINDOWS]
    + ["return_1d"]
    + [f"volatility_{w}" for w in VOLATILITY_WINDOWS]
    + ["volume_change", f"rsi_{RSI_WINDOW}", "macd", "macd_signal", "macd_hist", "hl_range"]
)

RETURN_MODE_FEATURES = (
    ["return_1d"]
    + [f"momentum_{k}" for k in LAG_DAYS if k > 1]
    + [f"dist_sma_{w}" for w in SMA_WINDOWS]
    + [f"volatility_{w}" for w in VOLATILITY_WINDOWS]
    + ["volume_change", f"rsi_{RSI_WINDOW}", "macd_pct", "macd_signal_pct",
       "macd_hist_pct", "hl_range"]
)


def feature_columns(target_mode: str) -> list[str]:
    """Which feature columns the models use for a given target mode."""
    if target_mode == "price":
        return list(PRICE_MODE_FEATURES)
    if target_mode == "return":
        return list(RETURN_MODE_FEATURES)
    raise ValueError("target_mode must be 'return' or 'price'.")


def compute_rsi(close: pd.Series, window: int = RSI_WINDOW) -> pd.Series:
    """
    Relative Strength Index (0-100), using Wilder's smoothing.

    RSI compares the size of recent gains with recent losses.
    Above ~70 is often called "overbought", below ~30 "oversold".
    """
    change = close.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)
    # Wilder's smoothing is an exponential average with alpha = 1/window.
    avg_gain = gains.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = losses.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    # If there were no losses at all, RSI is 100 by definition.
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi.where(avg_gain.notna())


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26,
                 signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Moving Average Convergence Divergence.

    macd      = 12-day EMA - 26-day EMA   (short-term vs long-term trend)
    signal    = 9-day EMA of macd
    histogram = macd - signal
    """
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd, macd_signal, macd - macd_signal


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create every feature and both targets from a clean OHLCV DataFrame.

    The first ~50 rows will contain NaN (not enough history yet for the
    50-day average) and the LAST row has no target (tomorrow is unknown).
    Use `split_labelled_and_latest` to separate those.
    """
    close = df["Close"]
    out = pd.DataFrame(index=df.index)
    out["close"] = close

    # --- Lagged prices: the close k trading days ago.
    for k in LAG_DAYS:
        out[f"close_lag_{k}"] = close.shift(k)

    # --- Simple moving averages over the last w days (including today).
    for w in SMA_WINDOWS:
        out[f"sma_{w}"] = close.rolling(window=w, min_periods=w).mean()

    # --- Returns and momentum (percentage changes).
    out["return_1d"] = close / close.shift(1) - 1
    for k in LAG_DAYS:
        if k > 1:
            out[f"momentum_{k}"] = close / close.shift(k) - 1

    # --- Distance from moving averages (in %).
    for w in SMA_WINDOWS:
        out[f"dist_sma_{w}"] = close / out[f"sma_{w}"] - 1

    # --- Rolling volatility: standard deviation of daily returns.
    for w in VOLATILITY_WINDOWS:
        out[f"volatility_{w}"] = out["return_1d"].rolling(window=w, min_periods=w).std()

    # --- Volume change vs the previous day. A day with zero volume would give
    #     an infinite change, so we treat that as "no information" (0).
    vol_change = df["Volume"] / df["Volume"].shift(1) - 1
    out["volume_change"] = vol_change.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # --- Technical indicators.
    out[f"rsi_{RSI_WINDOW}"] = compute_rsi(close)
    macd, macd_signal, macd_hist = compute_macd(close)
    out["macd"], out["macd_signal"], out["macd_hist"] = macd, macd_signal, macd_hist
    out["macd_pct"] = macd / close
    out["macd_signal_pct"] = macd_signal / close
    out["macd_hist_pct"] = macd_hist / close

    # --- Intraday range as a % of the close (a simple daily volatility measure).
    out["hl_range"] = (df["High"] - df["Low"]) / close

    # --- Targets: the ONLY place we look into the future, on purpose.
    out[TARGET_PRICE] = close.shift(-1)
    out[TARGET_RETURN] = out[TARGET_PRICE] / close - 1

    return out


def split_labelled_and_latest(features: pd.DataFrame,
                              target_mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate the feature table into:
      * labelled: rows with complete features AND a known next-day target
                  (used for training and evaluation);
      * latest:   the most recent complete row, whose next-day close is not
                  known yet (used for the "latest prediction").
    """
    cols = feature_columns(target_mode)
    complete = features.dropna(subset=cols)
    labelled = complete.dropna(subset=[TARGET_PRICE, TARGET_RETURN])
    unlabelled = complete[complete[TARGET_PRICE].isna()]
    latest = unlabelled.tail(1)
    return labelled, latest
