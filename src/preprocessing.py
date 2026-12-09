"""
Preprocessing: turn raw downloaded prices into a clean, reliable table.

What we fix
-----------
1. Dates out of order or duplicated          -> sort and keep one row per date.
2. Text or junk in numeric columns           -> converted to numbers (bad values become NaN).
3. Impossible values (prices <= 0)           -> treated as missing.
4. Small gaps (a few missing days in a row)  -> forward-filled with the last known value.
5. Anything still missing                    -> those rows are dropped.

Why forward-fill and never back-fill?
Forward-filling copies a PAST value forward: something you would have known at
the time. Back-filling copies a FUTURE value backwards: that would leak tomorrow's
information into today's row (data leakage), so we never do it.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.data_collection import REQUIRED_COLUMNS

logger = logging.getLogger(__name__)

MAX_FORWARD_FILL = 3  # never fill more than 3 consecutive missing trading days


def clean_stock_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean a raw OHLCV DataFrame indexed by date.

    Returns the cleaned DataFrame and a small report describing what changed,
    which is printed in the pipeline log and saved with the results.
    """
    if df.empty:
        raise ValueError("Cannot clean an empty DataFrame.")

    report: dict[str, Any] = {"rows_in": int(len(df))}
    out = df.copy()

    # 1. Chronological order and one row per date.
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    duplicates = int(out.index.duplicated(keep="last").sum())
    out = out[~out.index.duplicated(keep="last")]
    report["duplicates_removed"] = duplicates

    # 2. Force numeric types.
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # 3. Impossible values become missing.
    price_cols = [c for c in out.columns if c != "Volume"]
    out[price_cols] = out[price_cols].where(out[price_cols] > 0)
    if "Volume" in out.columns:
        out["Volume"] = out["Volume"].where(out["Volume"] >= 0)

    report["missing_values_before"] = {c: int(v) for c, v in out.isna().sum().items() if v}

    # 4. Forward-fill short gaps only (uses past information only).
    missing_before_fill = int(out.isna().sum().sum())
    out = out.ffill(limit=MAX_FORWARD_FILL)
    report["values_forward_filled"] = missing_before_fill - int(out.isna().sum().sum())

    # 5. Drop rows that are still incomplete (e.g. at the very start of the data).
    before_drop = len(out)
    out = out.dropna(subset=[c for c in REQUIRED_COLUMNS if c in out.columns])
    report["rows_dropped"] = int(before_drop - len(out))

    out["Volume"] = out["Volume"].astype("float64")

    # Sanity check: High should be the highest price of the day, Low the lowest.
    inconsistent = int(((out["High"] < out[["Open", "Close"]].max(axis=1)) |
                        (out["Low"] > out[["Open", "Close"]].min(axis=1))).sum())
    report["high_low_inconsistencies"] = inconsistent
    if inconsistent:
        logger.warning("%d rows have High/Low values inconsistent with Open/Close.", inconsistent)

    if out.empty:
        raise ValueError("No usable rows remain after cleaning.")

    report["rows_out"] = int(len(out))
    report["start_date"] = out.index.min().strftime("%Y-%m-%d")
    report["end_date"] = out.index.max().strftime("%Y-%m-%d")
    return out, report
