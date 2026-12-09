# Data

## Source
Daily stock prices are downloaded from **Yahoo Finance** using the open-source
[`yfinance`](https://github.com/ranaroussi/yfinance) library. `yfinance` is an
unofficial wrapper and is intended for personal and educational use; please
respect Yahoo's terms of use.

## Folders
| Folder | Contents | Created by |
|---|---|---|
| `raw/` | One CSV per ticker exactly as downloaded (`AAPL.csv`, …) | `src/data_collection.py` |
| `processed/` | `<TICKER>_clean.csv` (cleaned prices) and `<TICKER>_features.csv` (features + targets) | `src/pipeline.py` |

Both folders are excluded from Git (see `.gitignore`) because they can be
re-created at any time with `python main.py --refresh`.

## Columns (raw data)
| Column | Meaning |
|---|---|
| `Date` | Trading day (exchange local date) |
| `Open`, `High`, `Low`, `Close` | Prices for the day, adjusted for stock splits |
| `Adj Close` | Close additionally adjusted for dividends (kept for reference) |
| `Volume` | Number of shares traded |

The models predict the next trading day's **`Close`**.

## Caching
A CSV younger than 24 hours is re-used instead of downloading again. If a
download fails, an older cached CSV is used (with a warning). If no data can be
obtained, the pipeline stops with an error. **It never fabricates data.**

## Limitations
- Free data can contain occasional errors, gaps or late revisions.
- Daily bars only: no intraday, news, fundamentals or macroeconomic data.
- History length is limited to the number of years requested (default 5).
