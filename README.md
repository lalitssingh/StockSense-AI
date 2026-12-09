<div align="center">

# 📈 StockSense AI

### Stock Price Prediction & Market Trend Analysis Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E)

*An end-to-end, leakage-free machine-learning pipeline that forecasts the next trading day's
closing price for US stocks and asks the question most tutorials skip:
**does the model actually beat a naive "tomorrow = today" forecast?***

</div>

> ⚠️ **Educational project.** StockSense AI is a learning and portfolio project. It is not
> a trading system, and nothing in this repository is investment advice.

---

## Contents
- [Overview](#overview)
- [Problem statement](#problem-statement)
- [Results](#results)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Technologies](#technologies)
- [Installation (macOS)](#installation-macos)
- [Usage](#usage)
- [Methodology](#methodology)
- [Outputs](#outputs)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

---

## Overview

StockSense AI downloads five years of daily market data for **Apple (AAPL)**, **Microsoft
(MSFT)** and **NVIDIA (NVDA)**. It cleans the data, engineers 20+ financial features,
trains five forecasting approaches and evaluates them out-of-sample. Results are published
as charts, CSV reports and an interactive **Streamlit dashboard**.

**What this project demonstrates**

| Skill | Where |
|---|---|
| Collecting real-world financial data, with caching and graceful failures | `src/data_collection.py` |
| Cleaning and validating time-series data | `src/preprocessing.py` |
| Exploratory data analysis with publication-quality charts | `src/exploratory_analysis.py` |
| Feature engineering (lags, moving averages, volatility, RSI, MACD) without look-ahead | `src/feature_engineering.py` |
| Chronological train/validation/test splits and time-series cross-validation | `src/model_training.py` |
| Honest evaluation against a naive baseline | `src/model_evaluation.py` |
| Automated reporting, a dashboard and tests | `src/reporting.py`, `dashboard/app.py`, `tests/` |

## Problem statement

> **Can standard machine-learning models forecast a stock's next-day closing price more
> accurately than a naive random-walk forecast ("tomorrow's close = today's close")?**

The weak form of the *efficient market hypothesis* suggests that past prices alone should
contain little exploitable information about tomorrow's price. This project tests that idea
empirically. It trains Linear Regression, Random Forest, Gradient Boosting and XGBoost on
technical features. Each model is compared with the naive baseline on data it has never
seen. A careful "no meaningful improvement" is a valid, and common, finding.

## Results

<!-- RESULTS:START -->
_Results below were generated automatically by `python main.py` on 2026-12-09 15:49._

### Best model per stock (out-of-sample test set)

| Ticker | Best model (chosen on validation) | Test MAE | Naive MAE | Skill vs naive | Test RMSE | Price R² | Naive price R² | Return R² | Direction accuracy | Beats naive? |
|---|---|---|---|---|---|---|---|---|---|---|
| AAPL | Random Forest | $3.70 | $3.71 | +0.34% | $5.03 | 0.9718 | 0.9717 | -0.0146 | 54.4% | Yes |
| MSFT | Linear Regression | $7.14 | $7.12 | -0.21% | $9.83 | 0.9714 | 0.9715 | -0.0090 | 50.5% | No |
| NVDA | Random Forest | $4.56 | $4.49 | -1.58% | $6.33 | 0.9279 | 0.9296 | -0.0018 | 50.0% | No |

**Key findings**

- 2 of 9 model/stock combinations achieved a lower test MAE than the naive 'tomorrow = today' baseline.
- AAPL: the validation-selected Random Forest scored a test MAE of $3.70 vs $3.71 for the naive baseline (+0.34%).
- MSFT: the validation-selected Linear Regression scored a test MAE of $7.14 vs $7.12 for the naive baseline (-0.21%).
- NVDA: the validation-selected Random Forest scored a test MAE of $4.56 vs $4.49 for the naive baseline (-1.58%).
- The naive baseline alone reaches a price R² of 0.930–0.972, which shows why a high price R² is not evidence of forecasting skill. Return R² and skill vs naive are the meaningful measures.

### Latest next-day forecasts

| Ticker | Data as of | Last close | Model | Next-day forecast | Implied move |
|---|---|---|---|---|---|
| AAPL | 2026-12-08 | $354.05 | Random Forest | $354.25 | +0.06% |
| MSFT | 2026-12-08 | $476.88 | Linear Regression | $478.24 | +0.28% |
| NVDA | 2026-12-08 | $129.86 | Random Forest | $132.03 | +1.67% |

> These figures are an educational, out-of-sample backtest. They are not investment advice and do not imply future profitability.

### Selected charts

![Actual vs predicted](outputs/figures/AAPL_07_actual_vs_predicted.png)

![Skill vs naive](outputs/figures/all_skill_vs_naive.png)

![Model comparison](outputs/figures/AAPL_10_model_comparison.png)

![Growth comparison](outputs/figures/comparison_01_growth.png)

Full details: [`outputs/reports/performance_report.md`](outputs/reports/performance_report.md)
<!-- RESULTS:END -->

## Architecture

```mermaid
flowchart LR
    A[Yahoo Finance<br/>yfinance] -->|download + cache| B[data/raw]
    B --> C[Cleaning<br/>preprocessing.py]
    C --> D[Feature engineering<br/>lags · MAs · RSI · MACD]
    D --> E[EDA charts]
    D --> F[Chronological split<br/>train · validation · test]
    F --> G[Models<br/>Naive · LR · RF · GB · XGB]
    G --> H[Evaluation<br/>MAE · RMSE · R² · MAPE]
    H --> I[Reports + charts<br/>outputs/]
    H --> J[Saved models<br/>models/]
    I --> K[Streamlit dashboard]
    J --> K
```

## Project structure

```
StockSense-AI/
├── main.py                     # ▶ runs the whole pipeline
├── dashboard/
│   └── app.py                  # ▶ Streamlit dashboard
├── src/
│   ├── config.py               # all settings (tickers, years, splits, paths)
│   ├── data_collection.py      # download, cache, graceful failure
│   ├── preprocessing.py        # cleaning and validation
│   ├── feature_engineering.py  # features + next-day targets (no leakage)
│   ├── exploratory_analysis.py # EDA statistics and charts
│   ├── model_training.py       # splits, tuning, training, saving
│   ├── model_evaluation.py     # metrics, best-model selection, charts
│   ├── visualization.py        # shared chart theme
│   ├── reporting.py            # CSV/Markdown reports, README results
│   └── pipeline.py             # glues every stage together
├── notebooks/
│   └── StockSense_Analysis.ipynb   # step-by-step walkthrough
├── tests/
│   └── test_pipeline.py        # 20 automated tests (run offline)
├── data/        raw/ · processed/ · README.md
├── models/      trained models (.joblib)
├── outputs/     figures/ · reports/
├── .streamlit/config.toml      # dashboard theme
├── requirements.txt
├── LICENSE
└── README.md
```

## Technologies

| Purpose | Tools |
|---|---|
| Language | Python 3.11+ |
| Data | yfinance, pandas, NumPy |
| Machine learning | scikit-learn, XGBoost (optional), joblib |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Testing | pytest |

## Installation (macOS)

**Requirements:** Python 3.11 or newer (check with `python3 --version`) and an internet
connection for the first data download.

```bash
# 1. Go to the project folder
cd ~/Projects/StockSense-AI

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install the dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

**Optional: XGBoost on macOS.** XGBoost needs Apple's OpenMP runtime. If the pipeline says
*"XGBoost not available"*, install it with [Homebrew](https://brew.sh) using
`brew install libomp`. If you don't, the other models still run and XGBoost is skipped.

**If `pip install` fails** on a very new Python version, create the virtual environment with
Python 3.12 or 3.13 instead (for example `python3.12 -m venv .venv`).

## Usage

### Run the full pipeline

```bash
python main.py
```

This downloads (or loads cached) data, cleans it, builds features, creates EDA charts,
tunes and trains every model, evaluates them, saves the models, writes reports and refreshes
the **Results** section of this README. It takes about 1–3 minutes.

| Option | What it does |
|---|---|
| `--tickers AAPL TSLA GOOGL` | Analyse other stocks |
| `--years 10` | Download more history (default 5) |
| `--refresh` | Ignore the 24-hour cache and re-download |
| `--target-mode price` | Models predict the price directly instead of the return (for comparison) |
| `--no-tune` | Skip hyper-parameter tuning (faster) |
| `--no-readme` | Don't update this README |

### Launch the dashboard

```bash
streamlit run dashboard/app.py
```

It opens at `http://localhost:8501` with a stock selector, candlestick chart with moving
averages, returns and risk analysis, model comparison, actual-vs-predicted charts and the
latest forecasts. You can also analyse a new ticker from the sidebar.

### Run the tests

```bash
python -m pytest
```

The tests run **offline** on synthetic random-walk data (generated only inside the tests).
They check for look-ahead leakage, target alignment, chronological splits, metric
calculations, graceful download failures and a complete end-to-end run.

### Explore the notebook

Open `notebooks/StockSense_Analysis.ipynb` in VS Code, select the `.venv` kernel, and run the
cells top to bottom.

## Methodology

### 1. Data
Daily Open, High, Low, Close, Adjusted Close and Volume from Yahoo Finance for the last five
years. Each download is cached in `data/raw/` for 24 hours. See [`data/README.md`](data/README.md).

### 2. Cleaning
Rows are sorted and de-duplicated, values coerced to numbers, and impossible prices (≤ 0)
treated as missing. Gaps of up to three days are **forward-filled**. Data is **never
back-filled**, because that would copy future values into the past.

### 3. Feature engineering
Each row is a trading day *t*. Features use only information available at the close of
day *t*; the **target is the close on day *t + 1***.

| Group | Features |
|---|---|
| Lagged prices | close 1, 2, 5, 10 and 20 days ago |
| Moving averages | 5, 10, 20 and 50-day simple moving averages, and % distance from each |
| Returns & momentum | 1-day return; 2, 5, 10 and 20-day momentum |
| Volatility | 10 and 20-day rolling standard deviation of returns; daily high–low range |
| Volume | day-on-day volume change |
| Indicators | RSI (14, Wilder smoothing); MACD, signal line and histogram |

A dedicated test changes all prices *after* a given day and checks that no feature *on or
before* that day changes. That is a direct check for look-ahead leakage.

**Return mode (default).** Models learn the next-day **% return** from scale-free features,
and the prediction is converted back into a price: `forecast = close_t × (1 + predicted
return)`. Tree-based models cannot predict values outside the range they were trained on, so
a Random Forest trained on raw prices fails when a stock reaches new highs. Every metric is
still computed on the next-day **closing price in dollars**. Use `--target-mode price` to
see the difference.

### 4. Models
| Model | Idea |
|---|---|
| **Naive baseline** | Tomorrow's close = today's close (random-walk forecast) |
| **Linear Regression** | Weighted sum of standardised features |
| **Random Forest** | Average of many decorrelated decision trees |
| **Gradient Boosting** | Trees added one at a time, each correcting the previous errors |
| **XGBoost** | Regularised, optimised gradient boosting (used if installed) |

### 5. Validation scheme (no shuffling)
```
|──────────── train 70% ────────────|── validation 15% ──|──── test 15% ────|
oldest                                                              newest
```
1. **Tuning:** a small grid search with `TimeSeriesSplit` cross-validation on the training set.
2. **Model selection:** fit on train, score on validation. The best model is the one with the
   lowest validation MAE.
3. **Final evaluation:** refit on train + validation, score **once** on the untouched test set.
4. **Deployment:** refit on all labelled data, save to `models/`, and forecast the next day.

### 6. Metrics, and why R² is not enough
| Metric | Meaning |
|---|---|
| **MAE** | Average absolute error in dollars |
| **RMSE** | Like MAE, but penalises large misses more |
| **R²** | Share of price variance explained |
| **MAPE** | Average absolute error as a % of price |
| **Return R²** | R² of the predicted vs actual % move: the honest test of skill |
| **Direction accuracy** | How often the predicted up/down move had the right sign |
| **Skill vs naive** | % reduction in MAE compared with the naive baseline |

**Why no model is chosen because it has the highest R².** Prices are highly persistent:
tomorrow's price is almost always close to today's. The naive baseline therefore reaches a
price R² of around 0.9–0.99 without learning anything. A model with an R² of 0.99 can still
be *worse* than doing nothing clever. StockSense AI selects models on validation MAE and
reports skill against the naive baseline and Return R² alongside R².

## Outputs

| Location | Contents |
|---|---|
| `outputs/figures/` | ~37 PNG charts: price & volume, moving averages, returns, return distribution, volatility & drawdowns, correlation heatmaps, cross-stock comparisons, actual vs predicted, error distributions, residuals, model comparison, feature importance |
| `outputs/reports/all_metrics.csv` | Every metric for every model, ticker and split |
| `outputs/reports/<TICKER>_test_predictions.csv` | Day-by-day test predictions of every model |
| `outputs/reports/latest_predictions.csv` | Next-trading-day forecasts |
| `outputs/reports/performance_report.md` | Readable summary of the run |
| `models/*.joblib` | Trained models, with their feature lists and settings |

## Limitations

- **Daily stock prices are close to a random walk.** Small improvements over the naive
  baseline may not be statistically significant or stable across time periods.
- **Price-only information.** No news, earnings, fundamentals, macroeconomic data or
  market sentiment is used.
- **One test period.** Results depend on the market regime in the test window. A
  walk-forward backtest across many windows would be more robust.
- **No trading simulation.** Transaction costs, slippage and position sizing are not
  modelled, so forecast accuracy does not translate into profitability.
- **Data source.** yfinance is unofficial and can occasionally fail or return revised data.
- **Survivorship bias.** The chosen stocks are today's well-known winners.

## Future improvements

- [ ] Walk-forward (rolling-origin) evaluation and a Diebold–Mariano significance test
- [ ] Additional indicators: Bollinger Bands, ATR, OBV, market index and VIX features
- [ ] Direction classification (up/down) with calibrated probabilities
- [ ] Prediction intervals (quantile regression) instead of single-point forecasts
- [ ] LSTM / temporal convolutional networks, compared against the same baseline
- [ ] A simple backtest with transaction costs
- [ ] Scheduled daily refresh and dashboard deployment (e.g. Streamlit Community Cloud)

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

Market data by Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance).
Built with pandas, scikit-learn, Matplotlib, Seaborn, Plotly and Streamlit.
