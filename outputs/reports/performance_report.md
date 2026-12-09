# StockSense AI — Performance Report

_Generated automatically on 2026-12-09 15:49. Target: next trading day's closing price (models trained in **return** mode)._

> These figures are an educational, out-of-sample backtest. They are not investment advice and do not imply future profitability.

## Data

| ticker | start_date | end_date | trading_days | total_return_pct | annualised_volatility_pct | max_drawdown_pct |
|---|---|---|---|---|---|---|
| AAPL | 2021-12-09 | 2026-12-08 | 1254 | 102.82 | 28.01 | -33.43 |
| MSFT | 2021-12-09 | 2026-12-08 | 1254 | 43.16 | 28.61 | -37.45 |
| NVDA | 2021-12-09 | 2026-12-08 | 1254 | 325.91 | 54.05 | -63.72 |

## Key findings

- 2 of 9 model/stock combinations achieved a lower test MAE than the naive 'tomorrow = today' baseline.
- AAPL: the validation-selected Random Forest scored a test MAE of $3.70 vs $3.71 for the naive baseline (+0.34%).
- MSFT: the validation-selected Linear Regression scored a test MAE of $7.14 vs $7.12 for the naive baseline (-0.21%).
- NVDA: the validation-selected Random Forest scored a test MAE of $4.56 vs $4.49 for the naive baseline (-1.58%).
- The naive baseline alone reaches a price R² of 0.930–0.972, which shows why a high price R² is not evidence of forecasting skill. Return R² and skill vs naive are the meaningful measures.

## Best model per stock (test set)

| Ticker | Best model (chosen on validation) | Test MAE | Naive MAE | Skill vs naive | Test RMSE | Price R² | Naive price R² | Return R² | Direction accuracy | Beats naive? |
|---|---|---|---|---|---|---|---|---|---|---|
| AAPL | Random Forest | $3.70 | $3.71 | +0.34% | $5.03 | 0.9718 | 0.9717 | -0.0146 | 54.4% | Yes |
| MSFT | Linear Regression | $7.14 | $7.12 | -0.21% | $9.83 | 0.9714 | 0.9715 | -0.0090 | 50.5% | No |
| NVDA | Random Forest | $4.56 | $4.49 | -1.58% | $6.33 | 0.9279 | 0.9296 | -0.0018 | 50.0% | No |

## All models (test set) — ★ = best on validation

| Ticker | Model | MAE | RMSE | R² | MAPE | Return R² | Direction | Skill vs naive |
|---|---|---|---|---|---|---|---|---|
| AAPL | Naive Baseline | $3.71 | $5.04 | 0.9717 | 1.19% | -0.0164 | n/a | +0.00% |
| AAPL | Linear Regression | $3.72 | $5.08 | 0.9712 | 1.20% | -0.0387 | 49.5% | -0.35% |
| AAPL | Random Forest ★ | $3.70 | $5.03 | 0.9718 | 1.19% | -0.0146 | 54.4% | +0.34% |
| AAPL | Gradient Boosting | $3.74 | $5.09 | 0.9711 | 1.20% | -0.0377 | 51.6% | -0.76% |
| MSFT | Naive Baseline | $7.12 | $9.81 | 0.9715 | 1.58% | -0.0037 | n/a | +0.00% |
| MSFT | Linear Regression ★ | $7.14 | $9.83 | 0.9714 | 1.59% | -0.0090 | 50.5% | -0.21% |
| MSFT | Random Forest | $7.22 | $9.89 | 0.9710 | 1.61% | -0.0236 | 50.0% | -1.33% |
| MSFT | Gradient Boosting | $7.10 | $9.81 | 0.9715 | 1.59% | -0.0146 | 53.8% | +0.33% |
| NVDA | Naive Baseline | $4.49 | $6.26 | 0.9296 | 2.31% | -0.0009 | n/a | +0.00% |
| NVDA | Linear Regression | $4.59 | $6.30 | 0.9287 | 2.38% | 0.0056 | 51.1% | -2.39% |
| NVDA | Random Forest ★ | $4.56 | $6.33 | 0.9279 | 2.37% | -0.0018 | 50.0% | -1.58% |
| NVDA | Gradient Boosting | $4.69 | $6.36 | 0.9274 | 2.46% | 0.0399 | 47.8% | -4.54% |

## Latest next-day forecasts

| Ticker | Data as of | Last close | Model | Next-day forecast | Implied move |
|---|---|---|---|---|---|
| AAPL | 2026-12-08 | $354.05 | Random Forest | $354.25 | +0.06% |
| MSFT | 2026-12-08 | $476.88 | Linear Regression | $478.24 | +0.28% |
| NVDA | 2026-12-08 | $129.86 | Random Forest | $132.03 | +1.67% |

_Forecasts use each stock's best model, refitted on all available labelled data._
