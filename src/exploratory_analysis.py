"""
Exploratory Data Analysis (EDA): understand the data before modelling it.

For each stock we produce:
  * price & volume history           * daily returns
  * 20/50/200-day moving averages    * return distribution vs a normal curve
  * rolling volatility & drawdowns   * feature correlation heatmap
And across all stocks:
  * growth of $100 comparison        * correlation of daily returns
  * risk vs return scatter

Every chart is saved to outputs/figures/ and a summary table to outputs/reports/.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src import visualization as viz
from src.config import Settings
from src.feature_engineering import RETURN_MODE_FEATURES, TARGET_RETURN

logger = logging.getLogger(__name__)

TRADING_DAYS = 252  # approx. trading days in a year, used to annualise


# --------------------------------------------------------------------- stats
def summary_statistics(df: pd.DataFrame, ticker: str) -> dict:
    """Headline statistics for one stock over the downloaded period."""
    close = df["Close"]
    returns = close.pct_change().dropna()
    years = (close.index[-1] - close.index[0]).days / 365.25
    total_return = close.iloc[-1] / close.iloc[0] - 1
    drawdown = close / close.cummax() - 1
    return {
        "ticker": ticker,
        "start_date": close.index[0].strftime("%Y-%m-%d"),
        "end_date": close.index[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(close)),
        "first_close": round(float(close.iloc[0]), 2),
        "last_close": round(float(close.iloc[-1]), 2),
        "total_return_pct": round(float(total_return * 100), 2),
        "cagr_pct": round(float(((1 + total_return) ** (1 / years) - 1) * 100), 2) if years > 0 else np.nan,
        "annualised_volatility_pct": round(float(returns.std() * np.sqrt(TRADING_DAYS) * 100), 2),
        "max_drawdown_pct": round(float(drawdown.min() * 100), 2),
        "best_day_pct": round(float(returns.max() * 100), 2),
        "worst_day_pct": round(float(returns.min() * 100), 2),
        "avg_daily_volume": int(df["Volume"].mean()),
    }


# ------------------------------------------------------------ per-ticker plots
def plot_price_volume(df: pd.DataFrame, ticker: str, path: Path) -> Path:
    fig, (ax1, ax2) = viz.new_figure(2, 1, figsize=(12, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    close = df["Close"]
    ax1.plot(close.index, close, color=viz.CYAN, lw=1.6, label="Close")
    ax1.fill_between(close.index, close, close.min() * 0.95, color=viz.CYAN, alpha=0.08)
    ax1.set_ylabel("Price (USD)")
    viz.currency_axis(ax1)
    ax1.legend(loc="upper left")

    up = df["Close"] >= df["Open"]
    ax2.bar(df.index[up], df["Volume"][up], color=viz.GREEN, alpha=0.55, width=1.0)
    ax2.bar(df.index[~up], df["Volume"][~up], color=viz.RED, alpha=0.55, width=1.0)
    ax2.set_ylabel("Volume")
    viz.volume_axis(ax2)
    viz.format_date_axis(ax2)

    change = close.iloc[-1] / close.iloc[0] - 1
    viz.add_header(fig, f"{ticker} · Price & Trading Volume",
                   f"Daily closing price and volume (green = up day, red = down day)  ·  "
                   f"period change {change:+.1%}")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_moving_averages(df: pd.DataFrame, ticker: str, path: Path) -> Path:
    fig, ax = viz.new_figure(figsize=(12, 6))
    close = df["Close"]
    ax.plot(close.index, close, color=viz.TEXT, lw=1.1, alpha=0.85, label="Close")
    for window, color in [(20, viz.CYAN), (50, viz.AMBER), (200, viz.VIOLET)]:
        ax.plot(close.index, close.rolling(window).mean(), color=color, lw=1.6,
                label=f"{window}-day MA")
    ax.set_ylabel("Price (USD)")
    viz.currency_axis(ax)
    viz.format_date_axis(ax)
    ax.legend(loc="upper left", ncol=4)
    viz.add_header(fig, f"{ticker} · Moving Averages",
                   "20-day (short-term), 50-day (medium-term) and 200-day (long-term) trend lines")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_daily_returns(df: pd.DataFrame, ticker: str, path: Path) -> Path:
    returns = df["Close"].pct_change().dropna()
    fig, ax = viz.new_figure(figsize=(12, 5))
    colors = np.where(returns >= 0, viz.GREEN, viz.RED)
    ax.bar(returns.index, returns, color=colors, width=1.0, alpha=0.85)
    ax.axhline(0, color=viz.MUTED, lw=0.8)
    viz.percent_axis(ax, decimals=0)
    viz.format_date_axis(ax)
    ax.set_ylabel("Daily return")
    worst, best = returns.idxmin(), returns.idxmax()
    for day, va in [(best, "bottom"), (worst, "top")]:
        ax.annotate(f"{returns[day]:+.1%}\n{day:%d %b %Y}" if va == "bottom" else
                    f"{day:%d %b %Y}\n{returns[day]:+.1%}",
                    xy=(day, returns[day]), xytext=(8, 0), textcoords="offset points",
                    fontsize=8, color=viz.TEXT, va=va)
    viz.add_header(fig, f"{ticker} · Daily Returns",
                   f"Percentage change from one close to the next  ·  "
                   f"{(returns > 0).mean():.0%} of days were up days")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_return_distribution(df: pd.DataFrame, ticker: str, path: Path) -> Path:
    returns = df["Close"].pct_change().dropna()
    mu, sigma = returns.mean(), returns.std()
    fig, ax = viz.new_figure(figsize=(12, 5.5))
    ax.hist(returns, bins=80, density=True, color=viz.CYAN, alpha=0.55,
            edgecolor=viz.PANEL, label="Actual daily returns")
    x = np.linspace(returns.min(), returns.max(), 400)
    normal_pdf = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    ax.plot(x, normal_pdf, color=viz.AMBER, lw=2, label="Normal distribution (same mean & std)")
    ax.axvline(mu, color=viz.TEXT, lw=1, ls="--", alpha=0.7)
    viz.percent_axis(ax, axis="x", decimals=0)
    ax.set_xlabel("Daily return")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left")
    stats_text = (f"Mean      {mu:+.3%}\nStd dev   {sigma:.3%}\n"
                  f"Skew      {returns.skew():+.2f}\nKurtosis  {returns.kurt():+.2f}")
    ax.text(0.985, 0.95, stats_text, transform=ax.transAxes, ha="right", va="top",
            family="monospace", fontsize=9, color=viz.TEXT,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": viz.BG, "edgecolor": viz.GRID})
    kurt = returns.kurt()
    note = ("Excess kurtosis above 0 = 'fat tails': extreme days happen more often than a "
            "normal curve predicts" if kurt > 0.5 else
            "Returns are close to a normal (bell-shaped) distribution in this period")
    viz.add_header(fig, f"{ticker} · Return Distribution", note)
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_volatility(df: pd.DataFrame, ticker: str, path: Path) -> Path:
    close = df["Close"]
    returns = close.pct_change()
    fig, (ax1, ax2) = viz.new_figure(2, 1, figsize=(12, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2]})
    for window, color in [(20, viz.CYAN), (60, viz.AMBER)]:
        vol = returns.rolling(window).std() * np.sqrt(TRADING_DAYS)
        ax1.plot(vol.index, vol, color=color, lw=1.5, label=f"{window}-day rolling volatility")
    ax1.set_ylabel("Annualised volatility")
    viz.percent_axis(ax1)
    ax1.legend(loc="upper left")

    drawdown = close / close.cummax() - 1
    ax2.fill_between(drawdown.index, drawdown, 0, color=viz.RED, alpha=0.35)
    ax2.plot(drawdown.index, drawdown, color=viz.RED, lw=1)
    ax2.set_ylabel("Drawdown")
    viz.percent_axis(ax2)
    viz.format_date_axis(ax2)
    viz.add_header(fig, f"{ticker} · Volatility & Drawdowns",
                   f"How much the price swings (top) and how far it fell from its previous "
                   f"peak (bottom)  ·  max drawdown {drawdown.min():.1%}")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_correlation_heatmap(features: pd.DataFrame, ticker: str, path: Path) -> Path:
    cols = list(RETURN_MODE_FEATURES) + [TARGET_RETURN]
    corr = features[cols].dropna().corr()
    labels = [c.replace("_", " ") for c in corr.columns]
    cmap = LinearSegmentedColormap.from_list("stocksense", [viz.RED, viz.PANEL, viz.CYAN])
    fig, ax = viz.new_figure(figsize=(12, 10))
    sns.heatmap(corr, ax=ax, cmap=cmap, vmin=-1, vmax=1, center=0, square=True,
                annot=True, fmt=".2f", annot_kws={"size": 7, "color": viz.TEXT},
                linewidths=0.5, linecolor=viz.BG, xticklabels=labels, yticklabels=labels,
                cbar_kws={"shrink": 0.7})
    ax.grid(False)
    ax.tick_params(axis="x", rotation=60)
    viz.add_header(fig, f"{ticker} · Feature Correlation Heatmap",
                   "Last row/column = next-day return (the thing we want to predict). "
                   "Values near 0 mean weak linear relationships.")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


# -------------------------------------------------------------- comparisons
def plot_growth_comparison(prices: dict[str, pd.DataFrame], path: Path) -> Path:
    fig, ax = viz.new_figure(figsize=(12, 6))
    closes = pd.DataFrame({t: df["Close"] for t, df in prices.items()}).dropna()
    growth = closes / closes.iloc[0] * 100
    for i, ticker in enumerate(growth.columns):
        ax.plot(growth.index, growth[ticker], color=viz.ticker_color(i), lw=1.7,
                label=f"{ticker}  (${growth[ticker].iloc[-1]:,.0f})")
    ax.axhline(100, color=viz.MUTED, lw=0.8, ls="--")
    ax.set_ylabel("Value of $100 invested")
    viz.currency_axis(ax)
    viz.format_date_axis(ax)
    ax.legend(loc="upper left")
    viz.add_header(fig, "Stock Comparison · Growth of $100",
                   f"Prices rebased to 100 on {growth.index[0]:%d %b %Y} so stocks with "
                   "different prices can be compared fairly (dividends excluded)")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_returns_correlation(prices: dict[str, pd.DataFrame], path: Path) -> Path:
    returns = pd.DataFrame({t: df["Close"].pct_change() for t, df in prices.items()}).dropna()
    corr = returns.corr()
    cmap = LinearSegmentedColormap.from_list("stocksense", [viz.RED, viz.PANEL, viz.CYAN])
    size = max(5.5, 1.6 * len(corr) + 2.5)
    fig, ax = viz.new_figure(figsize=(size + 2, size))
    sns.heatmap(corr, ax=ax, cmap=cmap, vmin=-1, vmax=1, center=0, square=True,
                annot=True, fmt=".2f", annot_kws={"size": 12, "color": viz.TEXT},
                linewidths=1, linecolor=viz.BG, cbar_kws={"shrink": 0.7})
    ax.grid(False)
    viz.add_header(fig, "Stock Comparison · Return Correlation",
                   "How similarly the stocks move day to day (1 = identical)")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_risk_return(summary: pd.DataFrame, path: Path) -> Path:
    fig, ax = viz.new_figure(figsize=(10, 6.5))
    for i, row in enumerate(summary.itertuples()):
        ax.scatter(row.annualised_volatility_pct / 100, row.cagr_pct / 100, s=260,
                   color=viz.ticker_color(i), edgecolor=viz.TEXT, linewidth=0.8, zorder=3)
        ax.annotate(row.ticker, (row.annualised_volatility_pct / 100, row.cagr_pct / 100),
                    xytext=(12, 6), textcoords="offset points", fontsize=11,
                    fontweight="bold", color=viz.TEXT)
    ax.set_xlabel("Risk: annualised volatility")
    ax.set_ylabel("Return: compound annual growth (CAGR)")
    viz.percent_axis(ax, axis="x")
    viz.percent_axis(ax, axis="y")
    ax.margins(0.25)
    viz.add_header(fig, "Stock Comparison · Risk vs Return",
                   "Further right = bumpier ride; higher up = stronger growth over the period")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


# ------------------------------------------------------------------- runner
def run_eda(prices: dict[str, pd.DataFrame], features: dict[str, pd.DataFrame],
            settings: Settings, write_summary: bool = True) -> tuple[pd.DataFrame, list[Path]]:
    """
    Create every EDA chart and the summary table. Returns (summary, figure paths).
    With write_summary=False only the per-ticker charts are made.
    """
    settings.ensure_dirs()
    fig_dir = settings.figures_dir
    paths: list[Path] = []
    rows = []
    for ticker, df in prices.items():
        logger.info("EDA charts for %s...", ticker)
        rows.append(summary_statistics(df, ticker))
        paths += [
            plot_price_volume(df, ticker, fig_dir / f"{ticker}_01_price_volume.png"),
            plot_moving_averages(df, ticker, fig_dir / f"{ticker}_02_moving_averages.png"),
            plot_daily_returns(df, ticker, fig_dir / f"{ticker}_03_daily_returns.png"),
            plot_return_distribution(df, ticker, fig_dir / f"{ticker}_04_return_distribution.png"),
            plot_volatility(df, ticker, fig_dir / f"{ticker}_05_volatility.png"),
            plot_correlation_heatmap(features[ticker], ticker,
                                     fig_dir / f"{ticker}_06_correlation_heatmap.png"),
        ]

    summary = pd.DataFrame(rows)
    for row in rows:
        pd.DataFrame([row]).to_csv(settings.reports_dir / f"{row['ticker']}_eda_summary.csv",
                                   index=False)
    if not write_summary:
        return summary, paths
    summary.to_csv(settings.reports_dir / "eda_summary.csv", index=False)

    if len(prices) > 1:
        paths += [
            plot_growth_comparison(prices, fig_dir / "comparison_01_growth.png"),
            plot_returns_correlation(prices, fig_dir / "comparison_02_return_correlation.png"),
            plot_risk_return(summary, fig_dir / "comparison_03_risk_return.png"),
        ]
    return summary, paths
