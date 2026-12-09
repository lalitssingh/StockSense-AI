"""
The end-to-end pipeline, used by main.py, the dashboard and the tests.

    load/download -> clean -> features -> EDA -> train -> evaluate -> save -> report
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import Settings
from src.data_collection import DataDownloadError, load_stock_data, normalise_ticker
from src.exploratory_analysis import run_eda
from src.feature_engineering import build_features, split_labelled_and_latest
from src.model_evaluation import plot_skill_overview, run_evaluation
from src.model_training import NAIVE, save_models, train_models
from src.preprocessing import clean_stock_data
from src.reporting import write_reports

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    metrics: pd.DataFrame
    latest: pd.DataFrame
    eda_summary: pd.DataFrame
    best_models: dict[str, str]
    failed: dict[str, str] = field(default_factory=dict)
    figures: list[Path] = field(default_factory=list)
    report_path: Path | None = None


def run_pipeline(settings: Settings, refresh: bool = False,
                 downloader: Callable | None = None,
                 update_readme: bool = True,
                 write_summary: bool = True) -> PipelineResult:
    """
    Run every stage for every ticker in `settings.tickers`.

    write_summary=False skips the cross-ticker files (comparison charts, combined
    reports, README). The dashboard uses this when adding one extra ticker, so it
    does not overwrite the results of the main run.
    """
    settings.validate()
    settings.ensure_dirs()
    tickers = [normalise_ticker(t) for t in settings.tickers]

    prices: dict[str, pd.DataFrame] = {}
    features: dict[str, pd.DataFrame] = {}
    cleaning: dict[str, dict] = {}
    failed: dict[str, str] = {}

    # 1-3. Data -> cleaning -> features
    for ticker in tickers:
        try:
            raw, source = load_stock_data(ticker, settings, refresh=refresh, downloader=downloader)
            clean, report = clean_stock_data(raw)
            report["source"] = source
            cleaning[ticker] = report
            feats = build_features(clean)
            clean.to_csv(settings.processed_dir / f"{ticker}_clean.csv")
            feats.to_csv(settings.processed_dir / f"{ticker}_features.csv")
            prices[ticker], features[ticker] = clean, feats
            logger.info("%s: %d clean rows (%s to %s) from %s.", ticker, report["rows_out"],
                        report["start_date"], report["end_date"], source)
        except (DataDownloadError, ValueError) as exc:
            failed[ticker] = str(exc)
            logger.error("Skipping %s: %s", ticker, exc)

    if not prices:
        raise DataDownloadError(
            "No ticker could be loaded. Nothing was fabricated; please check your internet "
            "connection and the ticker symbols, then run the pipeline again.\n"
            + "\n".join(f"  {t}: {e}" for t, e in failed.items())
        )

    # 4. Exploratory analysis
    eda_summary, figures = run_eda(prices, features, settings, write_summary=write_summary)

    # 5-7. Train, evaluate, save
    all_metrics, latest_rows, best_models = [], [], {}
    for ticker in prices:
        try:
            labelled, latest_row = split_labelled_and_latest(features[ticker], settings.target_mode)
            output = train_models(ticker, labelled, latest_row, settings)
            save_models(output, settings)
            metrics, best, figs = run_evaluation(output, settings)
        except ValueError as exc:
            failed[ticker] = str(exc)
            logger.error("Could not model %s: %s", ticker, exc)
            continue
        figures += figs
        all_metrics.append(metrics)
        best_models[ticker] = best
        if not latest_row.empty:
            last_close = float(latest_row["close"].iloc[0])
            for name, res in output.results.items():
                if res.latest_pred is None:
                    continue
                latest_rows.append({
                    "ticker": ticker,
                    "as_of_date": latest_row.index[0].strftime("%Y-%m-%d"),
                    "last_close": round(last_close, 4),
                    "model": name,
                    "is_best": name == best,
                    "predicted_next_close": round(res.latest_pred, 4),
                    "implied_change_pct": round((res.latest_pred / last_close - 1) * 100, 4),
                })
        ticker_latest = pd.DataFrame([r for r in latest_rows if r["ticker"] == ticker])
        ticker_latest.to_csv(settings.reports_dir / f"{ticker}_latest_predictions.csv", index=False)
        logger.info("%s: best model on validation = %s", ticker, best)

    if not all_metrics:
        raise ValueError("No ticker had enough data to train models.\n"
                         + "\n".join(f"  {t}: {e}" for t, e in failed.items()))

    metrics = pd.concat(all_metrics, ignore_index=True)
    latest = pd.DataFrame(latest_rows)
    report_path = None
    if write_summary:
        figures.append(plot_skill_overview(metrics,
                                           settings.figures_dir / "all_skill_vs_naive.png"))
        # 8. Reports
        report_path = write_reports(metrics, latest, eda_summary, cleaning, settings,
                                    update_readme=update_readme)
    return PipelineResult(metrics=metrics, latest=latest, eda_summary=eda_summary,
                          best_models=best_models, failed=failed, figures=figures,
                          report_path=report_path)


__all__ = ["run_pipeline", "PipelineResult", "NAIVE"]
