"""
Reporting: turn the results of a pipeline run into files people can read.

Creates in outputs/reports/:
  * all_metrics.csv            - every metric, every model, every ticker
  * latest_predictions.csv     - next-trading-day forecast from each ticker's best model
  * performance_report.md      - a readable summary of the run
  * run_metadata.json          - settings and dates of the run (used by the dashboard)
and refreshes the "Results" section of README.md between the RESULTS markers.

Nothing in these reports is written by hand: every number comes from the run.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import Settings
from src.model_training import NAIVE

logger = logging.getLogger(__name__)

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"

DISCLAIMER = ("These figures are an educational, out-of-sample backtest. They are not "
              "investment advice and do not imply future profitability.")


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependencies)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row.values) + " |")
    return "\n".join(lines)


def best_model_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker: the validation-selected best model and its TEST results."""
    rows = []
    for ticker, grp in metrics.groupby("ticker", sort=False):
        test = grp[grp["split"] == "test"].set_index("model")
        best = grp.loc[grp["is_best"], "model"].iloc[0]
        b, n = test.loc[best], test.loc[NAIVE]
        rows.append({
            "Ticker": ticker,
            "Best model (chosen on validation)": best,
            "Test MAE": f"${b['MAE']:.2f}",
            "Naive MAE": f"${n['MAE']:.2f}",
            "Skill vs naive": f"{b['Skill_vs_naive_pct']:+.2f}%",
            "Test RMSE": f"${b['RMSE']:.2f}",
            "Price R²": f"{b['R2']:.4f}",
            "Naive price R²": f"{n['R2']:.4f}",
            "Return R²": f"{b['Return_R2']:.4f}",
            "Direction accuracy": (f"{b['Direction_accuracy_pct']:.1f}%"
                                   if pd.notna(b["Direction_accuracy_pct"]) else "n/a"),
            "Beats naive?": "Yes" if b["MAE"] < n["MAE"] else "No",
        })
    return pd.DataFrame(rows)


def full_test_table(metrics: pd.DataFrame) -> pd.DataFrame:
    test = metrics[metrics["split"] == "test"].copy()
    out = pd.DataFrame({
        "Ticker": test["ticker"],
        "Model": test["model"] + test["is_best"].map({True: " ★", False: ""}),
        "MAE": test["MAE"].map("${:.2f}".format),
        "RMSE": test["RMSE"].map("${:.2f}".format),
        "R²": test["R2"].map("{:.4f}".format),
        "MAPE": test["MAPE_pct"].map("{:.2f}%".format),
        "Return R²": test["Return_R2"].map("{:.4f}".format),
        "Direction": test["Direction_accuracy_pct"].map(
            lambda v: "n/a" if pd.isna(v) else f"{v:.1f}%"),
        "Skill vs naive": test["Skill_vs_naive_pct"].map("{:+.2f}%".format),
    })
    return out


def latest_predictions_table(latest: pd.DataFrame) -> pd.DataFrame:
    """Forecast table showing only each ticker's best model."""
    if latest.empty:
        return pd.DataFrame({"Note": ["No forecast available (no unlabelled latest row)."]})
    latest = latest[latest["is_best"]]
    return pd.DataFrame({
        "Ticker": latest["ticker"],
        "Data as of": latest["as_of_date"],
        "Last close": latest["last_close"].map("${:,.2f}".format),
        "Model": latest["model"],
        "Next-day forecast": latest["predicted_next_close"].map("${:,.2f}".format),
        "Implied move": latest["implied_change_pct"].map("{:+.2f}%".format),
    })


def key_findings(metrics: pd.DataFrame) -> list[str]:
    """Plain-English findings generated from the numbers (not written by hand)."""
    test = metrics[(metrics["split"] == "test") & (metrics["model"] != NAIVE)]
    naive = metrics[(metrics["split"] == "test") & (metrics["model"] == NAIVE)].set_index("ticker")
    beat = int((test["Skill_vs_naive_pct"] > 0).sum())
    findings = [
        f"{beat} of {len(test)} model/stock combinations achieved a lower test MAE than the "
        "naive 'tomorrow = today' baseline.",
    ]
    best_rows = metrics[(metrics["split"] == "test") & metrics["is_best"]]
    for _, r in best_rows.iterrows():
        findings.append(
            f"{r['ticker']}: the validation-selected {r['model']} scored a test MAE of "
            f"${r['MAE']:.2f} vs ${naive.loc[r['ticker'], 'MAE']:.2f} for the naive baseline "
            f"({r['Skill_vs_naive_pct']:+.2f}%)."
        )
    findings.append(
        f"The naive baseline alone reaches a price R² of "
        f"{naive['R2'].min():.3f}–{naive['R2'].max():.3f}, which shows why a high price R² "
        "is not evidence of forecasting skill. Return R² and skill vs naive are the "
        "meaningful measures."
    )
    return findings


def write_reports(all_metrics: pd.DataFrame, latest: pd.DataFrame, eda_summary: pd.DataFrame,
                  cleaning: dict[str, dict], settings: Settings,
                  update_readme: bool = True) -> Path:
    """Write every report file and (optionally) refresh the README results section."""
    settings.ensure_dirs()
    rep = settings.reports_dir
    all_metrics.to_csv(rep / "all_metrics.csv", index=False)
    latest.to_csv(rep / "latest_predictions.csv", index=False)

    run_time = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta = {
        "generated_at": run_time,
        "tickers": list(all_metrics["ticker"].unique()),
        "years": settings.years,
        "target_mode": settings.target_mode,
        "train_frac": settings.train_frac,
        "val_frac": settings.val_frac,
        "tuned": settings.tune,
        "data_cleaning": cleaning,
    }
    (rep / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    summary = best_model_summary(all_metrics)
    lines = [
        "# StockSense AI — Performance Report",
        "",
        f"_Generated automatically on {run_time}. Target: next trading day's closing price "
        f"(models trained in **{settings.target_mode}** mode)._",
        "",
        f"> {DISCLAIMER}",
        "",
        "## Data",
        "",
        markdown_table(eda_summary[["ticker", "start_date", "end_date", "trading_days",
                                    "total_return_pct", "annualised_volatility_pct",
                                    "max_drawdown_pct"]]),
        "",
        "## Key findings",
        "",
        *[f"- {f}" for f in key_findings(all_metrics)],
        "",
        "## Best model per stock (test set)",
        "",
        markdown_table(summary),
        "",
        "## All models (test set) — ★ = best on validation",
        "",
        markdown_table(full_test_table(all_metrics)),
        "",
        "## Latest next-day forecasts",
        "",
        markdown_table(latest_predictions_table(latest)),
        "",
        "_Forecasts use each stock's best model, refitted on all available labelled data._",
        "",
    ]
    report_path = rep / "performance_report.md"
    report_path.write_text("\n".join(lines))

    if update_readme:
        _update_readme(summary, latest, all_metrics, run_time, settings)
    return report_path


def _update_readme(summary: pd.DataFrame, latest: pd.DataFrame, metrics: pd.DataFrame,
                   run_time: str, settings: Settings) -> None:
    readme = settings.project_root / "README.md"
    if not readme.exists():
        return
    text = readme.read_text()
    if README_START not in text or README_END not in text:
        logger.warning("README results markers not found; README not updated.")
        return
    tickers = list(metrics["ticker"].unique())
    first = tickers[0]
    block = [
        README_START,
        f"_Results below were generated automatically by `python main.py` on {run_time}._",
        "",
        "### Best model per stock (out-of-sample test set)",
        "",
        markdown_table(summary),
        "",
        "**Key findings**",
        "",
        *[f"- {f}" for f in key_findings(metrics)],
        "",
        "### Latest next-day forecasts",
        "",
        markdown_table(latest_predictions_table(latest)),
        "",
        f"> {DISCLAIMER}",
        "",
        "### Selected charts",
        "",
        f"![Actual vs predicted](outputs/figures/{first}_07_actual_vs_predicted.png)",
        "",
        "![Skill vs naive](outputs/figures/all_skill_vs_naive.png)",
        "",
        f"![Model comparison](outputs/figures/{first}_10_model_comparison.png)",
        "",
    ]
    if len(tickers) > 1:
        block += ["![Growth comparison](outputs/figures/comparison_01_growth.png)", ""]
    block += [f"Full details: [`outputs/reports/performance_report.md`]"
              f"(outputs/reports/performance_report.md)", README_END]
    before = text.split(README_START)[0]
    after = text.split(README_END, 1)[1]
    readme.write_text(before + "\n".join(block) + after)
    logger.info("README results section updated.")
