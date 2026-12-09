"""
Model evaluation: metrics, best-model selection and evaluation charts.

Metrics (all computed on the next-day CLOSING PRICE in dollars)
---------------------------------------------------------------
* MAE   - Mean Absolute Error: average size of the error in $. Easy to explain.
* RMSE  - Root Mean Squared Error: like MAE but punishes big misses more.
* R²    - share of price variation "explained". WARNING: for prices this is
          almost always ~0.99, even for the naive "no change" guess, because
          tomorrow's price is always close to today's. A high R² alone proves nothing.
* MAPE  - Mean Absolute Percentage Error. Safe here because prices are never 0.
* Return R²         - R² of the implied % move vs the actual % move. This is the
                      honest test of skill: the naive model scores 0 by construction
                      (or slightly below), and anything above 0 is genuine signal.
* Direction accuracy - how often the predicted up/down move had the right sign.
* Skill vs naive     - % reduction in MAE compared with the naive baseline.
                      Positive = better than "no change"; negative = worse.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import visualization as viz
from src.config import Settings
from src.feature_engineering import TARGET_PRICE
from src.model_training import NAIVE, TrainingOutput

logger = logging.getLogger(__name__)

METRIC_COLUMNS = ["MAE", "RMSE", "R2", "MAPE_pct", "Return_R2",
                  "Direction_accuracy_pct", "Skill_vs_naive_pct"]


# -------------------------------------------------------------------- metrics
def regression_metrics(actual: pd.Series, predicted: pd.Series,
                       close_today: pd.Series) -> dict[str, float]:
    """All metrics for one set of next-day close predictions."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    today = np.asarray(close_today, dtype=float)

    actual_ret = actual / today - 1
    pred_ret = predicted / today - 1
    moved = np.abs(pred_ret) > 1e-12          # the naive model never predicts a move
    direction = (np.mean(np.sign(pred_ret[moved]) == np.sign(actual_ret[moved])) * 100
                 if moved.any() else np.nan)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "MAPE_pct": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
        "Return_R2": float(r2_score(actual_ret, pred_ret)),
        "Direction_accuracy_pct": float(direction),
    }


def evaluate(output: TrainingOutput) -> pd.DataFrame:
    """Metrics for every model on the validation and test sets."""
    rows = []
    for split_name, split_df, attr in [("validation", output.val, "val_pred"),
                                       ("test", output.test, "test_pred")]:
        naive_mae = None
        split_rows = []
        for name, res in output.results.items():
            pred = getattr(res, attr)
            m = regression_metrics(split_df[TARGET_PRICE], pred, split_df["close"])
            if name == NAIVE:
                naive_mae = m["MAE"]
            split_rows.append({"ticker": output.ticker, "model": name, "split": split_name,
                               "params": res.params or "", "cv_mae": res.cv_mae, **m})
        for r in split_rows:
            r["Skill_vs_naive_pct"] = (1 - r["MAE"] / naive_mae) * 100 if naive_mae else np.nan
        rows += split_rows
    return pd.DataFrame(rows)


def select_best_model(metrics: pd.DataFrame) -> str:
    """
    Best model = lowest MAE on the VALIDATION set (never the test set, which must
    stay untouched until the very end). The naive baseline is excluded.
    """
    val = metrics[(metrics["split"] == "validation") & (metrics["model"] != NAIVE)]
    return str(val.sort_values("MAE").iloc[0]["model"])


def predictions_frame(output: TrainingOutput) -> pd.DataFrame:
    """Test-set predictions from every model, side by side, for the CSV export."""
    df = pd.DataFrame({
        "close_today": output.test["close"],
        "actual_next_close": output.test[TARGET_PRICE],
    })
    for name, res in output.results.items():
        df[f"pred_{name.lower().replace(' ', '_')}"] = res.test_pred
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------- plots
def plot_actual_vs_predicted(output: TrainingOutput, best: str, path: Path) -> Path:
    test = output.test
    actual = test[TARGET_PRICE]
    dates = test.index + pd.tseries.offsets.BDay(1)    # the day each prediction is FOR
    fig, (ax1, ax2) = viz.new_figure(2, 1, figsize=(13, 9),
                                     gridspec_kw={"height_ratios": [3, 2]})

    ax1.plot(dates, actual, color=viz.TEXT, lw=2.0, label="Actual close", zorder=5)
    for name, res in output.results.items():
        style = {"ls": "--", "lw": 1.0, "alpha": 0.8} if name == NAIVE else {"lw": 1.2, "alpha": 0.9}
        ax1.plot(dates, res.test_pred, color=viz.model_color(name), label=name, **style)
    ax1.set_ylabel("Price (USD)")
    viz.currency_axis(ax1)
    viz.format_date_axis(ax1)
    ax1.legend(loc="upper left", ncol=3)
    ax1.set_title("Full test period: all models", loc="left")

    zoom = slice(-60, None)
    ax2.plot(dates[zoom], actual.iloc[zoom], color=viz.TEXT, lw=2, marker="o", ms=3,
             label="Actual close", zorder=5)
    ax2.plot(dates[zoom], output.results[best].test_pred.iloc[zoom],
             color=viz.model_color(best), lw=1.6, marker="o", ms=3, label=f"{best} (best)")
    ax2.plot(dates[zoom], output.results[NAIVE].test_pred.iloc[zoom],
             color=viz.model_color(NAIVE), lw=1.2, ls="--", label=NAIVE)
    ax2.set_ylabel("Price (USD)")
    viz.currency_axis(ax2)
    viz.format_date_axis(ax2)
    ax2.legend(loc="upper left", ncol=3)
    ax2.set_title("Zoom: last 60 test days", loc="left")

    viz.add_header(fig, f"{output.ticker} · Actual vs Predicted Next-Day Close",
                   f"Out-of-sample test period {test.index[0]:%d %b %Y} – "
                   f"{test.index[-1]:%d %b %Y}  ·  models never saw these days during training")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_error_distribution(output: TrainingOutput, path: Path) -> Path:
    actual = output.test[TARGET_PRICE]
    fig, ax = viz.new_figure(figsize=(12, 6))
    errors = {name: res.test_pred - actual for name, res in output.results.items()}
    lim = np.nanpercentile(np.abs(np.concatenate([e.values for e in errors.values()])), 99)
    bins = np.linspace(-lim, lim, 36)
    for name, err in errors.items():
        ax.hist(err, bins=bins, histtype="step", lw=1.8, density=True,
                color=viz.model_color(name), label=f"{name}  (MAE {viz.money(err.abs().mean())})")
    ax.axvline(0, color=viz.TEXT, lw=0.8, ls="--")
    viz.currency_axis(ax, axis="x")
    ax.set_xlabel("Prediction error (predicted − actual)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left")
    viz.add_header(fig, f"{output.ticker} · Prediction Error Distribution (test set)",
                   "Narrower and centred on $0 is better. Similar shapes = similar skill.")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_residuals(output: TrainingOutput, best: str, path: Path) -> Path:
    test = output.test
    actual = test[TARGET_PRICE]
    pred = output.results[best].test_pred
    resid = actual - pred
    naive_err = (actual - output.results[NAIVE].test_pred).abs()
    color = viz.model_color(best)

    fig = viz.new_figure(figsize=(13, 9))[0]
    fig.clf()
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    ax1.bar(test.index, resid, color=np.where(resid >= 0, viz.GREEN, viz.RED), width=1.0, alpha=0.8)
    ax1.axhline(0, color=viz.MUTED, lw=0.8)
    viz.currency_axis(ax1)
    viz.format_date_axis(ax1)
    ax1.set_ylabel("Residual (actual − predicted)")
    ax1.set_title(f"{best}: residuals over time (green = under-predicted)", loc="left")

    ax2.scatter(pred, resid, s=12, color=color, alpha=0.6, edgecolor="none")
    ax2.axhline(0, color=viz.MUTED, lw=0.8)
    viz.currency_axis(ax2, axis="x")
    viz.currency_axis(ax2)
    ax2.set_xlabel("Predicted close")
    ax2.set_ylabel("Residual")
    ax2.set_title("Residuals vs predicted (should look like random noise)", loc="left")

    window = 20
    ax3.plot(test.index, resid.abs().rolling(window).mean(), color=color, lw=1.6, label=best)
    ax3.plot(test.index, naive_err.rolling(window).mean(), color=viz.model_color(NAIVE),
             lw=1.4, ls="--", label=NAIVE)
    viz.currency_axis(ax3)
    viz.format_date_axis(ax3)
    ax3.set_ylabel(f"{window}-day rolling MAE")
    ax3.set_title("Rolling error: best model vs naive", loc="left")
    ax3.legend(loc="upper left")

    viz.add_header(fig, f"{output.ticker} · Residual Analysis · {best}",
                   "Residuals = what the model got wrong. Patterns here mean there is "
                   "structure the model failed to capture.")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_model_comparison(metrics: pd.DataFrame, ticker: str, path: Path) -> Path:
    test = metrics[(metrics["ticker"] == ticker) & (metrics["split"] == "test")]
    test = test.sort_values("MAE", ascending=False).reset_index(drop=True)
    naive_mae = float(test.loc[test["model"] == NAIVE, "MAE"].iloc[0])
    fig, (ax1, ax2) = viz.new_figure(1, 2, figsize=(13, 5.5),
                                     gridspec_kw={"width_ratios": [1.1, 1]})
    y = np.arange(len(test))
    colors = [viz.model_color(m) for m in test["model"]]

    # Left: MAE in dollars, with RMSE noted next to each bar.
    ax1.barh(y, test["MAE"], color=colors, alpha=0.9, height=0.6)
    ax1.set_yticks(y, test["model"])
    ax1.grid(axis="y", visible=False)
    viz.currency_axis(ax1, axis="x")
    ax1.set_xlabel("Test MAE (lower is better)")
    ax1.axvline(naive_mae, color=viz.TEXT, lw=1, ls="--")
    for yi, (mae, rmse) in enumerate(zip(test["MAE"], test["RMSE"])):
        ax1.text(mae, yi, f"  {viz.money(mae)}  (RMSE {viz.money(rmse)})", va="center",
                 fontsize=9, color=viz.TEXT)
    ax1.set_xlim(0, test["MAE"].max() * 1.45)
    ax1.set_title("Average error in dollars (dashed line = naive)", loc="left")

    # Right: improvement over the naive baseline in %.
    skill = test["Skill_vs_naive_pct"]
    ax2.barh(y, skill, color=[viz.GREEN if v > 0 else viz.RED for v in skill],
             alpha=0.85, height=0.6)
    ax2.axvline(0, color=viz.TEXT, lw=1)
    ax2.set_yticks(y, [""] * len(y))
    ax2.grid(axis="y", visible=False)
    lim = max(abs(skill).max() * 1.6, 0.5)
    ax2.set_xlim(-lim, lim)
    viz.points_percent_axis(ax2, axis="x")
    ax2.set_xlabel("MAE improvement vs naive (higher is better)")
    for yi, v in enumerate(skill):
        ax2.text(v, yi, f" {v:+.2f}% " if v != 0 else "  baseline", va="center",
                 ha="left" if v >= 0 else "right", fontsize=9, color=viz.TEXT)
    ax2.set_title("Skill vs naive 'no change' forecast", loc="left")

    viz.add_header(fig, f"{ticker} · Model Performance Comparison",
                   "Out-of-sample test set. A model only adds value if it beats the naive "
                   "'tomorrow = today' forecast.")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_feature_importance(output: TrainingOutput, best: str, path: Path) -> Path | None:
    imp = output.results[best].importances
    if imp is None:
        return None
    imp = imp.head(15).iloc[::-1]
    fig, ax = viz.new_figure(figsize=(11, 6.5))
    ax.barh([c.replace("_", " ") for c in imp.index], imp.values,
            color=viz.model_color(best), alpha=0.9, height=0.65)
    ax.grid(axis="y", visible=False)
    viz.percent_axis(ax, axis="x")
    ax.set_xlabel("Relative importance")
    kind = ("share of total split importance" if best != "Linear Regression"
            else "share of total |standardised coefficient|")
    viz.add_header(fig, f"{output.ticker} · What the {best} model relies on",
                   f"Top features ({kind}). Importance shows reliance, not that the "
                   "feature truly predicts the future.")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


def plot_skill_overview(metrics: pd.DataFrame, path: Path) -> Path:
    """One chart summarising every model on every ticker vs the naive baseline."""
    test = metrics[(metrics["split"] == "test") & (metrics["model"] != NAIVE)]
    pivot = test.pivot(index="ticker", columns="model", values="Skill_vs_naive_pct")
    order = [m for m in viz.MODEL_COLORS if m in pivot.columns]
    pivot = pivot[order + [m for m in pivot.columns if m not in order]]
    fig, ax = viz.new_figure(figsize=(12, 6))
    n_models = len(pivot.columns)
    width = 0.8 / n_models
    x = np.arange(len(pivot.index))
    for i, model in enumerate(pivot.columns):
        vals = pivot[model].values
        ax.bar(x + i * width - 0.4 + width / 2, vals, width=width * 0.92,
               color=viz.model_color(model), label=model, alpha=0.92)
        for xi, v in zip(x, vals):
            ax.text(xi + i * width - 0.4 + width / 2, v, f"{v:+.1f}%", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8, color=viz.TEXT)
    ax.axhline(0, color=viz.TEXT, lw=1)
    ax.set_xticks(x, pivot.index)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("MAE improvement vs naive baseline")
    viz.points_percent_axis(ax)
    ax.margins(y=0.25)
    ax.legend(loc="upper left", ncol=n_models)
    viz.add_header(fig, "All Stocks · Skill vs Naive Baseline (test set)",
                   "Above 0 = the model beat 'tomorrow = today'. Below 0 = it did worse "
                   "than doing nothing clever.")
    viz.finish_layout(fig)
    return viz.save_figure(fig, path)


# --------------------------------------------------------------------- runner
def run_evaluation(output: TrainingOutput, settings: Settings) -> tuple[pd.DataFrame, str, list[Path]]:
    """Compute metrics, save CSVs and charts for one ticker."""
    settings.ensure_dirs()
    t = output.ticker
    metrics = evaluate(output)
    best = select_best_model(metrics)
    metrics["is_best"] = metrics["model"] == best

    metrics.to_csv(settings.reports_dir / f"{t}_metrics.csv", index=False)
    predictions_frame(output).to_csv(settings.reports_dir / f"{t}_test_predictions.csv")

    fig_dir = settings.figures_dir
    paths = [
        plot_actual_vs_predicted(output, best, fig_dir / f"{t}_07_actual_vs_predicted.png"),
        plot_error_distribution(output, fig_dir / f"{t}_08_error_distribution.png"),
        plot_residuals(output, best, fig_dir / f"{t}_09_residuals.png"),
        plot_model_comparison(metrics, t, fig_dir / f"{t}_10_model_comparison.png"),
    ]
    imp_path = plot_feature_importance(output, best, fig_dir / f"{t}_11_feature_importance.png")
    if imp_path:
        paths.append(imp_path)
    return metrics, best, paths
