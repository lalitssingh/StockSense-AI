"""
Automated tests for StockSense AI.

Run with:   python -m pytest

They check the most important (and most error-prone) parts of the pipeline:
no look-ahead leakage, correct targets, chronological splits, metrics,
graceful download failures, and a complete end-to-end run (offline).
"""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from src.config import Settings
from src.data_collection import DataDownloadError, load_stock_data, normalise_ticker
from src.feature_engineering import (PRICE_MODE_FEATURES, RETURN_MODE_FEATURES, TARGET_PRICE,
                                     TARGET_RETURN, build_features, compute_macd, compute_rsi,
                                     split_labelled_and_latest)
from src.model_evaluation import regression_metrics, select_best_model
from src.model_training import NAIVE, NaiveBaseline, chronological_split, to_price
from src.pipeline import run_pipeline
from src.preprocessing import clean_stock_data


# ------------------------------------------------------------- data collection
def test_normalise_ticker_cleans_and_validates():
    assert normalise_ticker(" aapl ") == "AAPL"
    assert normalise_ticker("brk-b") == "BRK-B"
    with pytest.raises(ValueError):
        normalise_ticker("not a ticker!")


def test_download_failure_without_cache_raises(tmp_path):
    settings = Settings(project_root=tmp_path)

    def broken(ticker, years):
        raise ConnectionError("no internet")

    with pytest.raises(DataDownloadError):
        load_stock_data("AAPL", settings, downloader=broken)
    # Nothing fabricated: no file was written.
    assert not (settings.raw_dir / "AAPL.csv").exists()


def test_download_failure_falls_back_to_stale_cache(tmp_path, fake_downloader):
    settings = Settings(project_root=tmp_path, cache_max_age_hours=0)
    load_stock_data("AAPL", settings, downloader=fake_downloader)  # creates the cache

    def broken(ticker, years):
        raise ConnectionError("no internet")

    df, source = load_stock_data("AAPL", settings, downloader=broken)
    assert source == "stale-cache" and len(df) > 0


def test_fresh_cache_avoids_new_download(tmp_path, fake_downloader):
    settings = Settings(project_root=tmp_path, cache_max_age_hours=24)
    _, first = load_stock_data("MSFT", settings, downloader=fake_downloader)
    calls = []

    def counting(ticker, years):
        calls.append(ticker)
        return fake_downloader(ticker, years)

    _, second = load_stock_data("MSFT", settings, downloader=counting)
    assert first == "download" and second == "cache" and calls == []


# --------------------------------------------------------------- preprocessing
def test_cleaning_sorts_dedupes_and_forward_fills(ohlcv):
    messy = ohlcv.iloc[:200].copy()
    messy.iloc[50, messy.columns.get_loc("Close")] = np.nan
    messy.iloc[60, messy.columns.get_loc("Open")] = -5          # impossible price
    messy = pd.concat([messy, messy.iloc[[10]]]).sample(frac=1, random_state=1)  # dup + shuffle

    clean, report = clean_stock_data(messy)
    assert clean.index.is_monotonic_increasing
    assert not clean.index.duplicated().any()
    assert report["duplicates_removed"] == 1
    assert clean.isna().sum().sum() == 0
    # The missing close was filled with the PREVIOUS day's close (never the next one).
    assert clean["Close"].iloc[50] == pytest.approx(clean["Close"].iloc[49])


def test_cleaning_never_backfills(ohlcv):
    df = ohlcv.iloc[:100].copy()
    df.iloc[0, df.columns.get_loc("Close")] = np.nan
    clean, report = clean_stock_data(df)
    assert clean.index[0] == df.index[1]   # first row dropped, not back-filled
    assert report["rows_dropped"] == 1


# --------------------------------------------------------- feature engineering
def test_target_is_next_day_close(ohlcv):
    feats = build_features(ohlcv)
    assert feats[TARGET_PRICE].iloc[:-1].tolist() == ohlcv["Close"].iloc[1:].tolist()
    assert np.isnan(feats[TARGET_PRICE].iloc[-1])
    expected_ret = ohlcv["Close"].iloc[1:].values / ohlcv["Close"].iloc[:-1].values - 1
    np.testing.assert_allclose(feats[TARGET_RETURN].iloc[:-1].values, expected_ret)


def test_features_do_not_use_future_information(ohlcv):
    """Changing prices AFTER day k must not change any feature on or before day k."""
    k = 700
    base = build_features(ohlcv)
    altered = ohlcv.copy()
    altered.iloc[k + 1:, :5] *= 3.0          # wildly different future
    changed = build_features(altered)
    cols = sorted(set(PRICE_MODE_FEATURES) | set(RETURN_MODE_FEATURES))
    pd.testing.assert_frame_equal(base[cols].iloc[:k + 1], changed[cols].iloc[:k + 1])


def test_rsi_and_macd_are_well_formed(ohlcv):
    rsi = compute_rsi(ohlcv["Close"]).dropna()
    assert rsi.between(0, 100).all()
    macd, signal, hist = compute_macd(ohlcv["Close"])
    np.testing.assert_allclose((macd - signal).dropna(), hist.dropna())


def test_split_labelled_and_latest(ohlcv):
    feats = build_features(ohlcv)
    labelled, latest = split_labelled_and_latest(feats, "return")
    assert len(latest) == 1 and latest.index[0] == ohlcv.index[-1]
    assert labelled[RETURN_MODE_FEATURES + [TARGET_PRICE]].notna().all().all()
    assert labelled.index.max() < latest.index[0]


# ------------------------------------------------------------- model training
def test_chronological_split_has_no_overlap_or_shuffling(ohlcv):
    df = build_features(ohlcv).dropna()
    train, val, test = chronological_split(df, 0.7, 0.15)
    assert train.index.max() < val.index.min() < val.index.max() < test.index.min()
    assert len(train) + len(val) + len(test) == len(df)


def test_naive_baseline_predicts_today_close(ohlcv):
    feats = build_features(ohlcv).dropna()
    for mode in ("return", "price"):
        raw = NaiveBaseline(mode).fit(feats).predict(feats)
        np.testing.assert_allclose(to_price(raw, feats["close"], mode), feats["close"])


def test_split_refuses_tiny_datasets(ohlcv):
    with pytest.raises(ValueError):
        chronological_split(ohlcv.iloc[:80], 0.7, 0.15)


# ----------------------------------------------------------------- evaluation
def test_regression_metrics_known_values():
    actual = pd.Series([101.0, 99.0, 102.0, 100.0])
    today = pd.Series([100.0, 100.0, 100.0, 100.0])
    perfect = regression_metrics(actual, actual, today)
    assert perfect["MAE"] == 0 and perfect["RMSE"] == 0 and perfect["R2"] == 1
    assert perfect["Direction_accuracy_pct"] == 100

    naive = regression_metrics(actual, today, today)
    assert naive["MAE"] == pytest.approx(1.0)
    assert naive["MAPE_pct"] == pytest.approx(np.mean([1 / 101, 1 / 99, 2 / 102, 0]) * 100)
    assert np.isnan(naive["Direction_accuracy_pct"])   # naive never predicts a move


def test_best_model_is_chosen_on_validation_not_test():
    metrics = pd.DataFrame([
        {"model": NAIVE, "split": "validation", "MAE": 1.0},
        {"model": "A", "split": "validation", "MAE": 2.0},
        {"model": "B", "split": "validation", "MAE": 1.5},
        {"model": "A", "split": "test", "MAE": 0.1},     # A looks best on test...
        {"model": "B", "split": "test", "MAE": 3.0},
    ])
    assert select_best_model(metrics) == "B"           # ...but selection ignores the test set


# ---------------------------------------------------------------- end to end
README_TEMPLATE = "# Test\n\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n\nfooter\n"


def test_full_pipeline_runs_offline(tmp_path, fake_downloader):
    (tmp_path / "README.md").write_text(README_TEMPLATE)
    settings = Settings(tickers=["AAA", "BBB"], project_root=tmp_path, tune=False)
    result = run_pipeline(settings, downloader=fake_downloader)

    models = set(result.metrics["model"])
    assert {NAIVE, "Linear Regression", "Random Forest", "Gradient Boosting"} <= models
    assert set(result.metrics["split"]) == {"validation", "test"}
    assert set(result.best_models) == {"AAA", "BBB"}
    assert result.latest["is_best"].sum() == 2

    # Every expected output exists.
    for name in ["all_metrics.csv", "latest_predictions.csv", "performance_report.md",
                 "eda_summary.csv", "run_metadata.json", "AAA_metrics.csv",
                 "AAA_test_predictions.csv", "AAA_latest_predictions.csv",
                 "AAA_eda_summary.csv"]:
        assert (settings.reports_dir / name).exists(), name
    figs = {p.name for p in settings.figures_dir.glob("*.png")}
    for name in ["AAA_01_price_volume.png", "AAA_06_correlation_heatmap.png",
                 "AAA_07_actual_vs_predicted.png", "AAA_09_residuals.png",
                 "comparison_01_growth.png", "all_skill_vs_naive.png"]:
        assert name in figs, name
    assert any(settings.models_dir.glob("AAA_random_forest.joblib"))

    readme = (tmp_path / "README.md").read_text()
    assert "old" not in readme and "Best model per stock" in readme and "footer" in readme


def test_pipeline_with_tuning_and_price_mode(tmp_path, fake_downloader):
    settings = Settings(tickers=["CCC"], project_root=tmp_path, tune=True,
                        cv_splits=2, target_mode="price")
    result = run_pipeline(settings, downloader=fake_downloader, update_readme=False)
    rf = result.metrics[(result.metrics["model"] == "Random Forest")].iloc[0]
    assert rf["params"] and rf["cv_mae"] > 0


def test_pipeline_fails_clearly_when_no_data(tmp_path):
    def broken(ticker, years):
        raise ConnectionError("offline")

    with pytest.raises(DataDownloadError):
        run_pipeline(Settings(tickers=["AAPL"], project_root=tmp_path), downloader=broken)


def test_single_ticker_mode_keeps_existing_summary(tmp_path, fake_downloader):
    """The dashboard's 'add a ticker' run must not overwrite the main run's summary files."""
    run_pipeline(Settings(tickers=["AAA", "BBB"], project_root=tmp_path, tune=False),
                 downloader=fake_downloader, update_readme=False)
    before = (tmp_path / "outputs" / "reports" / "all_metrics.csv").read_text()
    result = run_pipeline(Settings(tickers=["CCC"], project_root=tmp_path, tune=False),
                          downloader=fake_downloader, write_summary=False)
    assert result.report_path is None
    assert (tmp_path / "outputs" / "reports" / "all_metrics.csv").read_text() == before
    assert (tmp_path / "outputs" / "reports" / "CCC_metrics.csv").exists()


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        Settings(target_mode="banana").validate()
    with pytest.raises(ValueError):
        Settings(train_frac=0.9, val_frac=0.2).validate()
