"""
StockSense AI — run the complete pipeline with one command.

    python main.py                          # AAPL, MSFT, NVDA with default settings
    python main.py --tickers AAPL TSLA      # choose your own stocks
    python main.py --refresh                # ignore the cache and re-download
    python main.py --target-mode price      # models predict price directly (for comparison)
    python main.py --no-tune                # skip hyper-parameter search (faster)

Results are written to outputs/ and models/, and the README results section is refreshed.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
import time

# Draw charts to files without opening windows. Must be set before matplotlib is imported.
os.environ.setdefault("MPLBACKEND", "Agg")

REQUIRED = {"pandas": "pandas", "numpy": "numpy", "sklearn": "scikit-learn",
            "matplotlib": "matplotlib", "seaborn": "seaborn", "joblib": "joblib",
            "yfinance": "yfinance"}
OPTIONAL = {"xgboost": "XGBoost model", "streamlit": "the dashboard", "plotly": "the dashboard"}


def check_dependencies() -> None:
    """Stop with a helpful message if a required package is missing."""
    missing = []
    for module, package in REQUIRED.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        print("\n❌ Missing required packages: " + ", ".join(missing))
        print("   Activate your virtual environment and run:  pip install -r requirements.txt\n")
        sys.exit(1)
    for module, purpose in OPTIONAL.items():
        try:
            importlib.import_module(module)
        except Exception:
            print(f"ℹ️  Optional package '{module}' not available ({purpose} will be skipped).")


def parse_args(argv=None) -> argparse.Namespace:
    from src.config import DEFAULT_TICKERS
    p = argparse.ArgumentParser(description="StockSense AI — stock price prediction pipeline")
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                   help=f"Ticker symbols (default: {' '.join(DEFAULT_TICKERS)})")
    p.add_argument("--years", type=int, default=5, help="Years of history to download (default 5)")
    p.add_argument("--refresh", action="store_true", help="Re-download even if cached data exists")
    p.add_argument("--target-mode", choices=["return", "price"], default="return",
                   help="What models learn to predict internally (default: return)")
    p.add_argument("--no-tune", action="store_true", help="Skip hyper-parameter tuning")
    p.add_argument("--no-readme", action="store_true", help="Do not update README results")
    return p.parse_args(argv)


def main(argv=None) -> int:
    check_dependencies()
    args = parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    # Keep third-party libraries quiet.
    for noisy in ("yfinance", "urllib3", "peewee", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from src.config import Settings
    from src.data_collection import DataDownloadError
    from src.pipeline import run_pipeline

    from src.data_collection import normalise_ticker
    try:
        tickers = list(dict.fromkeys(normalise_ticker(t) for t in args.tickers))
    except ValueError as exc:
        print(f"\n❌ {exc}\n")
        return 3
    settings = Settings(tickers=tickers, years=args.years,
                        target_mode=args.target_mode, tune=not args.no_tune)

    print("\n📈 StockSense AI — running pipeline for: " + ", ".join(settings.tickers) + "\n")
    start = time.time()
    try:
        result = run_pipeline(settings, refresh=args.refresh,
                              update_readme=not args.no_readme)
    except DataDownloadError as exc:
        print(f"\n❌ Data could not be loaded.\n{exc}\n")
        return 2
    except ValueError as exc:
        print(f"\n❌ {exc}\n")
        return 3

    test = result.metrics[(result.metrics["split"] == "test") & result.metrics["is_best"]]
    naive = result.metrics[(result.metrics["split"] == "test") &
                           (result.metrics["model"] == "Naive Baseline")].set_index("ticker")
    print("\n" + "=" * 78)
    print(f"{'Ticker':<8}{'Best model':<20}{'Test MAE':>10}{'Naive MAE':>11}"
          f"{'Skill':>9}{'Forecast':>12}")
    print("-" * 78)
    for _, r in test.iterrows():
        fc = result.latest[(result.latest["ticker"] == r["ticker"]) & result.latest["is_best"]]
        fc_text = f"${fc['predicted_next_close'].iloc[0]:,.2f}" if not fc.empty else "n/a"
        print(f"{r['ticker']:<8}{r['model']:<20}{r['MAE']:>10.2f}"
              f"{naive.loc[r['ticker'], 'MAE']:>11.2f}{r['Skill_vs_naive_pct']:>+8.2f}%"
              f"{fc_text:>12}")
    print("=" * 78)
    if result.failed:
        print("\n⚠️  Some tickers were skipped:")
        for t, e in result.failed.items():
            print(f"   {t}: {e}")
    print(f"\n✅ Done in {time.time() - start:.0f}s. {len(result.figures)} charts saved to "
          f"outputs/figures/, report at {result.report_path.relative_to(settings.project_root)}")
    print("   Launch the dashboard with:  streamlit run dashboard/app.py\n")
    print("   Educational project — not investment advice.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
