"""
Central configuration for StockSense AI.

Every setting that you might want to change (tickers, how many years of data,
train/validation/test split sizes, where files are saved) lives here, so you
never have to hunt through the code to change it.

All paths are built relative to the project folder, so the project works
wherever you put it on your Mac (no hard-coded "/Users/..." paths).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# The project root is the folder that contains this "src" folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default stocks analysed by the pipeline. Change this list to analyse others,
# or pass tickers on the command line:  python main.py --tickers AAPL TSLA
DEFAULT_TICKERS: list[str] = ["AAPL", "MSFT", "NVDA"]

# Fixed seed so Random Forest / Gradient Boosting results are reproducible.
RANDOM_STATE = 42


@dataclass
class Settings:
    """All run-time settings for one pipeline run."""

    tickers: list[str] = field(default_factory=lambda: list(DEFAULT_TICKERS))

    # How many years of daily history to download.
    years: int = 5

    # Re-use a downloaded CSV if it is younger than this (avoids repeated downloads).
    cache_max_age_hours: float = 24.0

    # What the models learn to predict internally:
    #   "return" -> next-day % return, converted back into a next-day closing price
    #               (recommended: lets tree models handle prices they never saw).
    #   "price"  -> next-day closing price directly.
    # Either way, every model is EVALUATED on the next-day closing price in dollars.
    target_mode: str = "return"

    # Chronological split: first 70% train, next 15% validation, last 15% test.
    train_frac: float = 0.70
    val_frac: float = 0.15

    # Number of folds for time-series cross-validation during tuning.
    cv_splits: int = 4

    # Whether to run the (small) hyper-parameter search.
    tune: bool = True

    random_state: int = RANDOM_STATE

    # Root folder for all inputs/outputs (tests point this at a temporary folder).
    project_root: Path = PROJECT_ROOT

    # ------------------------------------------------------------------ paths
    @property
    def raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def figures_dir(self) -> Path:
        return self.project_root / "outputs" / "figures"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "outputs" / "reports"

    def ensure_dirs(self) -> None:
        """Create every output folder if it does not exist yet."""
        for d in (self.raw_dir, self.processed_dir, self.models_dir,
                  self.figures_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

    def validate(self) -> None:
        """Fail early with a clear message if a setting makes no sense."""
        if self.target_mode not in {"return", "price"}:
            raise ValueError("target_mode must be 'return' or 'price'.")
        if not 0 < self.train_frac < 1 or not 0 < self.val_frac < 1:
            raise ValueError("train_frac and val_frac must be between 0 and 1.")
        if self.train_frac + self.val_frac >= 1:
            raise ValueError("train_frac + val_frac must leave room for a test set.")
        if self.years < 2:
            raise ValueError("Use at least 2 years of data so every split has enough rows.")
        if not self.tickers:
            raise ValueError("Provide at least one ticker.")
