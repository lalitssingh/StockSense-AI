"""
Model training: chronological splits, a small hyper-parameter search, and
training of every model.

Models
------
1. Naive Baseline     - "tomorrow's close = today's close". Every real model must beat this.
2. Linear Regression  - a weighted sum of the features (scaled first).
3. Random Forest      - many decision trees averaged together.
4. Gradient Boosting  - trees built one after another, each fixing the last one's errors.
5. XGBoost            - a fast, popular gradient-boosting library (used if installed).

How the data is used (no shuffling, ever)
-----------------------------------------
    |------------- train (70%) -------------|-- validation (15%) --|---- test (15%) ----|
    oldest                                                                         newest

1. TUNE:      hyper-parameters are chosen with TimeSeriesSplit cross-validation on TRAIN only.
2. VALIDATE:  fit on TRAIN, score on VALIDATION -> used to pick the best model.
3. TEST:      refit on TRAIN+VALIDATION, score once on TEST -> the honest, final result.
4. DEPLOY:    refit on ALL labelled data -> saved to models/ and used for the latest forecast.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import Settings
from src.feature_engineering import TARGET_PRICE, TARGET_RETURN, feature_columns

logger = logging.getLogger(__name__)

NAIVE = "Naive Baseline"


class NaiveBaseline(BaseEstimator, RegressorMixin):
    """
    Predicts "no change": tomorrow's close equals today's close.

    In 'return' mode that means a predicted return of 0.
    In 'price' mode it simply returns today's close (the 'close' feature).
    """

    def __init__(self, target_mode: str = "return"):
        self.target_mode = target_mode

    def fit(self, X, y=None):  # nothing to learn
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if self.target_mode == "price":
            return np.asarray(X["close"], dtype=float)
        return np.zeros(len(X))


@dataclass
class ModelSpec:
    """A model plus the (small) grid of hyper-parameters we try for it."""
    name: str
    pipeline: Pipeline
    param_grid: dict = field(default_factory=dict)


@dataclass
class ModelResult:
    """Everything produced for one model on one ticker."""
    name: str
    params: dict
    cv_mae: float | None
    val_pred: pd.Series            # predicted next-day CLOSE on the validation set
    test_pred: pd.Series           # predicted next-day CLOSE on the test set
    production_model: Pipeline     # fitted on all labelled data
    latest_pred: float | None      # forecast for the next (unknown) trading day
    importances: pd.Series | None  # feature importance (trees) or |coefficient| (linear)


@dataclass
class TrainingOutput:
    ticker: str
    target_mode: str
    features: list[str]
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    latest_row: pd.DataFrame
    results: dict[str, ModelResult]


# ------------------------------------------------------------------ helpers
def xgboost_available() -> bool:
    """True if XGBoost can be imported (on macOS it also needs `brew install libomp`)."""
    try:
        import xgboost  # noqa: F401
        return True
    except Exception as exc:  # ImportError, or XGBoostError when libomp is missing
        logger.info("XGBoost not available (%s). It will be skipped.", exc.__class__.__name__)
        return False


def build_model_specs(settings: Settings) -> list[ModelSpec]:
    """The models we train, with small, computationally cheap search grids."""
    rs = settings.random_state
    specs = [
        ModelSpec(NAIVE, Pipeline([("model", NaiveBaseline(settings.target_mode))])),
        ModelSpec("Linear Regression",
                  Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])),
        ModelSpec(
            "Random Forest",
            Pipeline([("model", RandomForestRegressor(
                n_estimators=200, max_depth=6, min_samples_leaf=10,
                random_state=rs, n_jobs=-1))]),
            {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [5, 20]},
        ),
        ModelSpec(
            "Gradient Boosting",
            Pipeline([("model", GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=2,
                subsample=0.8, random_state=rs))]),
            {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3],
             "model__n_estimators": [150, 300]},
        ),
    ]
    if xgboost_available():
        from xgboost import XGBRegressor
        specs.append(ModelSpec(
            "XGBoost",
            Pipeline([("model", XGBRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                colsample_bytree=0.8, objective="reg:squarederror",
                tree_method="hist", random_state=rs, n_jobs=-1, verbosity=0))]),
            {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 4],
             "model__n_estimators": [200, 400]},
        ))
    return specs


def chronological_split(df: pd.DataFrame, train_frac: float,
                        val_frac: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows in time order: oldest -> train, middle -> validation, newest -> test."""
    df = df.sort_index()
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    if n_train < 100 or n_val < 20 or n - n_train - n_val < 20:
        raise ValueError(
            f"Only {n} usable rows: not enough for a reliable train/validation/test split. "
            "Download more years of data."
        )
    return df.iloc[:n_train], df.iloc[n_train:n_train + n_val], df.iloc[n_train + n_val:]


def target_column(target_mode: str) -> str:
    return TARGET_RETURN if target_mode == "return" else TARGET_PRICE


def to_price(raw_pred: np.ndarray, close_today: pd.Series, target_mode: str) -> pd.Series:
    """Convert a model's raw output into a predicted next-day closing price."""
    raw_pred = np.asarray(raw_pred, dtype=float)
    if target_mode == "return":
        prices = close_today.to_numpy(dtype=float) * (1 + raw_pred)
    else:
        prices = raw_pred
    return pd.Series(prices, index=close_today.index, name="predicted_close")


def feature_importance(model: Pipeline, features: list[str]) -> pd.Series | None:
    """Tree importances, or absolute standardised coefficients for linear models."""
    est = model.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        values = est.feature_importances_
    elif hasattr(est, "coef_"):
        values = np.abs(np.ravel(est.coef_))
    else:
        return None
    imp = pd.Series(values, index=features, dtype=float)
    total = imp.sum()
    return (imp / total if total > 0 else imp).sort_values(ascending=False)


def tune(spec: ModelSpec, X: pd.DataFrame, y: pd.Series,
         settings: Settings) -> tuple[Pipeline, dict, float | None]:
    """Pick hyper-parameters with time-series cross-validation on the training set."""
    if not spec.param_grid or not settings.tune:
        return clone(spec.pipeline), {}, None
    search = GridSearchCV(
        clone(spec.pipeline), spec.param_grid,
        cv=TimeSeriesSplit(n_splits=settings.cv_splits),
        scoring="neg_mean_absolute_error", n_jobs=1, refit=False,
    )
    search.fit(X, y)
    best = clone(spec.pipeline).set_params(**search.best_params_)
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return best, params, float(-search.best_score_)


# ------------------------------------------------------------------- main API
def train_models(ticker: str, labelled: pd.DataFrame, latest_row: pd.DataFrame,
                 settings: Settings) -> TrainingOutput:
    """Train, validate and test every model for one ticker."""
    mode = settings.target_mode
    feats = feature_columns(mode)
    ycol = target_column(mode)
    train, val, test = chronological_split(labelled, settings.train_frac, settings.val_frac)
    train_val = pd.concat([train, val])
    logger.info("%s split -> train %d rows (%s to %s), validation %d, test %d (%s to %s)",
                ticker, len(train), train.index[0].date(), train.index[-1].date(),
                len(val), len(test), test.index[0].date(), test.index[-1].date())

    results: dict[str, ModelResult] = {}
    for spec in build_model_specs(settings):
        logger.info("  Training %s...", spec.name)
        base, params, cv_mae = tune(spec, train[feats], train[ycol], settings)

        m_val = clone(base).fit(train[feats], train[ycol])
        val_pred = to_price(m_val.predict(val[feats]), val["close"], mode)

        m_test = clone(base).fit(train_val[feats], train_val[ycol])
        test_pred = to_price(m_test.predict(test[feats]), test["close"], mode)

        m_prod = clone(base).fit(labelled[feats], labelled[ycol])
        latest_pred = None
        if not latest_row.empty:
            latest_pred = float(to_price(m_prod.predict(latest_row[feats]),
                                         latest_row["close"], mode).iloc[0])

        results[spec.name] = ModelResult(
            name=spec.name, params=params, cv_mae=cv_mae, val_pred=val_pred,
            test_pred=test_pred, production_model=m_prod, latest_pred=latest_pred,
            importances=None if spec.name == NAIVE else feature_importance(m_test, feats),
        )

    return TrainingOutput(ticker=ticker, target_mode=mode, features=feats, train=train,
                          val=val, test=test, latest_row=latest_row, results=results)


def save_models(output: TrainingOutput, settings: Settings) -> list[Path]:
    """Save each production model with the information needed to reuse it."""
    settings.ensure_dirs()
    paths = []
    for name, res in output.results.items():
        if name == NAIVE:
            continue
        path = settings.models_dir / f"{output.ticker}_{name.lower().replace(' ', '_')}.joblib"
        joblib.dump({
            "ticker": output.ticker,
            "model_name": name,
            "model": res.production_model,
            "features": output.features,
            "target_mode": output.target_mode,
            "params": res.params,
            "trained_through": str(output.test.index[-1].date()),
        }, path)
        paths.append(path)
    return paths
