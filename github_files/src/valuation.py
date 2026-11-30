"""Reproducible Random Forest property-price model with validation and tuning.

This offline module does not call RentCast, AWS, or SHAP. It trains on any
DataFrame with the five feature columns plus ``price`` -- the bundled synthetic
sample, or Charlotte, NC listings pulled from RentCast by the team pipeline.

Changes made after peer code review:
  * ``find_invalid_rows`` / ``validate_listings`` drop physically impossible
    records (e.g. squareFootage <= 0, bedrooms < 0) before training.
  * ``train_and_evaluate`` tunes the forest with GridSearchCV + KFold
    cross-validation instead of one fixed model on one split.
  * A median-price baseline is scored alongside the default and tuned forests.
  * ``save_model`` stores the model together with its metrics, parameters and
    training-data summary so earlier models can be audited and compared.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

FEATURE_COLUMNS = ["bedrooms", "bathrooms", "squareFootage", "yearBuilt", "lotSize"]
TARGET_COLUMN = "price"

# Hyperparameter grid searched with cross-validation (keys use the Pipeline step name).
PARAM_GRID: Dict[str, list] = {
    "regressor__n_estimators": [100, 300],
    "regressor__max_depth": [None, 10, 20],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__max_features": ["sqrt", 1.0],
}

EARLIEST_YEAR_BUILT = 1800


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return numeric property features in the model's required column order.

    Missing columns raise ValueError; unparseable values become NaN and are
    imputed by the fitted Pipeline rather than filled using test data.
    """
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    return df.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")


def find_invalid_rows(features: pd.DataFrame) -> pd.Series:
    """Flag rows whose (non-missing) values are physically impossible.

    Rules: squareFootage <= 0, bedrooms < 0, bathrooms <= 0, lotSize < 0,
    or yearBuilt before 1800 or after next year. Missing values are not
    flagged here; the pipeline's median imputer handles them.
    """
    latest_year = date.today().year + 1
    f = features
    invalid = (
        (f["squareFootage"] <= 0)
        | (f["bedrooms"] < 0)
        | (f["bathrooms"] <= 0)
        | (f["lotSize"] < 0)
        | (f["yearBuilt"] < EARLIEST_YEAR_BUILT)
        | (f["yearBuilt"] > latest_year)
    )
    return invalid.fillna(False)


def validate_listings(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, int]]:
    """Clean training data: drop impossible records and rows without a valid price.

    Returns ``(features, prices, report)`` where ``report`` counts the rows
    kept and dropped for each reason.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset is missing target column: {TARGET_COLUMN}")
    features = prepare_features(df)
    prices = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    bad_price = prices.isna() | (prices <= 0)
    impossible = find_invalid_rows(features) & ~bad_price
    keep = ~(bad_price | impossible)
    report = {
        "rows_in": int(len(df)),
        "dropped_bad_price": int(bad_price.sum()),
        "dropped_impossible": int(impossible.sum()),
        "rows_kept": int(keep.sum()),
    }
    return features.loc[keep], prices.loc[keep], report


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Median imputation followed by a default RandomForestRegressor."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=random_state)),
    ])


def _score(model: Any, x_train, y_train, x_test, y_test, cv: KFold) -> Dict[str, float]:
    """Cross-validated MAE on the training split, then holdout MAE and R^2."""
    cv_mae = -cross_val_score(model, x_train, y_train, cv=cv,
                              scoring="neg_mean_absolute_error").mean()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return {
        "cv_mae": float(cv_mae),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "test_r2": float(r2_score(y_test, pred)),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    random_state: int = 42,
    cv_folds: int = 5,
    param_grid: Optional[Dict[str, list]] = None,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Validate data, tune the forest with CV, and compare against baselines.

    Steps: drop impossible rows -> 75/25 train/test split -> GridSearchCV with
    ``cv_folds``-fold KFold on the training split (scored by MAE) -> score the
    median-price baseline, the default forest and the tuned forest.

    Returns ``(tuned_model, report)``. ``report`` holds the validation counts,
    best parameters and a metrics dict per model (cv_mae, test_mae, test_r2).
    """
    x, y, validation = validate_listings(df)
    if len(y) < 2 * cv_folds:
        raise ValueError(f"At least {2 * cv_folds} valid rows are needed; got {len(y)}")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state
    )
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    search = GridSearchCV(
        build_pipeline(random_state),
        param_grid=param_grid or PARAM_GRID,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    tuned = search.best_estimator_
    tuned_pred = tuned.predict(x_test)

    metrics = {
        "median_baseline": _score(DummyRegressor(strategy="median"),
                                  x_train, y_train, x_test, y_test, cv),
        "rf_default": _score(build_pipeline(random_state),
                             x_train, y_train, x_test, y_test, cv),
        "rf_tuned": {
            "cv_mae": float(-search.best_score_),
            "test_mae": float(mean_absolute_error(y_test, tuned_pred)),
            "test_r2": float(r2_score(y_test, tuned_pred)),
        },
    }
    report = {
        "validation": validation,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "cv_folds": cv_folds,
        "best_params": {k.replace("regressor__", ""): v for k, v in search.best_params_.items()},
        "metrics": metrics,
    }
    return tuned, report


def train_model(df: pd.DataFrame, random_state: int = 42) -> Tuple[Pipeline, float]:
    """Backward-compatible wrapper: return ``(tuned_model, holdout_MAE)``."""
    model, report = train_and_evaluate(df, random_state=random_state)
    return model, report["metrics"]["rf_tuned"]["test_mae"]


def predict_listing(model: Pipeline, listing: Union[Mapping, pd.DataFrame]) -> float:
    """Predict one listing's price in USD using the same feature ordering."""
    df = listing if isinstance(listing, pd.DataFrame) else pd.DataFrame([listing])
    if len(df) != 1:
        raise ValueError("predict_listing expects exactly one listing")
    features = prepare_features(df)
    if bool(find_invalid_rows(features).iloc[0]):
        raise ValueError("Listing has physically impossible values")
    return float(model.predict(features)[0])


def save_model(
    model: Pipeline,
    path: Union[str, Path],
    report: Optional[Dict[str, Any]] = None,
    data_source: str = "unspecified",
) -> Dict[str, Any]:
    """Save the model plus metadata (metrics, params, data summary) for auditing.

    The file holds a dict: model, metrics/report, data_source, feature columns,
    UTC timestamp and scikit-learn version. Load only trusted model files.
    """
    bundle = {
        "model": model,
        "report": report or {},
        "data_source": data_source,
        "feature_columns": list(FEATURE_COLUMNS),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)
    return bundle


def load_model_bundle(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a saved bundle (model + metadata). Older plain-model files are wrapped."""
    obj = joblib.load(path)
    return obj if isinstance(obj, dict) and "model" in obj else {"model": obj, "report": {}}


def load_model(path: Union[str, Path]) -> Pipeline:
    """Load only the fitted model from a trusted saved file."""
    return load_model_bundle(path)["model"]
