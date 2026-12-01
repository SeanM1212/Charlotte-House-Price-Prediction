"""Predict Charlotte, NC house sale prices with a tuned Random Forest.

This offline module does not call RentCast, AWS, or SHAP. It trains on any
DataFrame with the five feature columns plus ``price``: the bundled synthetic
sample, or Charlotte, NC listings pulled from RentCast by the team pipeline.

Functions
---------
prepare_features
    Select and convert the five model features.
find_invalid_rows, validate_listings
    Flag and drop physically impossible records.
train_and_evaluate, train_model
    Tune the forest with cross-validation and compare it to baselines.
predict_listing
    Estimate the price of one house.
save_model, load_model_bundle, load_model
    Save and reload a model with its metrics.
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

# The five inputs the model uses. The order matters: the forest only sees
# column positions, so training and prediction must use the same order.
FEATURE_COLUMNS = ["bedrooms", "bathrooms", "squareFootage", "yearBuilt", "lotSize"]
TARGET_COLUMN = "price"  # what we are predicting (sale price in USD)

# Settings GridSearchCV tries (2 x 3 x 3 x 2 = 36 combinations).
# The "regressor__" prefix points each setting at the pipeline's forest step.
PARAM_GRID: Dict[str, list] = {
    "regressor__n_estimators": [100, 300],        # number of trees
    "regressor__max_depth": [None, 10, 20],       # how deep each tree can grow
    "regressor__min_samples_split": [2, 5, 10],   # min rows needed to split a node
    "regressor__max_features": ["sqrt", 1.0],     # features considered per split
}

EARLIEST_YEAR_BUILT = 1800  # anything older is treated as a data error


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the model's input columns and convert them to numbers.

    Columns come back in the order the model was trained on. Values that
    can't be read as numbers become NaN; the fitted pipeline fills them in
    later with training-set medians, so no test data leaks into training.

    Parameters
    ----------
    df : pandas.DataFrame
        Listings with at least the columns ``bedrooms``, ``bathrooms``,
        ``squareFootage``, ``yearBuilt`` and ``lotSize``. Extra columns
        are ignored.

    Returns
    -------
    pandas.DataFrame
        The five feature columns as numbers, in ``FEATURE_COLUMNS`` order.

    Raises
    ------
    ValueError
        If any of the five feature columns is missing.

    Examples
    --------
    >>> house = pd.DataFrame([{"lotSize": 6000, "yearBuilt": 2005,
    ...     "squareFootage": "1650", "bathrooms": 2, "bedrooms": 3}])
    >>> prepare_features(house).columns.tolist()
    ['bedrooms', 'bathrooms', 'squareFootage', 'yearBuilt', 'lotSize']
    """
    # Fail early with a clear message if a required column isn't there.
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    # Keep only our five columns (in order) and turn text like "3" into numbers.
    # errors="coerce" turns junk values into NaN instead of crashing.
    return df.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")


def find_invalid_rows(features: pd.DataFrame) -> pd.Series:
    """Flag houses whose values can't physically exist.

    A row is flagged if squareFootage <= 0, bedrooms < 0, bathrooms <= 0,
    lotSize < 0, or yearBuilt is before 1800 or after next year. Blank
    values are not flagged, because the pipeline's imputer handles them.

    Parameters
    ----------
    features : pandas.DataFrame
        Output of ``prepare_features``.

    Returns
    -------
    pandas.Series of bool
        True for each impossible row, False otherwise.

    Examples
    --------
    >>> rows = pd.DataFrame([
    ...     {"bedrooms": 3, "bathrooms": 2, "squareFootage": 1650,
    ...      "yearBuilt": 2005, "lotSize": 6000},
    ...     {"bedrooms": 3, "bathrooms": 2, "squareFootage": 0,
    ...      "yearBuilt": 2005, "lotSize": 6000}])
    >>> find_invalid_rows(prepare_features(rows)).tolist()
    [False, True]
    """
    # Allow next year because new builds are sometimes listed early.
    latest_year = date.today().year + 1
    f = features
    # A row is invalid if ANY of these checks is true.
    invalid = (
        (f["squareFootage"] <= 0)
        | (f["bedrooms"] < 0)
        | (f["bathrooms"] <= 0)
        | (f["lotSize"] < 0)
        | (f["yearBuilt"] < EARLIEST_YEAR_BUILT)
        | (f["yearBuilt"] > latest_year)
    )
    # Comparisons with NaN can come back as missing; treat those as "not invalid".
    return invalid.fillna(False)


def validate_listings(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, int]]:
    """Clean training data before the model sees it.

    Drops rows with a missing or non-positive price, then drops rows that
    ``find_invalid_rows`` flags. Each dropped row is counted once.

    Parameters
    ----------
    df : pandas.DataFrame
        Listings with the five feature columns plus ``price``.

    Returns
    -------
    features : pandas.DataFrame
        Cleaned feature columns.
    prices : pandas.Series
        Sale prices for the kept rows, aligned with ``features``.
    report : dict
        Counts under ``rows_in``, ``rows_kept``, ``dropped_bad_price`` and
        ``dropped_impossible``.

    Raises
    ------
    ValueError
        If ``price`` or any feature column is missing.

    Examples
    --------
    >>> df = pd.DataFrame([
    ...     {"bedrooms": 3, "bathrooms": 2, "squareFootage": 1650,
    ...      "yearBuilt": 2005, "lotSize": 6000, "price": 300000},
    ...     {"bedrooms": 3, "bathrooms": 2, "squareFootage": -10,
    ...      "yearBuilt": 2005, "lotSize": 6000, "price": 250000}])
    >>> features, prices, report = validate_listings(df)
    >>> report["rows_kept"], report["dropped_impossible"]
    (1, 1)
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset is missing target column: {TARGET_COLUMN}")
    features = prepare_features(df)
    prices = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    # Can't learn from a house with no price or a price of $0 or less.
    bad_price = prices.isna() | (prices <= 0)
    # Only count a row as "impossible" if it wasn't already dropped for price,
    # so each dropped row is counted once in the report.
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
    """Make an untrained median-imputer + Random Forest pipeline.

    Parameters
    ----------
    random_state : int, default 42
        Seed for the forest, so results repeat run to run.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``imputer`` (SimpleImputer, median) and ``regressor``
        (RandomForestRegressor with 100 trees).

    Examples
    --------
    >>> list(build_pipeline().named_steps)
    ['imputer', 'regressor']
    """
    # The imputer is inside the pipeline so its medians are learned from the
    # training data only. That keeps test data from leaking into training.
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=random_state)),
    ])


def _score(model: Any, x_train, y_train, x_test, y_test, cv: KFold) -> Dict[str, float]:
    """Score one model with cross-validation and on the held-out test set.

    Private helper for ``train_and_evaluate``. Fits ``model`` in place.

    Parameters
    ----------
    model : sklearn estimator
        Unfitted model or pipeline.
    x_train, y_train : pandas.DataFrame, pandas.Series
        Training features and prices.
    x_test, y_test : pandas.DataFrame, pandas.Series
        Held-out features and prices.
    cv : sklearn.model_selection.KFold
        Folds used for the cross-validated score.

    Returns
    -------
    dict
        ``cv_mae``, ``test_mae`` (both in USD) and ``test_r2``.
    """
    # sklearn reports MAE as a negative number (bigger is better), so flip it.
    cv_mae = -cross_val_score(model, x_train, y_train, cv=cv,
                              scoring="neg_mean_absolute_error").mean()
    # Fit on all of the training data, then check on the held-out test set.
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
    """Clean the data, tune the forest, and compare it against baselines.

    Steps: drop impossible rows, split 75/25 into train and test, run
    GridSearchCV with ``cv_folds``-fold KFold on the training split
    (scored by mean absolute error), then score a median-price baseline,
    the default forest and the tuned forest the same way.

    Parameters
    ----------
    df : pandas.DataFrame
        Listings with the five feature columns plus ``price``.
    random_state : int, default 42
        Seed for the split, the folds and the forest.
    cv_folds : int, default 5
        Number of cross-validation folds.
    param_grid : dict, optional
        Grid for GridSearchCV. Keys need the ``regressor__`` prefix.
        Defaults to ``PARAM_GRID`` (36 combinations).

    Returns
    -------
    model : sklearn.pipeline.Pipeline
        The tuned pipeline, refit on the full training split.
    report : dict
        ``validation`` (row counts), ``n_train``, ``n_test``, ``cv_folds``,
        ``best_params``, and ``metrics``, which holds ``cv_mae``,
        ``test_mae`` and ``test_r2`` for ``median_baseline``,
        ``rf_default`` and ``rf_tuned``.

    Raises
    ------
    ValueError
        If fewer than ``2 * cv_folds`` valid rows are left after cleaning.

    Examples
    --------
    >>> df = pd.read_csv("data/sample_listings.csv")
    >>> model, report = train_and_evaluate(
    ...     df, param_grid={"regressor__max_depth": [None, 10]})
    >>> sorted(report["metrics"])
    ['median_baseline', 'rf_default', 'rf_tuned']
    """
    # Step 1: clean the data.
    x, y, validation = validate_listings(df)
    # Each CV fold needs at least a couple of rows, so require 2 per fold.
    if len(y) < 2 * cv_folds:
        raise ValueError(f"At least {2 * cv_folds} valid rows are needed; got {len(y)}")

    # Step 2: hold out 25% of the data. The model never sees it during tuning.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state
    )
    # Shuffled K-fold with a fixed seed so results are the same every run.
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    # Step 3: try every combination in the grid and keep the one with the lowest MAE.
    search = GridSearchCV(
        build_pipeline(random_state),
        param_grid=param_grid or PARAM_GRID,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,  # use all CPU cores
    )
    search.fit(x_train, y_train)
    tuned = search.best_estimator_  # already refit on the full training split
    tuned_pred = tuned.predict(x_test)

    # Step 4: score all three models the same way so they can be compared.
    metrics = {
        # Baseline: predict the training median for every house.
        "median_baseline": _score(DummyRegressor(strategy="median"),
                                  x_train, y_train, x_test, y_test, cv),
        # Forest with default settings (no tuning).
        "rf_default": _score(build_pipeline(random_state),
                             x_train, y_train, x_test, y_test, cv),
        # Tuned forest. Its CV score comes straight from the grid search.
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
        # Strip the "regressor__" prefix so the params are easier to read.
        "best_params": {k.replace("regressor__", ""): v for k, v in search.best_params_.items()},
        "metrics": metrics,
    }
    return tuned, report


def train_model(df: pd.DataFrame, random_state: int = 42) -> Tuple[Pipeline, float]:
    """Train the tuned forest and return only the model and its test error.

    Kept so code written before the peer-review changes still runs.

    Parameters
    ----------
    df : pandas.DataFrame
        Listings with the five feature columns plus ``price``.
    random_state : int, default 42
        Seed passed to ``train_and_evaluate``.

    Returns
    -------
    model : sklearn.pipeline.Pipeline
        The tuned pipeline.
    test_mae : float
        Mean absolute error on the held-out test set, in USD.

    See Also
    --------
    train_and_evaluate : Returns the full report instead of one number.
    """
    model, report = train_and_evaluate(df, random_state=random_state)
    return model, report["metrics"]["rf_tuned"]["test_mae"]


def predict_listing(model: Pipeline, listing: Union[Mapping, pd.DataFrame]) -> float:
    """Estimate the sale price of one house.

    Uses the same feature prep and validity check as training, so a house
    with impossible values is rejected instead of getting a made-up price.

    Parameters
    ----------
    model : sklearn.pipeline.Pipeline
        A trained model from ``train_and_evaluate`` or ``load_model``.
    listing : dict or pandas.DataFrame
        One house: a dict or a one-row DataFrame with the five features.

    Returns
    -------
    float
        Predicted sale price in USD.

    Raises
    ------
    ValueError
        If ``listing`` has more than one row, is missing a feature, or has
        physically impossible values.

    Examples
    --------
    >>> house = {"bedrooms": 3, "bathrooms": 2, "squareFootage": 1650,
    ...          "yearBuilt": 2005, "lotSize": 6000}
    >>> price = predict_listing(model, house)
    >>> price > 0
    True
    """
    # Accept either a dict or a one-row DataFrame.
    df = listing if isinstance(listing, pd.DataFrame) else pd.DataFrame([listing])
    if len(df) != 1:
        raise ValueError("predict_listing expects exactly one listing")
    # Same prep and checks as training, so bad input gets rejected.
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
    """Save a model together with its metrics so runs can be compared later.

    Parameters
    ----------
    model : sklearn.pipeline.Pipeline
        The trained model.
    path : str or pathlib.Path
        Where to write the ``.joblib`` file. Missing folders are created.
    report : dict, optional
        The report from ``train_and_evaluate``.
    data_source : str, default "unspecified"
        Name of the data the model was trained on.

    Returns
    -------
    dict
        What was saved: ``model``, ``report``, ``data_source``,
        ``feature_columns``, ``trained_at`` (UTC) and ``sklearn_version``.

    Examples
    --------
    >>> bundle = save_model(model, "artifacts/demo.joblib", report=report,
    ...                     data_source="sample_listings.csv")
    >>> bundle["data_source"]
    'sample_listings.csv'
    """
    # Save more than the model so we can tell later where it came from
    # and how well it did.
    bundle = {
        "model": model,
        "report": report or {},
        "data_source": data_source,
        "feature_columns": list(FEATURE_COLUMNS),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,  # models may not load in other versions
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)  # create artifacts/ if needed
    joblib.dump(bundle, destination)
    return bundle


def load_model_bundle(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a saved model along with its metrics and metadata.

    Only load files you trust: loading a joblib file can run code.

    Parameters
    ----------
    path : str or pathlib.Path
        A file written by ``save_model``.

    Returns
    -------
    dict
        Same keys as ``save_model`` returns. Older files that hold only a
        model come back as ``{"model": model, "report": {}}``.

    Examples
    --------
    >>> load_model_bundle("artifacts/demo.joblib")["data_source"]
    'sample_listings.csv'
    """
    obj = joblib.load(path)
    # Older files saved only the model, so wrap those in the same dict shape.
    return obj if isinstance(obj, dict) and "model" in obj else {"model": obj, "report": {}}


def load_model(path: Union[str, Path]) -> Pipeline:
    """Load just the trained model from a saved file.

    Parameters
    ----------
    path : str or pathlib.Path
        A file written by ``save_model``.

    Returns
    -------
    sklearn.pipeline.Pipeline
        The trained model, ready for ``predict_listing``.

    Examples
    --------
    >>> reloaded = load_model("artifacts/demo.joblib")
    >>> predict_listing(reloaded, house) == predict_listing(model, house)
    True
    """
    return load_model_bundle(path)["model"]
