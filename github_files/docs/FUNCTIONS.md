# Function documentation

This file describes the functions in `src/valuation.py`, the offline module that
trains and runs the price model. Every function also has a full numpydoc docstring
(Parameters, Returns, Raises, Examples); run `help(function_name)` to read it.

## `prepare_features(df)`

- **Input:** `pandas.DataFrame` with columns `bedrooms`, `bathrooms`, `squareFootage`, `yearBuilt`, and `lotSize`.
- **Output:** Numeric DataFrame containing those five columns, in that order.
- **Behavior:** Converts strings to numeric where possible; unparseable values become missing values. Raises `ValueError` if a required column is absent.
- **Reason:** The same ordered features must be used for fitting and inference. A model pipeline handles missing values.

## `find_invalid_rows(features)` and `validate_listings(df)`

- **Input:** `find_invalid_rows` takes the output of `prepare_features`; `validate_listings` takes the raw DataFrame with a `price` column.
- **Output:** `find_invalid_rows` returns a boolean Series (True = impossible record). `validate_listings` returns `(features, prices, report)`, where `report` counts `rows_in`, `rows_kept`, `dropped_impossible` and `dropped_bad_price`.
- **Rules:** `squareFootage <= 0`, `bedrooms < 0`, `bathrooms <= 0`, `lotSize < 0`, `yearBuilt` before 1800 or after next year, and missing or non-positive prices. Missing *feature* values are kept and imputed by the pipeline.

## `train_and_evaluate(df, random_state=42, cv_folds=5, param_grid=None)`

- **Input:** Property DataFrame with the five feature columns plus `price`.
- **Output:** `(tuned_model, report)`. `report["metrics"]` has `median_baseline`, `rf_default` and `rf_tuned`, each with `cv_mae`, `test_mae` and `test_r2`; `report["best_params"]` holds the winning settings.
- **Behavior:** Validates the data, makes a reproducible 75/25 train/test split, runs `GridSearchCV` with `KFold(cv_folds, shuffle=True)` on the training split over `n_estimators` {100, 300}, `max_depth` {None, 10, 20}, `min_samples_split` {2, 5, 10} and `max_features` {"sqrt", 1.0}, scored by MAE. The baseline predicts the training-set median price for every home.
- **Limitation:** On the small synthetic sample the metrics are illustrative, not evidence of Charlotte market accuracy.

## `train_model(df, random_state=42)`

- **Output:** `(tuned_model, holdout_mae)`, a backward-compatible wrapper around `train_and_evaluate`.

## `predict_listing(model, listing)`

- **Input:** Trained pipeline and a dictionary or one-row DataFrame with the five features.
- **Output:** One estimated price as a Python float, in USD.
- **Behavior:** Orders the features as in training, rejects physically impossible inputs with `ValueError`, applies the fitted imputer, and predicts.

## `save_model(model, path, report=None, data_source="unspecified")`, `load_model_bundle(path)` and `load_model(path)`

- **Saved file:** a dict with `model`, `report` (metrics and best parameters), `data_source`, `feature_columns`, `trained_at` (UTC) and `sklearn_version`, so earlier models can be audited and benchmarked.
- **Loading:** `load_model_bundle` returns that dict (older plain-model files are wrapped); `load_model` returns only the fitted model.
- **Security:** Do not load joblib files from unknown or untrusted sources.

## Example usage

```python
import pandas as pd
from src.valuation import train_and_evaluate, predict_listing, save_model

df = pd.read_csv("data/sample_listings.csv")
model, report = train_and_evaluate(df)
mae = report["metrics"]["rf_tuned"]["cv_mae"]
new_house = {
    "bedrooms": 3, "bathrooms": 2, "squareFootage": 1650,
    "yearBuilt": 2005, "lotSize": 6000,
}
print("CV MAE:", mae)
print("Prediction:", predict_listing(model, new_house))
save_model(model, "artifacts/valuation_model.joblib", report=report, data_source="sample_listings.csv")
```

For a complete executable script, see [`bin/quickstart.py`](../bin/quickstart.py).

## Live data functions (`src/model_utils.py`)

Used by `bin/train_model.py` and `bin/demo.py`. They need `requirements-live.txt` and a `.env` file (see `.env.example`).

- `load_config(env_file=".env")`: reads `RENTCAST_API_KEY`, `S3_BUCKET_NAME`, `AWS_DEFAULT_REGION` and `S3_PREFIX`. Raises `ValueError` naming any missing variable, never printing values. AWS credentials are read by boto3 directly.
- `fetch_listings(api_key, city="Charlotte", state="NC", max_listings=500, property_type="Single Family")`: calls `GET https://api.rentcast.io/v1/listings/sale` with the `X-Api-Key` header, paging 500 at a time with `limit`/`offset` until it has `max_listings` or results run out. Raises `RuntimeError` on an error status.
- `make_raw_key(prefix, city, state)`: builds a timestamped key such as `raw/rentcast/NC/charlotte/2026-11-30T224500Z.json`.
- `save_raw_to_s3(listings, bucket, key)` / `load_raw_from_s3(bucket, key)` / `latest_raw_key(bucket, prefix)`: store, read back, and find the newest raw JSON file.
- `listings_to_frame(listings)`: keeps `id`, `formattedAddress`, the five features and `price`; missing fields become NaN; duplicate ids are dropped.
- `explain_with_shap(model, df)`: runs SHAP's `TreeExplainer` on the forest (after the pipeline's imputer) and returns each feature's dollar contribution per house plus the base value. SHAP explains model outputs but does not establish fairness.

RentCast sale listings carry asking prices, so the live model predicts list prices, not final sale prices.

Possible evaluation safeguards: time-aware data splits, checks for duplicate
listings, comparison of neighborhood-level error, and inspection of missing
features and outliers. SHAP explains model outputs but does not establish fairness.
