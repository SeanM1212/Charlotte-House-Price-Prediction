# Real-Time Residential Property Price Prediction Pipeline

**DTSC 3601 | Data Science Studio 3: Predictive Analysis & Their Impacts**

**Team members:** Sean McDevitt; Bryson Long; Gauri Shelly Kollassery 

## Overview

This Python project estimates residential property sale prices using housing attributes and a Random Forest regressor. The broader team project uses the RentCast API for property data, Amazon S3 for storage, and SHAP for explaining model predictions. This repository also includes a small, offline training example so anyone can test the prediction workflow without an API key or AWS account.

**Location:** Charlotte, North Carolina. The live pipeline requests RentCast sale listings filtered to `city=Charlotte`, `state=NC`. The bundled sample file in `github_files/data/` is synthetic and only demonstrates the code.

**Inputs:** bedrooms, bathrooms, square footage, year built, and lot size.  
**Output:** estimated property sale price in US dollars.

> **Important:** The bundled sample dataset is synthetic and is only intended to demonstrate the code. The demo's error metric is not evidence of real-world accuracy, and the predictions are not appraisals or financial advice.

## Required software and libraries

- Python 3.10 or later
- `pandas` — read and clean tabular property data
- `scikit-learn` — train/evaluate a Random Forest model
- `joblib` — save and reload the model
- **Optional live pipeline:** `requests` (RentCast API), `boto3` (AWS S3), `python-dotenv` (local configuration), and `shap` (model explanations)

## Installation

1. Clone the repository and move into the `github_files` folder (all code and requirements files live there):

   ```bash
   git clone https://github.com/SeanM1212/Charlotte-House-Price-Prediction.git
   cd Charlotte-House-Price-Prediction/github_files
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # macOS / Linux:
   source .venv/bin/activate
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```

3. Install the libraries:

   ```bash
   python -m pip install -r requirements.txt
   # Only if you are using live API/S3/SHAP integrations:
   python -m pip install -r requirements-live.txt
   ```

## Get started: train a small demo

Run the offline example from the `github_files/` folder:

```bash
python bin/quickstart.py                      # synthetic sample data
python bin/quickstart.py path/to/listings.csv # your own data, e.g. Charlotte listings from RentCast
python -m unittest discover -s tests          # run the unit tests
```

The script:

1. Loads the listings and drops physically impossible records (for example `squareFootage <= 0`, `bedrooms < 0`, `bathrooms <= 0`, `lotSize < 0`, or a `yearBuilt` before 1800 or in the future).
2. Splits the data 75/25 into training and held-out test sets.
3. Tunes the Random Forest with `GridSearchCV` and 5-fold `KFold` cross-validation (`n_estimators`, `max_depth`, `min_samples_split`, `max_features`), scored by mean absolute error (MAE).
4. Compares a median-price baseline, the default forest, and the tuned forest (cross-validated MAE, test MAE, test R²).
5. Predicts the price of an example home, with the typical error shown as ± the cross-validated MAE.
6. Saves the model together with its metrics, best parameters, data source, and timestamp to `artifacts/valuation_model.joblib`.

It runs without RentCast or AWS credentials. On the synthetic sample the numbers are illustrative only.

## Live data workflow (RentCast + AWS S3)

The live pipeline trains on real Charlotte listings. It needs `requirements-live.txt`, a RentCast API key, and an S3 bucket.

1. Copy `github_files/.env.example` to `github_files/.env` and fill in your own values. Never commit `.env`, cloud credentials, or API keys (`.gitignore` already excludes `.env`).
2. Train on fresh data:

   ```bash
   python bin/train_model.py                    # download up to 500 listings (1 API request), save raw JSON to S3, train
   python bin/train_model.py --from-s3 latest   # retrain on the newest saved download (no API request)
   ```

3. Predict and explain:

   ```bash
   python bin/demo.py --n 5 --shap              # compare predictions to asking prices, with SHAP explanations
   ```

What happens under the hood (`src/model_utils.py`):

1. `fetch_listings` requests active single-family sale listings for `city=Charlotte`, `state=NC` from the RentCast API, 500 per page.
2. `save_raw_to_s3` writes the untouched response to `s3://<bucket>/raw/rentcast/NC/charlotte/<timestamp>.json`, and `load_raw_from_s3` reads it back, so every model can be traced to the exact file it learned from.
3. `listings_to_frame` keeps the five features and `price`, and drops duplicate listings.
4. `train_and_evaluate` trains and scores the model; `save_model` records the S3 file as the data source.
5. `explain_with_shap` shows how much each feature raised or lowered each prediction.

Note: RentCast sale listings carry the **asking** price, so the live model predicts list prices rather than final sale prices.

## Repository structure

```text
.
├── README.md
└── github_files/
    ├── LICENSE
    ├── .env.example
    ├── requirements.txt
    ├── requirements-live.txt
    ├── src/
    │   ├── __init__.py
    │   ├── valuation.py       # model: validation, tuning, prediction, saving
    │   └── model_utils.py     # live data: RentCast, S3, SHAP
    ├── bin/
    │   ├── quickstart.py      # offline demo on sample data
    │   ├── train_model.py     # train on live RentCast data
    │   └── demo.py            # predict + explain live listings
    ├── data/
    │   └── sample_listings.csv
    ├── docs/
    │   └── FUNCTIONS.md
    └── tests/
        ├── test_valuation.py
        └── test_model_utils.py
```



## Major functions and documentation

- `prepare_features(df)` — select and convert supported housing features to numeric values.
- `find_invalid_rows(features)` / `validate_listings(df)` — flag and drop physically impossible records and rows without a valid price.
- `train_and_evaluate(df, random_state=42, cv_folds=5, param_grid=None)` — tune the Random Forest with cross-validation and compare it to a median-price baseline and the default forest.
- `train_model(df, random_state=42)` — backward-compatible wrapper returning `(tuned_model, holdout_MAE)`.
- `predict_listing(model, listing)` — generate a price estimate for a supplied listing.
- `save_model(model, path, report=None, data_source=...)` / `load_model_bundle(path)` / `load_model(path)` — save the model with its metrics and metadata, and reload it.
- `load_config()` / `fetch_listings(api_key, ...)` / `save_raw_to_s3(...)` / `load_raw_from_s3(...)` / `latest_raw_key(...)` / `listings_to_frame(listings)` / `explain_with_shap(model, df)` — the live RentCast, S3, and SHAP steps in `src/model_utils.py`.

Read [function documentation](github_files/docs/FUNCTIONS.md) for inputs, outputs, examples, and limitations. Example executable code is in [`github_files/bin/quickstart.py`](github_files/bin/quickstart.py).

## Responsible use and limitations

Property listings may be incomplete or unrepresentative, especially across neighborhoods or price ranges. Historical market conditions and biased coverage can influence model outputs. Evaluate real-world accuracy on held-out real listings, investigate errors across locations and property types, and use SHAP explanations as supporting diagnostics rather than proof of fairness. The sample training data is **not** suitable for deployment.

## Questions and support

Contact **Sean McDevitt** through DTSC 3601 course/group communications, or open an issue in the team's public GitHub repository. 

## License

This project is licensed under the MIT License. See the [LICENSE](github_files/LICENSE) file for the full text.
