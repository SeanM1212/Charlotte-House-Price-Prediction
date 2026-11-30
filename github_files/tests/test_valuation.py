"""Unit tests for src/valuation.py.

Run from the github_files folder:  python -m unittest discover -s tests

Edge cases covered:
  * feature columns are returned in the order the model was trained on
  * a missing required column raises ValueError
  * physically impossible rows (negative/zero sizes, bad years) are dropped
  * missing feature values are kept (imputed), not dropped
  * training reports metrics for the baseline, default and tuned forests
  * saved model files include metrics and metadata, and round-trip exactly
"""
import tempfile
import unittest
from pathlib import Path
from typing import Dict

import pandas as pd

from src.valuation import (
    FEATURE_COLUMNS, find_invalid_rows, load_model, load_model_bundle,
    predict_listing, prepare_features, save_model, train_and_evaluate,
    train_model, validate_listings,
)

DATA_PATH: Path = Path(__file__).resolve().parents[1] / "data" / "sample_listings.csv"
# Small grid keeps the test suite fast; the full grid runs in bin/quickstart.py.
SMALL_GRID: Dict[str, list] = {"regressor__max_depth": [None, 10]}
GOOD_HOUSE: Dict[str, float] = {
    "bedrooms": 3, "bathrooms": 2, "squareFootage": 1650, "yearBuilt": 2005, "lotSize": 6000,
}


class TestPrepareFeatures(unittest.TestCase):
    """Column selection, ordering and numeric conversion."""

    def test_features_order(self) -> None:
        """Columns come back in training order regardless of input order."""
        df = pd.DataFrame([dict(reversed(list(GOOD_HOUSE.items())))])
        self.assertEqual(prepare_features(df).columns.tolist(), FEATURE_COLUMNS)

    def test_missing_column_raises(self) -> None:
        """A dataset without a required feature column is rejected."""
        df = pd.DataFrame([{k: v for k, v in GOOD_HOUSE.items() if k != "lotSize"}])
        with self.assertRaises(ValueError):
            prepare_features(df)


class TestValidation(unittest.TestCase):
    """Physically impossible records are removed before training."""

    def test_impossible_rows_flagged(self) -> None:
        """Zero sqft, negative bedrooms, zero baths, negative lot and bad years are flagged."""
        bad = [
            {**GOOD_HOUSE, "squareFootage": 0},
            {**GOOD_HOUSE, "bedrooms": -1},
            {**GOOD_HOUSE, "bathrooms": 0},
            {**GOOD_HOUSE, "lotSize": -5},
            {**GOOD_HOUSE, "yearBuilt": 1700},
            {**GOOD_HOUSE, "yearBuilt": 3000},
        ]
        flags = find_invalid_rows(prepare_features(pd.DataFrame([GOOD_HOUSE] + bad)))
        self.assertEqual(flags.tolist(), [False] + [True] * len(bad))

    def test_missing_values_not_flagged(self) -> None:
        """A blank feature is left for the imputer instead of being dropped."""
        df = pd.DataFrame([{**GOOD_HOUSE, "lotSize": None, "price": 300000}])
        features, prices, report = validate_listings(df)
        self.assertEqual(report["rows_kept"], 1)

    def test_validate_listings_counts(self) -> None:
        """Bad prices and impossible rows are counted separately and removed."""
        df = pd.DataFrame([
            {**GOOD_HOUSE, "price": 300000},
            {**GOOD_HOUSE, "price": None},
            {**GOOD_HOUSE, "squareFootage": -10, "price": 250000},
        ])
        features, prices, report = validate_listings(df)
        self.assertEqual(
            (report["rows_kept"], report["dropped_bad_price"], report["dropped_impossible"]),
            (1, 1, 1),
        )
        self.assertEqual(len(features), len(prices))

    def test_predict_rejects_impossible_listing(self) -> None:
        """Prediction refuses an input with impossible values."""
        model, _ = train_and_evaluate(pd.read_csv(DATA_PATH), param_grid=SMALL_GRID)
        with self.assertRaises(ValueError):
            predict_listing(model, {**GOOD_HOUSE, "squareFootage": 0})


class TestTrainingAndSaving(unittest.TestCase):
    """Cross-validated training, baseline comparison and model tracking."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df: pd.DataFrame = pd.read_csv(DATA_PATH)
        cls.model, cls.report = train_and_evaluate(cls.df, param_grid=SMALL_GRID)

    def test_report_has_all_models(self) -> None:
        """Baseline, default and tuned forests each get CV MAE, test MAE and R^2."""
        for key in ("median_baseline", "rf_default", "rf_tuned"):
            m = self.report["metrics"][key]
            self.assertGreaterEqual(m["cv_mae"], 0)
            self.assertGreaterEqual(m["test_mae"], 0)
            self.assertIn("test_r2", m)

    def test_train_model_wrapper(self) -> None:
        """The original train_model API still returns (model, holdout MAE)."""
        model, mae = train_model(self.df.head(20))
        self.assertGreaterEqual(mae, 0)
        self.assertGreater(predict_listing(model, GOOD_HOUSE), 0)

    def test_save_and_load_bundle(self) -> None:
        """Saved files carry metrics and metadata and reload to identical predictions."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            save_model(self.model, path, report=self.report, data_source="sample_listings.csv")
            bundle = load_model_bundle(path)
            self.assertIn("rf_tuned", bundle["report"]["metrics"])
            self.assertEqual(bundle["data_source"], "sample_listings.csv")
            self.assertIn("trained_at", bundle)
            self.assertAlmostEqual(
                predict_listing(load_model(path), GOOD_HOUSE),
                predict_listing(self.model, GOOD_HOUSE),
            )


if __name__ == "__main__":
    unittest.main()
