"""Demo: validate listings, tune with CV, compare to a baseline, predict, save.

Run from the github_files folder with:  python bin/quickstart.py
Use your own data (e.g. Charlotte listings exported from RentCast):
    python bin/quickstart.py path/to/listings.csv
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.valuation import (  # noqa: E402
    load_model_bundle, predict_listing, save_model, train_and_evaluate,
)

LABELS = {
    "median_baseline": "Median-price baseline",
    "rf_default": "Random forest, defaults",
    "rf_tuned": "Random forest, tuned",
}


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sample_listings.csv"
    listings = pd.read_csv(data_path)

    print(f"1) Loaded {len(listings)} listings from {data_path.name}")
    model, report = train_and_evaluate(listings)
    v = report["validation"]
    print(f"2) Validation: kept {v['rows_kept']}, dropped {v['dropped_impossible']} impossible "
          f"and {v['dropped_bad_price']} missing-price rows")
    print(f"3) Tuned with GridSearchCV ({report['cv_folds']}-fold KFold). Best params: "
          f"{report['best_params']}")

    print("\n   Model                       CV MAE      Test MAE   Test R2")
    for key, label in LABELS.items():
        m = report["metrics"][key]
        print(f"   {label:<26} ${m['cv_mae']:>10,.0f}  ${m['test_mae']:>10,.0f}  {m['test_r2']:>7.2f}")

    example = {
        "bedrooms": 3, "bathrooms": 2, "squareFootage": 1650,
        "yearBuilt": 2005, "lotSize": 6000,
    }
    mae = report["metrics"]["rf_tuned"]["cv_mae"]
    predicted = predict_listing(model, example)
    print(f"\n4) New home {example}")
    print(f"   Predicted price: ${predicted:,.0f}  (typical error ±${mae:,.0f})")

    output = ROOT / "artifacts" / "valuation_model.joblib"
    save_model(model, output, report=report, data_source=data_path.name)
    bundle = load_model_bundle(output)
    assert abs(predict_listing(bundle["model"], example) - predicted) < 1e-8
    print(f"5) Saved model + metrics to {output.relative_to(ROOT)} "
          f"(trained {bundle['trained_at']})")


if __name__ == "__main__":
    main()
