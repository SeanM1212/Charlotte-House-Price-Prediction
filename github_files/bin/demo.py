"""Predict prices for real Charlotte listings with a trained model, and explain them.

Train first with bin/train_model.py (or bin/quickstart.py), then run from the
github_files folder:

    python bin/demo.py                    # 5 houses from the newest S3 download
    python bin/demo.py --n 10 --shap      # 10 houses, with SHAP explanations
    python bin/demo.py --from-s3 raw/rentcast/NC/charlotte/2026-11-30T224500Z.json

This script reads from S3 only, so it makes no RentCast API requests.
"""
import argparse
from pathlib import Path
import sys

# Add the github_files folder to the import path so "src" can be found.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_utils import (  # noqa: E402
    explain_with_shap, latest_raw_key, listings_to_frame, load_config, load_raw_from_s3,
)
from src.valuation import (  # noqa: E402
    FEATURE_COLUMNS, find_invalid_rows, load_model_bundle, predict_listing, prepare_features,
)


def parse_args(argv=None) -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(description="Predict and explain live listings.")
    parser.add_argument("--model", default=str(ROOT / "artifacts" / "valuation_model.joblib"))
    parser.add_argument("--from-s3", default="latest", metavar="KEY",
                        help="S3 key of saved listings ('latest' = newest)")
    parser.add_argument("--city", default="Charlotte")
    parser.add_argument("--state", default="NC")
    parser.add_argument("--n", type=int, default=5, help="number of houses to show")
    parser.add_argument("--shap", action="store_true", help="explain each prediction with SHAP")
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.env_file)

    # 1) Load the model and show where it came from.
    bundle = load_model_bundle(args.model)
    model = bundle["model"]
    mae = bundle.get("report", {}).get("metrics", {}).get("rf_tuned", {}).get("cv_mae")
    print(f"Model trained {bundle.get('trained_at', 'unknown')} on {bundle.get('data_source', 'unknown')}")

    # 2) Load listings from S3 and keep only houses the model can score.
    city_prefix = f"{cfg.s3_prefix}/{args.state.upper()}/{args.city.lower().replace(' ', '-')}"
    key = (latest_raw_key(cfg.s3_bucket, city_prefix, region=cfg.aws_region)
           if args.from_s3 == "latest" else args.from_s3)
    df = listings_to_frame(load_raw_from_s3(cfg.s3_bucket, key, region=cfg.aws_region))
    usable = df[~find_invalid_rows(prepare_features(df))].head(args.n)
    if usable.empty:
        sys.exit("No usable listings in that file.")

    # 3) Predict each house and compare to its asking price.
    print(f"\n{'Address':<45} {'List price':>12} {'Predicted':>12} {'Diff':>10}")
    for _, row in usable.iterrows():
        predicted = predict_listing(model, row[FEATURE_COLUMNS].to_dict())
        listed = row["price"]
        diff = f"{(predicted - listed) / listed:+.0%}" if listed and listed > 0 else "n/a"
        address = str(row["formattedAddress"] or row["id"])[:44]
        print(f"{address:<45} ${listed:>11,.0f} ${predicted:>11,.0f} {diff:>10}")
    if mae:
        print(f"\nTypical error from cross-validation: ±${mae:,.0f}")

    # 4) Optional: which features pushed each prediction up or down.
    if args.shap:
        contributions = explain_with_shap(model, usable)
        print("\nSHAP: dollars each feature added (+) or removed (-) from the base value "
              f"(${contributions['base_value'].iloc[0]:,.0f})")
        print(contributions[FEATURE_COLUMNS].round(0).to_string())


if __name__ == "__main__":
    main()
