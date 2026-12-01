"""Train the price model on live Charlotte listings: RentCast -> S3 -> model.

Run from the github_files folder after filling in .env (see .env.example):

    python bin/train_model.py                       # download new listings, then train
    python bin/train_model.py --max-listings 100    # smaller (cheaper) download
    python bin/train_model.py --from-s3 latest      # retrain on the newest saved download
    python bin/train_model.py --from-s3 raw/rentcast/NC/charlotte/2026-11-30T224500Z.json

Each download uses RentCast API requests from your plan (one per 500 listings).
"""
import argparse
from pathlib import Path
import sys

# Add the github_files folder to the import path so "src" can be found.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_utils import (  # noqa: E402
    fetch_listings, latest_raw_key, listings_to_frame, load_config,
    load_raw_from_s3, make_raw_key, save_raw_to_s3,
)
from src.valuation import save_model, train_and_evaluate  # noqa: E402

LABELS = {
    "median_baseline": "Median-price baseline",
    "rf_default": "Random forest, defaults",
    "rf_tuned": "Random forest, tuned",
}


def parse_args(argv=None) -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(description="Train on live RentCast listings.")
    parser.add_argument("--city", default="Charlotte")
    parser.add_argument("--state", default="NC")
    parser.add_argument("--max-listings", type=int, default=500,
                        help="listings to download (default 500 = one API request)")
    parser.add_argument("--from-s3", metavar="KEY",
                        help="skip the download and train on a saved S3 file ('latest' = newest)")
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "valuation_model.joblib"),
                        help="where to save the trained model")
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.env_file)
    city_prefix = f"{cfg.s3_prefix}/{args.state.upper()}/{args.city.lower().replace(' ', '-')}"

    # 1) Get raw data: either a fresh download saved to S3, or an earlier S3 file.
    if args.from_s3:
        key = (latest_raw_key(cfg.s3_bucket, city_prefix, region=cfg.aws_region)
               if args.from_s3 == "latest" else args.from_s3)
        print(f"1) Using saved listings at s3://{cfg.s3_bucket}/{key}")
    else:
        listings = fetch_listings(cfg.rentcast_api_key, city=args.city, state=args.state,
                                  max_listings=args.max_listings)
        key = make_raw_key(cfg.s3_prefix, args.city, args.state)
        uri = save_raw_to_s3(listings, cfg.s3_bucket, key, region=cfg.aws_region)
        print(f"1) Downloaded {len(listings)} listings from RentCast and saved them to {uri}")

    # 2) Always train from what is stored in S3, so every model can be traced
    #    back to the exact file it learned from.
    listings = load_raw_from_s3(cfg.s3_bucket, key, region=cfg.aws_region)
    df = listings_to_frame(listings)
    print(f"2) Read {len(df)} unique listings back from S3")

    # 3) Clean, tune with cross-validation, and compare against baselines.
    model, report = train_and_evaluate(df)
    v = report["validation"]
    print(f"3) Kept {v['rows_kept']} rows (dropped {v['dropped_impossible']} impossible, "
          f"{v['dropped_bad_price']} with no price). Best params: {report['best_params']}")
    print("\n   Model                       CV MAE      Test MAE   Test R2")
    for name, label in LABELS.items():
        m = report["metrics"][name]
        print(f"   {label:<26} ${m['cv_mae']:>10,.0f}  ${m['test_mae']:>10,.0f}  {m['test_r2']:>7.2f}")

    # 4) Save the model with its metrics and the S3 file it was trained on.
    save_model(model, args.output, report=report, data_source=f"s3://{cfg.s3_bucket}/{key}")
    print(f"\n4) Saved model to {args.output}")


if __name__ == "__main__":
    main()
