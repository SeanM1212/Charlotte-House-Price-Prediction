"""Unit tests for src/model_utils.py and the live scripts.

Run from the github_files folder:  python -m unittest discover -s tests

No real RentCast or AWS calls are made: a fake HTTP session and a fake S3
client stand in for them, so these tests need no API key and cost nothing.
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import model_utils  # noqa: E402
from src.model_utils import (  # noqa: E402
    Config, fetch_listings, latest_raw_key, listings_to_frame, load_config,
    load_raw_from_s3, make_raw_key, save_raw_to_s3,
)
from src.valuation import FEATURE_COLUMNS  # noqa: E402

DATA_PATH = ROOT / "data" / "sample_listings.csv"


def fake_listings(n=None):
    """Turn the sample CSV into RentCast-shaped listing dicts."""
    df = pd.read_csv(DATA_PATH)
    if n:
        df = df.head(n)
    return [{"id": f"id-{i}", "formattedAddress": f"{100 + i} Test St, Charlotte, NC",
             **row} for i, row in enumerate(df.to_dict("records"))]


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class FakeSession:
    """Serves listings in pages the way RentCast does (limit + offset)."""

    def __init__(self, listings, status_code=200):
        self.listings = listings
        self.status_code = status_code
        self.calls = []

    def get(self, url, headers, params, timeout):
        self.calls.append(params)
        if self.status_code != 200:
            return FakeResponse(self.status_code, {"message": "Unauthorized"})
        start, stop = params["offset"], params["offset"] + params["limit"]
        return FakeResponse(200, self.listings[start:stop])


class FakeS3:
    """In-memory stand-in for a boto3 S3 client."""

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[(Bucket, Key)] = (Body, datetime.now(timezone.utc))

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)][0])}

    def get_paginator(self, name):
        s3 = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                contents = [{"Key": k, "LastModified": t}
                            for (b, k), (_, t) in s3.objects.items()
                            if b == Bucket and k.startswith(Prefix)]
                yield {"Contents": contents}
        return Paginator()


class TestConfig(unittest.TestCase):
    """Settings are read from the environment and the key is never printed."""

    def test_missing_settings_named(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                load_config(env_file=None)
        self.assertIn("RENTCAST_API_KEY", str(ctx.exception))

    def test_key_hidden_in_repr(self):
        with mock.patch.dict(os.environ, {"RENTCAST_API_KEY": "secret-123",
                                          "S3_BUCKET_NAME": "b"}, clear=True):
            cfg = load_config(env_file=None)
        self.assertEqual(cfg.rentcast_api_key, "secret-123")
        self.assertNotIn("secret-123", repr(cfg))


class TestFetchListings(unittest.TestCase):
    """Paging and error handling for the RentCast request."""

    def test_pages_until_short_page(self):
        session = FakeSession(fake_listings() * 30)  # 1,200 listings available
        result = fetch_listings("k", max_listings=1200, session=session)
        self.assertEqual(len(result), 1200)
        self.assertEqual([c["offset"] for c in session.calls], [0, 500, 1000])
        self.assertEqual(session.calls[0]["limit"], 500)

    def test_stops_when_results_run_out(self):
        session = FakeSession(fake_listings())  # only 40 available
        self.assertEqual(len(fetch_listings("k", max_listings=500, session=session)), 40)
        self.assertEqual(len(session.calls), 1)

    def test_error_status_raises_without_key(self):
        with self.assertRaises(RuntimeError) as ctx:
            fetch_listings("my-secret-key", session=FakeSession([], status_code=401))
        self.assertIn("401", str(ctx.exception))
        self.assertNotIn("my-secret-key", str(ctx.exception))


class TestS3AndFrame(unittest.TestCase):
    """Raw data round-trips through S3 and becomes model-ready columns."""

    def test_round_trip_and_latest(self):
        s3 = FakeS3()
        old = make_raw_key("raw", "Charlotte", "NC", datetime(2026, 1, 1, tzinfo=timezone.utc))
        new = make_raw_key("raw", "Charlotte", "NC", datetime(2026, 2, 1, tzinfo=timezone.utc))
        save_raw_to_s3([{"id": "old"}], "b", old, s3_client=s3)
        uri = save_raw_to_s3(fake_listings(3), "b", new, s3_client=s3)
        self.assertEqual(uri, f"s3://b/{new}")
        self.assertEqual(load_raw_from_s3("b", new, s3_client=s3), fake_listings(3))
        self.assertEqual(latest_raw_key("b", "raw/NC/charlotte", s3_client=s3), new)

    def test_latest_raw_key_empty(self):
        with self.assertRaises(FileNotFoundError):
            latest_raw_key("b", "raw", s3_client=FakeS3())

    def test_listings_to_frame_dedupes_and_fills(self):
        raw = fake_listings(2) + [fake_listings(1)[0]] + [{"id": "x", "price": "300000"}]
        df = listings_to_frame(raw)
        self.assertEqual(len(df), 3)  # one duplicate id removed
        self.assertTrue(df.loc[df["id"] == "x", FEATURE_COLUMNS].isna().all(axis=None))
        self.assertEqual(df.loc[df["id"] == "x", "price"].iloc[0], 300000)

    def test_shap_missing_gives_clear_error(self):
        with mock.patch.dict(sys.modules, {"shap": None}):
            with self.assertRaises(ImportError) as ctx:
                model_utils.explain_with_shap(None, pd.DataFrame())
        self.assertIn("requirements-live.txt", str(ctx.exception))


class TestScriptsEndToEnd(unittest.TestCase):
    """train_model.py and demo.py run start to finish against fake services."""

    def test_train_then_demo(self):
        import bin.demo as demo
        import bin.train_model as train_model

        s3 = FakeS3()
        env = {"RENTCAST_API_KEY": "k", "S3_BUCKET_NAME": "bucket"}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(model_utils, "_s3_client", return_value=s3), \
                mock.patch("requests.Session", return_value=FakeSession(fake_listings())):
            model_path = str(Path(tmp) / "m.joblib")
            out = io.StringIO()
            with redirect_stdout(out):
                train_model.main(["--output", model_path, "--env-file", "",
                                  "--max-listings", "40"])
                demo.main(["--model", model_path, "--env-file", "", "--n", "3"])
            text = out.getvalue()
        self.assertIn("Downloaded 40 listings", text)
        self.assertIn("Saved model", text)
        self.assertIn("100 Test St", text)  # demo printed a real row
        self.assertEqual(len(s3.objects), 1)


if __name__ == "__main__":
    unittest.main()
