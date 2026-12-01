"""Live-data helpers: RentCast API -> Amazon S3 -> model-ready DataFrame -> SHAP.

These functions feed real Charlotte, NC listings into the model code in
``src/valuation.py``. They need the extra packages in
``requirements-live.txt`` (requests, boto3, python-dotenv, shap) and a local
``.env`` file with your RentCast key and S3 settings (see ``.env.example``).

Note: RentCast's sale-listings endpoint returns the *asking* (list) price of
each listing, so a model trained on it predicts list prices, not final sale
prices.

Functions
---------
load_config
    Read the API key and S3 settings from ``.env``.
fetch_listings
    Download sale listings for a city from the RentCast API.
make_raw_key, save_raw_to_s3, load_raw_from_s3, latest_raw_key
    Store and retrieve raw API responses in S3.
listings_to_frame
    Turn raw listings into the columns the model expects.
explain_with_shap
    Show how much each feature pushed a prediction up or down.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from .valuation import FEATURE_COLUMNS, TARGET_COLUMN

RENTCAST_SALE_URL = "https://api.rentcast.io/v1/listings/sale"
MAX_PAGE_SIZE = 500  # RentCast returns at most 500 listings per request


@dataclass
class Config:
    """Settings for the live pipeline, read from environment variables.

    Attributes
    ----------
    rentcast_api_key : str
        RentCast API key (sent in the ``X-Api-Key`` header).
    s3_bucket : str
        Name of the S3 bucket that stores raw API responses.
    aws_region : str
        AWS region of the bucket, e.g. ``"us-east-1"``.
    s3_prefix : str
        Folder inside the bucket for raw files.
    """

    rentcast_api_key: str
    s3_bucket: str
    aws_region: str = "us-east-1"
    s3_prefix: str = "raw/rentcast"

    def __repr__(self) -> str:
        # Never print the API key, even by accident in a log or traceback.
        return (f"Config(rentcast_api_key='***', s3_bucket={self.s3_bucket!r}, "
                f"aws_region={self.aws_region!r}, s3_prefix={self.s3_prefix!r})")


def load_config(env_file: Optional[str] = ".env") -> Config:
    """Read the RentCast key and S3 settings from ``.env`` and the environment.

    AWS credentials themselves (``AWS_ACCESS_KEY_ID``,
    ``AWS_SECRET_ACCESS_KEY``) are not stored here; boto3 reads them from
    the same environment on its own.

    Parameters
    ----------
    env_file : str or None, default ".env"
        Path to the ``.env`` file. Pass None to use only variables that are
        already set.

    Returns
    -------
    Config
        The settings needed by the rest of this module.

    Raises
    ------
    ValueError
        If ``RENTCAST_API_KEY`` or ``S3_BUCKET_NAME`` is missing. Only the
        variable names are reported, never their values.

    Examples
    --------
    >>> os.environ["RENTCAST_API_KEY"] = "test-key"
    >>> os.environ["S3_BUCKET_NAME"] = "my-bucket"
    >>> load_config(env_file=None).s3_bucket
    'my-bucket'
    """
    if env_file:
        from dotenv import load_dotenv  # optional dependency, imported only when needed
        load_dotenv(env_file)  # does nothing if the file doesn't exist
    required = {"RENTCAST_API_KEY": os.getenv("RENTCAST_API_KEY"),
                "S3_BUCKET_NAME": os.getenv("S3_BUCKET_NAME")}
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Missing settings in .env or environment: {', '.join(missing)}")
    return Config(
        rentcast_api_key=required["RENTCAST_API_KEY"],
        s3_bucket=required["S3_BUCKET_NAME"],
        aws_region=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        s3_prefix=os.getenv("S3_PREFIX", "raw/rentcast"),
    )


def fetch_listings(
    api_key: str,
    city: str = "Charlotte",
    state: str = "NC",
    max_listings: int = 500,
    property_type: Optional[str] = "Single Family",
    session: Any = None,
    timeout: float = 30.0,
) -> List[Dict[str, Any]]:
    """Download active sale listings for one city from the RentCast API.

    Requests pages of up to 500 listings (``limit`` + ``offset``) until
    ``max_listings`` is reached or RentCast runs out of results. Each
    request counts against your RentCast plan, so start small.

    Parameters
    ----------
    api_key : str
        RentCast API key.
    city : str, default "Charlotte"
        City name. RentCast treats it as case-sensitive.
    state : str, default "NC"
        Two-letter state code.
    max_listings : int, default 500
        Upper limit on listings to download.
    property_type : str or None, default "Single Family"
        RentCast property type filter. None returns every type.
    session : requests.Session, optional
        Reuse an existing session (also lets tests pass a fake one).
    timeout : float, default 30.0
        Seconds to wait for each response.

    Returns
    -------
    list of dict
        One dict per listing, exactly as RentCast returned it.

    Raises
    ------
    RuntimeError
        If RentCast answers with an error status (e.g. 401 for a bad key).

    Examples
    --------
    >>> listings = fetch_listings(cfg.rentcast_api_key, max_listings=50)  # doctest: +SKIP
    >>> listings[0]["formattedAddress"]  # doctest: +SKIP
    '123 Main St, Charlotte, NC 28202'
    """
    if max_listings < 1:
        raise ValueError("max_listings must be at least 1")
    if session is None:
        import requests  # optional dependency
        session = requests.Session()

    listings: List[Dict[str, Any]] = []
    offset = 0
    while len(listings) < max_listings:
        page_size = min(MAX_PAGE_SIZE, max_listings - len(listings))
        params = {"city": city, "state": state, "status": "Active",
                  "limit": page_size, "offset": offset}
        if property_type:
            params["propertyType"] = property_type
        response = session.get(
            RENTCAST_SALE_URL,
            headers={"X-Api-Key": api_key, "Accept": "application/json"},
            params=params,
            timeout=timeout,
        )
        if response.status_code != 200:
            # Show RentCast's message but never the key itself.
            raise RuntimeError(
                f"RentCast request failed ({response.status_code}): {response.text[:200]}"
            )
        page = response.json()
        listings.extend(page)
        if len(page) < page_size:  # a short page means there are no more results
            break
        offset += len(page)
    return listings[:max_listings]


def make_raw_key(prefix: str, city: str, state: str,
                 when: Optional[datetime] = None) -> str:
    """Build the S3 key for a raw download, stamped with the UTC time.

    Parameters
    ----------
    prefix : str
        Folder inside the bucket, e.g. ``"raw/rentcast"``.
    city, state : str
        Location the listings came from.
    when : datetime, optional
        Timestamp to use. Defaults to now (UTC).

    Returns
    -------
    str
        A key like ``raw/rentcast/NC/charlotte/2026-11-30T224500Z.json``.

    Examples
    --------
    >>> make_raw_key("raw/rentcast", "Charlotte", "NC",
    ...              datetime(2026, 11, 30, 22, 45, tzinfo=timezone.utc))
    'raw/rentcast/NC/charlotte/2026-11-30T224500Z.json'
    """
    when = when or datetime.now(timezone.utc)
    stamp = when.strftime("%Y-%m-%dT%H%M%SZ")
    city_slug = city.lower().replace(" ", "-")
    return f"{prefix.rstrip('/')}/{state.upper()}/{city_slug}/{stamp}.json"


def _s3_client(s3_client: Any, region: Optional[str]) -> Any:
    """Return the given client, or make a boto3 S3 client if none was given."""
    if s3_client is not None:
        return s3_client
    import boto3  # optional dependency
    return boto3.client("s3", region_name=region)


def save_raw_to_s3(listings: List[Dict[str, Any]], bucket: str, key: str,
                   s3_client: Any = None, region: Optional[str] = None) -> str:
    """Write the raw RentCast response to S3 as JSON.

    Keeping the untouched response means we can retrain later on exactly
    the same data, or re-clean it differently, without paying for the
    API call again.

    Parameters
    ----------
    listings : list of dict
        Output of ``fetch_listings``.
    bucket : str
        S3 bucket name.
    key : str
        Object key, usually from ``make_raw_key``.
    s3_client : boto3 S3 client, optional
        Existing client (tests pass a fake one).
    region : str, optional
        AWS region, used only when a new client has to be created.

    Returns
    -------
    str
        The object's location as ``s3://bucket/key``.

    Examples
    --------
    >>> uri = save_raw_to_s3(listings, cfg.s3_bucket, key)  # doctest: +SKIP
    """
    client = _s3_client(s3_client, region)
    client.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(listings).encode("utf-8"),
        ContentType="application/json",
    )
    return f"s3://{bucket}/{key}"


def load_raw_from_s3(bucket: str, key: str, s3_client: Any = None,
                     region: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read a raw RentCast response back from S3.

    Parameters
    ----------
    bucket : str
        S3 bucket name.
    key : str
        Object key written by ``save_raw_to_s3``.
    s3_client : boto3 S3 client, optional
        Existing client (tests pass a fake one).
    region : str, optional
        AWS region, used only when a new client has to be created.

    Returns
    -------
    list of dict
        The listings exactly as they were saved.

    Examples
    --------
    >>> listings = load_raw_from_s3(cfg.s3_bucket, key)  # doctest: +SKIP
    """
    client = _s3_client(s3_client, region)
    body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
    return json.loads(body)


def latest_raw_key(bucket: str, prefix: str, s3_client: Any = None,
                   region: Optional[str] = None) -> str:
    """Find the most recently saved raw file under a prefix.

    Parameters
    ----------
    bucket : str
        S3 bucket name.
    prefix : str
        Folder to search, e.g. ``"raw/rentcast/NC/charlotte"``.
    s3_client : boto3 S3 client, optional
        Existing client (tests pass a fake one).
    region : str, optional
        AWS region, used only when a new client has to be created.

    Returns
    -------
    str
        Key of the newest ``.json`` object.

    Raises
    ------
    FileNotFoundError
        If no ``.json`` files exist under ``prefix``.
    """
    client = _s3_client(s3_client, region)
    newest = None
    # list_objects_v2 returns at most 1,000 keys per call, so page through.
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".json") and (newest is None or obj["LastModified"] > newest["LastModified"]):
                newest = obj
    if newest is None:
        raise FileNotFoundError(f"No raw .json files found under s3://{bucket}/{prefix}")
    return newest["Key"]


def listings_to_frame(listings: List[Dict[str, Any]]) -> pd.DataFrame:
    """Turn raw RentCast listings into the table ``train_and_evaluate`` expects.

    Keeps the listing ``id`` and ``formattedAddress`` (handy for reading
    results), the five model features, and ``price``. Fields a listing
    doesn't have become NaN; duplicate listing ids are dropped.

    Parameters
    ----------
    listings : list of dict
        Raw listings from ``fetch_listings`` or ``load_raw_from_s3``.

    Returns
    -------
    pandas.DataFrame
        Columns ``id``, ``formattedAddress``, the five features, ``price``.

    Examples
    --------
    >>> raw = [{"id": "a1", "formattedAddress": "1 Elm St, Charlotte, NC",
    ...         "bedrooms": 3, "bathrooms": 2, "squareFootage": 1650,
    ...         "yearBuilt": 2005, "price": 425000}]
    >>> df = listings_to_frame(raw)
    >>> df.columns.tolist()
    ['id', 'formattedAddress', 'bedrooms', 'bathrooms', 'squareFootage', 'yearBuilt', 'lotSize', 'price']
    >>> bool(df["lotSize"].isna().iloc[0])
    True
    """
    columns = ["id", "formattedAddress", *FEATURE_COLUMNS, TARGET_COLUMN]
    # .get() fills in None for any field a listing is missing.
    rows = [{col: item.get(col) for col in columns} for item in listings]
    df = pd.DataFrame(rows, columns=columns)
    # The same house can show up twice across pages; keep the first copy.
    with_id = df["id"].notna()
    df = pd.concat([df[with_id].drop_duplicates(subset="id"), df[~with_id]])
    for col in [*FEATURE_COLUMNS, TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


def explain_with_shap(model: Any, listings: pd.DataFrame) -> pd.DataFrame:
    """Show how much each feature raised or lowered each predicted price.

    Uses SHAP's TreeExplainer on the Random Forest inside the pipeline.
    For each house, the base value plus that row's SHAP values equals the
    predicted price. SHAP explains the model; it does not prove the model
    is fair or correct.

    Parameters
    ----------
    model : sklearn.pipeline.Pipeline
        Trained pipeline from ``train_and_evaluate`` (steps ``imputer`` and
        ``regressor``).
    listings : pandas.DataFrame
        Houses to explain; must contain the five feature columns.

    Returns
    -------
    pandas.DataFrame
        One row per house, one column per feature (in USD), plus
        ``base_value``.

    Raises
    ------
    ImportError
        If the ``shap`` package isn't installed.

    Examples
    --------
    >>> contributions = explain_with_shap(model, df.head(3))  # doctest: +SKIP
    >>> contributions.loc[0, "squareFootage"]  # doctest: +SKIP
    61250.4
    """
    try:
        import shap
    except ImportError as err:
        raise ImportError("SHAP is not installed. Run: pip install -r requirements-live.txt") from err

    from .valuation import prepare_features

    # SHAP needs the same filled-in numbers the forest actually saw.
    features = prepare_features(listings)
    filled = model.named_steps["imputer"].transform(features)
    explainer = shap.TreeExplainer(model.named_steps["regressor"])
    values = explainer.shap_values(filled)
    result = pd.DataFrame(values, columns=FEATURE_COLUMNS, index=listings.index)
    base = explainer.expected_value
    result["base_value"] = float(base[0] if hasattr(base, "__len__") else base)
    return result
