# -*- coding: utf-8 -*-
"""
Standalone generator for `fact_instance_price_hourly.csv`.

Goals:
1. Prefer real public price data
2. Never write fake 0.0 prices
3. Keep region values compatible with current processed specs
4. Be reproducible for thesis/demo use

Sources used:
- `external_datasets/instances_vantage.json` (primary, multi-region, Linux on-demand)
- `external_datasets/aws_ec2_us_east_1_index.json` (secondary fallback for us-east-1)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
EXT = BASE / "external_datasets"
OUT = BASE / "processed"
OUT.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT / "fact_instance_price_hourly.csv"

REGION_NAME_MAP = {
    "us-east-1": "US East (N. Virginia)",
    "us-east-2": "US East (Ohio)",
    "us-west-1": "US West (N. California)",
    "us-west-2": "US West (Oregon)",
    "eu-west-1": "EU (Ireland)",
    "eu-west-2": "EU (London)",
    "eu-west-3": "EU (Paris)",
    "eu-central-1": "EU (Frankfurt)",
    "eu-central-2": "EU (Zurich)",
    "ap-northeast-1": "Asia Pacific (Tokyo)",
    "ap-northeast-2": "Asia Pacific (Seoul)",
    "ap-northeast-3": "Asia Pacific (Osaka)",
    "ap-southeast-1": "Asia Pacific (Singapore)",
    "ap-southeast-2": "Asia Pacific (Sydney)",
    "ap-south-1": "Asia Pacific (Mumbai)",
    "ap-south-2": "Asia Pacific (Hyderabad)",
    "ca-central-1": "Canada (Central)",
    "sa-east-1": "South America (Sao Paulo)",
    "me-south-1": "Middle East (Bahrain)",
    "me-central-1": "Middle East (UAE)",
    "af-south-1": "Africa (Cape Town)",
}


def region_display(region_code: str) -> str:
    return REGION_NAME_MAP.get(region_code, region_code)


def normalize_region_value(region) -> str:
    s = str(region or "").strip()
    if not s:
        return s
    return REGION_NAME_MAP.get(s, s)


def safe_float(value):
    try:
        x = float(value)
        return x if x > 0 else None
    except Exception:
        return None


def load_vantage_prices() -> pd.DataFrame:
    path = EXT / "instances_vantage.json"
    if not path.exists():
        return pd.DataFrame(columns=["timestamp", "cloud", "region", "instance_type", "price_usd_per_hour", "source"])

    items = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in items:
        itype = item.get("instance_type")
        pricing = item.get("pricing", {})
        if not itype or not isinstance(pricing, dict):
            continue
        for region_code, region_payload in pricing.items():
            linux = region_payload.get("linux", {}) if isinstance(region_payload, dict) else {}
            price = safe_float(linux.get("ondemand"))
            if price is None:
                continue
            rows.append(
                {
                    "timestamp": None,
                    "cloud": "aws",
                    "region": region_display(region_code),
                    "instance_type": itype,
                    "price_usd_per_hour": price,
                    "source": "vantage_linux_ondemand",
                }
            )
    return pd.DataFrame(rows)


def load_aws_us_east_1_prices() -> pd.DataFrame:
    path = EXT / "aws_ec2_us_east_1_index.json"
    if not path.exists():
        return pd.DataFrame(columns=["timestamp", "cloud", "region", "instance_type", "price_usd_per_hour", "source"])

    aws = json.loads(path.read_text(encoding="utf-8"))
    products = aws.get("products", {})
    terms = aws.get("terms", {}).get("OnDemand", {})
    rows = []

    for sku, offers in terms.items():
        prod = products.get(sku, {})
        if prod.get("productFamily") != "Compute Instance":
            continue
        attr = prod.get("attributes", {})
        if attr.get("operatingSystem") != "Linux":
            continue
        if attr.get("tenancy") not in {None, "Shared"}:
            continue
        itype = attr.get("instanceType")
        region = attr.get("location")
        if not itype or not region:
            continue

        for offer in offers.values():
            for dim in offer.get("priceDimensions", {}).values():
                if dim.get("unit") != "Hrs":
                    continue
                price = safe_float(dim.get("pricePerUnit", {}).get("USD"))
                if price is None:
                    continue
                rows.append(
                    {
                        "timestamp": None,
                        "cloud": "aws",
                        "region": normalize_region_value(region),
                        "instance_type": itype,
                        "price_usd_per_hour": price,
                        "source": "aws_offer_index_linux_ondemand",
                    }
                )
    return pd.DataFrame(rows)


def main():
    vantage_df = load_vantage_prices()
    aws_df = load_aws_us_east_1_prices()

    price_df = pd.concat([vantage_df, aws_df], ignore_index=True)
    if price_df.empty:
        raise RuntimeError("No valid positive price records found from configured sources.")

    price_df["region"] = price_df["region"].apply(normalize_region_value)
    price_df["price_usd_per_hour"] = pd.to_numeric(price_df["price_usd_per_hour"], errors="coerce")
    price_df = price_df.dropna(subset=["price_usd_per_hour"]).copy()
    price_df = price_df[price_df["price_usd_per_hour"] > 0].copy()

    source_rank = {
        "vantage_linux_ondemand": 1,
        "aws_offer_index_linux_ondemand": 2,
    }
    price_df["source_rank"] = price_df["source"].map(source_rank).fillna(99)
    price_df = price_df.sort_values(
        ["cloud", "region", "instance_type", "source_rank", "price_usd_per_hour"]
    )
    price_df = price_df.drop_duplicates(subset=["cloud", "region", "instance_type"], keep="first")

    out_df = price_df[["timestamp", "cloud", "region", "instance_type", "price_usd_per_hour"]].copy()
    out_df = out_df.sort_values(["region", "instance_type"]).reset_index(drop=True)
    out_df.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")

    print("[OK] wrote:", OUT_FILE)
    print("[INFO] rows:", len(out_df))
    print("[INFO] zero-price rows:", int((out_df["price_usd_per_hour"] <= 0).sum()))
    print("[INFO] sample:")
    print(out_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
