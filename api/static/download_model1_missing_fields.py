# -*- coding: utf-8 -*-
"""
模型1（train_model1_lowcarbon_config）字段补充下载脚本
目标：补充实例规格/价格相关字段（vcpu、memory、network、ebs、ondemand_price）
"""

import json
from pathlib import Path
from urllib.request import urlopen, Request

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
EXT = BASE / "external_datasets"
EXT.mkdir(parents=True, exist_ok=True)


def download(url: str, out_path: Path):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=120) as resp:
        data = resp.read()
    out_path.write_bytes(data)
    print(f"[OK] {out_path.name} ({len(data)} bytes)")


def validate_json(path: Path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        print(f"[VALID] {path.name} -> {type(obj).__name__}")
    except Exception as e:
        print(f"[INVALID] {path.name}: {e}")


def main():
    targets = [
        (
            "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/region_index.json",
            EXT / "aws_ec2_region_index.json",
        ),
        (
            "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/index.json",
            EXT / "aws_ec2_price_index.json",
        ),
        (
            "https://instances.vantage.sh/instances.json",
            EXT / "instances_vantage.json",
        ),
    ]

    for url, out_path in targets:
        try:
            download(url, out_path)
            validate_json(out_path)
        except Exception as e:
            print(f"[FAIL] {url} -> {e}")

    print("\nDONE: model1 missing fields download finished")


if __name__ == "__main__":
    main()
