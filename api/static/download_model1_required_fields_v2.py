# -*- coding: utf-8 -*-
"""
模型1字段下载（JSON-only）

任务1：只下载 JSON 数据源
- aws_ec2_region_index.json
- aws_ec2_us_east_1_index.json
- aws_ec2_price_index.json (全量大文件)
- instances_vantage.json

任务2说明：
memory_usage / cpu_usage / task_priority / power_consumption 属于业务工作负载字段，
不在 AWS 定价 JSON 或实例规格 JSON 中，无法通过本脚本从公开定价接口直接下载补齐。
"""

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
EXT = BASE / "external_datasets"
EXT.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def is_valid_json_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    try:
        load_json(path)
        return True
    except Exception:
        return False


def validate_json(path: Path):
    try:
        obj = load_json(path)
        if isinstance(obj, dict):
            data = obj.get("data")
            data_len = len(data) if isinstance(data, list) else "NA"
            print(f"[VALID] {path.name} -> dict, data_len={data_len}")
        elif isinstance(obj, list):
            print(f"[VALID] {path.name} -> list, len={len(obj)}")
        else:
            print(f"[VALID] {path.name} -> {type(obj).__name__}")
    except Exception as e:
        print(f"[INVALID] {path.name}: {e}")


def is_large_price_file_complete(path: Path, min_size_bytes: int = 5 * 1024 * 1024 * 1024) -> bool:
    return path.exists() and path.stat().st_size >= min_size_bytes and is_valid_json_file(path)


def download_stream_resume(url: str, out_path: Path, chunk_size: int = 1024 * 1024, retries: int = 3):
    part_path = out_path.with_suffix(out_path.suffix + ".part")
    last_err = None

    for i in range(1, retries + 1):
        try:
            start = part_path.stat().st_size if part_path.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            if start > 0:
                headers["Range"] = f"bytes={start}-"

            req = Request(url, headers=headers)
            with urlopen(req, timeout=180) as resp, part_path.open("ab" if start > 0 else "wb") as f:
                total = start
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
                    if total % (200 * 1024 * 1024) < chunk_size:
                        print(f"[DOWNLOADING] {out_path.name}: {total // (1024 * 1024)} MB")

            part_path.replace(out_path)
            print(f"[OK] {out_path.name} ({out_path.stat().st_size} bytes)")
            return
        except KeyboardInterrupt:
            print("[INTERRUPTED] user cancelled, .part preserved for resume")
            raise
        except Exception as e:
            last_err = e
            if i < retries:
                print(f"[RETRY] {out_path.name} due to: {e}")
                time.sleep(2)

    raise RuntimeError(f"download failed after {retries} retries: {url} -> {last_err}")


def main():
    targets = [
        (
            "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/region_index.json",
            EXT / "aws_ec2_region_index.json",
            False,
        ),
        (
            "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json",
            EXT / "aws_ec2_us_east_1_index.json",
            False,
        ),
        (
            "https://instances.vantage.sh/instances.json",
            EXT / "instances_vantage.json",
            False,
        ),
        (
            "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/index.json",
            EXT / "aws_ec2_price_index.json",
            True,
        ),
    ]

    for url, out_path, is_big in targets:
        try:
            if is_big:
                if is_large_price_file_complete(out_path):
                    print(f"[SKIP] {out_path.name} already complete ({out_path.stat().st_size} bytes)")
                    validate_json(out_path)
                else:
                    print(f"[INFO] {out_path.name} incomplete, continue/resume downloading...")
                    download_stream_resume(url, out_path)
                    validate_json(out_path)
            else:
                if is_valid_json_file(out_path):
                    print(f"[SKIP] {out_path.name} already exists and is valid")
                    validate_json(out_path)
                else:
                    download_stream_resume(url, out_path)
                    validate_json(out_path)
        except Exception as e:
            print(f"[FAIL] {url} -> {e}")

    print("\n[NOTE] model1 missing workload fields (memory_usage/cpu_usage/task_priority/power_consumption) are not downloadable from pricing JSON APIs.")
    print("DONE: model1 required JSON download finished")


if __name__ == "__main__":
    main()
