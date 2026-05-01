# -*- coding: utf-8 -*-
"""
模型3字段下载（增强版）
下载并生成：
1) carbon_intensity_uk_q1_2024.json
2) electricity_price_de_q1_2024.json
"""

import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
EXT = BASE / "external_datasets"
EXT.mkdir(parents=True, exist_ok=True)


def get_json(url: str, retries: int = 3):
    last_err = None
    for i in range(1, retries + 1):
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except KeyboardInterrupt:
            raise
        except Exception as e:
            last_err = e
            if i < retries:
                time.sleep(2)
    raise RuntimeError(f"request failed after {retries} retries: {url} -> {last_err}")


def to_ms(d: date, hour: int, minute: int, second: int):
    dt = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def download_uk_carbon_q1_2024(out_path: Path):
    month_ranges = [
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 31)),
    ]
    rows = []
    for start, end in month_ranges:
        url = f"https://api.carbonintensity.org.uk/intensity/{start.isoformat()}T00:00Z/{end.isoformat()}T23:30Z"
        payload = get_json(url)
        part = payload.get("data", []) if isinstance(payload, dict) else []
        rows.extend(part)
        print(f"[OK] UK carbon {start}~{end} ({len(part)} rows)")

    out_path.write_text(json.dumps({"data": rows}, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {out_path.name} ({len(rows)} rows)")


def download_de_price_q1_2024(out_path: Path):
    month_ranges = [
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 31)),
    ]
    rows = []
    for start, end in month_ranges:
        start_ms = to_ms(start, 0, 0, 0)
        end_ms = to_ms(end, 23, 59, 59)
        url = f"https://api.awattar.de/v1/marketdata?start={start_ms}&end={end_ms}"
        payload = get_json(url)
        part = payload.get("data", []) if isinstance(payload, dict) else []
        rows.extend(part)
        print(f"[OK] DE price {start}~{end} ({len(part)} rows)")

    out_path.write_text(json.dumps({"object": "list", "data": rows}, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {out_path.name} ({len(rows)} rows)")


def main():
    try:
        download_uk_carbon_q1_2024(EXT / "carbon_intensity_uk_q1_2024.json")
    except Exception as e:
        print(f"[FAIL] UK carbon intensity -> {e}")

    try:
        download_de_price_q1_2024(EXT / "electricity_price_de_q1_2024.json")
    except Exception as e:
        print(f"[FAIL] DE electricity price -> {e}")

    print("\nDONE: model3 required fields download finished")


if __name__ == "__main__":
    main()
