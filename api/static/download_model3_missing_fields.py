# -*- coding: utf-8 -*-
"""
模型3（train_model3_carbon_aware_scheduling）字段补充下载脚本
目标：补充时序调度所需字段（小时级碳强度 + 小时级电价）
"""

import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
EXT = BASE / "external_datasets"
EXT.mkdir(parents=True, exist_ok=True)


def get_json(url: str, retries: int = 3, sleep_seconds: float = 2.0):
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
                time.sleep(sleep_seconds)
    raise RuntimeError(f"request failed after {retries} retries: {url} -> {last_err}")


def to_ms(d: date, hour: int = 0, minute: int = 0, second: int = 0):
    dt = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def merge_local_monthly_uk_files() -> list:
    monthly_files = [
        EXT / "carbon_intensity_uk_2024_01.json",
        EXT / "carbon_intensity_uk_2024_02.json",
        EXT / "carbon_intensity_uk_2024_03.json",
    ]
    rows = []
    for p in monthly_files:
        if not p.exists():
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            part = obj.get("data", []) if isinstance(obj, dict) else []
            rows.extend(part)
            print(f"[OK] local {p.name} ({len(part)} rows)")
        except Exception as e:
            print(f"[WARN] local {p.name} parse failed -> {e}")
    return rows


def download_uk_carbon_q1_2024(out_path: Path):
    # 优先使用按时间窗口接口（该接口在你环境里可用性高于 /date/）
    month_ranges = [
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 31)),
    ]

    all_rows = []
    failed = False
    for start, end in month_ranges:
        url = f"https://api.carbonintensity.org.uk/intensity/{start.isoformat()}T00:00Z/{end.isoformat()}T23:30Z"
        try:
            payload = get_json(url)
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            all_rows.extend(rows)
            print(f"[OK] UK carbon {start}~{end} ({len(rows)} rows)")
        except Exception as e:
            failed = True
            print(f"[WARN] UK carbon API {start}~{end} failed -> {e}")
            break

    if failed or len(all_rows) == 0:
        print("[INFO] fallback to local monthly UK carbon files")
        all_rows = merge_local_monthly_uk_files()

    if len(all_rows) == 0:
        raise RuntimeError("UK carbon data empty after API + local fallback")

    merged = {"data": all_rows}
    out_path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {out_path.name} ({len(all_rows)} rows)")


def download_de_price_q1_2024_awattar(out_path: Path):
    month_ranges = [
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 31)),
    ]

    all_rows = []
    for start, end in month_ranges:
        start_ms = to_ms(start, 0, 0, 0)
        end_ms = to_ms(end, 23, 59, 59)
        url = f"https://api.awattar.de/v1/marketdata?start={start_ms}&end={end_ms}"
        payload = get_json(url)
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        all_rows.extend(rows)
        print(f"[OK] DE price {start}~{end} ({len(rows)} rows)")

    merged = {"object": "list", "data": all_rows}
    out_path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {out_path.name} ({len(all_rows)} rows)")


def main():
    try:
        download_uk_carbon_q1_2024(EXT / "carbon_intensity_uk_q1_2024.json")
    except Exception as e:
        print(f"[FAIL] UK carbon intensity -> {e}")

    try:
        download_de_price_q1_2024_awattar(EXT / "electricity_price_de_q1_2024.json")
    except Exception as e:
        print(f"[FAIL] DE electricity price -> {e}")

    print("\nDONE: model3 missing fields download finished")


if __name__ == "__main__":
    main()
