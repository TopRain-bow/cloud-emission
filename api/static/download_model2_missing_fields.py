# -*- coding: utf-8 -*-
"""
模型2（train_model2_green_transition_path）字段补充下载脚本
目标：补充区域转型决策常用字段（国家/区域能源与碳强度背景）
"""

from pathlib import Path
from urllib.request import urlopen, Request

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
EXT = BASE / "external_datasets"
EXT.mkdir(parents=True, exist_ok=True)


def download(url: str, out_path: Path):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=180) as resp:
        data = resp.read()
    out_path.write_bytes(data)
    print(f"[OK] {out_path.name} ({len(data)} bytes)")


def main():
    # 这些文件可用于补充“区域迁移/转型路径”上下文特征（能源结构、碳强度趋势）
    targets = [
        (
            "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
            EXT / "owid_energy_data.csv",
        ),
        (
            "https://ourworldindata.org/grapher/co2-per-unit-energy.csv?v=1&csvType=full&useColumnShortNames=true",
            EXT / "owid_co2_per_unit_energy.csv",
        ),
    ]

    for url, out_path in targets:
        try:
            download(url, out_path)
        except Exception as e:
            print(f"[FAIL] {url} -> {e}")

    print("\nDONE: model2 missing fields download finished")


if __name__ == "__main__":
    main()
