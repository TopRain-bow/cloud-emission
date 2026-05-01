# -*- coding: utf-8 -*-
"""
基于现有 vmCloud_data.csv 自动补齐模型1所需字段，并输出可训练文件。

补齐字段：
- memory_usage
- cpu_usage
- task_priority
- power_consumption

输出：
- vmCloud_data_model1_filled.csv
- model1_workload_fill_report.json
"""

import json
from pathlib import Path

import pandas as pd

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
VM_SRC = BASE / "new model" / "vmCloud_data.csv"
VM_OUT = BASE / "new model" / "vmCloud_data_model1_filled.csv"
REPORT_OUT = BASE / "external_datasets" / "model1_workload_fill_report.json"


def _fill_numeric_by_group_then_global(df: pd.DataFrame, col: str, group_col: str = "vm_id") -> pd.Series:
    s = pd.to_numeric(df[col], errors="coerce")
    if group_col in df.columns:
        s = s.fillna(s.groupby(df[group_col]).transform("median"))
    global_median = s.median()
    if pd.notna(global_median):
        s = s.fillna(global_median)
    return s


def _normalize_task_priority(df: pd.DataFrame) -> pd.Series:
    raw = df["task_priority"]

    # 先尝试直接数值化
    num = pd.to_numeric(raw, errors="coerce")

    # 如果全是空，按文本优先级映射
    if num.notna().sum() == 0:
        mapping = {
            "low": 1,
            "l": 1,
            "medium": 3,
            "med": 3,
            "normal": 3,
            "mid": 3,
            "high": 5,
            "h": 5,
            "urgent": 5,
            "critical": 5,
            "p0": 5,
            "p1": 4,
            "p2": 3,
            "p3": 2,
            "p4": 1,
        }
        txt = raw.astype(str).str.strip().str.lower()
        num = txt.map(mapping)

    # 组内 + 全局补齐
    if "vm_id" in df.columns:
        num = num.fillna(num.groupby(df["vm_id"]).transform("median"))
    med = num.median()
    if pd.notna(med):
        num = num.fillna(med)

    # 再兜底到 3（中优先级）
    num = num.fillna(3)
    return num.round().astype("Int64")


def main():
    if not VM_SRC.exists():
        raise FileNotFoundError(f"源文件不存在: {VM_SRC}")

    df = pd.read_csv(VM_SRC, low_memory=False)

    required = ["memory_usage", "cpu_usage", "task_priority", "power_consumption"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"源数据缺少必要列: {missing_cols}")

    before_missing = {c: float(df[c].isna().mean()) for c in required}

    df["memory_usage"] = _fill_numeric_by_group_then_global(df, "memory_usage")
    df["cpu_usage"] = _fill_numeric_by_group_then_global(df, "cpu_usage")
    df["power_consumption"] = _fill_numeric_by_group_then_global(df, "power_consumption")
    df["task_priority"] = _normalize_task_priority(df)

    after_missing = {c: float(df[c].isna().mean()) for c in required}

    VM_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(VM_OUT, index=False, encoding="utf-8-sig")

    report = {
        "source": str(VM_SRC),
        "output": str(VM_OUT),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "before_missing_ratio": before_missing,
        "after_missing_ratio": after_missing,
    }
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] filled file: {VM_OUT}")
    print(f"[OK] report file: {REPORT_OUT}")
    for c in required:
        print(f"[FILL] {c}: {before_missing[c]*100:.2f}% -> {after_missing[c]*100:.2f}%")


if __name__ == "__main__":
    main()
