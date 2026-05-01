# -*- coding: utf-8 -*-
"""
生成模型1训练CSV：train_model1_lowcarbon_config.csv

优先使用已补齐的 vmCloud_data_model1_filled.csv，
若不存在则回退到 vmCloud_data.csv 并在脚本内做最小补齐。
"""

from pathlib import Path
import pandas as pd

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
PROCESSED = BASE / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

VM_FILLED = BASE / "new model" / "vmCloud_data_model1_filled.csv"
VM_RAW = BASE / "new model" / "vmCloud_data.csv"

SPEC_FILE = PROCESSED / "dim_instance_specs.csv"
PRICE_FILE = PROCESSED / "fact_instance_price_hourly.csv"
OUT_FILE = PROCESSED / "train_model1_lowcarbon_config.csv"


def _fill_numeric_by_group_then_global(df: pd.DataFrame, col: str, group_col: str = "vm_id") -> pd.Series:
    s = pd.to_numeric(df[col], errors="coerce")
    if group_col in df.columns:
        s = s.fillna(s.groupby(df[group_col]).transform("median"))
    med = s.median()
    if pd.notna(med):
        s = s.fillna(med)
    return s


def prepare_vm_profile() -> pd.DataFrame:
    vm_path = VM_FILLED if VM_FILLED.exists() else VM_RAW
    print(f"[INFO] VM source: {vm_path}")

    vm = pd.read_csv(vm_path, low_memory=False)
    vm["timestamp"] = pd.to_datetime(vm["timestamp"], errors="coerce")
    vm = vm.dropna(subset=["timestamp"]).copy()

    need_cols = ["memory_usage", "cpu_usage", "task_priority", "power_consumption"]
    for c in need_cols:
        if c not in vm.columns:
            raise ValueError(f"vm data missing required column: {c}")

    vm["memory_usage"] = _fill_numeric_by_group_then_global(vm, "memory_usage")
    vm["cpu_usage"] = _fill_numeric_by_group_then_global(vm, "cpu_usage")
    vm["power_consumption"] = _fill_numeric_by_group_then_global(vm, "power_consumption")
    vm["task_priority"] = _fill_numeric_by_group_then_global(vm, "task_priority").round()

    vm["ts_hour"] = vm["timestamp"].dt.floor("h")

    agg = vm.groupby(["ts_hour", "vm_id"], as_index=False).agg({
        "cpu_usage": "mean",
        "memory_usage": "mean",
        "network_traffic": "sum",
        "power_consumption": "mean",
        "execution_time": "sum",
        "task_priority": "max",
    }).rename(columns={"ts_hour": "timestamp"})

    vm_profile = agg.groupby("vm_id", as_index=False).agg({
        "cpu_usage": "mean",
        "memory_usage": "mean",
        "network_traffic": "mean",
        "power_consumption": "mean",
        "execution_time": "mean",
        "task_priority": "max",
    })

    return vm_profile.head(5000)


def load_candidates() -> pd.DataFrame:
    if not SPEC_FILE.exists():
        raise FileNotFoundError(f"missing file: {SPEC_FILE}")
    if not PRICE_FILE.exists():
        raise FileNotFoundError(f"missing file: {PRICE_FILE}")

    spec = pd.read_csv(SPEC_FILE, low_memory=False)
    price = pd.read_csv(PRICE_FILE, low_memory=False)

    spec_small = spec[[
        "cloud", "region", "instance_type", "vcpu", "memory_gb", "network_performance", "operating_system"
    ]].copy()
    spec_small = spec_small[spec_small["cloud"] == "aws"]
    spec_small = spec_small[spec_small["operating_system"].fillna("").isin(["Linux", "NA", ""])].head(300)
    spec_small["operating_system"] = spec_small["operating_system"].fillna("Linux").replace("", "Linux").replace("NA", "Linux")

    price_small = price[["cloud", "region", "instance_type", "price_usd_per_hour"]].copy()
    price_small["price_usd_per_hour"] = pd.to_numeric(price_small["price_usd_per_hour"], errors="coerce")
    price_small = price_small.dropna(subset=["price_usd_per_hour"])
    price_small = price_small.groupby(["cloud", "region", "instance_type"], as_index=False)["price_usd_per_hour"].min()

    cand = spec_small.merge(price_small, on=["cloud", "region", "instance_type"], how="left")
    cand = cand.dropna(subset=["price_usd_per_hour"])
    return cand.head(80)


def main():
    vm_profile = prepare_vm_profile()
    cand = load_candidates()

    vm_profile["k"] = 1
    cand["k"] = 1
    m1 = vm_profile.merge(cand, on="k", how="inner").drop(columns=["k"])

    m1["estimated_energy_kwh"] = m1["power_consumption"].clip(lower=0)
    m1["region_factor_gco2_per_kwh"] = 410.0
    m1["estimated_emission_kgco2"] = m1["estimated_energy_kwh"] * m1["region_factor_gco2_per_kwh"] / 1000.0
    m1["score_label"] = (m1["price_usd_per_hour"] * 0.5 + m1["estimated_emission_kgco2"] * 0.5)

    m1.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")

    print(f"[OK] generated: {OUT_FILE}")
    print(f"[INFO] rows={len(m1)}, cols={len(m1.columns)}")
    miss = (m1[["memory_usage", "cpu_usage", "task_priority", "power_consumption", "operating_system"]].isna().mean() * 100)
    print("[INFO] key missing ratio (%):", {k: round(v, 4) for k, v in miss.to_dict().items()})


if __name__ == "__main__":
    main()
