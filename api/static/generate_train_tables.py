from pathlib import Path
import pandas as pd
# 1) 按你的项目路径改这里（建议保持不变）
BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
PROCESSED = BASE / "processed"
VM_FILE = PROCESSED / "fact_vm_workload_hourly.csv"
CARBON_FILE = PROCESSED / "fact_carbon_intensity_hourly.csv"
PRICE_FILE = PROCESSED / "fact_electricity_price_hourly.csv"
OUT_FILE = PROCESSED / "train_model3_carbon_aware_scheduling.csv"
def main():
    # 2) 读取数据
    vm = pd.read_csv(VM_FILE)
    carbon = pd.read_csv(CARBON_FILE)
    price = pd.read_csv(PRICE_FILE)
    # 3) 时间标准化到小时
    vm["timestamp"] = pd.to_datetime(vm["timestamp"], errors="coerce", utc=True).dt.floor("h").dt.tz_localize(None)
    carbon["timestamp"] = pd.to_datetime(carbon["timestamp"], errors="coerce", utc=True).dt.floor("h").dt.tz_localize(None)
    price["timestamp"] = pd.to_datetime(price["timestamp"], errors="coerce", utc=True).dt.floor("h").dt.tz_localize(None)
    vm = vm.dropna(subset=["timestamp"]).copy()
    carbon = carbon.dropna(subset=["timestamp"]).copy()
    price = price.dropna(subset=["timestamp"]).copy()

    # 3.1) 先补齐VM侧关键缺失值（模型3最优先）
    vm_key_cols = ["memory_usage", "cpu_usage", "power_consumption", "task_priority", "task_status"]
    vm_missing_before = (vm[vm_key_cols].isna().mean() * 100).to_dict()

    for col in ["memory_usage", "cpu_usage", "power_consumption"]:
        vm[col] = pd.to_numeric(vm[col], errors="coerce")
        if "vm_id" in vm.columns:
            vm[col] = vm[col].fillna(vm.groupby("vm_id")[col].transform("median"))
        if vm[col].notna().any():
            vm[col] = vm[col].fillna(vm[col].median())

    # task_priority 单独处理：避免整列为空导致无法用中位数补
    vm["task_priority"] = pd.to_numeric(vm["task_priority"], errors="coerce")
    if "vm_id" in vm.columns:
        vm["task_priority"] = vm["task_priority"].fillna(vm.groupby("vm_id")["task_priority"].transform("median"))
    if vm["task_priority"].notna().any():
        vm["task_priority"] = vm["task_priority"].fillna(vm["task_priority"].median())
    else:
        vm["task_priority"] = 3.0

    # task_status 用组内众数补，最后用全局众数兜底
    if "vm_id" in vm.columns:
        vm["task_status"] = vm["task_status"].fillna(
            vm.groupby("vm_id")["task_status"].transform(lambda s: s.mode().iloc[0] if not s.mode().empty else pd.NA)
        )
    global_mode = vm["task_status"].mode()
    vm["task_status"] = vm["task_status"].fillna(global_mode.iloc[0] if not global_mode.empty else "unknown")

    vm_missing_after = (vm[vm_key_cols].isna().mean() * 100).to_dict()
    print("[INFO] VM关键字段缺失率(补前%):", {k: round(v, 6) for k, v in vm_missing_before.items()})
    print("[INFO] VM关键字段缺失率(补后%):", {k: round(v, 6) for k, v in vm_missing_after.items()})
    # 4) 去重（同一小时取均值）
    carbon = (
        carbon.groupby("timestamp", as_index=False)["carbon_intensity_gco2_per_kwh"]
        .mean()
        .sort_values("timestamp")
    )
    price = (
        price.groupby("timestamp", as_index=False)["electricity_price_eur_per_mwh"]
        .mean()
        .sort_values("timestamp")
    )
    # 5) 主表按小时关联
    df = vm.merge(carbon, on="timestamp", how="left")
    df = df.merge(price, on="timestamp", how="left")
    # 6) 缺失值填充（避免训练时崩）
    if "carbon_intensity_gco2_per_kwh" in df.columns:
        carbon_num = pd.to_numeric(df["carbon_intensity_gco2_per_kwh"], errors="coerce")
        if carbon_num.notna().any():
            df["carbon_intensity_gco2_per_kwh"] = carbon_num.fillna(carbon_num.median())
        else:
            df["carbon_intensity_gco2_per_kwh"] = 200.0
    else:
        df["carbon_intensity_gco2_per_kwh"] = 200.0
    if "electricity_price_eur_per_mwh" in df.columns:
        price_num = pd.to_numeric(df["electricity_price_eur_per_mwh"], errors="coerce")
        if price_num.notna().any():
            df["electricity_price_eur_per_mwh"] = price_num.fillna(price_num.median())
        else:
            df["electricity_price_eur_per_mwh"] = 80.0
    else:
        df["electricity_price_eur_per_mwh"] = 80.0
    # 7) 构造训练特征/标签
    df["hour"] = df["timestamp"].dt.hour
    df["is_peak_hour"] = df["hour"].between(9, 21).astype(int)
    # 奖励函数（可按论文再调权重）
    df["reward"] = -(
        0.5 * df["power_consumption"].fillna(0)
        + 0.003 * df["carbon_intensity_gco2_per_kwh"].fillna(0)
        + 0.01 * df["electricity_price_eur_per_mwh"].fillna(0)
    )
    # 二分类动作标签：1=建议延迟/迁移，0=立即执行
    # 逻辑：碳强度高 且 任务优先级低 时标记为1
    task_priority_num = pd.to_numeric(df["task_priority"], errors="coerce").fillna(0)
    df["action_label"] = (
        (df["carbon_intensity_gco2_per_kwh"] > df["carbon_intensity_gco2_per_kwh"].median()) &
        (task_priority_num < 4)
    ).astype(int)
    # 8) 输出
    df.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"[OK] 已生成: {OUT_FILE}")
    print(f"[INFO] 行数: {len(df)}, 列数: {len(df.columns)}")
    print("[INFO] 列名:", list(df.columns))
if __name__ == "__main__":
    main()