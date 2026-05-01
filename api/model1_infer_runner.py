from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data_raw" / "processed"
MAKEUP = PROCESSED / "makeup"
MODEL = PROCESSED / "models" / "model1_recommender_pipeline.pkl"
SPECS = PROCESSED / "dim_instance_specs.csv"
PRICE = PROCESSED / "fact_instance_price_hourly.csv"
CARBON = PROCESSED / "fact_carbon_intensity_hourly.csv"
SCHEDULE = PROCESSED / "models" / "model1_recommender_schedule_hours.csv"
REGION_DIM = MAKEUP / "dim_region.csv"
FEATURES = ["cpu_usage","memory_usage","network_traffic","power_consumption","execution_time","task_priority","cloud","region","instance_type","vcpu","memory_gb","network_performance","operating_system","price_usd_per_hour","estimated_energy_kwh","region_factor_gco2_per_kwh","estimated_emission_kgco2"]
WEIGHTS = {"balanced":(0.40,0.40,0.20),"cost":(0.72,0.13,0.15),"carbon":(0.13,0.72,0.15)}
REGION_ALIASES = {
    "us-east-1": "US East (N. Virginia)",
    "us-east-2": "US East (Ohio)",
    "us-west-1": "US West (N. California)",
    "us-west-2": "US West (Oregon)",
    "ca-central-1": "Canada (Central)",
    "af-south-1": "Africa (Cape Town)",
    "ap-northeast-1": "Asia Pacific (Tokyo)",
    "ap-northeast-2": "Asia Pacific (Seoul)",
    "ap-northeast-3": "Asia Pacific (Osaka)",
    "ap-south-1": "Asia Pacific (Mumbai)",
    "ap-south-2": "Asia Pacific (Hyderabad)",
    "ap-southeast-1": "Asia Pacific (Singapore)",
    "ap-southeast-2": "Asia Pacific (Sydney)",
    "eu-central-1": "EU (Frankfurt)",
    "eu-central-2": "EU (Zurich)",
    "eu-west-1": "EU (Ireland)",
    "eu-west-2": "EU (London)",
    "eu-west-3": "EU (Paris)",
    "me-south-1": "Middle East (Bahrain)",
    "me-central-1": "Middle East (UAE)",
    "sa-east-1": "South America (Sao Paulo)",
}



def _parse_network_bandwidth_mbps(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        return v if np.isfinite(v) and v > 0 else np.nan
    s = str(value).strip()
    if not s:
        return np.nan
    num = pd.to_numeric(s, errors="coerce")
    if pd.notna(num) and float(num) > 0:
        return float(num)
    low = s.lower().replace("up to", "").replace("upto", "").replace(">", "").strip()
    import re
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", low)
    if not m:
        return np.nan
    val = float(m.group(1))
    if "tbps" in low or "terabit" in low:
        return val * 1_000_000.0
    if "gbps" in low or "gigabit" in low:
        return val * 1_000.0
    if "mbps" in low or "megabit" in low:
        return val
    if "kbps" in low or "kilobit" in low:
        return val / 1_000.0
    return val



def load_pool() -> pd.DataFrame:
    specs = pd.read_csv(SPECS, low_memory=False)
    prices = pd.read_csv(PRICE, low_memory=False)
    specs["vcpu"] = pd.to_numeric(specs.get("vcpu"), errors="coerce")
    specs["memory_gb"] = pd.to_numeric(specs.get("memory_gb"), errors="coerce")
    specs["network_bandwidth_mbps"] = specs.get("network_bandwidth_mbps")
    specs["network_bandwidth_mbps"] = specs["network_bandwidth_mbps"].apply(_parse_network_bandwidth_mbps)
    if "network_performance" in specs.columns:
        perf_bw = specs["network_performance"].apply(_parse_network_bandwidth_mbps)
        specs["network_bandwidth_mbps"] = specs["network_bandwidth_mbps"].fillna(perf_bw)
    specs["network_bandwidth_mbps"] = specs["network_bandwidth_mbps"].fillna(specs["network_bandwidth_mbps"].median())
    prices["price_usd_per_hour"] = pd.to_numeric(prices.get("price_usd_per_hour"), errors="coerce")
    specs = specs[specs.get("operating_system","").fillna("").astype(str).str.contains("Linux", case=False, na=False)]
    specs = specs[specs.get("tenancy","Shared").fillna("Shared").astype(str).eq("Shared")]
    specs = specs.drop_duplicates(subset=["cloud","region","instance_type"], keep="first")
    prices = prices.dropna(subset=["price_usd_per_hour"])
    prices = prices[prices["price_usd_per_hour"] > 0]
    prices = prices.sort_values(["cloud","region","instance_type","price_usd_per_hour"]).drop_duplicates(subset=["cloud","region","instance_type"], keep="first")

    merged = specs.merge(prices[["cloud","region","instance_type","price_usd_per_hour"]], on=["cloud","region","instance_type"], how="inner", suffixes=("_spec", "_price"))
    if "region_spec" in merged.columns and "region_price" in merged.columns:
        merged["region"] = merged["region_price"].where(merged["region_price"].astype(str).str.strip() != "", merged["region_spec"])
        merged = merged.drop(columns=["region_spec", "region_price"])
    merged["region"] = merged["region"].astype(str).str.strip()
    merged = merged.dropna(subset=["vcpu","memory_gb","price_usd_per_hour"])
    return merged.reset_index(drop=True)


def _region_display_to_code_map() -> dict[str, str]:
    if not REGION_DIM.exists():
        return {}
    d = pd.read_csv(REGION_DIM, low_memory=False)
    if d.empty or "region_display_name" not in d.columns or "region_code" not in d.columns:
        return {}
    d["region_display_name"] = d["region_display_name"].astype(str).str.strip()
    d["region_code"] = d["region_code"].astype(str).str.strip()
    d = d[(d["region_display_name"] != "") & (d["region_code"] != "")].drop_duplicates("region_display_name", keep="first")
    return dict(zip(d["region_display_name"], d["region_code"]))


def _region_code_to_display_map() -> dict[str, str]:
    mapping = _region_display_to_code_map()
    return {str(code).strip(): str(display).strip() for display, code in mapping.items() if str(code).strip() and str(display).strip()}


def _normalize_region_value(region: str) -> str:
    raw = str(region or "").strip()
    if not raw:
        return ""
    alias = REGION_ALIASES.get(raw.lower())
    if alias:
        return alias
    code_to_display = _region_code_to_display_map()
    if raw in code_to_display:
        return code_to_display[raw]
    lower_map = {k.lower(): v for k, v in code_to_display.items()}
    return lower_map.get(raw.lower(), raw)


def _region_match_mask(series: pd.Series, region: str) -> pd.Series:
    raw = str(region or "").strip()
    if not raw:
        return pd.Series(True, index=series.index)
    display = _normalize_region_value(raw)
    values = series.astype(str).str.strip()
    cmp = {raw.lower(), display.lower()}
    if raw.lower() in REGION_ALIASES:
        cmp.add(REGION_ALIASES[raw.lower()].lower())
    alias_inverse = {v.lower(): k.lower() for k, v in REGION_ALIASES.items()}
    if display.lower() in alias_inverse:
        cmp.add(alias_inverse[display.lower()])
    code_map = _region_display_to_code_map()
    if display in code_map:
        cmp.add(str(code_map[display]).strip().lower())
    return values.str.lower().isin(cmp)


def _region_display_to_id_map() -> dict[str, str]:
    if not REGION_DIM.exists():
        return {}
    d = pd.read_csv(REGION_DIM, low_memory=False)
    if d.empty or "region_display_name" not in d.columns or "region_id" not in d.columns:
        return {}
    d["region_display_name"] = d["region_display_name"].astype(str).str.strip()
    d["region_id"] = d["region_id"].astype(str).str.strip()
    d = d[(d["region_display_name"] != "") & (d["region_id"] != "")].drop_duplicates("region_display_name", keep="first")
    return dict(zip(d["region_display_name"], d["region_id"]))


def region_factor_map() -> tuple[dict[str, float], float]:
    # 基于训练同源数据按 region_id 计算碳强度中位数
    carbon_makeup = MAKEUP / "fact_region_carbon_hourly.csv"
    if not carbon_makeup.exists():
        if not CARBON.exists():
            return {}, 150.0
        df = pd.read_csv(CARBON, low_memory=False)
        s = pd.to_numeric(df.get("carbon_intensity_gco2_per_kwh"), errors="coerce").dropna()
        g = float(s.median()) if not s.empty else 150.0
        return {}, g

    cm = pd.read_csv(carbon_makeup, low_memory=False)
    cm["carbon_intensity_gco2_per_kwh"] = pd.to_numeric(cm.get("carbon_intensity_gco2_per_kwh"), errors="coerce")
    med = cm.dropna(subset=["region_id", "carbon_intensity_gco2_per_kwh"]).groupby("region_id", as_index=False)["carbon_intensity_gco2_per_kwh"].median()
    id_to_factor = dict(zip(med["region_id"].astype(str), med["carbon_intensity_gco2_per_kwh"].astype(float)))
    global_med = float(pd.to_numeric(cm.get("carbon_intensity_gco2_per_kwh"), errors="coerce").dropna().median()) if not cm.empty else 150.0
    global_med = global_med if np.isfinite(global_med) else 150.0

    display_to_id = _region_display_to_id_map()
    display_to_factor = {disp: float(id_to_factor.get(rid, global_med)) for disp, rid in display_to_id.items()}
    return display_to_factor, global_med

def schedule_payload() -> dict:
    default = {
        "best_hours": [0,1,2,3,4,23],
        "best_hours_local": [0,1,2,3,4,23],
        "best_hours_utc": [0,1,2,3,4,23],
        "timezone": "UTC",
        "strategy":"shift_to_low_carbon_price_hours",
        "strategy_label":"建议迁移到低碳低价时段执行",
    }
    if not SCHEDULE.exists():
        return default

    df = pd.read_csv(SCHEDULE, low_memory=False)
    if df.empty:
        return default

    # 新版：区域时区时段表
    if "recommended_schedule_hours_utc" in df.columns:
        row = df.iloc[0]
        utc_raw = str(row.get("recommended_schedule_hours_utc") or "")
        local_raw = str(row.get("recommended_schedule_hours_local") or utc_raw)
        tz = str(row.get("schedule_timezone") or row.get("timezone") or "UTC")
        def _parse_hours(v: str):
            vals = [x.strip() for x in v.split(",") if x.strip() != ""]
            out = []
            for x in vals:
                n = pd.to_numeric(x, errors="coerce")
                if pd.notna(n):
                    out.append(int(n))
            return sorted(set(out)) if out else [0,1,2,3,4,23]

        default["best_hours_utc"] = _parse_hours(utc_raw)
        default["best_hours_local"] = _parse_hours(local_raw)
        default["best_hours"] = default["best_hours_utc"]
        default["timezone"] = tz
        return default

    # 旧版：按 hour+schedule_penalty
    if "schedule_penalty" in df.columns:
        df["hour"] = pd.to_numeric(df.get("hour"), errors="coerce")
        df["schedule_penalty"] = pd.to_numeric(df.get("schedule_penalty"), errors="coerce")
        best = df.dropna(subset=["hour","schedule_penalty"]).sort_values("schedule_penalty").head(6)
        if not best.empty:
            hours = sorted(best["hour"].astype(int).tolist())
            default["best_hours"] = hours
            default["best_hours_local"] = hours
            default["best_hours_utc"] = hours
    return default


def schedule_by_region(region: str, fallback: dict) -> dict:
    if not SCHEDULE.exists():
        return dict(fallback)
    df = pd.read_csv(SCHEDULE, low_memory=False)
    if df.empty or "recommended_schedule_hours_utc" not in df.columns:
        return dict(fallback)

    r = str(region or "").strip()
    r_code = _region_display_to_code_map().get(r, r)
    row = None
    if "region_code" in df.columns and r_code:
        m = df[df["region_code"].astype(str).str.lower().eq(str(r_code).lower())]
        if not m.empty:
            row = m.iloc[0]
    if row is None:
        row = df.iloc[0]

    def _parse(v: str):
        vals = [x.strip() for x in str(v).split(",") if x.strip() != ""]
        out = []
        for x in vals:
            n = pd.to_numeric(x, errors="coerce")
            if pd.notna(n):
                out.append(int(n))
        return sorted(set(out)) if out else list(fallback.get("best_hours_utc", [0,1,2,3,4,23]))

    utc_h = _parse(row.get("recommended_schedule_hours_utc"))
    local_h = _parse(row.get("recommended_schedule_hours_local"))
    tz = str(row.get("schedule_timezone") or row.get("timezone") or fallback.get("timezone") or "UTC")
    return {
        **fallback,
        "best_hours": utc_h,
        "best_hours_utc": utc_h,
        "best_hours_local": local_h,
        "timezone": tz,
    }



def heuristic(df: pd.DataFrame, target: str) -> np.ndarray:
    w = WEIGHTS.get(target, WEIGHTS["balanced"])
    pn = 1 - (df["price_usd_per_hour"] - df["price_usd_per_hour"].min()) / max(1e-9, df["price_usd_per_hour"].max() - df["price_usd_per_hour"].min())
    en = 1 - (df["est_emission"] - df["est_emission"].min()) / max(1e-9, df["est_emission"].max() - df["est_emission"].min())
    fn = 1 - (df["fit_penalty"] - df["fit_penalty"].min()) / max(1e-9, df["fit_penalty"].max() - df["fit_penalty"].min())
    return (w[0]*pn + w[1]*en + w[2]*fn).to_numpy(dtype=float)


def _task_priority_value(raw) -> float:
    mapping = {"low": 1.0, "medium": 2.0, "high": 3.0}
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in mapping:
            return mapping[key]
    v = pd.to_numeric(raw, errors="coerce")
    return float(v) if pd.notna(v) else 2.0


def _target_weights(target: str) -> tuple[float, float, float]:
    return WEIGHTS.get(str(target or "balanced"), WEIGHTS["balanced"])


def _priority_mix(priority: float) -> tuple[float, float, float]:
    p = max(1.0, min(3.0, float(priority)))
    t = (p - 1.0) / 2.0
    price_w = 0.45 - 0.18 * t
    carbon_w = 0.35 - 0.08 * t
    fit_w = 0.20 + 0.26 * t
    total = price_w + carbon_w + fit_w
    return price_w / total, carbon_w / total, fit_w / total


def prepare(payload: dict) -> pd.DataFrame:
    c = load_pool().copy()
    region = str(payload.get("preferred_region") or "").strip()
    if region:
        # 支持传展示名或region_code；有区域偏好时必须严格命中
        r = c[_region_match_mask(c["region"], region)].copy()
        if r.empty:
            raise ValueError(f"区域偏好无匹配候选: {region}")
        c = r
    cpu, mem = float(payload["cpu_usage"]), float(payload["memory_usage"])
    req_vcpu, req_mem = max(1, int(np.ceil(cpu / 12.5))), max(2.0, float(np.ceil(mem / 8.0) * 4.0))
    c = c[(c["vcpu"] >= req_vcpu) & (c["memory_gb"] >= req_mem)].copy()
    if c.empty:
        fallback = load_pool().copy()
        if region:
            fallback = fallback[_region_match_mask(fallback["region"], region)].copy()
        if fallback.empty:
            raise ValueError(f"区域偏好无匹配候选: {region}" if region else "候选实例池为空")
        c = fallback.nsmallest(min(200, len(fallback)), "price_usd_per_hour").copy()

    c["cpu_usage"], c["memory_usage"], c["network_traffic"] = cpu, mem, float(payload["network_traffic"])
    task_priority_val = _task_priority_value(payload.get("task_priority"))
    c["power_consumption"], c["execution_time"], c["task_priority"] = float(payload["power_consumption"]), float(payload["execution_time"]), task_priority_val
    c["cpu_p90"], c["mem_p90"] = cpu, mem
    c["network_mean"], c["power_mean"], c["exec_mean"] = c["network_traffic"], c["power_consumption"], c["execution_time"]
    c["req_vcpu"], c["req_mem_gb"] = req_vcpu, req_mem

    c["cpu_load_ratio"] = (c["req_vcpu"] / c["vcpu"].replace(0, np.nan)).clip(lower=0.10, upper=1.20).fillna(1.0)
    c["mem_load_ratio"] = (c["req_mem_gb"] / c["memory_gb"].replace(0, np.nan)).clip(lower=0.10, upper=1.20).fillna(1.0)

    c["instance_idle_power"] = 8.0 + 1.8 * c["vcpu"].fillna(1) + 0.12 * c["memory_gb"].fillna(1)
    c["instance_dynamic_power"] = 2.6 * c["vcpu"].fillna(1) * c["cpu_load_ratio"] + 0.20 * c["memory_gb"].fillna(1) * c["mem_load_ratio"]

    net_traffic = c["network_mean"].clip(lower=0).fillna(0.0)
    net_bw = pd.to_numeric(c.get("network_bandwidth_mbps"), errors="coerce").fillna(1000.0).clip(lower=50.0)
    c["network_util_ratio"] = (net_traffic / net_bw).clip(lower=0.0, upper=2.5)
    c["network_energy_kwh"] = c["execution_time"].clip(lower=0) * (0.0025 * net_traffic + 0.9 * c["network_util_ratio"])
    c["instance_dynamic_power"] = c["instance_dynamic_power"] + 1.2 * net_traffic + 18.0 * c["network_util_ratio"]
    c["instance_power_est"] = c["instance_idle_power"] + c["instance_dynamic_power"]

    # 让网络流量与实例规格共同影响能耗与碳排
    base_energy = np.maximum((0.38 * c["power_consumption"] + 0.62 * c["instance_power_est"]) * c["execution_time"], 0.1)
    c["estimated_energy_kwh"] = base_energy + c["network_energy_kwh"]
    display_factor_map, global_factor = region_factor_map()
    c["region_factor_gco2_per_kwh"] = c["region"].map(display_factor_map).astype(float)
    c["region_factor_gco2_per_kwh"] = c["region_factor_gco2_per_kwh"].fillna(global_factor)
    c["estimated_emission_kgco2"] = c["estimated_energy_kwh"] * c["region_factor_gco2_per_kwh"] / 1000.0
    c["est_emission"] = c["estimated_emission_kgco2"]

    cpu_gap = (c["vcpu"] - req_vcpu).clip(lower=0)
    mem_gap = (c["memory_gb"] - req_mem).clip(lower=0)
    net_gap = (net_bw - net_traffic).clip(lower=0)
    c["fit_penalty"] = cpu_gap * 0.7 + mem_gap * 0.45 + (net_gap / 1000.0) * 0.35

    c["tenancy"] = c.get("tenancy", "Shared").fillna("Shared").astype(str)
    c["storage_type"] = c.get("storage_type", "EBS").fillna("EBS").astype(str)
    c["storage_iops"] = pd.to_numeric(c.get("storage_iops", 3000), errors="coerce").fillna(3000.0)
    c["storage_throughput_mbps"] = pd.to_numeric(c.get("storage_throughput_mbps", 125), errors="coerce").fillna(125.0)
    c["network_bandwidth_mbps"] = pd.to_numeric(c.get("network_bandwidth_mbps", c.get("network_performance", 1000)), errors="coerce").fillna(1000.0)

    return c.reset_index(drop=True)


def build_model_input(df: pd.DataFrame, model) -> pd.DataFrame:
    required = list(getattr(model, "feature_names_in_", FEATURES))
    x = df.copy()
    for col in required:
        if col not in x.columns:
            x[col] = "" if col in {"cloud", "region", "instance_type", "operating_system", "task_priority", "tenancy", "storage_type", "network_performance"} else 0.0
    return x[required]


def pack(df: pd.DataFrame, top_k: int, target: str, mode: str, preferred_region: str = "") -> dict:
    sched = schedule_payload()
    k = max(1, min(int(top_k), 10))
    ranked = df.sort_values(["pred_score", "price_usd_per_hour", "est_emission"], ascending=[False, True, True]).copy()

    # 展示层去重：配置、价格、碳排完全相同的候选只保留一条
    ranked["_dedupe_memory_gb"] = pd.to_numeric(ranked.get("memory_gb"), errors="coerce").round(4)
    ranked["_dedupe_price"] = pd.to_numeric(ranked.get("price_usd_per_hour"), errors="coerce").round(6)
    ranked["_dedupe_emission"] = pd.to_numeric(ranked.get("est_emission"), errors="coerce").round(6)
    ranked = ranked.drop_duplicates(
        subset=["region", "vcpu", "_dedupe_memory_gb", "_dedupe_price", "_dedupe_emission"],
        keep="first",
    ).copy()

    if str(preferred_region or "").strip() and "region" in ranked.columns:
        preferred_display = _normalize_region_value(preferred_region)
        ranked = ranked[_region_match_mask(ranked["region"], preferred_display)].copy()

    # 若未指定区域偏好，优先做“按区域去重”展示，避免Top-K全部落在同一区域
    if not str(preferred_region or "").strip() and "region" in ranked.columns:
        seen = set()
        diverse_rows = []
        for _, row in ranked.iterrows():
            rg = str(row["region"])
            if rg not in seen:
                diverse_rows.append(row.to_dict())
                seen.add(rg)
            if len(diverse_rows) >= k:
                break
        if len(diverse_rows) < k:
            chosen = {(str(item.get("region")), str(item.get("instance_type"))) for item in diverse_rows}
            for _, row in ranked.iterrows():
                if len(diverse_rows) >= k:
                    break
                key = (str(row["region"]), str(row["instance_type"]))
                if key in chosen:
                    continue
                diverse_rows.append(row.to_dict())
                chosen.add(key)
        top = pd.DataFrame(diverse_rows).head(k).copy() if diverse_rows else ranked.head(k).copy()
    else:
        top = ranked.head(k).copy()

    top["rank"] = np.arange(1, len(top)+1)
    bp, be = float(df["price_usd_per_hour"].mean()), float(df["est_emission"].mean())
    p_min, p_max = float(df["price_usd_per_hour"].min()), float(df["price_usd_per_hour"].max())
    e_min, e_max = float(df["est_emission"].min()), float(df["est_emission"].max())
    fit_med = float(df["fit_penalty"].median())
    best = top.iloc[0]
    recs = []
    for r in top.itertuples(index=False):
        row_sched = schedule_by_region(str(r.region), sched)
        price_reduction_pct = round(max(0.0, (bp - float(r.price_usd_per_hour)) / max(1e-9, bp)) * 100, 2)
        emission_reduction_pct = round(max(0.0, (be - float(r.est_emission)) / max(1e-9, be)) * 100, 2)
        fit_vs_median_pct = round(max(0.0, (fit_med - float(r.fit_penalty)) / max(1e-9, fit_med)) * 100, 2)
        tags = []
        if float(r.price_usd_per_hour) <= bp:
            tags.append("低成本")
        if float(r.est_emission) <= be:
            tags.append("低碳")
        if float(r.fit_penalty) <= fit_med:
            tags.append("资源匹配")
        if float(r.price_usd_per_hour) <= (p_min + 0.2 * (p_max - p_min)):
            tags.append("价格前20%")
        if float(r.est_emission) <= (e_min + 0.2 * (e_max - e_min)):
            tags.append("碳排前20%")
        if float(getattr(r, "network_util_ratio", 0.0)) >= 0.65:
            tags.append("高流量友好")

        reason_parts = []
        if price_reduction_pct > 0:
            reason_parts.append(f"价格较候选均值低 {price_reduction_pct}%")
        if emission_reduction_pct > 0:
            reason_parts.append(f"碳排较候选均值低 {emission_reduction_pct}%")
        if fit_vs_median_pct > 0:
            reason_parts.append(f"资源匹配优于候选中位水平 {fit_vs_median_pct}%")
        if float(getattr(r, "network_util_ratio", 0.0)) >= 0.65:
            reason_parts.append("更适合较高网络负载场景")
        if not reason_parts:
            reason_parts.append("综合成本、碳排与资源匹配表现均衡")
        reason_text = "；".join(reason_parts) + "。"

        recs.append({
            "rank": int(r.rank),
            "region": str(r.region),
            "instance_type": str(r.instance_type),
            "vcpu": int(r.vcpu),
            "memory_gb": round(float(r.memory_gb), 2),
            "price_usd_per_hour": round(float(r.price_usd_per_hour), 4),
            "est_emission": round(float(r.est_emission), 4),
            "pred_score": round(float(r.pred_score), 6),
            "schedule_timezone": row_sched.get("timezone", "UTC"),
            "recommended_schedule_hours_local": row_sched.get("best_hours_local", row_sched.get("best_hours", [])),
            "recommended_schedule_hours_utc": row_sched.get("best_hours_utc", row_sched.get("best_hours", [])),
            "schedule_strategy": row_sched.get("strategy"),
            "schedule_strategy_label": row_sched.get("strategy_label"),
            "reason_tags": tags or ["综合平衡"],
            "reason_text": reason_text,
            "price_reduction_vs_avg_pct": price_reduction_pct,
            "emission_reduction_vs_avg_pct": emission_reduction_pct,
            "fit_improvement_vs_median_pct": fit_vs_median_pct,
        })
    rp = df.groupby("region", as_index=False)["pred_score"].mean().sort_values(["pred_score", "region"], ascending=[False, True])
    rp["priority_rank"] = np.arange(1, len(rp)+1)
    return {
        "summary": {
            "best_instance_type": str(best["instance_type"]),
            "best_region": str(best["region"]),
            "price_reduction_pct": round(max(0.0, (bp - float(best["price_usd_per_hour"])) / max(1e-9, bp)) * 100, 2),
            "emission_reduction_pct": round(max(0.0, (be - float(best["est_emission"])) / max(1e-9, be)) * 100, 2),
            "best_schedule_hours": sched["best_hours"],
            "best_schedule_hours_utc": sched.get("best_hours_utc", sched["best_hours"]),
            "best_schedule_hours_local": sched.get("best_hours_local", sched["best_hours"]),
            "schedule_timezone": sched.get("timezone", "UTC"),
            "optimize_target": target,
            "inference_mode": mode,
        },
        "recommendations": recs,
        "region_priority": [
            {"region": str(x.region), "priority_rank": int(x.priority_rank), "pred_score": round(float(x.pred_score), 6)}
            for x in rp.itertuples(index=False)
        ],
        "schedule": schedule_by_region(str(best["region"]), sched),
        "explanations": [
            "当前结果由训练环境解释器直接生成。",
            "排序会同时考虑模型预测、优化目标与任务优先级。",
            "区域优先级来自当前候选池内各区域综合得分汇总。",
        ],
    }
def main() -> int:
    if len(sys.argv) < 3:
        print("usage: model1_infer_runner.py input.json output.json", file=sys.stderr)
        return 2
    inp, out = Path(sys.argv[1]), Path(sys.argv[2])
    payload = json.loads(inp.read_text(encoding="utf-8"))

    if payload.get("list_region_options_only"):
        region_df = load_pool()
        if region_df.empty or "region" not in region_df.columns:
            out.write_text(json.dumps({"region_options": []}, ensure_ascii=False), encoding="utf-8")
            return 0
        region_options = sorted({str(x).strip() for x in region_df["region"].dropna().tolist() if str(x).strip()})
        out.write_text(json.dumps({"region_options": region_options}, ensure_ascii=False), encoding="utf-8")
        return 0

    df = prepare(payload)
    if df.empty:
        raise ValueError("候选实例池为空")
    target = str(payload.get("optimize_target") or "balanced")
    model = joblib.load(MODEL)
    model_input = build_model_input(df, model)
    df["pred_score_model"] = np.asarray(model.predict(model_input), dtype=float)

    # 优化目标二次排序：在模型分基础上叠加业务目标（成本/碳排/平衡）
    p = _task_priority_value(payload.get("task_priority"))
    priority_w = _priority_mix(p)
    target_w = _target_weights(target)
    blend = 0.45 if target == "balanced" else 0.60
    w = tuple((1.0 - blend) * priority_w[i] + blend * target_w[i] for i in range(3))
    w_sum = sum(w) or 1.0
    w = tuple(v / w_sum for v in w)

    pn = 1 - (df["price_usd_per_hour"] - df["price_usd_per_hour"].min()) / max(1e-9, df["price_usd_per_hour"].max() - df["price_usd_per_hour"].min())
    en = 1 - (df["est_emission"] - df["est_emission"].min()) / max(1e-9, df["est_emission"].max() - df["est_emission"].min())
    fn = 1 - (df["fit_penalty"] - df["fit_penalty"].min()) / max(1e-9, df["fit_penalty"].max() - df["fit_penalty"].min())
    df["pred_score_heuristic"] = (w[0] * pn + w[1] * en + w[2] * fn).astype(float)

    # 最终分：模型分 + 业务优化分；不同优化目标给予更明显的重排力度
    heuristic_weight = 0.32 if target == "balanced" else 0.48
    df["pred_score"] = ((1.0 - heuristic_weight) * df["pred_score_model"] + heuristic_weight * df["pred_score_heuristic"]).astype(float)

    df = df.sort_values(["pred_score","price_usd_per_hour"], ascending=[False, True]).copy()
    out.write_text(json.dumps(pack(df, int(payload.get("top_k", 5)), target, "external_python_model", str(payload.get("preferred_region") or "")), ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
