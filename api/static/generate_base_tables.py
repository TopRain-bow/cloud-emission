# -*- coding: utf-8 -*-
import json
import subprocess
import re
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
EXT = BASE / "external_datasets"
OUT = BASE / "processed"
OUT.mkdir(parents=True, exist_ok=True)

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

# ---------------------- helpers ----------------------

def download_file(url, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl.exe", "-L", url, "-o", str(out_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"download failed: {url}\n{res.stderr[-500:]}")

def _extract_first_number(x):
    if x is None:
        return None
    m = re.search(r"[-+]?[0-9]*\.?[0-9]+", str(x))
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None

def _pick_region_price(pricing_dict, preferred=("us-east-1", "eu-west-1", "eu-central-1")):
    if not isinstance(pricing_dict, dict):
        return None, None
    for reg in preferred:
        p = pricing_dict.get(reg, {})
        linux = p.get("linux", {}) if isinstance(p, dict) else {}
        od = linux.get("ondemand") if isinstance(linux, dict) else None
        if od is not None:
            try:
                return reg, float(od)
            except Exception:
                pass
    for reg, p in pricing_dict.items():
        linux = p.get("linux", {}) if isinstance(p, dict) else {}
        od = linux.get("ondemand") if isinstance(linux, dict) else None
        if od is not None:
            try:
                return reg, float(od)
            except Exception:
                continue
    return None, None


def normalize_region_value(region):
    s = str(region or "").strip()
    if not s:
        return s
    return REGION_NAME_MAP.get(s, s)

def enrich_from_vantage_instances(spec_df, price_df):
    inst_path = EXT / "instances_vantage.json"
    if not inst_path.exists():
        return spec_df, price_df
    with open(inst_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    v_rows = []
    p_rows = []
    for x in items:
        itype = x.get("instance_type")
        if not itype:
            continue
        region_code, od_price = _pick_region_price(x.get("pricing", {}))
        ebs_iops = _extract_first_number(x.get("ebs_iops"))
        ebs_thr = _extract_first_number(x.get("ebs_throughput"))
        net_mbps = _extract_first_number(x.get("network_performance"))
        v_rows.append({
            "cloud": "aws",
            "region": normalize_region_value(region_code if region_code else "us-east-1"),
            "instance_type": itype,
            "vcpu": x.get("vCPU"),
            "memory_gb": x.get("memory"),
            "network_bandwidth_mbps": net_mbps,
            "network_performance": x.get("network_performance"),
            "storage_type": "ebs_only",
            "storage_iops": ebs_iops,
            "storage_throughput_mbps": ebs_thr,
            "tenancy": None,
            "operating_system": "Linux",
        })
        if od_price is not None:
            p_rows.append({
                "timestamp": None,
                "cloud": "aws",
                "region": normalize_region_value(region_code if region_code else "us-east-1"),
                "instance_type": itype,
                "price_usd_per_hour": od_price,
            })

    vdf = pd.DataFrame(v_rows)
    if not vdf.empty:
        missing_cols = [col for col in spec_df.columns if col not in vdf.columns]
        for col in missing_cols:
            vdf[col] = pd.NA
        extra_cols = [col for col in vdf.columns if col not in spec_df.columns]
        for col in extra_cols:
            spec_df[col] = pd.NA
        vdf = vdf[spec_df.columns]
        spec_df = pd.concat([spec_df, vdf], ignore_index=True)

    pdf = pd.DataFrame(p_rows)
    if not pdf.empty:
        price_df = pd.concat([price_df, pdf], ignore_index=True)

    spec_df = spec_df.drop_duplicates(subset=["cloud", "region", "instance_type", "operating_system", "tenancy"])
    price_df = price_df.drop_duplicates(subset=["cloud", "region", "instance_type", "price_usd_per_hour"])
    return spec_df, price_df

def load_uk_carbon_rows():
    carbon_rows = []
    for p in sorted(EXT.glob("carbon_intensity_uk_*.json")):
        try:
            data = json.load(open(p, "r", encoding="utf-8")).get("data", [])
        except Exception:
            continue
        for r in data:
            ts = r.get("from")
            if not ts:
                continue
            actual = r.get("intensity", {}).get("actual")
            forecast = r.get("intensity", {}).get("forecast")
            val = actual if actual is not None else forecast
            if val is None:
                continue
            carbon_rows.append({
                "timestamp": ts,
                "region": "uk",
                "carbon_intensity_gco2_per_kwh": val,
            })
    return carbon_rows


def parse_aws_memory_gib(value):
    if value is None:
        return None
    try:
        s = str(value).strip()
        s = s.replace("GiB", "").replace("GB", "").strip()
        return float(s)
    except Exception:
        return None


def parse_aws_vcpu(value):
    try:
        return int(float(value))
    except Exception:
        return None


def parse_network_perf(value):
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ["low", "moderate", "high", "very high"]:
        return None
    for token in ["gbps", "gigabit", "gibps"]:
        if token in s:
            num = s.split(token)[0].strip()
            try:
                return float(num)
            except Exception:
                return None
    return None


def utc_hour_from_ts(ts_ms):
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)


# ---------------------- 1) dim_instance_specs ----------------------
aws_path = EXT / "aws_ec2_us_east_1_index.json"
with open(aws_path, "r", encoding="utf-8") as f:
    aws = json.load(f)

spec_rows = []
for sku, prod in aws.get("products", {}).items():
    if prod.get("productFamily") != "Compute Instance":
        continue
    attr = prod.get("attributes", {})
    itype = attr.get("instanceType")
    if not itype:
        continue
    spec_rows.append({
        "cloud": "aws",
        "region": normalize_region_value(attr.get("location")),
        "instance_type": itype,
        "vcpu": parse_aws_vcpu(attr.get("vcpu")),
        "memory_gb": parse_aws_memory_gib(attr.get("memory")),
        "network_bandwidth_mbps": None,
        "network_performance": attr.get("networkPerformance"),
        "storage_type": None,
        "tenancy": attr.get("tenancy"),
        "operating_system": attr.get("operatingSystem")
    })

spec_df = pd.DataFrame(spec_rows).drop_duplicates(subset=["cloud", "region", "instance_type", "vcpu", "memory_gb", "network_performance", "operating_system", "tenancy"])
if not spec_df.empty:
    spec_df["region"] = spec_df["region"].apply(normalize_region_value)


# ---------------------- 2) fact_instance_price_hourly ----------------------
price_rows = []
terms = aws.get("terms", {}).get("OnDemand", {})
for sku, term in terms.items():
    prod = aws.get("products", {}).get(sku, {})
    if prod.get("productFamily") != "Compute Instance":
        continue
    attr = prod.get("attributes", {})
    itype = attr.get("instanceType")
    if not itype:
        continue
    for offer_code, offer in term.items():
        for dim_code, dim in offer.get("priceDimensions", {}).items():
            unit = dim.get("unit")
            price = dim.get("pricePerUnit", {}).get("USD")
            if unit != "Hrs" or price is None:
                continue
            price_rows.append({
                "timestamp": None,
                "cloud": "aws",
                "region": normalize_region_value(attr.get("location")),
                "instance_type": itype,
                "price_usd_per_hour": float(price)
            })

price_df = pd.DataFrame(price_rows).drop_duplicates(subset=["cloud", "region", "instance_type", "price_usd_per_hour"])
if not price_df.empty:
    price_df["region"] = price_df["region"].apply(normalize_region_value)
spec_df, price_df = enrich_from_vantage_instances(spec_df, price_df)
if not spec_df.empty:
    spec_df["region"] = spec_df["region"].apply(normalize_region_value)
if not price_df.empty:
    price_df["region"] = price_df["region"].apply(normalize_region_value)
spec_df.sort_values(["region", "instance_type"]).to_csv(OUT / "dim_instance_specs.csv", index=False)
price_df.to_csv(OUT / "fact_instance_price_hourly.csv", index=False)


# ---------------------- 3) fact_carbon_intensity_hourly ----------------------
carbon_files = [
    EXT / "carbon_intensity_uk_2024_01.json",
    EXT / "carbon_intensity_uk_2024_02.json",
    EXT / "carbon_intensity_uk_2024_03.json"
]
carbon_rows = []
for p in carbon_files:
    if not p.exists():
        continue
    data = json.load(open(p, "r", encoding="utf-8")).get("data", [])
    for r in data:
        ts = r.get("from")
        if not ts:
            continue
        carbon_rows.append({
            "timestamp": ts,
            "region": "uk",
            "carbon_intensity_gco2_per_kwh": r.get("intensity", {}).get("actual")
        })

carbon_df = pd.DataFrame(carbon_rows).dropna()
carbon_df.to_csv(OUT / "fact_carbon_intensity_hourly.csv", index=False)


# ---------------------- 4) fact_electricity_price_hourly ----------------------
price_path = EXT / "electricity_price_de_q1_2024.json"
price_rows = []
if price_path.exists():
    data = json.load(open(price_path, "r", encoding="utf-8")).get("data", [])
    for r in data:
        ts = utc_hour_from_ts(r.get("start_timestamp"))
        price_rows.append({
            "timestamp": ts.isoformat(),
            "region": "de",
            "electricity_price_eur_per_mwh": r.get("marketprice")
        })

price_hourly_df = pd.DataFrame(price_rows)
price_hourly_df.to_csv(OUT / "fact_electricity_price_hourly.csv", index=False)


# ---------------------- 5) fact_vm_workload_hourly ----------------------
vm_path = BASE / "new model" / "vmCloud_data.csv"
vm_df = pd.read_csv(vm_path)
vm_df["timestamp"] = pd.to_datetime(vm_df["timestamp"], errors="coerce")
vm_df = vm_df.dropna(subset=["timestamp"])
vm_df["ts_hour"] = vm_df["timestamp"].dt.floor("h")

agg = vm_df.groupby(["ts_hour", "vm_id"], as_index=False).agg({
    "cpu_usage": "mean",
    "memory_usage": "mean",
    "network_traffic": "sum",
    "power_consumption": "mean",
    "execution_time": "sum",
    "task_priority": "max",
    "task_status": "last"
})
agg["task_priority"] = pd.to_numeric(agg["task_priority"], errors="coerce")
if agg["task_priority"].notna().any():
    agg["task_priority"] = agg["task_priority"].fillna(agg["task_priority"].median())
else:
    agg["task_priority"] = 0.0
agg = agg.rename(columns={"ts_hour": "timestamp"})
agg.to_csv(OUT / "fact_vm_workload_hourly.csv", index=False)


# ---------------------- 6) dim_region_mapping ----------------------
region_rows = []
ef = pd.read_csv(BASE / "emission_factors.csv")
for r in ef["region"].unique():
    region_rows.append({
        "region": r,
        "timezone": None,
        "country": None,
        "carbon_region_code": None
    })
region_rows += [
    {"region": "uk", "timezone": "Europe/London", "country": "UK", "carbon_region_code": "UK"},
    {"region": "de", "timezone": "Europe/Berlin", "country": "DE", "carbon_region_code": "DE"}
]
region_df = pd.DataFrame(region_rows).drop_duplicates(subset=["region"])
region_df.to_csv(OUT / "dim_region_mapping.csv", index=False)

# ---------------------- 7) train_model1_lowcarbon_config ----------------------
# Lightweight training table: VM profile + candidate instance + price/carbon signals
vm_profile = agg.groupby("vm_id", as_index=False).agg({
    "cpu_usage": "mean",
    "memory_usage": "mean",
    "network_traffic": "mean",
    "power_consumption": "mean",
    "execution_time": "mean",
    "task_priority": "max"
})
vm_profile["task_priority"] = pd.to_numeric(vm_profile["task_priority"], errors="coerce")
if vm_profile["task_priority"].notna().any():
    vm_profile["task_priority"] = vm_profile["task_priority"].fillna(vm_profile["task_priority"].median())
else:
    vm_profile["task_priority"] = 0.0
vm_profile = vm_profile.head(5000)

spec_small = spec_df[["cloud", "region", "instance_type", "vcpu", "memory_gb", "network_performance", "operating_system"]].copy()
spec_small = spec_small[spec_small["cloud"] == "aws"]
spec_small = spec_small[spec_small["operating_system"].fillna("").isin(["Linux", "NA", ""])].head(300)

price_small = price_df[["cloud", "region", "instance_type", "price_usd_per_hour"]].copy()
price_small = price_small.groupby(["cloud", "region", "instance_type"], as_index=False)["price_usd_per_hour"].min()

cand = spec_small.merge(price_small, on=["cloud", "region", "instance_type"], how="left")
cand = cand.dropna(subset=["price_usd_per_hour"])

sample_idx = list(range(min(len(cand), 80)))
cand = cand.iloc[sample_idx].copy()
vm_profile["k"] = 1
cand["k"] = 1
m1 = vm_profile.merge(cand, on="k", how="inner").drop(columns=["k"])

m1["estimated_energy_kwh"] = (m1["power_consumption"].fillna(m1["power_consumption"].median()) * 1.0).clip(lower=0)
m1["region_factor_gco2_per_kwh"] = 410.0
m1["estimated_emission_kgco2"] = m1["estimated_energy_kwh"] * m1["region_factor_gco2_per_kwh"] / 1000.0
m1["score_label"] = (m1["price_usd_per_hour"] * 0.5 + m1["estimated_emission_kgco2"] * 0.5)
m1.to_csv(OUT / "train_model1_lowcarbon_config.csv", index=False)


# ---------------------- 8) train_model2_green_transition_path ----------------------
# Build action-based transition samples from daily cost/emissions
daily = pd.read_csv(BASE / "daily_cost_emissions.csv")
daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
daily = daily.dropna(subset=["date"])

actions = [
    ("rightsizing", 0.85, 0.88),
    ("region_shift", 0.95, 0.78),
    ("serverless_refactor", 0.90, 0.82),
    ("schedule_offpeak", 0.92, 0.86),
]

m2_rows = []
for _, r in daily.head(120000).iterrows():
    base_cost = float(r.get("cost_usd", 0.0))
    base_em = float(r.get("emissions_kgco2", 0.0))
    for a_name, c_mul, e_mul in actions:
        next_cost = base_cost * c_mul
        next_em = base_em * e_mul
        m2_rows.append({
            "date": r.get("date"),
            "project_id": r.get("project_id"),
            "service": r.get("service"),
            "region": r.get("region"),
            "action": a_name,
            "current_cost_usd": base_cost,
            "current_emissions_kgco2": base_em,
            "next_cost_usd": next_cost,
            "next_emissions_kgco2": next_em,
            "cost_saving_usd": base_cost - next_cost,
            "emission_reduction_kgco2": base_em - next_em,
        })

m2 = pd.DataFrame(m2_rows)
m2.to_csv(OUT / "train_model2_green_transition_path.csv", index=False)


# ---------------------- 9) train_model3_carbon_aware_scheduling ----------------------
# Join VM hourly workload with hourly carbon+price proxies for scheduling policy learning
vmh = agg.copy()
vmh = vmh.sort_values("timestamp").reset_index(drop=True)
vmh = vmh.head(800000)

c = carbon_df.copy()
c["timestamp"] = pd.to_datetime(c["timestamp"], errors="coerce")
c = c.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

p = price_hourly_df.copy()
p["timestamp"] = pd.to_datetime(p["timestamp"], errors="coerce")
p = p.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

if len(c) > 0:
    vmh["carbon_intensity_gco2_per_kwh"] = c["carbon_intensity_gco2_per_kwh"].iloc[vmh.index % len(c)].values
else:
    vmh["carbon_intensity_gco2_per_kwh"] = 200.0

if len(p) > 0:
    vmh["electricity_price_eur_per_mwh"] = p["electricity_price_eur_per_mwh"].iloc[vmh.index % len(p)].values
else:
    vmh["electricity_price_eur_per_mwh"] = 80.0

vmh["hour"] = pd.to_datetime(vmh["timestamp"]).dt.hour
vmh["is_peak_hour"] = vmh["hour"].between(9, 21).astype(int)
vmh["task_priority"] = pd.to_numeric(vmh["task_priority"], errors="coerce")
if vmh["task_priority"].notna().any():
    vmh["task_priority"] = vmh["task_priority"].fillna(vmh["task_priority"].median())
else:
    vmh["task_priority"] = 0.0
vmh["scheduling_reward"] = -(
    0.5 * vmh["power_consumption"].fillna(0)
    + 0.003 * vmh["carbon_intensity_gco2_per_kwh"].fillna(0)
    + 0.01 * vmh["electricity_price_eur_per_mwh"].fillna(0)
)
vmh["action_label"] = ((vmh["carbon_intensity_gco2_per_kwh"] > vmh["carbon_intensity_gco2_per_kwh"].median()) &
                       (vmh["task_priority"] < 4)).astype(int)
vmh.to_csv(OUT / "train_model3_carbon_aware_scheduling.csv", index=False)

print("DONE")


