# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
PROCESSED = BASE / "processed"
EXT = BASE / "external_datasets"
SRC = PROCESSED / "train_model2_green_transition_path.csv"
OUT = PROCESSED / "train_model2_green_transition_path_enriched.csv"
BENCH = PROCESSED / "model2_action_benchmark.csv"
OWID_ENERGY = EXT / "owid_energy_data.csv"
OWID_CO2 = EXT / "owid_co2_per_unit_energy.csv"

REGION_META = {
    "asia-northeast1": {"country": "Japan", "group": "APAC", "region_carbon_factor": 0.78},
    "asia-south1": {"country": "India", "group": "APAC", "region_carbon_factor": 1.02},
    "australia-southeast1": {"country": "Australia", "group": "APAC", "region_carbon_factor": 0.72},
    "europe-north1": {"country": "Finland", "group": "EMEA", "region_carbon_factor": 0.42},
    "europe-west1": {"country": "Belgium", "group": "EMEA", "region_carbon_factor": 0.51},
}
SERVICE_META = {
    "bigquery": ("analytics", 2, 3, 0.72), "cloud_functions": ("serverless", 1, 2, 0.92),
    "cloud_loadbalancer": ("network", 1, 2, 0.35), "cloud_run": ("container_serverless", 2, 3, 0.88),
    "cloud_storage": ("storage", 1, 2, 0.45), "compute_engine": ("iaas_compute", 3, 4, 0.58),
    "genai_api": ("ai_api", 2, 3, 0.84), "gke": ("container_platform", 4, 4, 0.67),
    "pubsub": ("messaging", 1, 2, 0.66), "vertex_ai": ("ml_platform", 4, 5, 0.81),
}
ACTION_META = {
    "rightsizing": (0.10, 1, 0.93, 1, "phase_1", 0.12, 0.12, 1),
    "region_shift": (0.22, 3, 0.82, 3, "phase_2", 0.28, 0.33, 3),
    "serverless_refactor": (0.26, 4, 0.86, 4, "phase_2", 0.34, 0.41, 4),
    "schedule_offpeak": (0.07, 1, 0.79, 2, "phase_1", 0.08, 0.10, 2),
}
PHASE_ORDER = {"phase_1": 1, "phase_2": 2, "phase_3": 3}


def safe_ratio(a, b):
    b = b.replace(0, np.nan)
    s = a / b
    return s.replace([np.inf, -np.inf], np.nan)


def load_owid():
    e = pd.read_csv(OWID_ENERGY, low_memory=False)
    c = pd.read_csv(OWID_CO2, low_memory=False)
    e["year"] = pd.to_numeric(e.get("year"), errors="coerce")
    c["year"] = pd.to_numeric(c.get("year"), errors="coerce")
    e = e[e["year"] >= 2019].copy()
    c = c[c["year"] >= 2019].copy()
    keep = ["country", "year", "carbon_intensity_elec", "low_carbon_share_elec", "renewables_share_elec", "fossil_share_elec", "energy_per_gdp", "gdp"]
    e = e[[x for x in keep if x in e.columns]].sort_values(["country", "year"]).groupby("country", as_index=False).tail(1)
    c = c.rename(columns={"entity": "country", "emissions_total_per_unit_energy": "co2_per_unit_energy"})
    c = c[[x for x in ["country", "year", "co2_per_unit_energy"] if x in c.columns]].sort_values(["country", "year"]).groupby("country", as_index=False).tail(1)
    return e.merge(c, on="country", how="left")


def main():
    df = pd.read_csv(SRC, low_memory=False)
    for col in ["current_cost_usd", "current_emissions_kgco2", "next_cost_usd", "next_emissions_kgco2", "cost_saving_usd", "emission_reduction_kgco2"]:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "project_id", "service", "region", "action"]).copy()

    rmeta = pd.DataFrame([{"region": k, **v} for k, v in REGION_META.items()])
    smeta = pd.DataFrame([
        {"service": k, "service_category": v[0], "migration_complexity": v[1], "service_criticality": v[2], "modernization_suitability": v[3]}
        for k, v in SERVICE_META.items()
    ])
    ameta = pd.DataFrame([
        {"action": k, "capex_ratio": v[0], "duration_months": v[1], "tech_priority": v[2], "implementation_difficulty": v[3], "target_stage": v[4], "budget_share": v[5], "risk_score": v[6], "constraint_level": v[7]}
        for k, v in ACTION_META.items()
    ])

    df = df.merge(rmeta, on="region", how="left").merge(load_owid(), on="country", how="left").merge(smeta, on="service", how="left").merge(ameta, on="action", how="left")
    for col in ["carbon_intensity_elec", "low_carbon_share_elec", "renewables_share_elec", "fossil_share_elec", "energy_per_gdp", "gdp", "co2_per_unit_energy"]:
        s = pd.to_numeric(df.get(col), errors="coerce")
        med = s.dropna().median()
        df[col] = s.fillna(med if pd.notna(med) else 0.0)

    df["cost_saving_rate"] = safe_ratio(df["cost_saving_usd"], df["current_cost_usd"]).fillna(0).clip(lower=0)
    df["emission_reduction_rate"] = safe_ratio(df["emission_reduction_kgco2"], df["current_emissions_kgco2"]).fillna(0).clip(lower=0)
    df["annualized_current_cost_usd"] = df["current_cost_usd"] * 24 * 365
    df["annualized_cost_saving_usd"] = df["cost_saving_usd"] * 24 * 365
    df["annualized_emission_reduction_kgco2"] = df["emission_reduction_kgco2"] * 24 * 365
    df["estimated_transition_cost_usd"] = df["annualized_current_cost_usd"] * df["capex_ratio"].fillna(0.15) * (1 + 0.08 * (df["migration_complexity"].fillna(2) - 1))
    df["recommended_budget_usd"] = df["estimated_transition_cost_usd"] * (1 + df["budget_share"].fillna(0.15))
    df["roi_ratio"] = safe_ratio(df["annualized_cost_saving_usd"], df["estimated_transition_cost_usd"]).fillna(0)
    df["payback_period_months"] = safe_ratio(df["estimated_transition_cost_usd"], (df["annualized_cost_saving_usd"] / 12).replace(0, np.nan)).fillna(36).clip(1, 60)
    df["time_budget_months"] = (df["duration_months"].fillna(1) + df["migration_complexity"].fillna(1) - 1).astype(int)
    df["phase_order"] = df["target_stage"].map(PHASE_ORDER).fillna(3).astype(int)
    df["stage_target_carbon_reduction_pct"] = df["emission_reduction_rate"] * 100
    df["stage_target_cost_reduction_pct"] = df["cost_saving_rate"] * 100
    df["renewable_advantage_score"] = 0.55 * df["low_carbon_share_elec"] + 0.45 * df["renewables_share_elec"]
    df["grid_carbon_risk_score"] = df["carbon_intensity_elec"] * df["region_carbon_factor"].fillna(1.0)
    df["technical_priority_score"] = (0.55 * df["tech_priority"].fillna(0.7) + 0.20 * df["modernization_suitability"].fillna(0.5) + 0.15 * (1 - df["risk_score"].fillna(0.3)) + 0.10 * (1 / df["implementation_difficulty"].fillna(2).clip(lower=1)))
    df["constraint_score"] = 0.35 * df["constraint_level"].fillna(2) + 0.35 * df["migration_complexity"].fillna(2) + 0.30 * df["service_criticality"].fillna(3)
    df["post_action_cost_index"] = safe_ratio(df["next_cost_usd"], df["current_cost_usd"]).fillna(1).clip(0, 2)
    df["post_action_carbon_index"] = safe_ratio(df["next_emissions_kgco2"], df["current_emissions_kgco2"]).fillna(1).clip(0, 2)
    df["transition_benefit_score"] = 0.40 * df["cost_saving_rate"] + 0.40 * df["emission_reduction_rate"] + 0.12 * df["technical_priority_score"] + 0.08 * (df["renewable_advantage_score"] / 100.0)
    df["transition_feasibility_score"] = (1 - (0.40 * (df["constraint_score"] / df["constraint_score"].max()) + 0.35 * df["risk_score"].fillna(0.2) + 0.25 * (df["payback_period_months"] / df["payback_period_months"].max()))).clip(0, 1)
    df["path_label_score"] = 0.58 * df["transition_benefit_score"] + 0.42 * df["transition_feasibility_score"]
    df["state_key"] = df["project_id"].astype(str) + "|" + df["service"].astype(str) + "|" + df["region"].astype(str)
    df["action_key"] = df["action"].astype(str)
    df["next_state_key"] = df["state_key"] + "|" + df["target_stage"].astype(str) + "|" + df["action"].astype(str)

    bench = df.groupby("action", as_index=False).agg(
        avg_cost_saving_rate=("cost_saving_rate", "mean"),
        avg_emission_reduction_rate=("emission_reduction_rate", "mean"),
        avg_transition_cost_usd=("estimated_transition_cost_usd", "mean"),
        avg_payback_period_months=("payback_period_months", "mean"),
        avg_technical_priority_score=("technical_priority_score", "mean"),
        avg_path_label_score=("path_label_score", "mean"),
        sample_count=("action", "size"),
    ).sort_values("avg_path_label_score", ascending=False)

    df = df.sort_values(["project_id", "service", "region", "phase_order", "technical_priority_score"], ascending=[True, True, True, True, False])
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    bench.to_csv(BENCH, index=False, encoding="utf-8-sig")
    print(f"[OK] {OUT}")
    print(f"[OK] {BENCH}")
    print(f"[INFO] rows={len(df)}, cols={len(df.columns)}")
    print("[INFO] core fields ready:", ["recommended_budget_usd", "time_budget_months", "constraint_score", "stage_target_carbon_reduction_pct", "technical_priority_score", "roi_ratio", "payback_period_months", "path_label_score"])

if __name__ == "__main__":
    main()
