from pathlib import Path
import json, subprocess
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
P, MAKEUP, OUT = BASE / "processed", BASE / "processed" / "makeup", BASE / "processed" / "models"
OUT.mkdir(parents=True, exist_ok=True)
REGION_FILE = MAKEUP / "dim_region.csv"
INSTANCE_FILE = MAKEUP / "dim_instance.csv"
PRICE_FILE = MAKEUP / "fact_instance_price_hourly.csv"
CARBON_FILE = MAKEUP / "fact_region_carbon_hourly.csv"
WORKLOAD_FILE = MAKEUP / "fact_workload_profile.csv"
MODEL_OUT = OUT / "model1_recommender_pipeline.pkl"
METRICS_OUT = OUT / "model1_recommender_metrics.json"
TOPK_OUT = OUT / "model1_recommender_topk.csv"
REGION_OUT = OUT / "model1_recommender_region_priority.csv"
SCHEDULE_OUT = OUT / "model1_recommender_schedule_hours.csv"

def req_vcpu(x): return max(1, int(np.ceil(float(x) / 25.0)))
def req_mem(x): return max(1.0, float(x) * 1.2)
def norm_grp(g, col):
    z = pd.to_numeric(g[col], errors="coerce").astype(float).values
    mn, mx = np.nanmin(z), np.nanmax(z)
    if (not np.isfinite(mn)) or (not np.isfinite(mx)) or mx - mn < 1e-12: return pd.Series(np.zeros(len(g)), index=g.index)
    return pd.Series((z - mn) / (mx - mn), index=g.index)
def hitrate_at_k(g, k=5, pred_col="pred_score"):
    t = set(g.nlargest(k, "target_score")["instance_type"].astype(str)); p = set(g.nlargest(k, pred_col)["instance_type"].astype(str))
    return len(t & p) / max(1, len(t))
def has_nvidia_gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception: return False

def build_estimator():
    use_gpu = has_nvidia_gpu(); print(f"[INFO] GPU available: {use_gpu}")
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror", tree_method="hist", device="cuda" if use_gpu else "cpu", random_state=42), f"xgboost_{'gpu' if use_gpu else 'cpu'}"
    except Exception as e:
        print(f"[WARN] xgboost unavailable, fallback: {e}")
        return HistGradientBoostingRegressor(learning_rate=0.05, max_depth=8, max_iter=300, random_state=42), "hist_gradient_boosting"

region, inst = pd.read_csv(REGION_FILE, low_memory=False), pd.read_csv(INSTANCE_FILE, low_memory=False)
price, carbon = pd.read_csv(PRICE_FILE, low_memory=False), pd.read_csv(CARBON_FILE, low_memory=False)
workload = pd.read_csv(WORKLOAD_FILE, low_memory=False)
print("[INFO] shapes:", region.shape, inst.shape, price.shape, carbon.shape, workload.shape)

price["timestamp_utc"] = pd.to_datetime(price["timestamp_utc"], errors="coerce", utc=True)
carbon["timestamp_utc"] = pd.to_datetime(carbon["timestamp_utc"], errors="coerce", utc=True)
price["price_usd_per_hour"] = pd.to_numeric(price["price_usd_per_hour"], errors="coerce")
carbon["carbon_intensity_gco2_per_kwh"] = pd.to_numeric(carbon["carbon_intensity_gco2_per_kwh"], errors="coerce")
for c in ["vcpu", "memory_gb", "network_bandwidth_mbps", "storage_iops", "storage_throughput_mbps"]: inst[c] = pd.to_numeric(inst.get(c), errors="coerce")

price_min = price.dropna(subset=["price_usd_per_hour"]).sort_values(["region_id", "instance_id", "price_usd_per_hour"]).drop_duplicates(["region_id", "instance_id"], keep="first")
carbon_med = carbon.dropna(subset=["carbon_intensity_gco2_per_kwh"]).groupby("region_id", as_index=False)["carbon_intensity_gco2_per_kwh"].median().rename(columns={"carbon_intensity_gco2_per_kwh": "region_carbon_g"})

cand = price_min.merge(inst, on="instance_id", how="left").merge(region[["region_id", "cloud", "region_code", "region_display_name", "country_code"]], on="region_id", how="left").merge(carbon_med, on="region_id", how="left")
if "cloud" not in cand.columns: cand["cloud"] = cand.get("cloud_x", cand.get("cloud_y"))
cand = cand[cand["cloud"].fillna("").str.lower().eq("aws")].copy()
cand["region_carbon_g"] = pd.to_numeric(cand["region_carbon_g"], errors="coerce").fillna(pd.to_numeric(cand["region_carbon_g"], errors="coerce").median())
for c in ["vcpu", "memory_gb", "price_usd_per_hour"]: cand[c] = pd.to_numeric(cand[c], errors="coerce")
cand = cand.dropna(subset=["vcpu", "memory_gb", "price_usd_per_hour"]).copy()
print("[INFO] candidate rows:", cand.shape)

# region timezone mapping for schedule
region_tz = region[["region_id", "region_code", "timezone"]].drop_duplicates().copy()
region_tz["timezone"] = region_tz["timezone"].fillna("UTC").replace({"": "UTC", "NA": "UTC"})

hourly = carbon.copy(); hourly["hour"] = hourly["timestamp_utc"].dt.hour
hourly = hourly.dropna(subset=["hour", "carbon_intensity_gco2_per_kwh"]).groupby("hour", as_index=False)["carbon_intensity_gco2_per_kwh"].mean()
if hourly.empty: hourly = pd.DataFrame({"hour": range(24), "carbon_intensity_gco2_per_kwh": [200.0] * 24})
x = hourly["carbon_intensity_gco2_per_kwh"].astype(float)
hourly["carbon_intensity_gco2_per_kwh_n"] = 0.0 if (x.max() - x.min()) < 1e-12 else (x - x.min()) / (x.max() - x.min())
hourly["schedule_penalty"] = hourly["carbon_intensity_gco2_per_kwh_n"]
best_hours = sorted(hourly.nsmallest(6, "schedule_penalty")["hour"].astype(int).tolist())

# region-level local/utc low-carbon windows
carbon_tz = carbon.merge(region_tz, on="region_id", how="left")
carbon_tz["timezone"] = carbon_tz["timezone"].fillna("UTC")
parts = []
for tz, g in carbon_tz.groupby("timezone", dropna=False):
    gg = g.copy()
    try:
        gg["local_hour"] = gg["timestamp_utc"].dt.tz_convert(str(tz)).dt.hour
    except Exception:
        gg["local_hour"] = gg["timestamp_utc"].dt.hour
    parts.append(gg)
carbon_local = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(carbon_tz.columns) + ["local_hour"])
region_hourly_local = carbon_local.dropna(subset=["region_id", "local_hour", "carbon_intensity_gco2_per_kwh"]).groupby(["region_id", "region_code", "timezone", "local_hour"], as_index=False)["carbon_intensity_gco2_per_kwh"].mean()
region_hourly_utc = carbon_tz.assign(utc_hour=carbon_tz["timestamp_utc"].dt.hour).dropna(subset=["region_id", "utc_hour", "carbon_intensity_gco2_per_kwh"]).groupby(["region_id", "region_code", "timezone", "utc_hour"], as_index=False)["carbon_intensity_gco2_per_kwh"].mean()
local_top = region_hourly_local.sort_values(["region_id", "carbon_intensity_gco2_per_kwh", "local_hour"]).groupby("region_id", as_index=False).head(6)
utc_top = region_hourly_utc.sort_values(["region_id", "carbon_intensity_gco2_per_kwh", "utc_hour"]).groupby("region_id", as_index=False).head(6)
region_schedule_local = local_top.groupby("region_id", as_index=False).agg(region_code=("region_code", "first"), recommended_schedule_hours_local=("local_hour", lambda s: ",".join(map(str, sorted(set(s.astype(int).tolist()))))), schedule_timezone=("timezone", "first"))
region_schedule_utc = utc_top.groupby("region_id", as_index=False).agg(recommended_schedule_hours_utc=("utc_hour", lambda s: ",".join(map(str, sorted(set(s.astype(int).tolist()))))) )
region_schedule = region_schedule_local.merge(region_schedule_utc, on="region_id", how="outer")
print("[INFO] best_hours(global_utc):", best_hours)
print("[INFO] region_schedule rows:", region_schedule.shape)
print("[INFO] best_hours:", best_hours)

w = workload.copy().head(2500)
for c in ["cpu_usage_p90", "memory_usage_p90", "network_traffic_mean", "power_consumption_mean", "execution_time_mean", "task_priority_max"]: w[c] = pd.to_numeric(w.get(c), errors="coerce")
rows = []
for r in w.itertuples(index=False):
    rv, rm = req_vcpu(r.cpu_usage_p90 if pd.notna(r.cpu_usage_p90) else 20.0), req_mem(r.memory_usage_p90 if pd.notna(r.memory_usage_p90) else 8.0)
    sub = cand[(cand["vcpu"] >= rv) & (cand["memory_gb"] >= rm)].copy()
    sub = sub.nsmallest(50, "price_usd_per_hour") if not sub.empty else cand.nsmallest(50, "price_usd_per_hour").copy()
    sub["workload_id"] = str(r.workload_id)
    sub["cpu_p90"], sub["mem_p90"] = float(r.cpu_usage_p90) if pd.notna(r.cpu_usage_p90) else 20.0, float(r.memory_usage_p90) if pd.notna(r.memory_usage_p90) else 8.0
    sub["network_mean"], sub["power_mean"] = float(r.network_traffic_mean) if pd.notna(r.network_traffic_mean) else 0.0, float(r.power_consumption_mean) if pd.notna(r.power_consumption_mean) else 1.0
    sub["exec_mean"], sub["task_priority"] = float(r.execution_time_mean) if pd.notna(r.execution_time_mean) else 1.0, float(r.task_priority_max) if pd.notna(r.task_priority_max) else 2.0
    rows.append(sub)

train_df = pd.concat(rows, ignore_index=True)
train_df["req_vcpu"] = np.ceil(train_df["cpu_p90"] / 25.0).clip(lower=1)
train_df["req_mem_gb"] = (train_df["mem_p90"] * 1.2).clip(lower=1.0)
train_df["cpu_load_ratio"] = (train_df["req_vcpu"] / train_df["vcpu"].replace(0, np.nan)).clip(lower=0.10, upper=1.20).fillna(1.0)
train_df["mem_load_ratio"] = (train_df["req_mem_gb"] / train_df["memory_gb"].replace(0, np.nan)).clip(lower=0.10, upper=1.20).fillna(1.0)
train_df["instance_idle_power"] = 8.0 + 1.8 * train_df["vcpu"] + 0.12 * train_df["memory_gb"]
train_df["instance_dynamic_power"] = 2.6 * train_df["vcpu"] * train_df["cpu_load_ratio"] + 0.20 * train_df["memory_gb"] * train_df["mem_load_ratio"] + 0.0015 * train_df["network_mean"]
train_df["instance_power_est"] = train_df["instance_idle_power"] + train_df["instance_dynamic_power"]
train_df["est_power"] = 0.55 * train_df["power_mean"].clip(lower=0) + 0.45 * train_df["instance_power_est"].clip(lower=0)
train_df["est_emission"] = train_df["est_power"] * train_df["region_carbon_g"] / 1000.0
train_df["risk_raw"] = 1.0 / (1.0 + (train_df["vcpu"] - train_df["req_vcpu"]).clip(lower=0) + 0.5 * (train_df["memory_gb"] - train_df["req_mem_gb"]).clip(lower=0))
for src, dst in [("price_usd_per_hour", "cost_n"), ("est_emission", "carbon_n"), ("risk_raw", "risk_n")]: train_df[dst] = train_df.groupby("workload_id", group_keys=False).apply(lambda g: norm_grp(g, src), include_groups=False)
train_df["target_score"] = 1.0 - (0.20 * train_df["cost_n"] + 0.60 * train_df["carbon_n"] + 0.20 * train_df["risk_n"])
train_df["target_score"] = train_df["target_score"].clip(0.0, 1.0)
print("[INFO] train_df:", train_df.shape)

DROP = ["target_score", "workload_id", "cost_n", "carbon_n", "risk_n", "est_power", "risk_raw", "region_id", "instance_id", "timestamp_utc"]
X = train_df[[c for c in train_df.columns if c not in DROP]].copy()
y = pd.to_numeric(train_df["target_score"], errors="coerce")
groups = train_df["workload_id"].astype(str)
mask = y.notna(); X, y, groups = X.loc[mask], y.loc[mask], groups.loc[mask]
train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups=groups))
X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

model, model_name = build_estimator()
num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
cat_cols = [c for c in X_train.columns if c not in num_cols]
pre = ColumnTransformer([("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols), ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)])
pipeline = Pipeline([("preprocessor", pre), ("model", model)])
pipeline.fit(X_train, y_train)
print("[OK] recommender model fitted")

y_pred = pipeline.predict(X_test)
mae, rmse = mean_absolute_error(y_test, y_pred), float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2 = r2_score(y_test, y_pred)
spearman = pd.Series(y_test.values).corr(pd.Series(y_pred), method="spearman")
baseline_mae = mean_absolute_error(y_test, np.full_like(y_test.values, float(y_train.mean()), dtype=float))

test_frame = train_df.loc[X_test.index].copy(); test_frame["pred_score"] = y_pred
TOPK = 5
c_base = test_frame.groupby("workload_id")["est_emission"].transform("median")
p_base = test_frame.groupby("workload_id")["price_usd_per_hour"].transform("median")
c_pen = ((test_frame["est_emission"] - c_base) / c_base.replace(0, np.nan)).fillna(0.0).clip(lower=0.0)
p_pen = ((test_frame["price_usd_per_hour"] - p_base) / p_base.replace(0, np.nan)).fillna(0.0).clip(lower=0.0)
test_frame["pred_score_adjusted"] = test_frame["pred_score"] - 0.45 * c_pen - 0.10 * p_pen

hr5 = float(test_frame.groupby("workload_id").apply(lambda g: hitrate_at_k(g, TOPK, "pred_score_adjusted"), include_groups=False).mean())
pred_top1 = test_frame.sort_values(["workload_id", "pred_score_adjusted"], ascending=[True, False]).groupby("workload_id").head(1)
avg_ref = test_frame.groupby("workload_id", as_index=False).agg(avg_price=("price_usd_per_hour", "mean"), avg_emission=("est_emission", "mean"))
benefit = pred_top1.merge(avg_ref, on="workload_id", how="left")
price_reduction = float(((benefit["avg_price"] - benefit["price_usd_per_hour"]) / benefit["avg_price"].replace(0, np.nan)).fillna(0).mean())
emission_reduction = float(((benefit["avg_emission"] - benefit["est_emission"]) / benefit["avg_emission"].replace(0, np.nan)).fillna(0).mean())
metrics = {"model_name": model_name, "mae": float(mae), "baseline_mae": float(baseline_mae), "rmse": rmse, "r2": float(r2), "spearman": float(spearman) if pd.notna(spearman) else None, "hitrate_at_5": hr5, "avg_price_reduction_vs_candidates": price_reduction, "avg_emission_reduction_vs_candidates": emission_reduction, "best_schedule_hours_global_utc": best_hours}
print("[RESULT]", metrics)

region_priority = pred_top1.groupby("region_code", as_index=False)["pred_score_adjusted"].mean().sort_values("pred_score_adjusted", ascending=False)
region_priority["priority_rank"] = np.arange(1, len(region_priority) + 1)
pred_topk = test_frame.sort_values(["workload_id", "pred_score_adjusted"], ascending=[True, False]).groupby("workload_id").head(TOPK).copy()
pred_topk["rank"] = pred_topk.groupby("workload_id")["pred_score_adjusted"].rank(method="first", ascending=False).astype(int)
pred_topk = pred_topk.merge(region_tz[["region_id", "timezone"]], on="region_id", how="left")
pred_topk = pred_topk.merge(region_schedule, on="region_id", how="left")
if "region_code" not in pred_topk.columns:
    pred_topk["region_code"] = pred_topk.get("region_code_x", pred_topk.get("region_code_y"))
pred_topk["schedule_timezone"] = pred_topk["schedule_timezone"].fillna(pred_topk["timezone"]).fillna("UTC")
pred_topk["recommended_schedule_hours_local"] = pred_topk["recommended_schedule_hours_local"].fillna(",".join(map(str, best_hours)))
pred_topk["recommended_schedule_hours_utc"] = pred_topk["recommended_schedule_hours_utc"].fillna(",".join(map(str, best_hours)))
pred_topk["schedule_strategy"] = "shift_to_low_carbon_hours_by_region_timezone"
pred_topk = pred_topk[["workload_id", "rank", "region_code", "instance_type", "vcpu", "memory_gb", "price_usd_per_hour", "est_emission", "pred_score_adjusted", "schedule_timezone", "recommended_schedule_hours_local", "recommended_schedule_hours_utc", "schedule_strategy"]].rename(columns={"pred_score_adjusted": "pred_score"})

joblib.dump(pipeline, MODEL_OUT)
with open(METRICS_OUT, "w", encoding="utf-8") as f: json.dump(metrics, f, ensure_ascii=False, indent=2)
pred_topk.to_csv(TOPK_OUT, index=False, encoding="utf-8-sig")
region_priority.to_csv(REGION_OUT, index=False, encoding="utf-8-sig")
region_schedule.to_csv(SCHEDULE_OUT, index=False, encoding="utf-8-sig")
print(pred_topk.head(10).to_string(index=False))
print("[OK] saved:", MODEL_OUT, METRICS_OUT, TOPK_OUT, REGION_OUT, SCHEDULE_OUT)
print(__import__("sys").executable)
