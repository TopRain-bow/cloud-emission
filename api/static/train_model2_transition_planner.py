from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
PROCESSED = BASE / "processed"
MODELS = PROCESSED / "models"
MODELS.mkdir(parents=True, exist_ok=True)
DATA = PROCESSED / "train_model2_green_transition_path_enriched.csv"
MODEL_OUT = MODELS / "model2_transition_planner_pipeline.pkl"
METRICS_OUT = MODELS / "model2_transition_planner_metrics.json"
TOP_OUT = MODELS / "model2_transition_planner_top_actions.csv"
FEATURES_OUT = MODELS / "model2_transition_planner_features.json"
TARGET = "path_label_score"
GROUP = "state_key"


def top1_hit_rate(frame: pd.DataFrame, pred_col: str, actual_col: str) -> float:
    hits = []
    for _, g in frame.groupby(GROUP):
        if g.empty:
            continue
        actual = g.sort_values(actual_col, ascending=False).iloc[0]["action"]
        pred = g.sort_values(pred_col, ascending=False).iloc[0]["action"]
        hits.append(float(actual == pred))
    return float(np.mean(hits)) if hits else 0.0


def main():
    df = pd.read_csv(DATA, low_memory=False)
    y = pd.to_numeric(df[TARGET], errors="coerce")
    keep = [
        "service", "region", "action", "country", "group", "service_category", "target_stage",
        "current_cost_usd", "current_emissions_kgco2", "next_cost_usd", "next_emissions_kgco2",
        "cost_saving_usd", "emission_reduction_kgco2", "cost_saving_rate", "emission_reduction_rate",
        "recommended_budget_usd", "estimated_transition_cost_usd", "roi_ratio", "payback_period_months",
        "time_budget_months", "phase_order", "technical_priority_score", "constraint_score",
        "renewable_advantage_score", "grid_carbon_risk_score", "migration_complexity",
        "service_criticality", "modernization_suitability", "risk_score", "constraint_level",
        "post_action_cost_index", "post_action_carbon_index", "transition_benefit_score",
        "transition_feasibility_score", "co2_per_unit_energy", "carbon_intensity_elec",
        "low_carbon_share_elec", "renewables_share_elec", "fossil_share_elec",
    ]
    features = [c for c in keep if c in df.columns]
    X = df[features].copy()
    mask = y.notna() & df[GROUP].notna()
    X, y, g = X.loc[mask], y.loc[mask], df.loc[mask, GROUP].astype(str)

    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups=g))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    pipe = Pipeline([("preprocessor", pre), ("model", model)])
    pipe.fit(X_train, y_train)

    pred = pd.Series(pipe.predict(X_test), index=X_test.index, dtype=float)
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)
    spearman = pd.Series(y_test.values).corr(pred.reset_index(drop=True), method="spearman")
    baseline = mean_absolute_error(y_test, np.full(len(y_test), float(y_train.mean())))

    test_frame = df.loc[X_test.index, [GROUP, "service", "region", "action", TARGET, "recommended_budget_usd", "time_budget_months", "constraint_score", "roi_ratio"]].copy()
    test_frame["pred_score"] = pred
    hit1 = top1_hit_rate(test_frame, "pred_score", TARGET)
    top_actions = test_frame.sort_values([GROUP, "pred_score"], ascending=[True, False]).groupby(GROUP).head(3).copy()
    top_actions["rank"] = top_actions.groupby(GROUP)["pred_score"].rank(method="first", ascending=False).astype(int)

    metrics = {
        "model_name": "random_forest_regressor",
        "target": TARGET,
        "rows": int(len(X)),
        "feature_count": int(len(features)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae": float(mae),
        "baseline_mae": float(baseline),
        "rmse": rmse,
        "r2": float(r2),
        "spearman": float(spearman) if pd.notna(spearman) else None,
        "top1_action_hit_rate": float(hit1),
    }

    joblib.dump(pipe, MODEL_OUT)
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(FEATURES_OUT, "w", encoding="utf-8") as f:
        json.dump({"features": features, "group_column": GROUP, "target": TARGET}, f, ensure_ascii=False, indent=2)
    top_actions.to_csv(TOP_OUT, index=False, encoding="utf-8-sig")
    print("[OK] saved:", MODEL_OUT, METRICS_OUT, FEATURES_OUT, TOP_OUT)
    print("[RESULT]", metrics)


if __name__ == "__main__":
    main()
