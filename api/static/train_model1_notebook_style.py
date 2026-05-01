# %% [markdown]
# # 模型1训练与评估（Notebook风格脚本）
# 
# 使用数据：`train_model1_lowcarbon_config.csv`
# 
# 目标：训练回归模型预测 `score_label`，并完成评估与模型保存。

# %%
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor


# %% [markdown]
# ## 1) 路径配置

# %%
BASE = Path(r"d:/bigdata/carbon_system v8.12/Carbon_Project/Carbon_Cloud_System/data_raw")
PROCESSED = BASE / "processed"
DATA_FILE = PROCESSED / "train_model1_lowcarbon_config.csv"

MODEL_DIR = PROCESSED / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUT = MODEL_DIR / "model1_random_forest.pkl"
METRICS_OUT = MODEL_DIR / "model1_eval_metrics.json"

print("[INFO] DATA_FILE:", DATA_FILE)
print("[INFO] MODEL_OUT:", MODEL_OUT)


# %% [markdown]
# ## 2) 读取数据并做基础检查

# %%
df = pd.read_csv(DATA_FILE, low_memory=False)
print("[INFO] shape:", df.shape)
print("[INFO] columns:", list(df.columns))
print("\n[INFO] missing ratio (%):")
print((df.isna().mean() * 100).sort_values(ascending=False).head(10))


# %% [markdown]
# ## 3) 定义特征与标签

# %%
TARGET = "score_label"

# 根据你当前模型1训练表定义一组实用特征
candidate_features = [
    "cpu_usage",
    "memory_usage",
    "network_traffic",
    "power_consumption",
    "execution_time",
    "task_priority",
    "cloud",
    "region",
    "instance_type",
    "vcpu",
    "memory_gb",
    "network_performance",
    "operating_system",
    "price_usd_per_hour",
    "estimated_energy_kwh",
    "region_factor_gco2_per_kwh",
    "estimated_emission_kgco2",
]

features = [c for c in candidate_features if c in df.columns]

if TARGET not in df.columns:
    raise ValueError(f"目标列不存在: {TARGET}")

X = df[features].copy()
y = pd.to_numeric(df[TARGET], errors="coerce")

# 去掉目标值为空的样本
valid_idx = y.notna()
X = X.loc[valid_idx].copy()
y = y.loc[valid_idx].copy()

print("[INFO] feature count:", len(features))
print("[INFO] sample count after target clean:", len(X))


# %% [markdown]
# ## 4) 划分训练/测试集

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("[INFO] train size:", X_train.shape)
print("[INFO] test size:", X_test.shape)


# %% [markdown]
# ## 5) 构建预处理 + 模型 Pipeline

# %%
numeric_features = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
categorical_features = [c for c in X_train.columns if c not in numeric_features]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ]
)

print("[INFO] numeric_features:", numeric_features)
print("[INFO] categorical_features:", categorical_features)


# %% [markdown]
# ## 6) 训练模型

# %%
pipeline.fit(X_train, y_train)
print("[OK] model fitted")


# %% [markdown]
# ## 7) 评估模型

# %%
y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# 避免除0错误
den = np.where(np.abs(y_test.values) < 1e-9, 1e-9, np.abs(y_test.values))
mape = float(np.mean(np.abs((y_test.values - y_pred) / den)))

metrics = {
    "mae": float(mae),
    "rmse": float(rmse),
    "r2": float(r2),
    "mape": float(mape),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "feature_count": int(len(features)),
}

print("[RESULT] MAE :", metrics["mae"])
print("[RESULT] RMSE:", metrics["rmse"])
print("[RESULT] R2  :", metrics["r2"])
print("[RESULT] MAPE:", metrics["mape"])


# %% [markdown]
# ## 8) 查看前20个重要特征

# %%
rf = pipeline.named_steps["model"]
prep = pipeline.named_steps["preprocessor"]

feature_names = prep.get_feature_names_out()
importances = rf.feature_importances_

imp_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances,
}).sort_values("importance", ascending=False)

print(imp_df.head(20).to_string(index=False))


# %% [markdown]
# ## 9) 保存模型与评估结果

# %%
joblib.dump(pipeline, MODEL_OUT)
with open(METRICS_OUT, "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print("[OK] model saved:", MODEL_OUT)
print("[OK] metrics saved:", METRICS_OUT)


# %% [markdown]
# ## 10) 快速单条预测示例

# %%
sample = X_test.iloc[[0]].copy()
sample_pred = pipeline.predict(sample)[0]
print("[INFO] sample true:", float(y_test.iloc[0]))
print("[INFO] sample pred:", float(sample_pred))
