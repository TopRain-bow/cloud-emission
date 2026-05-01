from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# ── 路径配置 ────────────────────────────────────────────────────────────────
# 从本文件向上3级到达 Carbon_Cloud_System/ 根目录
ROOT       = Path(__file__).resolve().parents[3]
DATA_RAW   = ROOT / "data_raw"
MODEL_DIR  = DATA_RAW / "model"           # 存放 .pkl 和 .keras 模型文件
GY_DIR     = DATA_RAW / "gy"              # 存放原始碳强度历史数据

RF_PKL     = MODEL_DIR / "model3b_scheduler.pkl"          # RF 调度模型 + LabelEncoder + 评估指标
LSTM_KERAS = MODEL_DIR / "model3a_lstm_carbon.keras"      # LSTM Keras 权重文件
HOURLY_CSV = GY_DIR   / "hourly_carbon_intensity.csv"     # 按小时存储的历史碳强度序列

SEQ_LEN  = 24   # LSTM 输入窗口长度：读取最近 24 小时的历史序列
PRED_LEN = 24   # LSTM 输出长度：预测未来 24 小时的碳强度

# ── 静态枚举元数据 ──────────────────────────────────────────────────────────
# 与训练时保持一致，用于前端下拉选项和后端校验
TASK_TYPES      = ["compute", "gpu", "io", "network"]
TASK_PRIORITIES = ["low", "medium", "high"]
REGIONS_ALL = [
    "asia-northeast1", "asia-south1", "australia-southeast1",
    "europe-north1", "europe-west1", "me-central1",
    "southamerica-east1", "us-central1", "us-east1",
]

# RF 表单默认值，对应 /api/model3/default-form 返回值
DEFAULT_FORM: dict[str, Any] = {
    "task_type":             "compute",   # 任务类型
    "task_priority":         "medium",    # 任务优先级
    "region":                "us-central1",
    "hour_of_day":           10,          # 当前执行小时（0-23）
    "cpu_usage":             60.0,        # CPU 使用率 (%)
    "memory_usage":          40.0,        # 内存使用率 (%)
    "duration_min":          120.0,       # 预计执行时长（分钟）
    "deadline_hours":        24.0,        # 截止余量（小时）
    "can_defer":             1,           # 是否允许延迟执行（0/1）
    "current_carbon_g_kwh":  400.0,       # 当前区域碳强度（gCO₂/kWh）
    "current_price_usd_kwh": 0.08,        # 当前区域电价（USD/kWh）
}

# LSTM 独立预测表单默认值，对应 /api/model3/default-lstm-form 返回值
DEFAULT_LSTM_FORM: dict[str, Any] = {
    "region":    "us-central1",
    "hours_ago": 24,   # 向前取多少小时的历史作为参考（实际 LSTM 始终用最近 SEQ_LEN 行）
}


# ── 懒加载 + LRU 缓存 ──────────────────────────────────────────────────────
# 以下三个 loader 在首次调用时加载，之后从内存缓存直接返回，避免重复 IO

@lru_cache(maxsize=1)
def _load_rf() -> dict:
    """
    加载 RF 调度模型包（pkl）。
    pkl 内容结构：
      rf_optimal    - RandomForestClassifier：判断当前方案是否最优（二分类）
      rf_rec_region - RandomForestClassifier：推荐迁移区域（多分类）
      rf_saving     - RandomForestRegressor：预测可节省碳排放量（回归，kg）
      le_ttype      - LabelEncoder：任务类型编码
      le_prio       - LabelEncoder：任务优先级编码
      le_reg        - LabelEncoder：当前区域编码
      le_rreg       - LabelEncoder：推荐区域解码（与 le_reg 分开，避免类别集合不同）
      metrics       - dict：训练评估指标
    """
    if not RF_PKL.exists():
        raise FileNotFoundError(f"RF pkl not found: {RF_PKL}")
    with open(RF_PKL, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _load_lstm():
    """
    加载 LSTM Keras 模型（.keras 格式）。
    架构：输入 (batch, 24, 4) → BiLSTM/LSTM 层 → Dense → 输出 (batch, 24)
    延迟导入 TensorFlow，避免在不使用模型时占用启动时间。
    """
    if not LSTM_KERAS.exists():
        raise FileNotFoundError(f"LSTM model not found: {LSTM_KERAS}")
    import tensorflow as tf
    return tf.keras.models.load_model(str(LSTM_KERAS))


@lru_cache(maxsize=1)
def _load_hourly():
    """
    加载小时级碳强度历史 CSV（hourly_carbon_intensity.csv）。
    列：timestamp, region, g_co2_per_kwh, hour, is_weekend, is_peak
    timestamp 解析为 UTC-aware datetime，供后续排序和时间戳生成。
    """
    import pandas as pd
    if not HOURLY_CSV.exists():
        raise FileNotFoundError(f"Hourly CSV not found: {HOURLY_CSV}")
    df = pd.read_csv(HOURLY_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df


# ── 区域级 StandardScaler（每个区域独立拟合，最多缓存 32 个） ────────────────
@lru_cache(maxsize=32)
def _get_scaler(region: str):
    """
    对指定区域的全量历史 g_co2_per_kwh 数据拟合 StandardScaler。
    每个区域的碳强度量纲不同（如芬兰约 35，印度约 632），
    独立 scaler 确保 LSTM 输入标准化后均值=0、方差=1，不同区域之间互不干扰。
    """
    from sklearn.preprocessing import StandardScaler
    df = _load_hourly()
    sub = df[df["region"] == region]["g_co2_per_kwh"].dropna().values.reshape(-1, 1)
    if len(sub) == 0:
        raise ValueError(f"No data for region: {region}")
    sc = StandardScaler()
    sc.fit(sub)
    return sc


# ── 公开 API 函数（被 mysql_api.py 路由层直接调用）────────────────────────────

def get_default_form() -> dict[str, Any]:
    """返回 RF 推荐表单的默认填充值，供前端「示例」按钮使用。"""
    return DEFAULT_FORM


def get_default_lstm_form() -> dict[str, Any]:
    """返回 LSTM 独立预测表单的默认值。"""
    return DEFAULT_LSTM_FORM


def get_overview() -> dict[str, Any]:
    """
    返回模型元信息，包括：
    - 模型名称、版本、架构描述
    - LSTM 输入/输出规格说明
    - 支持的区域、任务类型、任务优先级枚举
    - RF 模型在测试集上的评估指标（从 pkl 中读取）
    对应接口：GET /api/model3/overview
    """
    metrics: dict = {}
    try:
        metrics = _load_rf().get("metrics", {})
    except Exception as e:
        metrics = {"error": str(e)}
    return {
        "model_name":    "碳感知工作负载调度推荐",
        "model_version": "3 (LSTM + RF)",
        "description":   "两阶段推理：① LSTM 预测未来24小时碳强度曲线；② RF 综合任务属性与环境给出最优调度建议。",
        "lstm_input":    f"过去 {SEQ_LEN} 小时碳强度序列（4特征）",
        "lstm_output":   f"未来 {PRED_LEN} 小时碳强度预测（gCO₂/kWh）",
        "rf_inputs":     "任务属性 + 当前环境（16特征）",
        "rf_outputs":    "是否最优 / 推荐区域 / 预计节省量",
        "regions":       REGIONS_ALL,
        "task_types":    TASK_TYPES,
        "task_priorities": TASK_PRIORITIES,
        "metrics":       metrics,
    }


# ── LSTM 独立预测 ──────────────────────────────────────────────────────────
def predict_lstm(params: dict[str, Any]) -> dict[str, Any]:
    """
    阶段一：LSTM 碳强度时序预测。
    对应接口：POST /api/model3/lstm-predict

    输入参数：
        region    - 目标区域（必须在 REGIONS_ALL 中）
        hours_ago - 参考历史窗口长度（clamp 到 [24, 96]，实际 LSTM 始终用最近 24 行）

    推理流程：
        1. 从历史 CSV 取指定区域最近 SEQ_LEN(24) 行
        2. 构建 4 维特征矩阵：[标准化碳强度, 小时归一化, 是否周末, 是否高峰]
        3. LSTM.predict((1, 24, 4)) → scaled (1, 24)
        4. inverse_transform 还原实际 gCO₂/kWh 值，clip 到非负
        5. 滑动窗口（步长1，宽度3小时）找均值最低的连续时段作为最优执行窗口

    返回：
        history_hours / history_vals  - 历史窗口数据（用于前端图表对比）
        future_hours  / future_vals   - 未来 24h 预测时间戳和碳强度
        best_window                   - 推荐低碳执行窗口（起始偏移、均值碳强度、标签）
        current_carbon                - 当前（最新一条历史）碳强度
        min/max/avg_forecast          - 预测值统计
    """
    import pandas as pd

    region   = str(params.get("region", "us-central1"))
    hours_ago = int(params.get("hours_ago", SEQ_LEN))
    # 将 hours_ago clamp 在 [SEQ_LEN, SEQ_LEN*4]，保证至少有 24h 历史可用
    hours_ago = max(SEQ_LEN, min(hours_ago, SEQ_LEN * 4))

    df  = _load_hourly()
    sub = df[df["region"] == region].sort_values("timestamp").reset_index(drop=True)
    if len(sub) < SEQ_LEN:
        raise ValueError(f"区域 {region} 数据不足 {SEQ_LEN} 行")

    # 取最近 SEQ_LEN 行作为 LSTM 输入窗口
    window = sub.tail(SEQ_LEN).copy()
    sc     = _get_scaler(region)

    # 构建 (24, 4) 特征矩阵
    # 特征1：标准化碳强度（该区域独立 scaler，均值0方差1）
    # 特征2：小时 / 23 归一化到 [0, 1]
    # 特征3：是否周末（0/1）
    # 特征4：是否高峰时段（0/1，训练时定义：9-11、18-21 为高峰）
    X = np.stack([
        sc.transform(window[["g_co2_per_kwh"]]).flatten(),
        window["hour"].values / 23.0,
        window["is_weekend"].values.astype(float),
        window["is_peak"].values.astype(float),
    ], axis=1).astype(np.float32)   # shape: (24, 4)

    model       = _load_lstm()
    # reshape 为 (1, 24, 4) 满足 Keras batch 输入格式
    pred_scaled = model.predict(X.reshape(1, SEQ_LEN, 4), verbose=0)   # (1, 24)
    # 反标准化还原到实际碳强度单位（gCO₂/kWh），clip 确保非负
    pred_vals   = sc.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    pred_vals   = np.clip(pred_vals, 0, None)

    # 构建未来 24 个时间戳字符串（以最后一条历史记录为基准，每隔1小时）
    last_ts = window["timestamp"].iloc[-1]
    future_hours = [
        (last_ts + pd.Timedelta(hours=i + 1)).strftime("%H:%M")
        for i in range(PRED_LEN)
    ]

    # 历史窗口数据，用于前端图表中与预测曲线拼接对比
    history_vals  = window["g_co2_per_kwh"].tolist()
    history_hours = [str(int(h)) + ":00" for h in window["hour"].tolist()]

    # 最优执行窗口：找预测值中连续 3 小时均值最低的起点
    # 遍历 [0, PRED_LEN-3) 共 22 个起点，返回最小均值对应的索引
    best_start = int(np.argmin(
        [pred_vals[i:i+3].mean() for i in range(PRED_LEN - 2)]
    ))
    best_window = {
        "start_hour_offset": best_start + 1,        # 距当前多少小时后开始（1-based）
        "end_hour_offset":   best_start + 3,
        "avg_carbon":        round(float(pred_vals[best_start:best_start+3].mean()), 2),
        "label":             f"+{best_start+1}h ~ +{best_start+3}h",
    }

    return {
        "region":        region,
        "history_hours": history_hours,
        "history_vals":  [round(float(v), 2) for v in history_vals],
        "future_hours":  future_hours,
        "future_vals":   [round(float(v), 2) for v in pred_vals],
        "best_window":   best_window,
        "current_carbon": round(float(window["g_co2_per_kwh"].iloc[-1]), 2),
        "min_forecast":  round(float(pred_vals.min()), 2),
        "max_forecast":  round(float(pred_vals.max()), 2),
        "avg_forecast":  round(float(pred_vals.mean()), 2),
    }


# ── RF 最终调度推荐（内部自动调用 LSTM 增强建议） ────────────────────────────
def recommend(params: dict[str, Any]) -> dict[str, Any]:
    """
    阶段二：RF 综合调度推荐。
    对应接口：POST /api/model3/recommend

    输入参数（11个字段）：
        task_type             - 任务类型（compute/gpu/io/network）
        task_priority         - 任务优先级（low/medium/high）
        region                - 当前执行区域
        hour_of_day           - 计划执行小时（0-23）
        cpu_usage             - CPU 使用率 (%)
        memory_usage          - 内存使用率 (%)
        duration_min          - 预计执行时长（分钟）
        deadline_hours        - 截止余量（小时）
        can_defer             - 是否可延迟（0/1）
        current_carbon_g_kwh  - 当前碳强度（gCO₂/kWh）
        current_price_usd_kwh - 当前电价（USD/kWh）

    16 维特征向量构建逻辑：
        [0]  cpu_usage
        [1]  memory_usage
        [2]  duration_min
        [3]  current_carbon_g_kwh  / 800.0       → 归一化（800 为量纲上限）
        [4]  current_price_usd_kwh / 0.25        → 归一化
        [5]  sin(2π * hour / 24)                 → 时间周期连续编码（避免23→0跳变）
        [6]  cos(2π * hour / 24)
        [7]  is_peak   = 1 if hour in [9-11, 18-21] else 0
        [8]  is_offpeak= 1 if hour in [2-5] else 0
        [9]  is_weekend= 0（当前版本固定为工作日）
        [10] le_ttype.transform(task_type)        → 任务类型整数编码
        [11] le_prio.transform(task_priority)     → 优先级整数编码
        [12] le_reg.transform(region)             → 区域整数编码
        [13] urgency = 1.0 / deadline_hours       → 截止紧迫度（越小余量越宽松）
        [14] workload = (cpu + mem) / 200.0       → 综合负载率
        [15] can_defer

    三个 RF 模型并行推理：
        rf_optimal    → is_opt (0/1) + opt_prob（最优概率）
        rf_rec_region → rec_reg（推荐区域，经 le_rreg 反解码）
        rf_saving     → saving（预计节省碳排放 kg，clip 到非负）

    内部 LSTM 增强：
        对推荐区域（或当前区域）额外调用 predict_lstm()，
        将预测曲线和最优窗口附加到结果的 lstm_forecast 字段，
        同时传给 _build_advice() 生成更丰富的延迟建议文字。

    返回：
        is_optimal          - RF 判断当前方案是否最优（0/1）
        optimal_prob        - 最优概率置信度
        recommended_region  - RF 推荐迁移到的区域
        potential_saving_kg - 预计节省碳排放量（kg）
        advice              - 自然语言调度建议（含 LSTM 时序提示）
        input_summary       - 本次推理的关键输入摘要
        lstm_forecast       - 推荐区域的 LSTM 预测曲线（可选，存在则前端渲染增强图表）
    """
    m = _load_rf()

    # ── 解包并类型转换 ────────────────────────────────────────────────────────
    task_type             = str(params["task_type"])
    task_priority         = str(params["task_priority"])
    region                = str(params["region"])
    hour_of_day           = int(params["hour_of_day"])
    cpu_usage             = float(params["cpu_usage"])
    memory_usage          = float(params["memory_usage"])
    duration_min          = float(params["duration_min"])
    deadline_hours        = float(params["deadline_hours"])
    can_defer             = int(params["can_defer"])
    current_carbon_g_kwh  = float(params["current_carbon_g_kwh"])
    current_price_usd_kwh = float(params["current_price_usd_kwh"])

    # ── 枚举合法性校验（与训练时的 LabelEncoder.classes_ 比对）────────────────
    for enc_key, val, choices in [
        ("le_ttype", task_type,     m["le_ttype"].classes_.tolist()),
        ("le_prio",  task_priority, m["le_prio"].classes_.tolist()),
        ("le_reg",   region,        m["le_reg"].classes_.tolist()),
    ]:
        if val not in choices:
            raise ValueError(f"'{val}' 不在支持范围内，可选: {choices}")

    # ── 派生时间特征 ──────────────────────────────────────────────────────────
    # 高峰时段：早高峰 9-11 点，晚高峰 18-21 点
    is_peak    = 1 if (9 <= hour_of_day <= 11 or 18 <= hour_of_day <= 21) else 0
    # 低谷时段：深夜凌晨 2-5 点（碳强度和电价通常最低）
    is_offpeak = 1 if 2 <= hour_of_day <= 5 else 0
    is_weekend = 0   # 当前版本未引入日期信息，固定工作日
    # 截止紧迫度：余量越小（越紧急）urgency 越大，RF 越倾向于不建议迁移
    urgency    = 1.0 / max(1.0, deadline_hours)
    # 综合负载率：CPU 和内存使用率之和除以满载值 200
    workload   = (cpu_usage + memory_usage) / 200.0

    # ── 构建 16 维特征向量 ────────────────────────────────────────────────────
    inp = [
        cpu_usage,
        memory_usage,
        duration_min,
        current_carbon_g_kwh  / 800.0,              # 归一化
        current_price_usd_kwh / 0.25,               # 归一化
        np.sin(2 * np.pi * hour_of_day / 24),        # 时间周期编码（连续）
        np.cos(2 * np.pi * hour_of_day / 24),
        is_peak,
        is_offpeak,
        is_weekend,
        m["le_ttype"].transform([task_type])[0],     # 任务类型整数编码
        m["le_prio"].transform([task_priority])[0],  # 优先级整数编码
        m["le_reg"].transform([region])[0],          # 当前区域整数编码
        urgency,
        workload,
        can_defer,
    ]

    # ── 三个 RF 模型并行推理 ──────────────────────────────────────────────────
    # rf_optimal：当前调度方案是否已最优（二分类，1=最优，0=可优化）
    is_opt   = int(m["rf_optimal"].predict([inp])[0])
    opt_prob = float(m["rf_optimal"].predict_proba([inp])[0][1])  # 类别1（最优）的概率

    # rf_rec_region：推荐将任务迁移到哪个区域（多分类），le_rreg 反解码为字符串
    rec_reg  = m["le_rreg"].inverse_transform(m["rf_rec_region"].predict([inp]))[0]

    # rf_saving：预测迁移后可减少的碳排放量（回归，kg），clip 到非负避免负值输出
    saving   = max(0.0, float(m["rf_saving"].predict([inp])[0]))

    # ── 内部调用 LSTM 增强建议 ─────────────────────────────────────────────────
    # 对推荐区域（优先）或当前区域做 LSTM 预测，获取未来碳强度曲线，
    # 用于判断是否值得延迟执行（当 LSTM 预测未来低碳窗口碳强度 < 当前 85% 时触发建议）
    lstm_hint: dict = {}
    try:
        if rec_reg in REGIONS_ALL:
            lstm_hint = predict_lstm({"region": rec_reg, "hours_ago": SEQ_LEN})
        elif region in REGIONS_ALL:
            lstm_hint = predict_lstm({"region": region, "hours_ago": SEQ_LEN})
    except Exception:
        pass  # LSTM 不可用时降级，RF 结果仍正常返回

    # ── 生成自然语言建议 ──────────────────────────────────────────────────────
    advice = _build_advice(
        is_opt, opt_prob, region, rec_reg, saving,
        current_carbon_g_kwh, hour_of_day, can_defer,
        deadline_hours, lstm_hint,
    )

    # ── 组装返回结果 ──────────────────────────────────────────────────────────
    result: dict[str, Any] = {
        "is_optimal":          is_opt,
        "optimal_prob":        round(opt_prob, 3),
        "recommended_region":  rec_reg,
        "potential_saving_kg": round(saving, 4),
        "advice":              advice,
        "input_summary": {
            "task_type":      task_type,
            "task_priority":  task_priority,
            "region":         region,
            "hour_of_day":    hour_of_day,
            "carbon_g_kwh":   current_carbon_g_kwh,
        },
    }
    # 仅当 LSTM 成功获取预测结果时才附加 lstm_forecast 字段
    # 前端通过判断该字段是否存在来决定是否渲染"LSTM 增强"图表区块
    if lstm_hint:
        result["lstm_forecast"] = {
            "region":       lstm_hint["region"],
            "future_hours": lstm_hint["future_hours"],
            "future_vals":  lstm_hint["future_vals"],
            "best_window":  lstm_hint["best_window"],
        }
    return result


def _build_advice(
    is_opt: int, prob: float, cur_region: str, rec_region: str,
    saving: float, carbon: float, hour: int, can_defer: int,
    deadline_hours: float, lstm_hint: dict,
) -> str:
    """
    根据 RF 推理结果和 LSTM 预测提示拼接自然语言建议文字。

    规则优先级（从高到低）：
    1. RF 判断当前方案是否最优 → 给出基础评价
    2. 推荐区域与当前区域不同且节省量 > 0 → 建议迁移
    3. LSTM 预测到未来低碳窗口（碳强度 < 当前 85%）且在截止时间内 → 建议延迟
    4. 当前碳强度 > 500 且处于高峰时段且可延迟 → 建议等待低谷（02:00-05:00）
    """
    parts = []

    # 规则1：基础最优性评价
    if is_opt:
        parts.append(f"当前调度方案已接近最优（置信度 {prob:.0%}）。")
    else:
        parts.append(f"当前调度方案存在优化空间（最优概率仅 {prob:.0%}）。")

    # 规则2：跨区域迁移建议
    if rec_region != cur_region and saving > 0:
        parts.append(f"建议将任务迁移至 {rec_region}，预计可减少碳排放 {saving:.4f} kg。")
    elif rec_region == cur_region:
        parts.append("当前区域已是推荐执行区域。")

    # 规则3：LSTM 时序延迟建议（仅在 can_defer=1 时触发）
    if lstm_hint and can_defer:
        bw = lstm_hint.get("best_window", {})
        if bw:
            offset = bw.get("start_hour_offset", 0)
            avg_c  = bw.get("avg_carbon", 0)
            # 低碳窗口均值碳强度比当前低 15% 以上，且窗口起点在截止余量内
            if avg_c < carbon * 0.85 and offset <= deadline_hours:
                parts.append(
                    f"LSTM预测显示 {bw['label']} 碳强度将降至 {avg_c:.0f} gCO₂/kWh"
                    f"（当前 {carbon:.0f}），建议延迟执行。"
                )

    # 规则4：高碳高峰兜底建议
    if carbon > 500 and can_defer:
        is_peak = 9 <= hour <= 11 or 18 <= hour <= 21
        if is_peak:
            parts.append("当前处于用电高峰且碳强度较高，建议延迟至低谷时段（02:00–05:00）执行。")

    return " ".join(parts)
