"""
model2_infer_runner.py  ─  模型二命令行推理入口
用法: python model2_infer_runner.py input.json output.json

input.json 字段（与 Model2RecommendRequest 一致）:
    enterprise_id, industry, company_size, budget_tier,
    time_horizon_months, total_budget_usd, initial_carbon_tco2,
    initial_renewable_pct, primary_region,
    used_containerization, used_serverless_refactor, used_renewable_ppa,
    used_decommission_legacy, used_region_shift_low_carbon,
    used_rightsizing, used_schedule_offpeak, used_storage_tiering,
    used_establish_monitoring
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# ─── 路径配置 ─────────────────────────────────────────────────────────────────
_THIS   = Path(__file__).resolve()
_ROOT   = _THIS.parents[3]                           # Carbon_Cloud_System/
_TRAIN  = _ROOT / "data_raw" / "model2" / "train"
_OUTPUT = _TRAIN / "output"
_MODEL  = _OUTPUT / "model2_green_transition.pkl"

# 把 train/ 加入 sys.path，让 predict.py 能找到 feature_engineering
sys.path.insert(0, str(_TRAIN))

# ─── 动作标记显示名 ────────────────────────────────────────────────────────────
ACTION_LABELS: dict[str, str] = {
    "used_containerization":        "容器化部署",
    "used_serverless_refactor":     "Serverless重构",
    "used_renewable_ppa":           "绿电采购(PPA)",
    "used_decommission_legacy":     "下线遗留系统",
    "used_region_shift_low_carbon": "迁移至低碳区域",
    "used_rightsizing":             "实例右置(Rightsizing)",
    "used_schedule_offpeak":        "错峰调度",
    "used_storage_tiering":         "存储分层",
    "used_establish_monitoring":    "建立碳监控体系",
}

ROI_TIER_ZH: dict[str, str] = {
    "negative": "负ROI（暂不建议）",
    "low":      "低ROI（0-15%）",
    "medium":   "中ROI（15-50%）",
    "high":     "高ROI（50%+）",
}
CARBON_TIER_ZH: dict[str, str] = {
    "low":       "低减排（<15%）",
    "medium":    "中减排（15-40%）",
    "high":      "高减排（40-65%）",
    "excellent": "卓越减排（65%+）",
}


def _build_enterprise(payload: dict) -> dict:
    """把 API payload 直接透传到 predict.predict()"""
    return {
        "industry":              str(payload.get("industry", "manufacturing")),
        "company_size":          str(payload.get("company_size", "medium")),
        "budget_tier":           str(payload.get("budget_tier", "moderate")),
        "time_horizon_months":   float(payload.get("time_horizon_months", 24)),
        "total_budget_usd":      float(payload.get("total_budget_usd", 1_000_000)),
        "initial_carbon_tco2":   float(payload.get("initial_carbon_tco2", 1000)),
        "initial_renewable_pct": float(payload.get("initial_renewable_pct", 15)),
        "primary_region":        str(payload.get("primary_region", "us-east1")),
        # 动作标记
        "used_containerization":          int(payload.get("used_containerization", 0)),
        "used_serverless_refactor":       int(payload.get("used_serverless_refactor", 0)),
        "used_renewable_ppa":             int(payload.get("used_renewable_ppa", 0)),
        "used_decommission_legacy":       int(payload.get("used_decommission_legacy", 0)),
        "used_region_shift_low_carbon":   int(payload.get("used_region_shift_low_carbon", 0)),
        "used_rightsizing":               int(payload.get("used_rightsizing", 0)),
        "used_schedule_offpeak":          int(payload.get("used_schedule_offpeak", 0)),
        "used_storage_tiering":           int(payload.get("used_storage_tiering", 0)),
        "used_establish_monitoring":      int(payload.get("used_establish_monitoring", 0)),
    }


def _format_result(raw: dict, enterprise: dict) -> dict:
    """把 GreenTransitionPredictor.predict() 结果格式化成 API 响应"""
    roi_tier    = raw.get("predicted_roi_tier", "unknown")
    carbon_tier = raw.get("predicted_carbon_tier", "unknown")
    cr_pct      = raw.get("predicted_carbon_reduction_pct", 0.0)
    target_prob = raw.get("target_achieved_prob", 0.0)
    opt_prob    = raw.get("is_optimal_prob", 0.0)
    first_phase = raw.get("recommended_first_phase_actions", [])
    best_plan   = raw.get("best_action_plan", {})

    # 推荐动作中文列表
    recommended_zh = [ACTION_LABELS.get(a, a) for a in first_phase]
    best_plan_zh   = {ACTION_LABELS.get(k, k): v for k, v in best_plan.items()}

    # 生成总结文字
    roi_text    = ROI_TIER_ZH.get(roi_tier, roi_tier)
    carbon_text = CARBON_TIER_ZH.get(carbon_tier, carbon_tier)
    summary_text = (
        f"预测碳减排率 {cr_pct:.1f}%，达成目标概率 {target_prob*100:.0f}%，"
        f"ROI等级：{roi_text}，碳减等级：{carbon_text}。"
    )

    return {
        "enterprise_id": str(enterprise.get("enterprise_id", "demo")),
        "summary": {
            "predicted_carbon_reduction_pct": round(cr_pct, 2),
            "target_achieved_prob":           round(target_prob, 4),
            "is_optimal_prob":                round(opt_prob, 4),
            "pairwise_win_rate":              round(raw.get("pairwise_win_rate", 0.0), 4),
            "predicted_roi_tier":             roi_tier,
            "predicted_roi_tier_zh":          roi_text,
            "predicted_carbon_tier":          carbon_tier,
            "predicted_carbon_tier_zh":       carbon_text,
            "summary_text":                   summary_text,
        },
        "recommended_first_phase_actions": first_phase,
        "recommended_first_phase_zh":      recommended_zh,
        "best_action_plan":    best_plan,
        "best_action_plan_zh": best_plan_zh,
        "confidence_notes":    raw.get("confidence_notes", {}),
        "explanations": [
            f"模型基于 {enterprise.get('industry','manufacturing')} 行业、"
            f"{enterprise.get('company_size','medium')} 规模企业画像进行六任务联合预测。",
            f"碳减排率预测误差约 ±2.9%（MAE），R²=0.983，81.9% 样本在5%误差内。",
            f"Task2 目标达成概率（≥40%碳减）准确率 93.75%，F1=0.938。",
            f"ROI等级预测准确率 95.6%，碳减等级准确率 91.9%。",
            "建议优先实施第一阶段推荐动作，并在监控体系建立后评估后续动作效果。",
        ],
    }


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: model2_infer_runner.py input.json output.json", file=sys.stderr)
        return 2

    inp, out = Path(sys.argv[1]), Path(sys.argv[2])
    payload  = json.loads(inp.read_text(encoding="utf-8"))

    # 动态导入（依赖项放在 train/ 下）
    from predict import GreenTransitionPredictor  # type: ignore

    model_path = str(_MODEL)
    predictor  = GreenTransitionPredictor(model_path=model_path)

    enterprise = _build_enterprise(payload)
    enterprise["enterprise_id"] = payload.get("enterprise_id", "demo")

    raw    = predictor.predict(enterprise)
    result = _format_result(raw, enterprise)

    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
