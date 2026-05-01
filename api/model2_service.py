from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import json
import os
import subprocess
import tempfile

ROOT    = Path(__file__).resolve().parents[3]
MODEL2  = ROOT / "data_raw" / "model2"
OUTPUT  = MODEL2 / "train" / "output"
METRICS_FILE = OUTPUT / "model2_metrics.json"
RUNNER  = Path(__file__).resolve().with_name("model2_infer_runner.py")
EXTERNAL_PY = Path(os.getenv("MODEL2_EXTERNAL_PYTHON",
                              os.getenv("MODEL1_EXTERNAL_PYTHON",
                                        r"C:\Users\Dell\Desktop\大学\2025-8.8实训\nba_analysis\.venv\Scripts\python.exe")))

REGIONS = [
    "us-east1", "us-central1", "us-west1",
    "europe-north1", "europe-west1", "europe-west3",
    "asia-south1", "asia-northeast1", "asia-southeast1",
    "southamerica-east1", "australia-southeast1", "me-central1",
]
INDUSTRIES    = ["manufacturing", "retail", "finance", "healthcare",
                  "logistics", "education", "media", "government"]
COMPANY_SIZES = ["small", "medium", "large"]
BUDGET_TIERS  = ["tight", "moderate", "comfortable", "generous"]

DEFAULT_FORM: dict[str, Any] = {
    "enterprise_id":         "demo-enterprise",
    "industry":              "manufacturing",
    "company_size":          "medium",
    "budget_tier":           "moderate",
    "time_horizon_months":   24,
    "total_budget_usd":      1_000_000.0,
    "initial_carbon_tco2":   1000.0,
    "initial_renewable_pct": 15.0,
    "primary_region":        "us-east1",
    "used_containerization":          0,
    "used_serverless_refactor":       0,
    "used_renewable_ppa":             0,
    "used_decommission_legacy":       0,
    "used_region_shift_low_carbon":   0,
    "used_rightsizing":               1,   # 默认开启基础动作
    "used_schedule_offpeak":          1,
    "used_storage_tiering":           0,
    "used_establish_monitoring":      1,   # 建立监控是所有路径的基础
}


@lru_cache(maxsize=1)
def _metrics() -> dict[str, Any]:
    if METRICS_FILE.exists():
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    return {}


def _external_ready() -> bool:
    return EXTERNAL_PY.exists() and RUNNER.exists()


def _run_external(payload: dict[str, Any]) -> dict[str, Any]:
    if not _external_ready():
        raise RuntimeError(
            f"模型解释器或推理脚本不存在: python={EXTERNAL_PY}, runner={RUNNER}"
        )
    with tempfile.TemporaryDirectory() as td:
        input_path  = Path(td) / "model2_input.json"
        output_path = Path(td) / "model2_output.json"
        input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [str(EXTERNAL_PY), str(RUNNER), str(input_path), str(output_path)],
            capture_output=True,
            text=False,
            timeout=180,
            env=env,
        )
        stdout = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
        stderr = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.returncode != 0:
            raise RuntimeError((stderr or stdout or "external_python_failed").strip())
        if not output_path.exists():
            raise RuntimeError("外部模型推理未生成输出文件")
        return json.loads(output_path.read_text(encoding="utf-8"))


def get_default_form() -> dict[str, Any]:
    d = dict(DEFAULT_FORM)
    d["region_options"]   = REGIONS
    d["industry_options"] = INDUSTRIES
    d["size_options"]     = COMPANY_SIZES
    d["budget_options"]   = BUDGET_TIERS
    return d


def get_overview() -> dict[str, Any]:
    m   = _metrics()
    rdy = _external_ready()
    t1  = m.get("task1_is_optimal", {})
    t2  = m.get("task2_target_achieved", {})
    t3  = m.get("task3_carbon_reduction", {})
    t4  = m.get("task4_roi_tier", {})
    t5  = m.get("task5_carbon_tier", {})
    t6  = m.get("task6_first_phase", {})
    return {
        "model_name":    "model2_green_transition",
        "model_version": "model2-v1",
        "model_status":  "ready" if rdy else "degraded",
        "model_error":   None if rdy else "external_runner_unavailable",
        "external_python_ready": rdy,
        "external_python": str(EXTERNAL_PY),
        "summary_text":  "模型2基于企业画像与预算约束，多任务预测绿色转型路径最优性、碳减率与ROI等级，并推荐第一阶段落地动作。",
        "tasks": {
            "task1_pairwise_accuracy":    round(float(t1.get("pairwise_accuracy", 0.0)), 4),
            "task1_auc":                  round(float(t1.get("auc", 0.0)), 4),
            "task2_accuracy":             round(float(t2.get("accuracy", 0.0)), 4),
            "task2_f1":                   round(float(t2.get("f1", 0.0)), 4),
            "task3_mae":                  round(float(t3.get("mae", 0.0)), 2),
            "task3_r2":                   round(float(t3.get("r2", 0.0)), 4),
            "task3_within5pct":           round(float(t3.get("within_5pct_accuracy", 0.0)), 4),
            "task4_accuracy":             round(float(t4.get("accuracy", 0.0)), 4),
            "task5_accuracy":             round(float(t5.get("accuracy", 0.0)), 4),
            "task6_f1_micro":             round(float(t6.get("f1_micro", 0.0)), 4),
        },
    }


def recommend(payload: dict[str, Any]) -> dict[str, Any]:
    return _run_external(payload)
