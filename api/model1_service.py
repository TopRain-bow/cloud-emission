from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import json
import os
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data_raw" / "processed"
MODELS = PROCESSED / "models"
METRICS_FILE = MODELS / "model1_recommender_metrics.json"
SCHEDULE_FILE = MODELS / "model1_recommender_schedule_hours.csv"
REGION_OPTIONS_FILE = PROCESSED / "dim_instance_specs.csv"
RUNNER = Path(__file__).resolve().with_name("model1_infer_runner.py")
EXTERNAL_PY = Path(os.getenv("MODEL1_EXTERNAL_PYTHON", r"C:\Users\Dell\Desktop\大学\2025-8.8实训\nba_analysis\.venv\Scripts\python.exe"))

DEFAULT_FORM = {
    "cpu_usage": 65.0,
    "memory_usage": 60.0,
    "network_traffic": 30.0,
    "execution_time": 4.0,
    "power_consumption": 1.5,
    "task_priority": "medium",
    "top_k": 5,
    "preferred_region": "",
    "allow_schedule_shift": True,
    "optimize_target": "balanced",
}
DEFAULT_SCHEDULE = {
    "best_hours": [0, 1, 2, 3, 4, 23],
    "best_hours_local": [0, 1, 2, 3, 4, 23],
    "best_hours_utc": [0, 1, 2, 3, 4, 23],
    "timezone": "UTC",
    "strategy": "shift_to_low_carbon_price_hours",
    "strategy_label": "建议迁移到低碳低价时段执行",
}


def get_default_form() -> dict[str, Any]:
    d = dict(DEFAULT_FORM)
    d["region_options"] = get_region_options()
    return d


def get_region_options() -> list[str]:
    try:
        # 与实际推理候选池保持一致，只返回当前确实可推荐的区域
        payload = {"cpu_usage": 65.0, "memory_usage": 60.0, "network_traffic": 30.0, "execution_time": 4.0, "power_consumption": 1.5, "task_priority": "medium"}
        out = _run_external({**DEFAULT_FORM, **payload, "top_k": 5, "preferred_region": "", "allow_schedule_shift": True, "optimize_target": "balanced", "list_region_options_only": True})
        regions = out.get("region_options") or []
        if regions:
            return sorted({str(x).strip() for x in regions if str(x).strip()})
    except Exception:
        pass

    if REGION_OPTIONS_FILE.exists():
        import pandas as pd

        df = pd.read_csv(REGION_OPTIONS_FILE, low_memory=False)
        if "cloud" in df.columns:
            df = df[df["cloud"].astype(str).str.lower().eq("aws")]
        if "region" in df.columns:
            vals = sorted({str(x).strip() for x in df["region"].dropna().tolist() if str(x).strip()})
            return vals
    return []


@lru_cache(maxsize=1)
def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@lru_cache(maxsize=1)
def _metrics() -> dict[str, Any]:
    return _read_json(METRICS_FILE)


@lru_cache(maxsize=1)
def _schedule() -> dict[str, Any]:
    if SCHEDULE_FILE.exists():
        import pandas as pd

        df = pd.read_csv(SCHEDULE_FILE, low_memory=False)
        if not df.empty:
            # 新版：区域时区时段表
            if "recommended_schedule_hours_utc" in df.columns:
                row = df.iloc[0]
                def _parse(v: Any) -> list[int]:
                    vals = [x.strip() for x in str(v or "").split(",") if x.strip()]
                    out: list[int] = []
                    for x in vals:
                        n = pd.to_numeric(x, errors="coerce")
                        if pd.notna(n):
                            out.append(int(n))
                    return sorted(set(out))

                utc_h = _parse(row.get("recommended_schedule_hours_utc")) or [0, 1, 2, 3, 4, 23]
                local_h = _parse(row.get("recommended_schedule_hours_local")) or utc_h
                tz = str(row.get("schedule_timezone") or row.get("timezone") or "UTC")
                return {
                    **DEFAULT_SCHEDULE,
                    "best_hours": utc_h,
                    "best_hours_utc": utc_h,
                    "best_hours_local": local_h,
                    "timezone": tz,
                }

            # 旧版：全局 hour + schedule_penalty
            if "schedule_penalty" in df.columns:
                df["hour"] = pd.to_numeric(df.get("hour"), errors="coerce")
                df["schedule_penalty"] = pd.to_numeric(df.get("schedule_penalty"), errors="coerce")
                best = df.dropna(subset=["hour", "schedule_penalty"]).sort_values("schedule_penalty").head(6)
                if not best.empty:
                    h = sorted(best["hour"].astype(int).tolist())
                    return {**DEFAULT_SCHEDULE, "best_hours": h, "best_hours_local": h, "best_hours_utc": h}
    return dict(DEFAULT_SCHEDULE)


def _external_ready() -> bool:
    return EXTERNAL_PY.exists() and RUNNER.exists()


def _run_external(payload: dict[str, Any]) -> dict[str, Any]:
    if not _external_ready():
        raise RuntimeError(f"模型解释器或推理脚本不存在: python={EXTERNAL_PY}, runner={RUNNER}")
    with tempfile.TemporaryDirectory() as td:
        input_path = Path(td) / "model1_input.json"
        output_path = Path(td) / "model1_output.json"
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


def get_overview() -> dict[str, Any]:
    metrics = _metrics()
    schedule = _schedule()
    ready = _external_ready()
    return {
        "model_name": metrics.get("model_name", "model1_recommender"),
        "model_status": "ready" if ready else "degraded",
        "model_version": "model1-v1",
        "r2": round(float(metrics.get("r2", 0.0)), 6),
        "spearman": round(float(metrics.get("spearman", 0.0)), 6),
        "hitrate_at_5": round(float(metrics.get("hitrate_at_5", 0.0)), 6),
        "avg_price_reduction_pct": round(float(metrics.get("avg_price_reduction_vs_candidates", 0.0)) * 100, 2),
        "avg_emission_reduction_pct": round(float(metrics.get("avg_emission_reduction_vs_candidates", 0.0)) * 100, 2),
        "best_schedule_hours": schedule["best_hours"],
        "schedule_strategy_label": schedule["strategy_label"],
        "summary_text": "模型1基于工作负载、实例规格、价格与碳强度进行实时推荐。",
        "model_error": None if ready else "external_runner_unavailable",
        "external_python": str(EXTERNAL_PY),
        "external_python_ready": ready,
    }


def recommend(payload: dict[str, Any]) -> dict[str, Any]:
    return _run_external(payload)
