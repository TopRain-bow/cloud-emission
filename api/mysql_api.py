"""
Carbon Cloud System V8 — API 主文件 (mysql_api.py)
====================================================
框架: FastAPI  |  数据库: MySQL (carbon_db)  |  端口: 8000

模块索引:
  MODULE 1   导入 & 依赖
  MODULE 2   配置中心 (数据库 / 路径 / 应用初始化)
  MODULE 3   Pydantic 请求/响应模型
  MODULE 4   工具函数 & 数据库辅助
  MODULE 5   页面路由 (所有 HTML 静态页面)
  MODULE 6   认证 API              POST /api/login  /api/register  /api/upload/avatar
  MODULE 7   旧版 Dashboard API    GET  /api/summary  /api/trend  /api/ranking  /api/map ...
  MODULE 8   碳排放趋势预测 API     GET  /api/prediction
  MODULE 9   关键因素分析 API       GET  /api/analysis/factors/*
  MODULE 10  高级数据分析 API       GET  /api/analysis/heatmap  svc_ranking  clusters ...
  MODULE 11  深度分析 API           GET  /api/depth/*
  MODULE 12  演变分析 API           GET  /api/evolution/*
  MODULE 13  数据文件 API           GET  /api/ods/*  /api/csv/*
  MODULE 14  数据挖掘扩展 API       GET  /api/analysis/anomalies/filter  region-migration ...
  MODULE 15  数据 CRUD API          GET/POST/PUT/DELETE  /api/data/*
  MODULE 16  用户管理 API           GET/POST/PUT/DELETE  /api/users/*  /api/profile/*
  MODULE 17  首页内容 API           GET/POST/PUT/DELETE  /api/home/*
  MODULE 18  机器学习模型 API       GET/POST  /api/model1/*  /api/model2/*  /api/model3/*
"""

# ==============================================================================
# MODULE 1: 导入 & 依赖
# ==============================================================================
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy import create_engine, text
from pydantic import BaseModel
from model1_service import get_default_form as model1_get_default_form, get_overview as model1_get_overview, recommend as model1_recommend
from model2_service import get_default_form as model2_get_default_form, get_overview as model2_get_overview, recommend as model2_recommend
from model3_service import (
    get_default_form as model3_get_default_form,
    get_default_lstm_form as model3_get_default_lstm_form,
    get_overview as model3_get_overview,
    recommend as model3_recommend,
    predict_lstm as model3_predict_lstm,
)
from passlib.context import CryptContext
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import os
import shutil
import uuid
import random
from datetime import datetime, timedelta
import math

# MODULE 1 (续): 机器学习库加载 — 可选依赖，缺失时降级为统计方法
print("🔄 Loading ML libraries...")
try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.ensemble import IsolationForest

    HAS_SKLEARN = True
    print("✅ Scikit-learn loaded successfully.")
except ImportError:
    HAS_SKLEARN = False
    print("⚠️ Warning: scikit-learn not installed. Advanced mining features will be limited.")

# ==============================================================================
# MODULE 2: 配置中心 (数据库 / 路径 / 应用初始化)
# ==============================================================================
VM_IP = '192.168.19.100'
DB_USER = 'root'
DB_PASS = '123456'
DB_PORT = '3306'
DB_NAME = 'carbon_db'

# 📂 CSV 文件根目录
CSV_ROOT_PATH = "/app/jobs/biyework/realtime_project/"
if not os.path.exists(CSV_ROOT_PATH):
    CSV_ROOT_PATH = r"D:\bigdata\2025.8.7实训\carbon_system\Carbon_Project\Carbon_Cloud_System\data_raw"

# 数据库连接
DATABASE_URL = f"mysql+pymysql://{DB_USER}:{DB_PASS}@{VM_IP}:{DB_PORT}/{DB_NAME}?charset=utf8mb4&use_unicode=1"
try:
    from sqlalchemy import event as _sa_event
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        connect_args={"charset": "utf8mb4"},
    )
    @_sa_event.listens_for(engine, "connect")
    def _set_utf8(dbapi_conn, rec):
        cur = dbapi_conn.cursor()
        cur.execute("SET NAMES utf8mb4 COLLATE utf8mb4_unicode_ci")
        cur.close()
except Exception as e:
    print(f"⚠️ Database Connection Warning: {e}")

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")

app = FastAPI(title="Carbon Cloud System V8 (Ultimate Edition)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 📂 静态文件与目录配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
AVATAR_DIR = os.path.join(STATIC_DIR, "avatars")
for d in [STATIC_DIR, AVATAR_DIR]:
    if not os.path.exists(d): os.makedirs(d)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ==============================================================================
# MODULE 3: Pydantic 请求/响应模型
# ==============================================================================
class UserLogin(BaseModel):
    username: str
    password: str


class UserRegister(BaseModel):
    username: str
    password: str
    full_name: str = "新用户"


class Model1RecommendRequest(BaseModel):
    cpu_usage: float
    memory_usage: float
    network_traffic: float
    execution_time: float
    power_consumption: float = 1.5
    task_priority: str = "medium"
    top_k: int = 5
    preferred_region: Optional[str] = None
    allow_schedule_shift: bool = True
    optimize_target: str = "balanced"


class Model2RecommendRequest(BaseModel):
    enterprise_id: str = "demo-enterprise"
    industry: str = "manufacturing"          # retail/finance/healthcare/manufacturing/logistics/education/media/government
    company_size: str = "medium"             # small/medium/large
    budget_tier: str = "moderate"            # tight/moderate/comfortable/generous
    time_horizon_months: int = 24
    total_budget_usd: float = 1_000_000.0
    initial_carbon_tco2: float = 1000.0      # 初始碳排放量 (tCO2e/year)
    initial_renewable_pct: float = 15.0      # 当前绿电占比 (%)
    primary_region: str = "us-east1"         # 主要云服务区域
    # 可选：用户预设动作标记（用于路径最优性评估）
    used_containerization: int = 0
    used_serverless_refactor: int = 0
    used_renewable_ppa: int = 0
    used_decommission_legacy: int = 0
    used_region_shift_low_carbon: int = 0
    used_rightsizing: int = 0
    used_schedule_offpeak: int = 0
    used_storage_tiering: int = 0
    used_establish_monitoring: int = 0


class Model3RecommendRequest(BaseModel):
    task_type: str = "compute"               # compute / gpu / io / network
    task_priority: str = "medium"            # low / medium / high
    region: str = "us-central1"
    hour_of_day: int = 10
    cpu_usage: float = 60.0
    memory_usage: float = 40.0
    duration_min: float = 120.0
    deadline_hours: float = 24.0
    can_defer: int = 1
    current_carbon_g_kwh: float = 400.0
    current_price_usd_kwh: float = 0.08


class Model3LstmRequest(BaseModel):
    region: str = "us-central1"
    hours_ago: int = 24


# ==============================================================================
# MODULE 4: 工具函数 & 数据库辅助
# ==============================================================================
def query_db(sql):
    """
    执行原始 SQL 字符串查询，返回字典列表。
    - NaN / NULL 值统一转换为 Python None，确保 JSON 可序列化。
    - 查询失败时打印错误并返回空列表，不向上层抛出异常。
    """
    try:
        df = pd.read_sql(sql, engine)
        df = df.where(pd.notnull(df), None)
        return df.to_dict(orient='records')
    except Exception as e:
        print(f"❌ DB Query Error: {e}")
        return []


def query_db_params(sql, params):
    """
    执行带命名参数的 SQL 查询（防止 SQL 注入），返回字典列表。
    sql 中使用 :param_name 占位符，params 为对应的字典。
    """
    try:
        df = pd.read_sql(text(sql), engine, params=params)
        df = df.where(pd.notnull(df), None)
        return df.to_dict(orient='records')
    except Exception as e:
        print(f"❌ DB Query Error: {e}")
        return []


def get_current_user_role(username: str):
    """
    从 sys_user 表查询用户角色。
    - 角色只有 'admin' 和 'user' 两种；未知角色一律视为 'user'。
    - 用户不存在时同样返回 'user'，保证降级安全。
    """
    sql = f"SELECT role FROM sys_user WHERE username = '{username}'"
    res = query_db(sql)
    role = res[0]['role'] if res else 'user'
    return role if role == 'admin' else 'user'


def check_permission(username: str, required_role: str):
    """
    基于角色层级判断当前用户是否拥有所需权限。
    角色层级: admin(2) > user(1)。
    返回 True 表示当前用户权限 >= 所需权限。
    """
    user_role = get_current_user_role(username)
    role_hierarchy = {'admin': 2, 'user': 1}
    return role_hierarchy.get(user_role, 0) >= role_hierarchy.get(required_role, 0)


def _load_emission_frame(limit: int | None = None):
    """
    从 dwd_carbon_emissions 表加载碳排放数据，返回清洗后的 DataFrame。

    处理逻辑：
    1. 按日期倒序加载（可选 limit 限制行数以加快响应）。
    2. 数值列强制转 float，缺失值填 0；字符串列缺失值填 'unknown'。
    3. 删除 usage_date 为 NaT 的异常行。
    4. 追加派生列：
       - month            : 'YYYY-MM' 格式月份字符串，用于月度聚合
       - carbon_intensity : carbon_emissions_kg / usage_amount，即单位使用量碳排放强度
    """
    sql = """
        SELECT usage_date, project_id, service, region, usage_amount, carbon_emissions_kg
        FROM dwd_carbon_emissions
        ORDER BY usage_date DESC, id DESC
    """
    if limit is not None and limit > 0:
        sql += f"\n        LIMIT {limit}"
    try:
        df = pd.read_sql(sql, engine)
    except Exception as e:
        print(f"❌ Load emission frame error: {e}")
        return pd.DataFrame()

    if df.empty:
        return df

    for col in ['usage_amount', 'carbon_emissions_kg']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    for col in ['service', 'region', 'project_id']:
        df[col] = df[col].fillna('unknown').astype(str)

    df['usage_date'] = pd.to_datetime(df['usage_date'], errors='coerce')
    df = df.dropna(subset=['usage_date']).copy()
    if df.empty:
        return df

    # 派生月份列，供月度聚合使用
    df['month'] = df['usage_date'].dt.strftime('%Y-%m')
    # 单位使用量碳排放强度：usage_amount=0 时置 0 避免除零
    df['carbon_intensity'] = np.where(df['usage_amount'] > 0,
                                      df['carbon_emissions_kg'] / df['usage_amount'], 0)
    return df


def _safe_round(value, digits: int = 4):
    """
    安全取整辅助函数。
    对 NaN、Inf 或无法转为 float 的值统一返回 0，
    确保所有 API 响应字段都是 JSON 合法数值。
    """
    try:
        if pd.isna(value) or np.isinf(value):
            return 0
        return round(float(value), digits)
    except Exception:
        return 0


def _factor_dimension_meta():
    """
    返回六大碳排放影响因素的元数据字典。
    每个 key 对应一个分析维度，包含：
      - label    : 中文因素名称
      - dimension: 所属分析维度（规模/结构/能效/空间/责任/时间）
      - color    : 前端图表配色（与 view_analysis_depth.html 保持一致）
    """
    return {
        'usage_amount': {'label': '资源使用量', 'dimension': '规模维度', 'color': '#f97316'},
        'service_type': {'label': '服务类型', 'dimension': '结构维度', 'color': '#8b5cf6'},
        'service_intensity': {'label': '单位服务碳强度', 'dimension': '能效维度', 'color': '#0ea5e9'},
        'region': {'label': '区域部署', 'dimension': '空间维度', 'color': '#10b981'},
        'project_id': {'label': '项目主体', 'dimension': '责任维度', 'color': '#ec4899'},
        'time_month': {'label': '时间波动', 'dimension': '时间维度', 'color': '#64748b'},
    }


def _build_factor_ranking(df: pd.DataFrame):
    """
    基于统计方法计算六大因素对碳排放的贡献得分，并按贡献率降序排列。

    评分逻辑：
    - usage_amount   : 使用量与碳排放的 Pearson 相关系数的绝对值（相关性强度）
    - service_type   : 按服务分组的碳排放均值标准差 / 全局标准差（组间差异度）
    - service_intensity: 按服务分组的碳强度均值标准差 / 全局碳强度标准差（能效差异）
    - region         : 按区域分组的碳排放均值标准差 / 全局标准差
    - project_id     : 按项目分组的碳排放均值标准差 / 全局标准差
    - time_month     : 按月分组的碳排放均值标准差 / 全局标准差

    group_effect() 内还乘以 coverage 系数（分组数/√样本数的归一化），
    避免分组极少时得分虚高。
    """
    meta = _factor_dimension_meta()
    if df.empty:
        return []

    emission_std = float(df['carbon_emissions_kg'].std()) or 1.0
    usage_corr = abs(float(df['usage_amount'].corr(df['carbon_emissions_kg']))) if len(df) > 1 else 0.0

    def group_effect(group_col, value_col='carbon_emissions_kg'):
        """计算某分组列对 value_col 的组间效应得分（标准化后乘以覆盖度）。"""
        grouped = df.groupby(group_col)[value_col].mean()
        if grouped.empty:
            return 0.0
        score = grouped.std() / emission_std if value_col == 'carbon_emissions_kg' else grouped.std()
        # coverage: 分组数越多、代表性越强，但最大为 1.0
        coverage = min(1.0, grouped.shape[0] / max(3.0, len(df) ** 0.5))
        return max(0.0, float(score) * float(coverage))

    intensity_std = float(df['carbon_intensity'].std()) or 1.0
    service_intensity_score = 0.0
    svc_intensity = df.groupby('service')['carbon_intensity'].mean()
    if not svc_intensity.empty:
        service_intensity_score = max(0.0, float(svc_intensity.std()) / intensity_std)

    raw_scores = {
        'usage_amount': usage_corr,
        'service_type': group_effect('service'),
        'service_intensity': service_intensity_score,
        'region': group_effect('region'),
        'project_id': group_effect('project_id'),
        'time_month': group_effect('month'),
    }
    total = sum(raw_scores.values()) or 1.0
    ranking = []
    for key, score in sorted(raw_scores.items(), key=lambda x: x[1], reverse=True):
        item = meta[key]
        ranking.append({
            'factor_key': key,
            'factor_name': item['label'],
            'dimension': item['dimension'],
            'score': _safe_round(score, 4),
            'contribution_pct': _safe_round(score / total * 100, 2),
            'color': item['color']
        })
    return ranking


def _top_label_value(series: pd.Series):
    """
    从 pandas Series 中取最大值对应的标签和值。
    series 的 index 为分组标签（服务名/区域名等），value 为聚合数值。
    返回: (标签字符串, 四舍五入后的数值)
    """
    if series.empty:
        return '-', 0
    idx = series.idxmax()
    return str(idx), _safe_round(series.loc[idx], 2)


# ==============================================================================
# MODULE 5: 页面路由 (HTML 静态页面)
# 所有返回 FileResponse 的 GET 路由集中在此处
# ==============================================================================
@app.get("/profile")
async def profile_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_profile.html'))

@app.get("/dashboard/overview")
async def dashboard_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_dashboard.html'))
    

@app.get("/")
def read_root():
    home_page = os.path.join(STATIC_DIR, 'view_home.html')
    return FileResponse(home_page) if os.path.exists(home_page) else {"error": "view_home.html missing"}

@app.get("/login")
def read_login():
    login_page = os.path.join(STATIC_DIR, 'login.html')
    return FileResponse(login_page) if os.path.exists(login_page) else {"error": "login.html missing"}



@app.get("/admin")
def read_admin():
    return FileResponse(os.path.join(STATIC_DIR, 'system.html'))

@app.get("/papers")
def read_papers_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_papers.html'))

@app.get("/scenarios")
def read_scenarios_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_scenarios.html'))

@app.get("/overview")
def read_overview_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_overview.html'))

@app.get("/features")
def read_features_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_features.html'))

@app.get("/visual")
def read_visual_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_visual.html'))

@app.get("/announce")
def read_announce_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_announce.html'))

@app.get("/model1")
def read_model1_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_model1.html'))

@app.get("/model2")
def read_model2_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_model2.html'))

@app.get("/model3")
def read_model3_page():
    return FileResponse(os.path.join(STATIC_DIR, 'view_model3.html'))

@app.get("/system")
def read_system():
    # 兼容老版总控台
    return FileResponse(os.path.join(STATIC_DIR, 'system.html'))

@app.get("/analysis/depth")
def read_analysis_depth():
    return FileResponse(os.path.join(STATIC_DIR, 'view_analysis_depth.html'))

@app.get("/analysis/evolution")
def read_analysis_evolution():
    return FileResponse(os.path.join(STATIC_DIR, 'view_analysis_evolution.html'))

@app.get("/home")
def read_home():
    return FileResponse(os.path.join(STATIC_DIR, "view_home.html"))

@app.get("/paper/{paper_id}")
def read_paper(paper_id: int):
    return FileResponse(os.path.join(STATIC_DIR, 'view_paper.html'))

# 独立页面：DWD 明细表管理
@app.get("/data/manage")
def read_data_manage():
    return FileResponse(os.path.join(STATIC_DIR, "data_manage.html"))


# ==============================================================================
# MODULE 9: 关键因素分析 API
# 路由: /api/analysis/factors/ranking | summary | mechanism | linkage
# ==============================================================================
@app.get("/api/analysis/factors/ranking")
def get_factor_ranking(limit: int | None = None):
    """
    六大因素贡献排名。
    - limit: 可选，限制加载的数据行数（用于快速预览）。
    - 返回按贡献率降序排列的因素列表 + 样本总量。
    """
    df = _load_emission_frame(limit)
    ranking = _build_factor_ranking(df)
    return {"items": ranking, "total": len(df)}


@app.get("/api/analysis/factors/summary")
def get_factor_summary(limit: int | None = None):
    """
    因素分析文字摘要。
    - 从 Top3 因素名、最高排放服务/区域/项目中自动生成一段中文结论句。
    - 前端直接将 main_reason 展示为分析结论。
    """
    df = _load_emission_frame(limit)
    ranking = _build_factor_ranking(df)
    if df.empty:
        return {
            "top_factors": [],
            "main_reason": "暂无数据，无法生成关键因素结论。",
            "sample_size": 0,
            "highest_service": "-",
            "highest_region": "-",
            "highest_project": "-"
        }

    svc_name, _ = _top_label_value(df.groupby('service')['carbon_emissions_kg'].sum())
    region_name, _ = _top_label_value(df.groupby('region')['carbon_emissions_kg'].sum())
    project_name, _ = _top_label_value(df.groupby('project_id')['carbon_emissions_kg'].sum())
    top_factors = ranking[:3]
    factor_names = '、'.join([x['factor_name'] for x in top_factors]) if top_factors else '资源使用量'
    main_reason = f"当前碳排放主要受{factor_names}共同驱动，高排放集中在{svc_name}服务、{region_name}区域以及{project_name}项目。"
    return {
        "top_factors": top_factors,
        "main_reason": main_reason,
        "sample_size": len(df),
        "highest_service": svc_name,
        "highest_region": region_name,
        "highest_project": project_name
    }


@app.get("/api/analysis/factors/mechanism")
def get_factor_mechanism(limit: int | None = None):
    """
    六大因素作用机制详情表。
    - 每个因素返回: factor_key / factor_name / dimension / how(作用机制说明) /
      metric(衡量指标) / impact(影响效果) / score(贡献率%) / color
    - score 来自 _build_factor_ranking() 的实时计算结果。
    """
    df = _load_emission_frame(limit)
    ranking = _build_factor_ranking(df)
    rank_map = {item['factor_key']: item for item in ranking}
    rows = [
        {
            "factor_key": "usage_amount",
            "factor_name": "资源使用量",
            "dimension": "规模维度",
            "how": "使用量越高，资源调用规模越大，总能耗和碳排放通常同步上升。",
            "metric": "单位使用量平均排放",
            "impact": "直接驱动总排放变化",
            "score": rank_map.get('usage_amount', {}).get('contribution_pct', 0),
            "color": "#f97316"
        },
        {
            "factor_key": "service_type",
            "factor_name": "服务类型",
            "dimension": "结构维度",
            "how": "不同云服务的计算密集度和处理方式不同，导致同等使用量下产生的碳排放不同。",
            "metric": "各服务平均排放与总排放",
            "impact": "决定高耗能服务占比",
            "score": rank_map.get('service_type', {}).get('contribution_pct', 0),
            "color": "#8b5cf6"
        },
        {
            "factor_key": "service_intensity",
            "factor_name": "单位服务碳强度",
            "dimension": "能效维度",
            "how": "单位业务量对应的排放强度越高，说明服务能效越低，同样负载下排放更高。",
            "metric": "碳强度(kg/单位使用量)",
            "impact": "反映服务能效差异",
            "score": rank_map.get('service_intensity', {}).get('contribution_pct', 0),
            "color": "#0ea5e9"
        },
        {
            "factor_key": "region",
            "factor_name": "区域部署",
            "dimension": "空间维度",
            "how": "不同部署区域承载的服务规模和业务结构不同，会导致区域间碳排放表现存在明显差异。",
            "metric": "区域平均排放与总排放",
            "impact": "形成空间差异分布",
            "score": rank_map.get('region', {}).get('contribution_pct', 0),
            "color": "#10b981"
        },
        {
            "factor_key": "project_id",
            "factor_name": "项目主体",
            "dimension": "责任维度",
            "how": "不同项目的业务负载和资源需求不同，因此会形成不同的排放责任主体。",
            "metric": "项目总排放与平均排放",
            "impact": "定位高排放责任来源",
            "score": rank_map.get('project_id', {}).get('contribution_pct', 0),
            "color": "#ec4899"
        },
        {
            "factor_key": "time_month",
            "factor_name": "时间波动",
            "dimension": "时间维度",
            "how": "业务高峰期和月度任务变化会引起阶段性排放波动，表现为时间上的起伏。",
            "metric": "月度总排放趋势",
            "impact": "体现排放波动规律",
            "score": rank_map.get('time_month', {}).get('contribution_pct', 0),
            "color": "#64748b"
        }
    ]
    return {"items": rows, "sample_size": len(df)}


@app.get("/api/analysis/factors/linkage")
def get_factor_linkage(limit: int | None = None):
    """
    因素关联数据（用于散点图、明细条形图、月度趋势等多图联动）。
    返回字段:
      - scatter        : 月×服务聚合散点 [usage, emission, 记录数, 服务名, 月份]（最近 80 条）
      - service_breakdown: Top8 服务的排放量 / 碳强度 / 使用量
      - region_breakdown : Top8 区域的排放量 / 碳强度
      - project_breakdown: Top8 项目的排放量 / 使用量
      - monthly_trend    : 最近 12 个月总排放量趋势
    """
    df = _load_emission_frame(limit)
    if df.empty:
        return {
            "scatter": [],
            "service_breakdown": [],
            "region_breakdown": [],
            "project_breakdown": [],
            "monthly_trend": []
        }

    scatter_df = df.groupby(['month', 'service'], as_index=False).agg({
        'usage_amount': 'mean',
        'carbon_emissions_kg': 'mean',
        'project_id': 'count'
    }).rename(columns={'project_id': 'records'})
    scatter = scatter_df.tail(80).apply(lambda r: [
        _safe_round(r['usage_amount'], 2),
        _safe_round(r['carbon_emissions_kg'], 2),
        int(r['records']),
        str(r['service']),
        str(r['month'])
    ], axis=1).tolist()

    svc_df = df.groupby('service', as_index=False).agg({
        'carbon_emissions_kg': 'sum',
        'carbon_intensity': 'mean',
        'usage_amount': 'sum'
    }).sort_values('carbon_emissions_kg', ascending=False).head(8)
    service_breakdown = svc_df.apply(lambda r: {
        'name': str(r['service']),
        'emission': _safe_round(r['carbon_emissions_kg'], 2),
        'intensity': _safe_round(r['carbon_intensity'], 4),
        'usage': _safe_round(r['usage_amount'], 2)
    }, axis=1).tolist()

    region_df = df.groupby('region', as_index=False).agg({
        'carbon_emissions_kg': 'sum',
        'carbon_intensity': 'mean'
    }).sort_values('carbon_emissions_kg', ascending=False).head(8)
    region_breakdown = region_df.apply(lambda r: {
        'name': str(r['region']),
        'emission': _safe_round(r['carbon_emissions_kg'], 2),
        'intensity': _safe_round(r['carbon_intensity'], 4)
    }, axis=1).tolist()

    project_df = df.groupby('project_id', as_index=False).agg({
        'carbon_emissions_kg': 'sum',
        'usage_amount': 'sum'
    }).sort_values('carbon_emissions_kg', ascending=False).head(8)
    project_breakdown = project_df.apply(lambda r: {
        'name': str(r['project_id']),
        'emission': _safe_round(r['carbon_emissions_kg'], 2),
        'usage': _safe_round(r['usage_amount'], 2)
    }, axis=1).tolist()

    month_df = df.groupby('month', as_index=False).agg({
        'carbon_emissions_kg': 'sum'
    }).sort_values('month').tail(12)
    monthly_trend = month_df.apply(lambda r: {
        'month': str(r['month']),
        'emission': _safe_round(r['carbon_emissions_kg'], 2)
    }, axis=1).tolist()

    return {
        'scatter': scatter,
        'service_breakdown': service_breakdown,
        'region_breakdown': region_breakdown,
        'project_breakdown': project_breakdown,
        'monthly_trend': monthly_trend
    }


# ==============================================================================
# MODULE 6: 认证 API
# 路由: POST /api/login | POST /api/register | POST /api/upload/avatar
# ==============================================================================
@app.post("/api/login")
def login(user: UserLogin):
    """
    用户登录接口。
    - 先按用户名查 sys_user 表；用户不存在直接 400。
    - 密码验证兼容两种存储格式：
        1. 明文（旧版兼容，直接字符串比较）
        2. pbkdf2_sha256 哈希（新版，使用 passlib 验证）
    - 验证通过后返回 username / full_name / role / avatar_url，
      前端据此判断权限和展示用户信息。
    """
    res = query_db(f"SELECT * FROM sys_user WHERE username = '{user.username}'")
    if not res: raise HTTPException(400, "用户不存在")
    db_user = res[0]
    valid = False
    # 优先尝试明文比较（兼容老数据）
    if user.password == db_user['password_hash']:
        valid = True
    else:
        # 再尝试 passlib 哈希验证
        try:
            valid = pwd_context.verify(user.password, db_user['password_hash'])
        except:
            pass
    if not valid: raise HTTPException(400, "密码错误")
    return {"msg": "登录成功", "username": db_user['username'], "full_name": db_user['full_name'],
            "role": db_user['role'], "avatar_url": db_user.get('avatar_url')}


@app.post("/api/register")
def register(user: UserRegister):
    """
    用户自助注册接口（仅允许注册普通用户 role='user'）。
    - 先查重：用户名已存在则 400。
    - 密码使用 pbkdf2_sha256 哈希后存储，不保存明文。
    - full_name 默认 '新用户'，用户注册后可在个人资料页修改。
    """
    if query_db(f"SELECT * FROM sys_user WHERE username = '{user.username}'"): raise HTTPException(400, "用户已存在")
    hashed = pwd_context.hash(user.password)
    with engine.connect() as conn:
        conn.execute(
            text("INSERT INTO sys_user (username, password_hash, full_name, role) VALUES (:u, :p, :f, 'user')"),
            {"u": user.username, "p": hashed, "f": user.full_name})
        conn.commit()
    return {"msg": "注册成功"}


@app.post("/api/upload/avatar")
async def upload_avatar(file: UploadFile = File(...), username: str = Form(...)):
    """
    上传用户头像接口。
    - 文件保存至 static/avatars/，文件名格式: {username}_{随机8位hex}.{扩展名}，避免覆盖冲突。
    - 保存成功后更新 sys_user.avatar_url 字段，返回前端可直接访问的 Web 路径。
    """
    ext = file.filename.split('.')[-1]
    filename = f"{username}_{uuid.uuid4().hex[:8]}.{ext}"
    with open(os.path.join(AVATAR_DIR, filename), "wb") as buffer: shutil.copyfileobj(file.file, buffer)
    web_path = f"/static/avatars/{filename}"
    with engine.connect() as conn:
        conn.execute(text("UPDATE sys_user SET avatar_url = :a WHERE username = :u"), {"a": web_path, "u": username})
        conn.commit()
    return {"url": web_path}


# ==============================================================================
# MODULE 7: 旧版 Dashboard API (兼容保留，勿删)
# 路由: /api/summary | /api/trend | /api/ranking | /api/distribution | /api/map | /api/scatter
# ==============================================================================
@app.get("/api/summary")
def get_summary():
    """
    仪表盘汇总 KPI：从预聚合表 ads_dashboard_summary 读取第一条记录。
    返回: total_emission(kg) / total_energy(kWh) / total_cost(USD)
    """
    data = query_db("SELECT * FROM ads_dashboard_summary LIMIT 1")
    return {"total_emission": data[0].get("total_emission_kg", 0), "total_energy": data[0].get("total_energy_kwh", 0),
            "total_cost": data[0].get("total_cost_usd", 0)} if data else {"total_emission": 0, "total_energy": 0,
                                                                          "total_cost": 0}

@app.get("/api/trend")
def get_trend():
    """
    日粒度碳排放趋势折线图数据，从 ads_daily_trend 预聚合表读取，按日期升序返回。
    返回: dates(日期列表) / values(碳排放列表) / costs(成本列表)
    """
    data = query_db("SELECT * FROM ads_daily_trend ORDER BY date_str ASC")
    return {"dates": [r['date_str'] for r in data], "values": [r['total_emission'] for r in data],
            "costs": [r['total_cost'] for r in data]}


@app.get("/api/ranking")
def get_ranking():
    """
    项目碳排放 Top 10 排名，用于仪表盘条形图。
    数据来自 ads_project_ranking 预聚合表，按总排放降序。
    """
    data = query_db("SELECT * FROM ads_project_ranking ORDER BY total_emission DESC LIMIT 10")
    return {"names": [r['owner'] for r in data], "values": [r['total_emission'] for r in data]}


@app.get("/api/distribution")
def get_distribution():
    """
    云服务类型碳排放占比分布，用于仪表盘饼图。
    数据来自 ads_service_distribution 预聚合表。
    """
    data = query_db("SELECT * FROM ads_service_distribution")
    return [{"name": r['service'], "value": r['total_emission']} for r in data]


@app.get("/api/map")
def get_map():
    """
    区域碳排放地图数据，按区域聚合后附加经纬度坐标。
    geo 字典维护了已知区域的精确坐标；未知区域按 fallback_index 分配虚拟位置，
    保证所有区域都能在 3D 地球上显示。
    """
    data = query_db("SELECT region, SUM(carbon_emissions_kg) as val FROM dwd_carbon_emissions GROUP BY region")
    # 与 3D 地球保持一致的区域坐标配置
    geo = {
        'us-central1': [-95.7129, 42.0308],
        'us-east1': [-79.9959, 33.3722],
        'europe-west1': [4.3517, 50.8503],
        'europe-north1': [24.9384, 60.1699],
        'asia-east1': [120.526, 23.593],
        'asia-northeast1': [139.6917, 35.6895],
        'asia-south1': [72.8777, 19.0760],
        'me-central1': [51.5348, 25.2854],
        'australia-southeast1': [151.2093, -33.8688],
        'southamerica-east1': [-46.6333, -23.5505],
    }
    result = []
    fallback_index = 0
    for r in data:
        region = r["region"]
        val = float(r["val"] or 0)
        if region in geo:
            lng, lat = geo[region]
        else:
            # 对于未知区域，按照索引给一个稳定但虚拟的位置，保证图上可见
            lng = -160 + (fallback_index * 30) % 320
            lat = -60 + ((fallback_index * 15) % 120)
            fallback_index += 1
        result.append({"name": region, "value": [lng, lat, val]})
    return result


@app.get("/api/scatter")
def get_scatter_old():
    """
    旧版仪表盘散点图：服务维度的成本 vs 碳排放。
    每个元素格式: [cost_usd, carbon_emissions_kg, service_name]
    """
    data = query_db(
        "SELECT service, SUM(cost_usd) as c, SUM(carbon_emissions_kg) as e FROM dwd_carbon_emissions GROUP BY service")
    return [[float(r['c']), float(r['e']), r['service']] for r in data]


# ==============================================================================
# MODULE 8: 碳排放趋势预测 API
# 路由: GET /api/prediction
# 逻辑: 取最近 30 天历史数据做线性趋势，生成未来 14 天预测 + 置信区间
# ==============================================================================
@app.get("/api/prediction")
def get_prediction():
    """
    简化版预测：
    - 先按天聚合历史碳排放
    - 使用最近 30 天做趋势估计
    - 用线性趋势 + 随机扰动，生成未来 14 天预测
    """
    try:
        sql = """
            SELECT 
                usage_date,
                SUM(carbon_emissions_kg) AS total_emission
            FROM dwd_carbon_emissions
            WHERE usage_date IS NOT NULL
            GROUP BY usage_date
            ORDER BY usage_date ASC
        """
        df = pd.read_sql(sql, engine)
        if df.empty:
            return {"dates": [], "values": [], "lowers": [], "uppers": []}

        # 确保日期为 datetime 类型并按时间排序
        df["usage_date"] = pd.to_datetime(df["usage_date"], errors="coerce")
        df = df.dropna(subset=["usage_date"]).sort_values("usage_date")

        # 只取最近 30 天作为基准
        df_recent = df.tail(30).copy()
        if df_recent.empty:
            df_recent = df.copy()

        # 计算简单线性趋势：用索引做自变量
        df_recent["idx"] = range(len(df_recent))
        x = df_recent["idx"].values
        y = df_recent["total_emission"].fillna(0).values

        # 回归系数 (最小二乘直线)
        if len(x) > 1:
            A = np.vstack([x, np.ones(len(x))]).T
            k, b = np.linalg.lstsq(A, y, rcond=None)[0]
        else:
            k, b = 0, float(y[0] if len(y) else 0)

        base_mean = float(df_recent["total_emission"].mean() or 0)
        base_std = float(df_recent["total_emission"].std() or 0)
        if base_std == 0:
            base_std = max(base_mean * 0.1, 1.0)

        # 生成未来 14 天日期
        last_date = df["usage_date"].max()
        future_dates = [last_date + timedelta(days=i) for i in range(1, 15)]

        pred_values = []
        lowers = []
        uppers = []

        start_idx = len(df_recent)
        for i, d in enumerate(future_dates):
            idx = start_idx + i
            trend_val = k * idx + b

            # 保证不为负，使用线性趋势直接作为预测值（去除随机噪声）
            val = max(0.0, trend_val)

            # 置信区间：以历史波动标准差为上下浮动范围
            low = max(0.0, val - 1.0 * base_std)
            up = max(low, val + 1.0 * base_std)

            pred_values.append(round(val, 2))
            lowers.append(round(low, 2))
            uppers.append(round(up, 2))

        date_strs = [d.strftime("%Y-%m-%d") for d in future_dates]
        return {"dates": date_strs, "values": pred_values, "lowers": lowers, "uppers": uppers}
    except Exception as e:
        print(f"Prediction API Error: {e}")
        return {"dates": [], "values": [], "lowers": [], "uppers": []}


# ==============================================================================
# MODULE 10: 高级数据分析 API (Sklearn 增强)
# 路由: /api/analysis/heatmap | svc_ranking | svc_rose | spatial_quarter
#        /api/analysis/anomalies | anomaly_zscore | clusters | evolution
#        /api/analysis/region-migration | service-replacement
# ==============================================================================

# (2) 碳强度月度变异模式 (热力图)
@app.get("/api/analysis/heatmap")
def get_heatmap_data():
    """
    月×区域碳强度热力图数据。
    - 碳强度 = carbon_emissions_kg / usage_amount（单位：kg/使用量单位）
    - heatmap_data 格式: [[月份索引, 区域索引, 碳强度值], ...]，供 ECharts heatmap 使用。
    - month_totals / region_totals 为原始碳排放量合计（非强度），用于趋势图和饼图。
    """
    try:
        sql = "SELECT usage_date, region, carbon_emissions_kg, usage_amount FROM dwd_carbon_emissions WHERE usage_date IS NOT NULL"
        df = pd.read_sql(sql, engine)
        if df.empty: return {"months": [], "regions": [], "data": []}

        # 核心修复: 强制转换日期，并删除无效日期 (NaT)
        df['usage_date'] = pd.to_datetime(df['usage_date'], errors='coerce')
        df = df.dropna(subset=['usage_date'])

        if df.empty: return {"months": [], "regions": [], "data": []}

        df['month'] = df['usage_date'].dt.strftime('%Y-%m')

        agg = df.groupby(['month', 'region']).agg({'carbon_emissions_kg': 'sum', 'usage_amount': 'sum'}).reset_index()
        months = sorted(agg['month'].unique().tolist())
        regions = sorted(agg['region'].unique().tolist())

        intensity_map = {}
        kg_map = {}
        for _, row in agg.iterrows():
            intensity = row['carbon_emissions_kg'] / row['usage_amount'] if row['usage_amount'] > 0 else 0
            intensity_map[(row['month'], row['region'])] = round(intensity, 4)
            kg_map[(row['month'], row['region'])] = round(float(row['carbon_emissions_kg']), 4)

        heatmap_data = []
        for i, m in enumerate(months):
            for j, r in enumerate(regions):
                heatmap_data.append([i, j, intensity_map.get((m, r), 0)])

        # 每月原始碳排放量合计（用于 KPI / 趋势图，不能用强度）
        month_totals = []
        for m in months:
            total_kg = sum(kg_map.get((m, r), 0) for r in regions)
            month_totals.append(round(total_kg, 2))

        # 每区域原始碳排放量合计（用于饼图）
        region_totals = []
        for r in regions:
            total_kg = sum(kg_map.get((m, r), 0) for m in months)
            region_totals.append(round(total_kg, 2))

        return {
            "months": months,
            "regions": regions,
            "data": heatmap_data,
            "month_totals": month_totals,
            "region_totals": region_totals
        }
    except Exception as e:
        print(f"Heatmap Error: {e}")
        return {"months": [], "regions": [], "data": []}


# 服务类型碳排 Top N（SQL 聚合，覆盖全量数据）
@app.get("/api/analysis/svc_ranking")
def get_svc_ranking(top: int = 10):
    """
    按服务类型聚合碳排放量，返回 Top N 服务（最大 20 条）。
    用于分析哪些云服务是主要碳排放源。
    """
    try:
        rows = query_db(
            f"SELECT service, SUM(carbon_emissions_kg) as total_kg "
            f"FROM dwd_carbon_emissions "
            f"GROUP BY service "
            f"ORDER BY total_kg DESC "
            f"LIMIT {min(top, 20)}"
        )
        return [{"service": r["service"], "total_kg": round(float(r["total_kg"]), 2)} for r in rows]
    except Exception as e:
        print(f"SvcRanking Error: {e}")
        return []


# (4) 服务类型碳排玫瑰图 — 总排放 + 碳强度 + 频率
@app.get("/api/analysis/svc_rose")
def get_svc_rose():
    """
    服务类型多维玫瑰图数据，每个服务返回:
      - total_kg : 总碳排放量
      - avg_kg   : 平均每次碳排放量
      - intensity: 碳强度（kg/使用量单位）
      - freq     : 数据记录条数（近似请求频率）
    """
    try:
        sql = """
            SELECT service,
                   SUM(carbon_emissions_kg)                              AS total_kg,
                   AVG(carbon_emissions_kg)                              AS avg_kg,
                   SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) AS intensity,
                   COUNT(*)                                              AS freq
            FROM dwd_carbon_emissions
            WHERE service IS NOT NULL
            GROUP BY service
            ORDER BY total_kg DESC
        """
        df = pd.read_sql(sql, engine)
        if df.empty:
            return []
        df = df.fillna(0)
        result = []
        for _, row in df.iterrows():
            result.append({
                "service": row["service"],
                "total_kg": round(float(row["total_kg"]), 2),
                "avg_kg": round(float(row["avg_kg"]), 4),
                "intensity": round(float(row["intensity"]), 6),
                "freq": int(row["freq"])
            })
        return result
    except Exception as e:
        print(f"SvcRose Error: {e}")
        return []


# (1) 碳排放时空分布格局 — 季度×区域×服务 聚合
@app.get("/api/analysis/spatial_quarter")
def get_spatial_quarter():
    """
    季度×区域×服务 三维碳排热力图数据。
    - quarters: 按 'YYYY-Q{1-4}' 格式列举所有有数据的季度。
    - heatmap : 聚合后的 [季度索引, 区域索引, 碳排放量]，供前端 heatmap 使用。
    - by_service: 按服务拆分的同格式数据，支持前端按服务筛选展示。
    """
    try:
        rows = query_db(
            "SELECT QUARTER(usage_date) as q, YEAR(usage_date) as y, "
            "  region, service, SUM(carbon_emissions_kg) as total_kg "
            "FROM dwd_carbon_emissions "
            "GROUP BY y, q, region, service "
            "ORDER BY y, q, region"
        )
        if not rows:
            return {"quarters": [], "regions": [], "services": [], "heatmap": [], "by_service": {}}

        quarters_set, regions_set, services_set = [], [], []
        seen_q, seen_r, seen_s = set(), set(), set()
        for r in rows:
            qk = f"{r['y']}-Q{r['q']}"
            if qk not in seen_q:
                seen_q.add(qk); quarters_set.append(qk)
            if r['region'] not in seen_r:
                seen_r.add(r['region']); regions_set.append(r['region'])
            if r['service'] not in seen_s:
                seen_s.add(r['service']); services_set.append(r['service'])

        qi = {v: i for i, v in enumerate(quarters_set)}
        ri = {v: i for i, v in enumerate(regions_set)}
        si = {v: i for i, v in enumerate(services_set)}

        # aggregate heatmap [q_idx, r_idx, value]
        heat = {}
        by_svc = {s: {} for s in services_set}
        for r in rows:
            qk = f"{r['y']}-Q{r['q']}"
            key = (qi[qk], ri[r['region']])
            heat[key] = heat.get(key, 0) + float(r['total_kg'])
            skey = (qi[qk], ri[r['region']])
            by_svc[r['service']][skey] = by_svc[r['service']].get(skey, 0) + float(r['total_kg'])

        heatmap = [[k[0], k[1], round(v, 2)] for k, v in heat.items()]
        by_service = {
            s: [[k[0], k[1], round(v, 2)] for k, v in d.items()]
            for s, d in by_svc.items()
        }
        return {
            "quarters": quarters_set,
            "regions": regions_set,
            "services": services_set,
            "heatmap": heatmap,
            "by_service": by_service
        }
    except Exception as e:
        print(f"SpatialQuarter Error: {e}")
        return {"quarters": [], "regions": [], "services": [], "heatmap": [], "by_service": {}}


# (11) 碳排异常检测 (Isolation Forest — 多特征 + 真实异常分)
@app.get("/api/analysis/anomalies")
def get_anomalies():
    """
    碳排放异常检测（无过滤参数版，处理全量数据）。
    检测策略（二路自适应）:
      - 数据量 > 50 且安装了 scikit-learn: 使用 IsolationForest（污染率 3%），
        异常分 = (max_score - decision_score) / range * 100
      - 否则降级为 Z-score 法：碳强度 Z-score > 2.5 视为异常
    返回按异常分降序排列的记录列表。
    """
    try:
        df = pd.read_sql(
            "SELECT id, usage_date, project_id, service, region, "
            "carbon_emissions_kg, usage_amount FROM dwd_carbon_emissions "
            "ORDER BY usage_date DESC",
            engine)
        if df.empty: return []

        df['carbon_emissions_kg'] = df['carbon_emissions_kg'].fillna(0)
        df['usage_amount'] = df['usage_amount'].fillna(1)
        df['carbon_intensity'] = df['carbon_emissions_kg'] / df['usage_amount'].replace(0, 1)

        if HAS_SKLEARN and len(df) > 50:
            scaler = MinMaxScaler()
            X = scaler.fit_transform(df[['carbon_emissions_kg', 'carbon_intensity']].values)
            model = IsolationForest(contamination=0.03, n_estimators=200, random_state=42)
            df['anomaly'] = model.fit_predict(X)
            raw_scores = model.decision_function(X)
            min_s, max_s = raw_scores.min(), raw_scores.max()
            span = max_s - min_s if max_s != min_s else 1
            df['score'] = ((max_s - raw_scores) / span * 100).round(1)
            anomalies = df[df['anomaly'] == -1].copy()
        else:
            mean = df['carbon_intensity'].mean()
            std = df['carbon_intensity'].std() or 1
            df['z'] = (df['carbon_intensity'] - mean) / std
            anomalies = df[df['z'] > 2.5].copy()
            anomalies['score'] = (anomalies['z'] * 10).round(1)

        anomalies['usage_date'] = anomalies['usage_date'].astype(str)
        anomalies = anomalies.sort_values('score', ascending=False)
        return anomalies[['id','usage_date','project_id','service','region',
                           'carbon_emissions_kg','score']].to_dict(orient='records')
    except Exception as e:
        print(f"Anomaly Error: {e}")
        return []


# (11-ext) 碳排异常指数地图 — 按区域 Z-score 着色
@app.get("/api/analysis/anomaly_zscore")
def get_anomaly_zscore():
    """
    区域级碳排放异常指数地图。
    - 对各区域的平均碳排放量做全局 Z-score 标准化：
        z = (区域均值 - 全局均值) / 全局标准差
    - z 越大表示该区域碳排放越异常偏高，前端据此着色地图区块。
    """
    try:
        sql = """
            SELECT region,
                   AVG(carbon_emissions_kg) AS avg_e,
                   STDDEV(carbon_emissions_kg) AS std_e,
                   SUM(carbon_emissions_kg) AS total_e,
                   COUNT(*) AS cnt
            FROM dwd_carbon_emissions
            WHERE region IS NOT NULL
            GROUP BY region
        """
        df = pd.read_sql(sql, engine)
        if df.empty:
            return []

        global_mean = float(df['avg_e'].mean())
        global_std = float(df['avg_e'].std()) or 1.0

        result = []
        for _, row in df.iterrows():
            z = round((float(row['avg_e']) - global_mean) / global_std, 3)
            result.append({
                "region": row["region"],
                "avg_emission": round(float(row["avg_e"]), 2),
                "total_emission": round(float(row["total_e"]), 2),
                "count": int(row["cnt"]),
                "zscore": z
            })

        result.sort(key=lambda x: x["zscore"], reverse=True)
        return result
    except Exception as e:
        print(f"Anomaly ZScore Error: {e}")
        return []


# (9) 季节性业务模式聚类 (K-Means — 5维特征)
@app.get("/api/analysis/clusters")
def get_clusters():
    """
    按项目对碳排放行为进行 K-Means 聚类分析（5 维特征）。
    特征: usage_amount / carbon_emissions_kg / cost_usd / svc_diversity / carbon_intensity

    聚类策略（二路自适应）:
      - 有 sklearn 且项目数 >= 3: StandardScaler + KMeans(k=min(3,n))，
        按组内平均排放量给簇贴标签: Eco(Low) / Balanced(Mid) / Heavy(High)
      - 否则: 按排放量排序后三等分，直接赋标签

    返回:
      - rows  : 每个项目的原始特征 + 所属簇标签
      - detail: 每个簇的服务组合 / 区域分布 / 季度季节性偏好
    """
    try:
        df = pd.read_sql("""
            SELECT project_id,
                   SUM(usage_amount)        as u,
                   SUM(carbon_emissions_kg) as e,
                   COALESCE(SUM(cost_usd),0) as c,
                   COUNT(DISTINCT service)  as svc_div,
                   SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) as intensity
            FROM dwd_carbon_emissions
            GROUP BY project_id
        """, engine)
        if df.empty: return {}

        df = df.fillna(0)
        df['intensity'] = df['intensity'].fillna(0)

        features = ['u', 'e', 'c', 'intensity', 'svc_div']

        if HAS_SKLEARN and len(df) >= 3:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df[features].values)
            kmeans = KMeans(n_clusters=min(3, len(df)), random_state=42, n_init=10)
            df['cluster'] = kmeans.fit_predict(X_scaled)
            cluster_stats = df.groupby('cluster')['e'].mean().sort_values()
            labels_map = {}
            sc = cluster_stats.index.tolist()
            if len(sc) > 0: labels_map[sc[0]] = 'Eco (Low)'
            if len(sc) > 1: labels_map[sc[1]] = 'Balanced (Mid)'
            if len(sc) > 2: labels_map[sc[2]] = 'Heavy (High)'
            df['label'] = df['cluster'].map(labels_map)
        else:
            df = df.sort_values('e')
            n = len(df)
            df['label'] = 'Balanced (Mid)'
            if n > 0:
                df.iloc[:n // 3, df.columns.get_loc('label')] = 'Eco (Low)'
                df.iloc[2 * n // 3:, df.columns.get_loc('label')] = 'Heavy (High)'

        project_label_map = dict(zip(df['project_id'], df['label']))

        # 服务组合 + 区域分布：按 project_id 关联簇标签
        detail_sql = """
            SELECT project_id, service, region,
                   QUARTER(usage_date) as quarter,
                   SUM(carbon_emissions_kg) as e
            FROM dwd_carbon_emissions
            WHERE usage_date IS NOT NULL
            GROUP BY project_id, service, region, quarter
        """
        det = pd.read_sql(detail_sql, engine)
        det['label'] = det['project_id'].map(project_label_map)
        det = det.dropna(subset=['label'])

        cluster_detail = {}
        for lbl in ['Eco (Low)', 'Balanced (Mid)', 'Heavy (High)']:
            sub = det[det['label'] == lbl]
            # 服务组合
            svc_agg = sub.groupby('service')['e'].sum().sort_values(ascending=False)
            svc_total = svc_agg.sum() or 1
            svc_data = [{"name": k, "value": round(float(v), 2), "pct": round(float(v)/svc_total*100, 1)}
                        for k, v in svc_agg.items()]
            # 区域分布
            rgn_agg = sub.groupby('region')['e'].sum().sort_values(ascending=False)
            rgn_data = [{"region": k, "value": round(float(v), 2)} for k, v in rgn_agg.items()]
            # 季节偏好（Q1-Q4）
            q_agg = sub.groupby('quarter')['e'].sum()
            season_data = [round(float(q_agg.get(q, 0)), 2) for q in [1, 2, 3, 4]]

            cluster_detail[lbl] = {
                "projects": df[df['label'] == lbl]['project_id'].tolist(),
                "svc": svc_data,
                "region": rgn_data,
                "season": season_data
            }

        base = df[['project_id','u','e','c','intensity','svc_div','label']].to_dict(orient='records')
        return {"rows": base, "detail": cluster_detail}
    except Exception as e:
        print(f"Cluster Error: {e}")
        return {}


# (3) [新增] 高碳排服务事件追踪 (时间轴动画数据)
@app.get("/api/analysis/evolution")
def get_evolution_data():
    try:
        # 按月、区域、服务聚合数据
        # FIX: %%Y-%%m 用于转义百分号，避免 Python 字符串格式化错误
        sql = """
            SELECT 
                DATE_FORMAT(usage_date, '%%Y-%%m') as month,
                region,
                service,
                SUM(carbon_emissions_kg) as emission,
                SUM(usage_amount) as usage_amt
            FROM dwd_carbon_emissions 
            WHERE usage_date IS NOT NULL
            GROUP BY month, region, service
            ORDER BY month ASC
        """
        df = pd.read_sql(sql, engine)

        if df.empty: return {"timeline": [], "data": []}

        # 获取所有月份和区域列表
        timeline = df['month'].unique().tolist()
        regions = df['region'].unique().tolist()

        # 构建 ECharts 需要的序列数据
        options_data = []

        for month in timeline:
            month_data = df[df['month'] == month]
            series_data = []
            for _, row in month_data.iterrows():
                try:
                    region_idx = regions.index(row['region'])
                    # 数据项: [X轴(区域), Y轴(排放), 气泡大小(用量), 服务名, 区域名]
                    series_data.append([
                        region_idx,
                        round(row['emission'], 2),
                        round(row['usage_amt'], 2),
                        row['service'],
                        row['region']
                    ])
                except:
                    continue
            options_data.append(series_data)

        return {
            "timeline": timeline,
            "regions": regions,
            "data": options_data
        }
    except Exception as e:
        print(f"Evolution Error: {e}")
        return {"timeline": [], "regions": [], "data": []}


# ==============================================================================
# MODULE 11: 深度分析 API
# 路由: /api/depth/efficiency | peaks | frequency | spatial_3d | interannual
# ==============================================================================

# API 15: 资源利用率与碳效关系 (Efficiency Scatter) - [View 1]
# X轴: 平均使用量(模拟CPU负载)，Y轴: 碳强度 = avg(emission)/avg(usage)
@app.get("/api/depth/efficiency")
def get_depth_efficiency():
    """
    服务维度的资源效率 vs 碳效率散点图数据。
    每个服务返回: avg_usage / avg_emission / intensity(碳强度) / avg_cost / 记录数
    intensity 越高说明该服务能效越低，是减碳优化的重点对象。
    """
    try:
        sql = """
            SELECT service,
                   AVG(usage_amount)                                      AS avg_usage,
                   AVG(carbon_emissions_kg)                               AS avg_emission,
                   AVG(carbon_emissions_kg)/NULLIF(AVG(usage_amount),0)   AS intensity,
                   COALESCE(AVG(cost_usd),0)                              AS avg_cost,
                   COUNT(*)                                               AS cnt
            FROM dwd_carbon_emissions
            WHERE usage_amount > 0 AND carbon_emissions_kg > 0
            GROUP BY service
        """
        df = pd.read_sql(sql, engine)
        if df.empty:
            return {"services": [], "data": []}

        df = df.fillna(0)

        services = df['service'].tolist()
        rows = []
        for _, r in df.iterrows():
            rows.append({
                "service": r["service"],
                "avg_usage": round(float(r["avg_usage"]), 4),
                "avg_emission": round(float(r["avg_emission"]), 4),
                "intensity": round(float(r["intensity"]), 6),
                "avg_cost": round(float(r["avg_cost"]), 4),
                "cnt": int(r["cnt"])
            })
        return {"services": services, "data": rows}
    except Exception as e:
        print(f"Efficiency API Error: {e}")
        return {"services": [], "data": []}
        return []


# API 16: 碳排峰值事件时序等高线 - 堆叠面积图
@app.get("/api/depth/peaks")
def get_depth_peaks(peak_date: str = None):
    """
    碳排放峰值事件时序分析。
    - 先查 Top10 峰值日（全局碳排放量最高的日期）。
    - 以选中峰值日为中心，取前 9 天+后 4 天（共 14 天）窗口，
      按项目分组返回日级碳排放时序，用于堆叠面积图展示多项目对峰值的贡献。
    - peak_date 为空时默认取碳排放最高的那一天。
    """
    try:
        # Top 10 峰值日
        top_sql = """
            SELECT usage_date, SUM(carbon_emissions_kg) as total
            FROM dwd_carbon_emissions WHERE usage_date IS NOT NULL
            GROUP BY usage_date ORDER BY total DESC LIMIT 10
        """
        top_df = pd.read_sql(top_sql, engine)
        if top_df.empty:
            return {"peak_date": None, "top_peaks": [], "dates": [], "projects": [], "series": []}

        top_peaks = [
            {"date": str(row['usage_date']), "total": round(float(row['total']), 2)}
            for _, row in top_df.iterrows()
        ]

        if peak_date:
            selected = pd.to_datetime(peak_date)
        else:
            selected = pd.to_datetime(top_df.iloc[0]['usage_date'])

        window_start = selected - pd.Timedelta(days=9)
        window_end = selected + pd.Timedelta(days=4)

        sql = text("""
            SELECT usage_date, project_id, SUM(carbon_emissions_kg) as e
            FROM dwd_carbon_emissions
            WHERE usage_date BETWEEN :start AND :end
            GROUP BY usage_date, project_id ORDER BY usage_date
        """)
        df = pd.read_sql(sql, engine, params={
            "start": window_start.strftime("%Y-%m-%d"),
            "end": window_end.strftime("%Y-%m-%d")
        })
        if df.empty:
            return {"peak_date": selected.strftime("%m-%d"), "top_peaks": top_peaks, "dates": [], "projects": [], "series": []}

        df['usage_date'] = pd.to_datetime(df['usage_date'])
        all_dates = sorted(df['usage_date'].unique())
        date_strs = [d.strftime("%m-%d") for d in all_dates]
        projects = sorted(df['project_id'].unique().tolist())

        pivot = df.pivot_table(index='usage_date', columns='project_id', values='e', aggfunc='sum').fillna(0)
        pivot = pivot.reindex(all_dates, fill_value=0)

        series = []
        for p in projects:
            vals = [round(float(pivot.loc[d, p]) if p in pivot.columns else 0, 2) for d in all_dates]
            series.append({"project": p, "data": vals})

        return {
            "peak_date": selected.strftime("%m-%d"),
            "top_peaks": top_peaks,
            "dates": date_strs,
            "projects": projects,
            "series": series
        }
    except Exception as e:
        print(f"Peaks API Error: {e}")
        return {"peak_date": None, "top_peaks": [], "dates": [], "projects": [], "series": []}


# API 17: 碳排强度频率分布 (Histogram) - [View 1]
@app.get("/api/depth/frequency")
def get_depth_frequency():
    """
    碳排放量的对数频率直方图，并附 log-normal 拟合曲线。
    分箱策略: log10 空间 10 等宽分箱，范围 [0.001, 100] kg。
    拟合参数: 在 log10 空间估计正态分布 (mu, sigma)，模拟 log-normal 分布。
    返回: bins(分箱标签) / counts(频次) / fit(拟合曲线高度) / mu / sigma
    """
    try:
        sql = "SELECT carbon_emissions_kg FROM dwd_carbon_emissions WHERE carbon_emissions_kg > 0"
        df = pd.read_sql(sql, engine)
        if df.empty:
            return {"bins": [], "counts": [], "fit": []}

        vals = df['carbon_emissions_kg'].astype(float).values
        import math

        # 对数等宽分箱：0.001 ~ 100 kg，10个箱
        log_edges = np.linspace(-3, 2, 11)  # log10 边界
        edges = [round(10**e, 6) for e in log_edges]
        labels = []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i+1]
            def fmt(v):
                if v < 0.01: return f'{v:.4f}'
                if v < 1:    return f'{v:.3f}'
                if v < 10:   return f'{v:.1f}'
                return f'{v:.0f}'
            labels.append(f'{fmt(lo)}-{fmt(hi)}')

        counts, _ = np.histogram(vals, bins=edges)
        counts = counts.tolist()

        # 拟合极值分布（Gumbel）：用均值和标准差估计参数
        # 在对数空间拟合正态（log-normal近似）
        log_vals = np.log10(vals)
        mu = float(log_vals.mean())
        sigma = float(log_vals.std()) or 1.0
        bin_centers_log = [(log_edges[i] + log_edges[i+1]) / 2 for i in range(10)]
        total = len(vals)
        bin_width_log = log_edges[1] - log_edges[0]
        fit = []
        for lc in bin_centers_log:
            # log-normal PDF * total * bin_width（在log10空间）
            pdf = (1 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((lc - mu) / sigma) ** 2)
            fit.append(round(pdf * total * bin_width_log, 2))

        return {"bins": labels, "counts": counts, "fit": fit, "mu": round(mu, 3), "sigma": round(sigma, 3)}
    except Exception as e:
        print(f"Frequency API Error: {e}")
        return {"bins": [], "counts": [], "fit": []}


# API 18: 区域碳强度垂直差异 (3D)
@app.get("/api/depth/spatial_3d")
def get_depth_spatial_3d():
    """
    区域×服务 3D 空间碳强度分布数据（用于 3D 地球气泡图）。
    - 为同一区域内的多个服务做均匀角度抖动（±1.2°），避免气泡重叠。
    - 未知区域按 fallback 规则分配虚拟坐标，保证数据仍可显示。
    返回: lng / lat / intensity / emission / region / service
    """
    try:
        geo_map = {
            'us-central1':        [-95.7129,  42.0308],
            'us-east1':           [-79.9959,  33.3722],
            'europe-west1':       [  4.3517,  50.8503],
            'europe-north1':      [ 24.9384,  60.1699],
            'asia-east1':         [120.5260,  23.5930],
            'asia-northeast1':    [139.6917,  35.6895],
            'asia-south1':        [ 72.8777,  19.0760],
            'me-central1':        [ 51.5348,  25.2854],
            'australia-southeast1':[151.2093, -33.8688],
            'southamerica-east1': [-46.6333, -23.5505],
        }

        sql = """
            SELECT region, service,
                   SUM(carbon_emissions_kg)                              AS emission,
                   SUM(usage_amount)                                     AS usage_amt,
                   SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) AS intensity
            FROM dwd_carbon_emissions
            WHERE region IS NOT NULL AND service IS NOT NULL
            GROUP BY region, service
        """
        data = query_db(sql)

        # 每个区域内服务按字母排序，给固定抖动偏移，避免重叠
        from collections import defaultdict
        region_services = defaultdict(list)
        for row in data:
            region_services[row['region']].append(row['service'])
        for r in region_services:
            region_services[r] = sorted(set(region_services[r]))

        result = []
        fallback_idx = 0
        for row in data:
            region = row['region']
            service = row['service']
            emission = float(row['emission'] or 0)
            intensity = float(row['intensity'] or 0)

            if region in geo_map:
                base_lng, base_lat = geo_map[region]
            else:
                base_lng = -150 + (fallback_idx * 30) % 300
                base_lat = -50 + (fallback_idx * 20) % 100
                fallback_idx += 1

            # 固定抖动：按服务在该区域的排序索引，均匀散开 ±1.2 度
            svc_list = region_services[region]
            n = len(svc_list)
            idx = svc_list.index(service) if service in svc_list else 0
            angle = (2 * 3.14159 * idx / max(n, 1))
            jitter_r = 1.2
            lng = round(base_lng + jitter_r * __import__('math').cos(angle), 4)
            lat = round(base_lat + jitter_r * __import__('math').sin(angle), 4)

            result.append({
                "lng": lng,
                "lat": lat,
                "intensity": round(intensity, 6),
                "emission": round(emission, 2),
                "region": region,
                "service": service,
            })

        return result
    except Exception as e:
        print(f"Spatial3D Error: {e}")
        return []


# API 19: 碳排要素年际变率 (Year-over-Year Line)
@app.get("/api/depth/interannual")
def get_depth_interannual():
    """
    年际对比折线图数据（多年 1-12 月趋势对比）。
    - 按年×月聚合，返回每年在 12 个月的总碳排放量和平均碳强度。
    - 前端以不同颜色的折线展示各年走势，用于识别年际变化规律。
    返回: months(01-12) / years(年份列表) / total(年→12月数组) / intensity(年→12月数组)
    """
    try:
        sql = """
            SELECT
                DATE_FORMAT(usage_date, '%%Y') AS year,
                DATE_FORMAT(usage_date, '%%m') AS month,
                SUM(carbon_emissions_kg)                              AS total,
                SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) AS intensity
            FROM dwd_carbon_emissions
            WHERE usage_date IS NOT NULL
            GROUP BY year, month
            ORDER BY year, month
        """
        df = pd.read_sql(sql, engine)
        if df.empty:
            return {"months": [], "years": [], "total": {}, "intensity": {}}

        months = [f"{i:02d}" for i in range(1, 13)]
        all_years = sorted(df['year'].unique().tolist())
        total_map = {}
        intensity_map = {}

        for year in all_years:
            yd = df[df['year'] == year]
            total_map[year] = []
            intensity_map[year] = []
            for m in months:
                row = yd[yd['month'] == m]
                total_map[year].append(round(float(row['total'].sum()), 2))
                iv = row['intensity'].mean() if not row.empty else 0
                intensity_map[year].append(round(float(iv) if iv == iv else 0, 6))

        return {"months": months, "years": all_years, "total": total_map, "intensity": intensity_map}
    except Exception as e:
        print(f"Interannual API Error: {e}")
        return {"months": [], "years": [], "total": {}, "intensity": {}}


# ==============================================================================
# MODULE 12: 演变分析 API
# 路由: /api/evolution/path | service_migration | case_study | optimization
# ==============================================================================
@app.get("/api/evolution/path")
def get_evolution_path():
    """
    项目碳排放演变路径（时间轴动画数据）。
    - 按季度×项目聚合，返回时间轴列表及每个季度的散点数据。
    - 每个散点格式: [cost, emission, usage_amt, project_id, quarter]
    - 前端使用 ECharts Timeline 动画展示项目在"成本-碳排放"平面的移动轨迹。
    """
    try:
        # 使用 quarter 聚合
        sql = """
            SELECT 
                CONCAT(YEAR(usage_date), '-Q', QUARTER(usage_date)) as quarter,
                project_id,
                SUM(cost_usd) as cost,
                SUM(carbon_emissions_kg) as emission,
                SUM(usage_amount) as usage_amt
            FROM dwd_carbon_emissions
            WHERE usage_date IS NOT NULL
            GROUP BY quarter, project_id
            ORDER BY quarter ASC
        """
        df = pd.read_sql(sql, engine)
        if df.empty: return {"timeline": [], "data": []}

        timeline = df['quarter'].unique().tolist()

        series_list = []
        for q in timeline:
            q_data = df[df['quarter'] == q]
            # 格式: [Cost, Emission, Usage, ProjectName, Quarter]
            period_data = q_data[['cost', 'emission', 'usage_amt', 'project_id', 'quarter']].values.tolist()
            series_list.append(period_data)

        return {"timeline": timeline, "data": series_list}
    except Exception as e:
        print(f"Evo Path API Error: {e}")
        return {"timeline": [], "data": []}


# (3) 高碳排服务空间迁移追踪 — 按月聚合，服务×区域碳排矩阵
@app.get("/api/evolution/service_migration")
def get_service_migration():
    """
    服务在各区域的月度碳排放迁移矩阵。
    - data[month][service][region] = 碳排放量
    - 前端使用此数据展示服务碳排放在不同区域间随时间的迁移动态。
    """
    try:
        df = pd.read_sql("""
            SELECT
                DATE_FORMAT(usage_date, '%%Y-%%m') as month,
                service,
                region,
                SUM(carbon_emissions_kg) as emission
            FROM dwd_carbon_emissions
            WHERE usage_date IS NOT NULL
            GROUP BY month, service, region
            ORDER BY month ASC
        """, engine)
        if df.empty:
            return {"timeline": [], "services": [], "regions": [], "data": {}}

        timeline = sorted(df['month'].unique().tolist())
        services = sorted(df['service'].unique().tolist())
        regions  = sorted(df['region'].unique().tolist())

        # data[month][service] = {region: emission, ...}
        result = {}
        for _, row in df.iterrows():
            m, svc, reg = row['month'], row['service'], row['region']
            result.setdefault(m, {}).setdefault(svc, {})[reg] = round(float(row['emission']), 2)

        return {"timeline": timeline, "services": services, "regions": regions, "data": result}
    except Exception as e:
        print(f"ServiceMigration Error: {e}")
        return {"timeline": [], "services": [], "regions": [], "data": {}}


# API 21: 典型高碳排个例时序剖析 - [View 2]
@app.get("/api/evolution/case_study")
def get_evolution_casestudy(project_id: str = None, service: str = None):
    """
    典型高碳排案例深度剖析，分两个面板：
    上面板（时序）: 指定 project×service 组合的日级时序
      - emission / usage_amt / cost / intensity
    下面板（区域）: 该 service 在各区域的总排放 / 碳强度 / 项目覆盖数

    不传 project_id/service 时默认取碳排最高的 Top1 组合。
    top_cases 供前端下拉选择其他案例（Top5）。
    """
    try:
        # Top-5 高碳排 project×service 组合供选择
        top_sql = """
            SELECT project_id, service,
                   SUM(carbon_emissions_kg)                              AS total_emission,
                   SUM(usage_amount)                                     AS total_usage,
                   SUM(cost_usd)                                         AS total_cost,
                   SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) AS intensity
            FROM dwd_carbon_emissions
            GROUP BY project_id, service
            ORDER BY total_emission DESC
            LIMIT 5
        """
        top_df = pd.read_sql(top_sql, engine)
        if top_df.empty:
            return {}

        top_cases = [
            {"project_id": row["project_id"], "service": row["service"],
             "total_emission": round(float(row["total_emission"]), 2)}
            for _, row in top_df.iterrows()
        ]

        if not project_id or not service:
            project_id = top_cases[0]["project_id"]
            service    = top_cases[0]["service"]

        # 上面板：该 project×service 的日级时序（碳排 + 用量 + 成本 + 碳强度）
        ts_sql = text("""
            SELECT usage_date,
                   SUM(carbon_emissions_kg)                              AS emission,
                   SUM(usage_amount)                                     AS usage_amt,
                   SUM(cost_usd)                                         AS cost,
                   SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) AS intensity
            FROM dwd_carbon_emissions
            WHERE project_id = :pid AND service = :svc
            GROUP BY usage_date
            ORDER BY usage_date
        """)
        ts_df = pd.read_sql(ts_sql, engine, params={"pid": project_id, "svc": service})
        ts_df["usage_date"] = pd.to_datetime(ts_df["usage_date"], errors="coerce")
        ts_df = ts_df.dropna(subset=["usage_date"]).sort_values("usage_date")

        # 下面板：该 service 在各区域的碳排总量 + 碳强度（空间影响范围）
        region_sql = text("""
            SELECT region,
                   SUM(carbon_emissions_kg)                              AS emission,
                   SUM(usage_amount)                                     AS usage_amt,
                   SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) AS intensity,
                   COUNT(DISTINCT project_id)                            AS proj_cnt
            FROM dwd_carbon_emissions
            WHERE service = :svc
            GROUP BY region
            ORDER BY emission DESC
        """)
        reg_df = pd.read_sql(region_sql, engine, params={"svc": service})

        return {
            "top_cases":  top_cases,
            "project_id": project_id,
            "service":    service,
            # 时序面板
            "dates":      [d.strftime("%Y-%m-%d") for d in ts_df["usage_date"]],
            "emission":   [round(float(v or 0), 2)  for v in ts_df["emission"]],
            "usage_amt":  [round(float(v or 0), 2)  for v in ts_df["usage_amt"]],
            "cost":       [round(float(v or 0), 4)  for v in ts_df["cost"]],
            "intensity":  [round(float(v or 0), 6)  for v in ts_df["intensity"]],
            # 区域面板
            "regions":    list(reg_df["region"]),
            "reg_emission":  [round(float(v or 0), 2) for v in reg_df["emission"]],
            "reg_intensity": [round(float(v or 0), 6) for v in reg_df["intensity"]],
            "reg_proj_cnt":  [int(v or 0) for v in reg_df["proj_cnt"]],
        }
    except Exception as e:
        print(f"Case Study API Error: {e}")
        return {}


# API 22: 服务—区域优化特征矩阵
@app.get("/api/evolution/optimization")
def get_evolution_optimization():
    """
    服务×区域优化矩阵，用于识别减碳优先级最高的服务-区域组合。
    - em_matrix[i][j]  : 服务 i 在区域 j 的总碳排放量（None 表示无数据）
    - int_matrix[i][j] : 服务 i 在区域 j 的碳强度（None 表示无数据）
    - svc_total / reg_total: 各服务/区域的全维度汇总，用于剖面矢量图。
    """
    try:
        sql = """
            SELECT service, region,
                   SUM(carbon_emissions_kg)                              AS emission,
                   SUM(usage_amount)                                     AS usage_amt,
                   SUM(carbon_emissions_kg)/NULLIF(SUM(usage_amount),0) AS intensity,
                   SUM(cost_usd)                                         AS cost,
                   COUNT(*)                                              AS cnt
            FROM dwd_carbon_emissions
            WHERE service IS NOT NULL AND region IS NOT NULL
            GROUP BY service, region
        """
        df = pd.read_sql(sql, engine)
        if df.empty:
            return {"services": [], "regions": [], "emission": [], "intensity": []}

        services = sorted(df['service'].unique().tolist())
        regions  = sorted(df['region'].unique().tolist())

        # 构建 service×region 矩阵（None 表示无数据）
        em_matrix  = []   # 碳排总量
        int_matrix = []   # 碳强度
        for svc in services:
            em_row  = []
            int_row = []
            for reg in regions:
                row = df[(df['service']==svc) & (df['region']==reg)]
                if row.empty:
                    em_row.append(None)
                    int_row.append(None)
                else:
                    em_row.append(round(float(row['emission'].iloc[0] or 0), 2))
                    iv = row['intensity'].iloc[0]
                    int_row.append(round(float(iv) if iv and iv==iv else 0, 6))
            em_matrix.append(em_row)
            int_matrix.append(int_row)

        # 服务维度汇总（用于剖面矢量）
        svc_total = []
        for svc in services:
            sub = df[df['service']==svc]
            svc_total.append(round(float(sub['emission'].sum()), 2))

        # 区域维度汇总
        reg_total = []
        for reg in regions:
            sub = df[df['region']==reg]
            reg_total.append(round(float(sub['emission'].sum()), 2))

        return {
            "services":   services,
            "regions":    regions,
            "em_matrix":  em_matrix,
            "int_matrix": int_matrix,
            "svc_total":  svc_total,
            "reg_total":  reg_total,
        }
    except Exception as e:
        print(f"Optimization API Error: {e}")
        return {"services": [], "regions": [], "em_matrix": [], "int_matrix": []}



# ==============================================================================
# MODULE 13: 数据文件 API (CSV / ODS 文件浏览)
# 路由: GET /api/ods/files | /api/ods/preview/{filename}
#        GET /api/csv/files | POST /api/csv/remarks
# ==============================================================================
@app.get("/api/ods/files")
def get_ods_files():
    """列出 CSV_ROOT_PATH 目录下所有 .csv 文件名（不含路径）。"""
    if not os.path.exists(CSV_ROOT_PATH): return {"files": [], "warning": "Path not found"}
    files = [f for f in os.listdir(CSV_ROOT_PATH) if f.endswith('.csv')]
    return {"files": files}


@app.get("/api/ods/preview/{filename}")
def get_ods_content(filename: str, page: int = 1, size: int = 20):
    """
    CSV 文件分页预览接口。
    - 文件存在: 流式跳行读取（skiprows）实现分页，避免大文件一次性加载。
    - 文件不存在: Fallback 到 MySQL 数据库对应表（table_map 映射）。
    - 返回: columns / items / total / page / size / total_pages
    """
    file_path = os.path.join(CSV_ROOT_PATH, filename)
    if not os.path.exists(file_path):
        # Fallback to DB table if file missing
        table_map = {'daily_usage.csv': 'ods_daily_usage', 'projects.csv': 'dim_projects'}
        return get_data_list(table_map.get(filename, 'ods_daily_usage'), page, size)

    try:
        header = pd.read_csv(file_path, nrows=0)
        cols = header.columns.tolist()
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            total_rows = sum(1 for _ in f) - 1

        skip = range(1, (page - 1) * size + 1)
        df = pd.read_csv(file_path, skiprows=skip, nrows=size, header=0, names=cols)
        data = df.where(pd.notnull(df), None).to_dict(orient='records')
        return {"columns": cols, "items": data, "total": total_rows, "page": page, "size": size,
                "total_pages": math.ceil(total_rows / size)}
    except Exception as e:
        raise HTTPException(500, f"CSV Error: {e}")


@app.get("/api/csv/files")
def get_csv_files_with_remarks(current_user: str = Query(None)):
    """
    列出 CSV 文件并附带备注信息。
    - 管理员(current_user 有权限)可看到 can_edit=True，允许在前端修改备注。
    - 备注从 csv_file_remarks 表读取，key 为文件名。
    """
    files = [f for f in os.listdir(CSV_ROOT_PATH) if f.endswith('.csv')] if os.path.exists(CSV_ROOT_PATH) else []
    remarks = {r['filename']: r['description'] for r in query_db("SELECT filename, description FROM csv_file_remarks")}
    can_edit = check_permission(current_user, 'admin') if current_user else False
    return {"files": [{"filename": f, "description": remarks.get(f, ""), "can_edit": can_edit} for f in files],
            "can_edit": can_edit}


@app.post("/api/csv/remarks")
def update_csv_remark_form(filename: str = Form(...), description: str = Form(...), current_user: str = Form(...)):
    """
    更新 CSV 文件备注（仅管理员可操作）。
    使用 INSERT ... ON DUPLICATE KEY UPDATE 实现 upsert，避免先查再写的竞态条件。
    """
    if not check_permission(current_user, 'admin'): raise HTTPException(403, "权限不足")
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO csv_file_remarks (filename, description, updated_by, updated_at) VALUES (:f, :d, :u, NOW()) ON DUPLICATE KEY UPDATE description=VALUES(description), updated_by=VALUES(updated_by)"),
            {"f": filename, "d": description, "u": current_user})
        conn.commit()
    return {"msg": "备注更新成功"}


# ==============================================================================
# MODULE 14: 数据挖掘扩展 API
# 路由: GET /api/analysis/anomalies/filter (带过滤参数的异常检测，区别于 MODULE 10 的 IsolationForest 版)
#        GET /api/analysis/region-migration | /api/analysis/service-replacement
# ==============================================================================

# 注意: /api/analysis/anomalies (无参数版) 已在 MODULE 10 注册，此处为带过滤参数的扩展版本
@app.get("/api/analysis/anomalies/filter")
def get_carbon_anomalies(
        project: Optional[str] = Query("all"),
        service: Optional[str] = Query("all"),
        start_date: Optional[str] = Query(None),
        end_date: Optional[str] = Query(None)
):
    """
    带过滤参数的碳排放异常检测（区别于 MODULE 10 的全量 IsolationForest 版本）。
    过滤维度: project / service / 时间范围 (start_date ~ end_date)

    检测算法（IQR + 均值倍数法）:
    1. 按 project×service 分组，用 IQR 方法剔除极端值后计算正常均值和标准差。
    2. 当某条记录碳排放 > 均值 * 3.0（即超出率 > 200%）时判定为异常。
    3. score = 超出比例 * 100（便于前端展示严重程度）。
    4. 自动推断异常原因：使用量激增 or 区域碳因子变更/配置异常。
    """
    # 构建查询条件
    where_clause = []
    if project != "all": where_clause.append(f"project_id = '{project}'")
    if service != "all": where_clause.append(f"service = '{service}'")
    if start_date: where_clause.append(f"usage_date >= '{start_date}'")
    if end_date: where_clause.append(f"usage_date <= '{end_date}'")
    where = "WHERE " + " AND ".join(where_clause) if where_clause else ""

    # 查询数据
    sql = f"""
        SELECT usage_date as date, project_id, service, carbon_emissions_kg as emissions_kgco2, usage_amount
        FROM dwd_carbon_emissions {where}
        ORDER BY usage_date ASC
    """
    df = pd.read_sql(sql, engine)
    if df.empty: return []

    # 计算每个项目-服务的常规均值和标准差（四分位法剔除极端值）
    def calculate_normal_stats(group_df):
        q1 = group_df['emissions_kgco2'].quantile(0.25)
        q3 = group_df['emissions_kgco2'].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        normal_df = group_df[
            (group_df['emissions_kgco2'] >= lower_bound) & (group_df['emissions_kgco2'] <= upper_bound)]
        return {
            'mean': normal_df['emissions_kgco2'].mean(),
            'std': normal_df['emissions_kgco2'].std()
        }

    # 按项目-服务分组计算统计量
    group_key = ['project_id', 'service']
    stats_map = df.groupby(group_key).apply(calculate_normal_stats).to_dict()

    # 识别异常
    anomalies = []
    for _, row in df.iterrows():
        key = (row['project_id'], row['service'])
        if key not in stats_map: continue
        stats = stats_map[key]
        if stats['mean'] == 0: continue

        # 异常判断：超出均值+2倍标准差
        excess_ratio = (row['emissions_kgco2'] - stats['mean']) / stats['mean']
        if excess_ratio > 2.0:
            # 推断异常原因
            reason = "使用量激增" if row['usage_amount'] > df[df['service'] == row['service']]['usage_amount'].quantile(
                0.9) else "区域碳因子变更或配置异常"
            # 为了与前端 view_analysis_evolution.html 的消费字段保持一致：
            # usage_date / project_id / service / carbon_emissions_kg / score
            anomalies.append({
                "usage_date": str(row["date"]),
                "project_id": row["project_id"],
                "service": row["service"],
                "carbon_emissions_kg": round(float(row["emissions_kgco2"]), 4),
                # 将超出比例转换为一个简单评分（百分比制），便于前端展示
                "score": round(excess_ratio * 100, 2),
                "reason": reason
            })

    return anomalies


# 2. 区域切换减排潜力测算 API
@app.get("/api/analysis/region-migration")
def calculate_region_migration_potential(
        project: Optional[str] = Query("all"),
        service: Optional[str] = Query("all"),
        target_region: str = Query(...)
):
    """
    计算将现有工作负载迁移到目标区域后的潜在减排量。
    计算公式:
      target_emission = total_usage × target_ef / 1000  (target_ef 单位: gCO₂/kWh)
      emission_reduction = current_emission - target_emission
      reduction_ratio = emission_reduction / current_emission

    - 区域碳因子(g_co2_per_kwh)从 dim_emission_factors 表读取；
      缺失时使用默认值（当前区域 470，目标区域 180）。
    - 结果按减排量降序排列，帮助决策优先迁移哪些项目/服务。
    """
    # 获取目标区域碳因子
    ef_sql = f"SELECT g_co2_per_kwh FROM dim_emission_factors WHERE region = '{target_region}'"
    target_ef = query_db(ef_sql)[0]['g_co2_per_kwh'] if query_db(ef_sql) else 180

    # 构建查询条件
    where_clause = []
    if project != "all": where_clause.append(f"project_id = '{project}'")
    if service != "all": where_clause.append(f"service = '{service}'")
    where = "WHERE " + " AND ".join(where_clause) if where_clause else ""

    # 查询当前使用量和碳排
    sql = f"""
        SELECT 
            project_id, service, region as current_region,
            SUM(carbon_emissions_kg) as current_emission,
            SUM(usage_amount) as total_usage
        FROM dwd_carbon_emissions {where}
        GROUP BY project_id, service, region
        HAVING SUM(carbon_emissions_kg) > 0
    """
    df = pd.read_sql(sql, engine)
    if df.empty: return []

    # 测算减排潜力
    results = []
    for _, row in df.iterrows():
        # 获取当前区域碳因子
        current_ef_sql = f"SELECT g_co2_per_kwh FROM dim_emission_factors WHERE region = '{row['current_region']}'"
        current_ef = query_db(current_ef_sql)[0]['g_co2_per_kwh'] if query_db(current_ef_sql) else 470

        # 计算目标碳排（假设使用量不变）
        target_emission = (row['total_usage'] * target_ef) / 1000  # 转换为kgCO₂
        emission_reduction = row['current_emission'] - target_emission
        reduction_ratio = emission_reduction / row['current_emission']

        results.append({
            'project_id': row['project_id'],
            'service': row['service'],
            'current_region': row['current_region'],
            'current_emission': round(row['current_emission'], 4),
            'target_region': target_region,
            'target_emission': round(target_emission, 4),
            'emission_reduction': round(emission_reduction, 4),
            'reduction_ratio': round(reduction_ratio, 4)
        })

    # 按减排量排序
    return sorted(results, key=lambda x: x['emission_reduction'], reverse=True)


# 3. 服务替换减排/降本潜力测算 API
@app.get("/api/analysis/service-replacement")
def calculate_service_replacement_potential(
        project: Optional[str] = Query("all"),
        source_service: str = Query(...),
        dest_service: str = Query(...)
):
    """
    计算将源服务替换为目标服务后的减排量和成本变化。
    计算公式:
      source_energy = usage × kwh_per_unit[source]
      dest_energy   = usage × kwh_per_unit[dest]
      emission_reduction = (source_energy - dest_energy) × region_ef / 1000
      cost_change = usage × (cost_per_unit[dest] - cost_per_unit[source])

    优先级评分（0-100）:
      priority_score = emission_score × 0.6 + cost_score × 0.4
      - emission_score: 减排比例归一化到 [0,100]
      - cost_score    : 成本下降越多分越高（100 + 成本变化率×100）
      高(≥80) / 中(≥50) / 低(<50) 三档优先级

    依赖表: service_energy_coefficients / service_cost_coefficients / dim_emission_factors
    """
    # 获取服务能耗系数和成本系数
    energy_sql = "SELECT service, kwh_per_unit FROM service_energy_coefficients"
    cost_sql = "SELECT service, cost_per_unit FROM service_cost_coefficients"
    energy_coeff = {row['service']: row['kwh_per_unit'] for row in query_db(energy_sql)}
    cost_coeff = {row['service']: row['cost_per_unit'] for row in query_db(cost_sql)}

    # 校验服务系数是否存在
    if source_service not in energy_coeff or dest_service not in energy_coeff:
        raise HTTPException(400, "服务能耗系数不存在")
    if source_service not in cost_coeff or dest_service not in cost_coeff:
        raise HTTPException(400, "服务成本系数不存在")

    # 构建查询条件
    where_clause = [f"service = '{source_service}'"]
    if project != "all": where_clause.append(f"project_id = '{project}'")
    where = "WHERE " + " AND ".join(where_clause)

    # 查询当前使用数据
    sql = f"""
        SELECT 
            project_id, SUM(usage_amount) as usage_amount,
            SUM(carbon_emissions_kg) as current_emission,
            region
        FROM dwd_carbon_emissions {where}
        GROUP BY project_id, region
    """
    df = pd.read_sql(sql, engine)
    if df.empty: return []

    # 测算潜力
    results = []
    for _, row in df.iterrows():
        # 获取区域碳因子
        ef_sql = f"SELECT g_co2_per_kwh FROM dim_emission_factors WHERE region = '{row['region']}'"
        region_ef = query_db(ef_sql)[0]['g_co2_per_kwh'] if query_db(ef_sql) else 470

        # 计算减排量（基于能耗系数差异）
        source_energy = row['usage_amount'] * energy_coeff[source_service]
        dest_energy = row['usage_amount'] * energy_coeff[dest_service]
        emission_reduction = (source_energy - dest_energy) * region_ef / 1000

        # 计算成本变化
        original_cost = row['usage_amount'] * cost_coeff[source_service]
        new_cost = row['usage_amount'] * cost_coeff[dest_service]
        cost_change = new_cost - original_cost

        # 计算推荐优先级（减排量权重60%，成本变化权重40%）
        emission_score = min(100, emission_reduction / row['current_emission'] * 100) if row[
                                                                                             'current_emission'] > 0 else 0
        cost_score = min(100, max(0, 100 + cost_change / original_cost * 100)) if original_cost > 0 else 0
        priority_score = emission_score * 0.6 + cost_score * 0.4
        priority = "高" if priority_score >= 80 else "中" if priority_score >= 50 else "低"

        results.append({
            'project_id': row['project_id'],
            'source_service': source_service,
            'dest_service': dest_service,
            'usage_amount': round(row['usage_amount'], 4),
            'emission_reduction': round(emission_reduction, 4),
            'original_cost': round(original_cost, 4),
            'new_cost': round(new_cost, 4),
            'cost_change': round(cost_change, 4),
            'priority': priority
        })

    # 按优先级和减排量排序
    return sorted(results, key=lambda x: (x['priority'] == '高', x['emission_reduction']), reverse=True)
# ==============================================================================
# MODULE 15: 数据 CRUD API
# 路由: GET /api/data/list/{table_name}
#        POST /api/data/emissions | PUT /api/data/emissions/{id} | DELETE /api/data/emissions/{id}
# ==============================================================================
@app.get("/api/data/list/{table_name}")
def get_data_list(table_name: str, page: int = 1, size: int = 20, search: Optional[str] = None,
                  col: Optional[str] = 'project_id', sort_by: Optional[str] = None, order: Optional[str] = 'desc',
                  date_from: Optional[str] = None, date_to: Optional[str] = None,
                  region: Optional[str] = None, service: Optional[str] = None, project_id: Optional[str] = None):
    """
    通用分页数据列表接口，支持多条件过滤。
    - table_name: 白名单校验（ALLOWED），防止任意表遍历攻击。
    - search/col : 模糊搜索，col 仅允许字母数字下划线（防列名注入）。
    - dwd_carbon_emissions 额外支持: 日期范围 / region / service / project_id 精确过滤。
    - sort_by: 前端传列名排序；不传时默认 ORDER BY id DESC。
    返回: items / total / page / size / total_pages / columns
    """
    ALLOWED = ['ods_daily_usage', 'dwd_carbon_emissions', 'dim_projects', 'sys_user', 'dim_region', 'dim_service_type']
    if table_name not in ALLOWED:
        raise HTTPException(400, "Invalid table")
    offset = (page - 1) * size
    conditions, params = [], {}
    if search and col:
        if not col.replace('_', '').isalnum(): col = 'project_id'
        conditions.append(f"{col} LIKE :search")
        params['search'] = f"%{search}%"
    if table_name == 'dwd_carbon_emissions':
        if date_from:
            conditions.append("usage_date >= :date_from"); params['date_from'] = date_from
        if date_to:
            conditions.append("usage_date <= :date_to");   params['date_to'] = date_to
        if region:
            conditions.append("region = :region");         params['region'] = region
        if service:
            conditions.append("service = :service");       params['service'] = service
        if project_id:
            conditions.append("project_id = :project_id"); params['project_id'] = project_id
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    order_clause = f"ORDER BY {sort_by} {'ASC' if order == 'asc' else 'DESC'}" if sort_by else "ORDER BY id DESC"
    total = query_db_params(f"SELECT COUNT(*) as total FROM {table_name} {where}", params)[0]['total']
    data  = query_db_params(f"SELECT * FROM {table_name} {where} {order_clause} LIMIT {size} OFFSET {offset}", params)
    cols  = list(data[0].keys()) if data else []
    return {"items": data, "total": total, "page": page, "size": size, "total_pages": math.ceil(total / size), "columns": cols}


@app.post("/api/data/emissions")
def create_emission(usage_date: str = Form(...), project_id: str = Form(...), service: str = Form(...),
                    region: str = Form(...), usage_amount: float = Form(...), carbon_emissions_kg: float = Form(...),
                    cost_usd: float = Form(0.0), current_user: str = Form(None)):
    """新增碳排放记录，仅管理员可操作（权限校验后写入 dwd_carbon_emissions）。"""
    if not current_user or not check_permission(current_user, 'admin'): raise HTTPException(403, "权限不足")
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO dwd_carbon_emissions (usage_date,project_id,service,region,usage_amount,carbon_emissions_kg,cost_usd) VALUES (:d,:p,:s,:r,:u,:c,:cu)"),
            {"d": usage_date, "p": project_id, "s": service, "r": region, "u": usage_amount, "c": carbon_emissions_kg, "cu": cost_usd})
        conn.commit()
    return {"msg": "新增成功"}


@app.put("/api/data/emissions/{item_id}")
def update_emission(item_id: int, usage_date: str = Form(...), project_id: str = Form(...), service: str = Form(...),
                    region: str = Form(...), usage_amount: float = Form(...), carbon_emissions_kg: float = Form(...),
                    cost_usd: float = Form(0.0), current_user: str = Form(None)):
    """修改指定 id 的碳排放记录，仅管理员可操作。"""
    if not current_user or not check_permission(current_user, 'admin'): raise HTTPException(403, "权限不足")
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE dwd_carbon_emissions SET usage_date=:d,project_id=:p,service=:s,region=:r,usage_amount=:u,carbon_emissions_kg=:c,cost_usd=:cu WHERE id=:id"),
            {"d": usage_date, "p": project_id, "s": service, "r": region, "u": usage_amount, "c": carbon_emissions_kg, "cu": cost_usd, "id": item_id})
        conn.commit()
    return {"msg": "修改成功"}


@app.delete("/api/data/emissions/{item_id}")
def delete_emission(item_id: int, current_user: Optional[str] = None):
    """删除指定 id 的碳排放记录（物理删除），仅管理员可操作。"""
    if not current_user or not check_permission(current_user, 'admin'): raise HTTPException(403, "权限不足")
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM dwd_carbon_emissions WHERE id = :id"), {"id": item_id})
        conn.commit()
    return {"msg": "删除成功"}


# ==============================================================================
# MODULE 16: 用户管理 API
# 路由: GET/POST/PUT/DELETE /api/users/*
#        GET /api/user/info | GET/PUT /api/profile/{username}
# ==============================================================================
def _normalize_user_role(role: Optional[str]) -> str:
    """
    规范化角色字符串，防止非法角色值写入数据库。
    只接受 'admin'（不区分大小写），其他任何值统一归为 'user'。
    """
    r = (role or 'user').strip().lower()
    return 'admin' if r == 'admin' else 'user'


@app.get("/api/users")
def get_users(search: Optional[str] = None, page: int = 1, size: int = 10):
    """
    分页查询用户列表（不返回 password_hash）。
    search 参数同时匹配 username / full_name / email 三个字段（LIKE 模糊搜索）。
    返回: items / users（兼容旧字段名）/ total / page / size / total_pages
    """
    offset = (page - 1) * size
    where_clause = "WHERE username LIKE :search OR full_name LIKE :search OR email LIKE :search" if search else ""
    sql_base = f"SELECT id, username, full_name, role, email, phone, department, position, created_at, avatar_url FROM sys_user {where_clause} ORDER BY id ASC LIMIT {size} OFFSET {offset}"
    count_sql = f"SELECT COUNT(*) as total FROM sys_user {where_clause}"
    if search:
        params = {"search": f"%{search}%"}
        users = query_db_params(sql_base, params)
        total_rows = query_db_params(count_sql, params)
    else:
        users = query_db(sql_base)
        total_rows = query_db(count_sql)

    total = int(total_rows[0]['total']) if total_rows else 0
    total_pages = math.ceil(total / size) if size > 0 else 1
    return {"items": users, "users": users, "total": total, "page": page, "size": size, "total_pages": total_pages}


@app.post("/api/users")
def create_user(username: str = Form(...), password: str = Form(...), full_name: str = Form("新用户"),
                role: str = Form("user"), email: Optional[str] = Form(None), phone: Optional[str] = Form(None),
                address: Optional[str] = Form(None), english_name: Optional[str] = Form(None),
                department: Optional[str] = Form(None), position: Optional[str] = Form(None),
                current_user: str = Form(...)):
    """
    管理员新增用户（仅限新增 role='user' 的普通用户，不允许通过此接口创建管理员）。
    密码使用 pbkdf2_sha256 哈希存储。
    """
    if not check_permission(current_user, 'admin'):
        raise HTTPException(403, "权限不足")
    if query_db(f"SELECT * FROM sys_user WHERE username = '{username}'"):
        raise HTTPException(400, "用户已存在")

    role_value = _normalize_user_role(role)
    if role_value != 'user':
        raise HTTPException(403, "管理员仅可新增普通用户")

    hashed = pwd_context.hash(password)
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO sys_user (username, password_hash, full_name, role, email, phone, address, english_name, department, position) "
            "VALUES (:u, :p, :f, :r, :e, :ph, :a, :en, :d, :pos)"
        ), {
            "u": username,
            "p": hashed,
            "f": full_name,
            "r": role_value,
            "e": email,
            "ph": phone,
            "a": address,
            "en": english_name,
            "d": department,
            "pos": position
        })
        conn.commit()
    return {"msg": "用户创建成功"}


@app.delete("/api/users/{user_id}")
def delete_user(user_id: int, current_user: str = Form(...)):
    """
    管理员删除用户（物理删除，谨慎操作）。
    安全约束：
    1. 只允许删除 role='user' 的普通用户，无法删除管理员。
    2. 不允许删除自己（current_user == target.username 时拒绝）。
    """
    if not check_permission(current_user, 'admin'):
        raise HTTPException(403, "权限不足")

    target = query_db(f"SELECT username, role FROM sys_user WHERE id = {user_id}")
    if not target:
        raise HTTPException(404, "用户不存在")
    if target[0]['username'] == current_user:
        raise HTTPException(400, "不能删除自己")
    if _normalize_user_role(target[0].get('role')) != 'user':
        raise HTTPException(403, "仅可删除普通用户")

    with engine.connect() as conn:
        conn.execute(text("DELETE FROM sys_user WHERE id = :id"), {"id": user_id})
        conn.commit()
    return {"msg": "用户删除成功"}


@app.get("/api/users/{user_id}")
def get_user_detail(user_id: int, current_user: str = Query(...)):
    if not check_permission(current_user, 'admin'): raise HTTPException(403, "权限不足")
    res = query_db(f"SELECT id, username, full_name, role, email, phone, address, english_name, department, position, avatar_url, created_at FROM sys_user WHERE id = {user_id}")
    if not res: raise HTTPException(404, "用户不存在")
    return res[0]


@app.put("/api/users/{user_id}")
def update_user(user_id: int,
                username: Optional[str] = Form(None),
                # 以下字段均为可选，只传需要修改的字段即可
                full_name: Optional[str] = Form(None),
                email: Optional[str] = Form(None),
                phone: Optional[str] = Form(None),
                address: Optional[str] = Form(None),
                english_name: Optional[str] = Form(None),
                department: Optional[str] = Form(None),
                position: Optional[str] = Form(None),
                role: Optional[str] = Form(None),
                password: Optional[str] = Form(None),
                current_user: str = Form(...)):
    """
    管理员修改用户信息（仅限普通用户）。
    - 支持部分更新：只传要改的字段，未传字段保持不变（动态 SET 子句）。
    - 如果传了 password 且不为空，则重新哈希后更新 password_hash。
    - 不允许将 role 修改为 admin（防止权限提升）。
    """
    if not check_permission(current_user, 'admin'):
        raise HTTPException(403, "权限不足")

    target = query_db(f"SELECT username, role FROM sys_user WHERE id = {user_id}")
    if not target:
        raise HTTPException(404, "用户不存在")

    target_role = _normalize_user_role(target[0].get('role'))
    if target_role != 'user':
        raise HTTPException(403, "仅可修改普通用户")

    fields = []
    params = {"id": user_id}
    if username is not None:
        fields.append("username = :username")
        params["username"] = username
    if full_name is not None:
        fields.append("full_name = :full_name")
        params["full_name"] = full_name
    if email is not None:
        fields.append("email = :email")
        params["email"] = email
    if phone is not None:
        fields.append("phone = :phone")
        params["phone"] = phone
    if address is not None:
        fields.append("address = :address")
        params["address"] = address
    if english_name is not None:
        fields.append("english_name = :english_name")
        params["english_name"] = english_name
    if department is not None:
        fields.append("department = :department")
        params["department"] = department
    if position is not None:
        fields.append("position = :position")
        params["position"] = position
    if role is not None:
        role_value = _normalize_user_role(role)
        if role_value != 'user':
            raise HTTPException(403, "仅可设置为普通用户")
        fields.append("role = :role")
        params["role"] = role_value
    if password is not None and password.strip():
        fields.append("password_hash = :password_hash")
        params["password_hash"] = pwd_context.hash(password)
    if not fields:
        return {"msg": "没有需要更新的内容"}
    sql = "UPDATE sys_user SET " + ", ".join(fields) + " WHERE id = :id"
    with engine.connect() as conn:
        conn.execute(text(sql), params)
        conn.commit()
    return {"msg": "用户更新成功"}


@app.get("/api/user/info")
def get_user_info(username: str = Query(...)):
    """
    获取当前登录用户的完整信息，含动态权限标志。
    - 移除 password_hash 字段，避免敏感信息泄露。
    - permissions 字段供前端判断是否显示管理入口。
    """
    res = query_db(f"SELECT * FROM sys_user WHERE username = '{username}'")
    if not res: raise HTTPException(404, "用户不存在")
    u = res[0]
    u['permissions'] = {'can_manage_users': u['role'] == 'admin', 'can_manage_data': u['role'] != 'user',
                        'can_crud_emissions': u['role'] != 'user'}
    if 'password_hash' in u: del u['password_hash']
    return u


@app.put("/api/profile/{username}")
def update_profile(username: str, full_name: Optional[str] = Form(None), email: Optional[str] = Form(None), phone: Optional[str] = Form(None),
                   # 个人资料字段，用户只能修改自己；管理员可修改任何人
                   address: Optional[str] = Form(None), english_name: Optional[str] = Form(None),
                   department: Optional[str] = Form(None), position: Optional[str] = Form(None),
                   current_user: str = Form(...)):
    """
    更新个人资料（不含密码和角色）。
    权限规则: current_user == username（本人）或 admin 均可操作，其他用户 403。
    """
    if current_user != username and not check_permission(current_user, 'admin'): raise HTTPException(403,
                                                                                                     "只能修改自己的资料")
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE sys_user SET full_name=:f, email=:e, phone=:ph, address=:a, english_name=:en, department=:d, position=:pos WHERE username=:u"),
            {"f": full_name, "e": email, "ph": phone, "a": address, "en": english_name, "d": department, "pos": position,
             "u": username})
        conn.commit()
    return {"msg": "更新成功"}


@app.get("/api/profile/{username}")
def get_profile(username: str):
    res = query_db(f"SELECT * FROM sys_user WHERE username = '{username}'")
    if not res:
        return {}
    u = res[0]
    if 'password_hash' in u:
        del u['password_hash']
    return u


# ==============================================================================
# MODULE 17: 首页内容 API
# 路由: GET/POST/PUT/DELETE /api/home/images | papers | announcements
#        GET/POST/DELETE /api/home/comments
#        GET/POST/PUT/DELETE /api/home/pages | tech_tags | lang_stats
# ==============================================================================

# --- 图片库 API ---
@app.get("/api/home/images")
def list_images():
    return query_db("SELECT * FROM home_images WHERE is_active=1 ORDER BY sort_order ASC, id DESC")

@app.post("/api/home/images")
async def create_image(
    title: str = Form(""),
    description: str = Form(""),
    sort_order: int = Form(0),
    current_user: str = Form("admin"),
    file: UploadFile = File(None)
):
    url = ""
    if file and file.filename:
        ext = file.filename.rsplit('.', 1)[-1].lower()
        fname = f"img_{uuid.uuid4().hex[:8]}.{ext}"
        dest = os.path.join(AVATAR_DIR, fname)
        with open(dest, 'wb') as f:
            f.write(await file.read())
        url = f"/static/avatars/{fname}"
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO home_images (title, description, url, sort_order, created_by) VALUES (:t,:d,:u,:s,:c)"),
            {"t": title, "d": description, "u": url, "s": sort_order, "c": current_user})
        conn.commit()
    return {"msg": "上传成功", "url": url}

@app.put("/api/home/images/{img_id}")
def update_image(
    img_id: int,
    title: str = Form(""),
    description: str = Form(""),
    sort_order: int = Form(0)
):
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE home_images SET title=:t, description=:d, sort_order=:s WHERE id=:id"),
            {"t": title, "d": description, "s": sort_order, "id": img_id})
        conn.commit()
    return {"msg": "更新成功"}

@app.delete("/api/home/images/{img_id}")
def delete_image(img_id: int, current_user: str = Form("admin")):
    with engine.connect() as conn:
        conn.execute(text("UPDATE home_images SET is_active=0 WHERE id=:id"), {"id": img_id})
        conn.commit()
    return {"msg": "删除成功"}

# --- 论文库 API ---
@app.get("/api/home/papers")
def list_papers(page: int = 1, size: int = 10):
    offset = (page - 1) * size
    total = query_db("SELECT COUNT(*) as cnt FROM papers WHERE is_active=1")[0]['cnt']
    items = query_db(f"SELECT id,title,authors,abstract,keywords,journal,pub_year,cover_url,view_count,sort_order,created_at FROM papers WHERE is_active=1 ORDER BY sort_order ASC, id DESC LIMIT {size} OFFSET {offset}")
    return {"items": items, "total": total, "page": page, "total_pages": max(1, -(-total // size))}

@app.get("/api/home/papers/{paper_id}")
def get_paper(paper_id: int):
    res = query_db(f"SELECT * FROM papers WHERE id={paper_id} AND is_active=1")
    if not res:
        raise HTTPException(404, "论文不存在")
    # 增加浏览次数
    with engine.connect() as conn:
        conn.execute(text("UPDATE papers SET view_count=view_count+1 WHERE id=:id"), {"id": paper_id})
        conn.commit()
    return res[0]

@app.post("/api/home/papers")
async def create_paper(
    title: str = Form(...),
    authors: str = Form(""),
    abstract: str = Form(""),
    content: str = Form(""),
    keywords: str = Form(""),
    journal: str = Form(""),
    pub_year: int = Form(2024),
    doi: str = Form(""),
    sort_order: int = Form(0),
    current_user: str = Form("admin"),
    cover: UploadFile = File(None)
):
    cover_url = ""
    if cover and cover.filename:
        ext = cover.filename.rsplit('.', 1)[-1].lower()
        fname = f"paper_{uuid.uuid4().hex[:8]}.{ext}"
        dest = os.path.join(AVATAR_DIR, fname)
        with open(dest, 'wb') as f:
            f.write(await cover.read())
        cover_url = f"/static/avatars/{fname}"
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO papers (title,authors,abstract,content,keywords,journal,pub_year,doi,cover_url,sort_order,created_by) VALUES (:ti,:au,:ab,:co,:kw,:jo,:py,:doi,:cu,:so,:cb)"),
            {"ti":title,"au":authors,"ab":abstract,"co":content,"kw":keywords,"jo":journal,"py":pub_year,"doi":doi,"cu":cover_url,"so":sort_order,"cb":current_user})
        conn.commit()
    return {"msg": "创建成功"}

@app.put("/api/home/papers/{paper_id}")
def update_paper(
    paper_id: int,
    title: str = Form(...),
    authors: str = Form(""),
    abstract: str = Form(""),
    content: str = Form(""),
    keywords: str = Form(""),
    journal: str = Form(""),
    pub_year: int = Form(2024),
    doi: str = Form(""),
    sort_order: int = Form(0)
):
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE papers SET title=:ti,authors=:au,abstract=:ab,content=:co,keywords=:kw,journal=:jo,pub_year=:py,doi=:doi,sort_order=:so WHERE id=:id"),
            {"ti":title,"au":authors,"ab":abstract,"co":content,"kw":keywords,"jo":journal,"py":pub_year,"doi":doi,"so":sort_order,"id":paper_id})
        conn.commit()
    return {"msg": "更新成功"}

@app.delete("/api/home/papers/{paper_id}")
def delete_paper(paper_id: int):
    with engine.connect() as conn:
        conn.execute(text("UPDATE papers SET is_active=0 WHERE id=:id"), {"id": paper_id})
        conn.commit()
    return {"msg": "删除成功"}

# --- 公告 API ---
@app.get("/api/home/announcements")
def list_announcements():
    return query_db("SELECT * FROM announcements WHERE is_active=1 ORDER BY is_pinned DESC, id DESC")

@app.post("/api/home/announcements")
def create_announcement(
    title: str = Form(...),
    content: str = Form(...),
    type: str = Form("info"),
    is_pinned: int = Form(0),
    current_user: str = Form("admin")
):
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO announcements (title,content,`type`,is_pinned,created_by) VALUES (:t,:c,:tp,:p,:cb)"),
            {"t":title,"c":content,"tp":type,"p":is_pinned,"cb":current_user})
        conn.commit()
    return {"msg": "创建成功"}

@app.put("/api/home/announcements/{ann_id}")
def update_announcement(
    ann_id: int,
    title: str = Form(...),
    content: str = Form(...),
    type: str = Form("info"),
    is_pinned: int = Form(0)
):
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE announcements SET title=:t,content=:c,`type`=:tp,is_pinned=:p WHERE id=:id"),
            {"t":title,"c":content,"tp":type,"p":is_pinned,"id":ann_id})
        conn.commit()
    return {"msg": "更新成功"}

@app.delete("/api/home/announcements/{ann_id}")
def delete_announcement(ann_id: int):
    with engine.connect() as conn:
        conn.execute(text("UPDATE announcements SET is_active=0 WHERE id=:id"), {"id": ann_id})
        conn.commit()
    return {"msg": "删除成功"}

# --- 评论 API ---
@app.get("/api/home/comments")
def list_comments(target_type: str = "home", target_id: int = 0, page: int = 1, size: int = 50):
    offset = (page - 1) * size
    # target_type='all' 时查询所有类型评论（供后台管理使用）
    if target_type == 'all':
        total = query_db("SELECT COUNT(*) as cnt FROM comments WHERE is_active=1")[0]['cnt']
        items = query_db(f"SELECT * FROM comments WHERE is_active=1 ORDER BY id DESC LIMIT {size} OFFSET {offset}")
    else:
        total = query_db(f"SELECT COUNT(*) as cnt FROM comments WHERE target_type='{target_type}' AND target_id={target_id} AND is_active=1")[0]['cnt']
        items = query_db(f"SELECT * FROM comments WHERE target_type='{target_type}' AND target_id={target_id} AND is_active=1 ORDER BY id DESC LIMIT {size} OFFSET {offset}")
    return {"items": items, "total": total}

@app.post("/api/home/comments")
def create_comment(
    target_type: str = Form("home"),
    target_id: int = Form(0),
    username: str = Form(...),
    content: str = Form(...)
):
    if not content.strip():
        raise HTTPException(400, "评论内容不能为空")
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO comments (target_type,target_id,username,content) VALUES (:tt,:tid,:u,:c)"),
            {"tt":target_type,"tid":target_id,"u":username,"c":content})
        conn.commit()
    return {"msg": "评论成功"}

@app.delete("/api/home/comments/{cmt_id}")
def delete_comment(cmt_id: int):
    with engine.connect() as conn:
        conn.execute(text("UPDATE comments SET is_active=0 WHERE id=:id"), {"id": cmt_id})
        conn.commit()
    return {"msg": "删除成功"}


# --- 页面内容 API (scenarios / overview / features 等 CMS 条目) ---
def ensure_home_pages_table():
    """
    启动时确保 home_pages 表存在，并兼容旧版 MySQL（5.x 不支持 ADD COLUMN IF NOT EXISTS）。
    先 SHOW COLUMNS 获取当前列名，再按需 ALTER TABLE 追加缺失列，
    避免重复执行导致报错。
    """
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS home_pages (
                id INT AUTO_INCREMENT PRIMARY KEY,
                `key` VARCHAR(64) NOT NULL,
                title VARCHAR(255) NOT NULL,
                content TEXT,
                color VARCHAR(32) DEFAULT '#f97316',
                icon VARCHAR(128) DEFAULT '',
                image_url VARCHAR(512) DEFAULT '',
                sort_order INT DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))
        conn.commit()
    # 兼容旧版MySQL(5.x不支持ADD COLUMN IF NOT EXISTS)：先SHOW COLUMNS再按需ALTER
    try:
        from sqlalchemy import text as _text
        _existing = []
        with engine.connect() as _cc:
            _rows = _cc.execute(_text("SHOW COLUMNS FROM home_pages")).fetchall()
            _existing = [r[0] for r in _rows]
        _cols = [
            ("color",      "VARCHAR(32) NOT NULL DEFAULT '#f97316'"),
            ("icon",       "VARCHAR(128) NOT NULL DEFAULT ''"),
            ("image_url",  "VARCHAR(512) NOT NULL DEFAULT ''"),
            ("sort_order", "INT NOT NULL DEFAULT 0"),
        ]
        with engine.connect() as _cc2:
            for _col, _cdef in _cols:
                if _col not in _existing:
                    try:
                        _cc2.execute(_text(f"ALTER TABLE home_pages ADD COLUMN `{_col}` {_cdef}"))
                        _cc2.commit()
                        print(f"Added column {_col} to home_pages")
                    except Exception as _ce:
                        print(f"Add column {_col} failed: {_ce}")
    except Exception as _e:
        print(f"home_pages column check error: {_e}")

try:
    ensure_home_pages_table()
except Exception as e:
    print(f"home_pages table init: {e}")

@app.get("/api/home/pages")
def get_home_pages(key: str = ""):
    if key:
        return query_db(f"SELECT * FROM home_pages WHERE `key`='{key}' ORDER BY sort_order, id")
    return query_db("SELECT * FROM home_pages ORDER BY `key`, sort_order, id")

@app.post("/api/home/pages")
async def create_home_page_item(
    key: str = Form(...),
    title: str = Form(...),
    content: str = Form(""),
    color: str = Form("#f97316"),
    icon: str = Form(""),
    sort_order: int = Form(0),
    image: UploadFile = File(None)
):
    image_url = ""
    if image and image.filename:
        import uuid as _uuid, os as _os
        ext = _os.path.splitext(image.filename)[1].lower() or ".jpg"
        fname = f"page_{_uuid.uuid4().hex[:8]}{ext}"
        fpath = _os.path.join(AVATAR_DIR, fname)
        with open(fpath, "wb") as f:
            f.write(await image.read())
        image_url = f"/static/avatars/{fname}"
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO home_pages (`key`,title,content,color,icon,image_url,sort_order) "
            "VALUES (:k,:t,:c,:cl,:ic,:img,:s)"
        ), {"k":key,"t":title,"c":content,"cl":color,"ic":icon,"img":image_url,"s":sort_order})
        conn.commit()
    return {"msg": "创建成功"}

@app.put("/api/home/pages/{item_id}")
async def update_home_page_item(
    item_id: int,
    key: str = Form(...),
    title: str = Form(...),
    content: str = Form(""),
    color: str = Form("#f97316"),
    icon: str = Form(""),
    sort_order: int = Form(0),
    image: UploadFile = File(None)
):
    ex = query_db(f"SELECT image_url FROM home_pages WHERE id={item_id}")
    image_url = (ex[0].get("image_url") or "") if ex else ""
    if image and image.filename:
        import uuid as _uuid, os as _os
        ext = _os.path.splitext(image.filename)[1].lower() or ".jpg"
        fname = f"page_{_uuid.uuid4().hex[:8]}{ext}"
        fpath = _os.path.join(AVATAR_DIR, fname)
        with open(fpath, "wb") as f:
            f.write(await image.read())
        image_url = f"/static/avatars/{fname}"
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE home_pages SET `key`=:k,title=:t,content=:c,color=:cl,"
            "icon=:ic,image_url=:img,sort_order=:s WHERE id=:id"
        ), {"k":key,"t":title,"c":content,"cl":color,"ic":icon,"img":image_url,"s":sort_order,"id":item_id})
        conn.commit()
    return {"msg": "更新成功"}

@app.delete("/api/home/pages/{item_id}")
def delete_home_page_item(item_id: int):
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM home_pages WHERE id=:id"), {"id": item_id})
        conn.commit()
    return {"msg": "删除成功"}


# --- 技术标签 API ---
def ensure_tech_tags_table():
    """启动时确保 tech_tags 表（技术标签）存在。"""
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS tech_tags (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(128) NOT NULL,
                description VARCHAR(512) DEFAULT '',
                color VARCHAR(32) DEFAULT '#f97316',
                sort_order INT DEFAULT 0
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))
        conn.commit()

try:
    ensure_tech_tags_table()
except Exception as e:
    print(f"tech_tags table init: {e}")

@app.get("/api/home/tech_tags")
def get_tech_tags():
    return query_db("SELECT * FROM tech_tags ORDER BY sort_order, id")

@app.post("/api/home/tech_tags")
def create_tech_tag(
    name: str = Form(...),
    description: str = Form(""),
    color: str = Form("#f97316"),
    sort_order: int = Form(0)
):
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO tech_tags (name,description,color,sort_order) VALUES (:n,:d,:c,:s)"
        ), {"n": name, "d": description, "c": color, "s": sort_order})
        conn.commit()
    return {"msg": "创建成功"}

@app.put("/api/home/tech_tags/{tag_id}")
def update_tech_tag(
    tag_id: int,
    name: str = Form(...),
    description: str = Form(""),
    color: str = Form("#f97316"),
    sort_order: int = Form(0)
):
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE tech_tags SET name=:n,description=:d,color=:c,sort_order=:s WHERE id=:id"
        ), {"n": name, "d": description, "c": color, "s": sort_order, "id": tag_id})
        conn.commit()
    return {"msg": "更新成功"}

@app.delete("/api/home/tech_tags/{tag_id}")
def delete_tech_tag(tag_id: int):
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM tech_tags WHERE id=:id"), {"id": tag_id})
        conn.commit()
    return {"msg": "删除成功"}


# --- 语言统计 API ---
def ensure_lang_stats_table():
    """
    启动时确保 lang_stats 表（语言占比统计）存在，并在空表时插入默认数据。
    默认数据为 Python/HTML/JavaScript/CSS/Shell 五种语言的预设占比。
    """
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS lang_stats (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(64) NOT NULL,
                percentage FLOAT NOT NULL DEFAULT 0,
                color VARCHAR(32) DEFAULT '#f97316',
                sort_order INT DEFAULT 0
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))
        # seed defaults if empty
        cnt = conn.execute(text("SELECT COUNT(*) as c FROM lang_stats")).fetchone()
        if cnt[0] == 0:
            defaults = [
                ('Python', 54.2, '#90CAF9', 1),
                ('HTML', 28.6, '#FFCCBC', 2),
                ('JavaScript', 10.1, '#FFF9C4', 3),
                ('CSS', 5.3, '#D1C4E9', 4),
                ('Shell', 1.8, '#A5D6A7', 5),
            ]
            for n,p,clr,s in defaults:
                conn.execute(text(
                    "INSERT INTO lang_stats (name,percentage,color,sort_order) VALUES (:n,:p,:c,:s)"
                ), {"n":n,"p":p,"c":clr,"s":s})
        conn.commit()

try:
    ensure_lang_stats_table()
except Exception as e:
    print(f"lang_stats table init: {e}")

@app.get("/api/home/lang_stats")
def get_lang_stats():
    return query_db("SELECT * FROM lang_stats ORDER BY sort_order, percentage DESC")

@app.post("/api/home/lang_stats")
def create_lang_stat(
    name: str = Form(...),
    percentage: float = Form(...),
    color: str = Form("#f97316"),
    sort_order: int = Form(0)
):
    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO lang_stats (name,percentage,color,sort_order) VALUES (:n,:p,:c,:s)"
        ), {"n": name, "p": percentage, "c": color, "s": sort_order})
        conn.commit()
    return {"msg": "创建成功"}

@app.put("/api/home/lang_stats/{stat_id}")
def update_lang_stat(
    stat_id: int,
    name: str = Form(...),
    percentage: float = Form(...),
    color: str = Form("#f97316"),
    sort_order: int = Form(0)
):
    with engine.connect() as conn:
        conn.execute(text(
            "UPDATE lang_stats SET name=:n,percentage=:p,color=:c,sort_order=:s WHERE id=:id"
        ), {"n": name, "p": percentage, "c": color, "s": sort_order, "id": stat_id})
        conn.commit()
    return {"msg": "更新成功"}

@app.delete("/api/home/lang_stats/{stat_id}")
def delete_lang_stat(stat_id: int):
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM lang_stats WHERE id=:id"), {"id": stat_id})
        conn.commit()
    return {"msg": "删除成功"}


# ==============================================================================
# MODULE 18: 机器学习模型 API
# 路由: GET /api/model1/overview | default-form  POST /api/model1/recommend
#        GET /api/model2/overview | default-form  POST /api/model2/recommend
#        GET /api/model3/overview | default-form | default-lstm-form
#        POST /api/model3/lstm-predict | recommend
# ==============================================================================

# --- 模型1: 云资源碳排放优化推荐 ---
@app.get("/api/model1/overview")
def api_model1_overview():
    """返回模型1的功能说明、输入参数说明和输出字段说明（用于前端展示）。"""
    return model1_get_overview()


@app.get("/api/model1/default-form")
def api_model1_default_form():
    """返回模型1的默认表单填充值，方便用户快速体验推荐功能。"""
    return model1_get_default_form()


@app.post("/api/model1/recommend")
def api_model1_recommend(req: Model1RecommendRequest):
    """
    云资源碳排放优化推荐。
    根据 CPU/内存/网络等负载指标和优化目标，推荐低碳云资源配置方案（Top K）。
    业务逻辑封装在 model1_service.recommend()。
    """
    try:
        return model1_recommend(req.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"模型1推荐失败: {e}")


# --- 模型2: 企业碳中和路径规划推荐 ---
@app.get("/api/model2/overview")
def api_model2_overview():
    """返回模型2的功能说明（企业碳中和路径规划）。"""
    return model2_get_overview()


@app.get("/api/model2/default-form")
def api_model2_default_form():
    """返回模型2的默认表单值（行业/公司规模/预算等）。"""
    return model2_get_default_form()


@app.post("/api/model2/recommend")
def api_model2_recommend(req: Model2RecommendRequest):
    """
    企业碳中和路径规划推荐。
    根据企业规模、行业、预算和当前碳排放状况，生成多阶段减碳行动路径和预期效果。
    业务逻辑封装在 model2_service.recommend()。
    """
    try:
        return model2_recommend(req.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"模型2推荐失败: {e}")


# --- 模型3: 碳感知工作负载调度推荐 (含 LSTM 预测) ---
@app.get("/api/model3/overview")
def api_model3_overview():
    """返回模型3的功能说明（碳感知调度 + LSTM 碳强度预测）。"""
    return model3_get_overview()


@app.get("/api/model3/default-form")
def api_model3_default_form():
    """返回模型3调度推荐的默认表单值（任务类型/区域/负载等）。"""
    return model3_get_default_form()


@app.get("/api/model3/default-lstm-form")
def api_model3_default_lstm_form():
    """返回 LSTM 预测的默认表单值（region + hours_ago）。"""
    return model3_get_default_lstm_form()


@app.post("/api/model3/lstm-predict")
def api_model3_lstm_predict(req: Model3LstmRequest):
    """
    LSTM 区域碳强度预测。
    基于指定区域过去 N 小时的历史碳强度序列，预测未来碳强度趋势。
    业务逻辑封装在 model3_service.predict_lstm()。
    """
    try:
        return model3_predict_lstm(req.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"LSTM预测失败: {e}")


@app.post("/api/model3/recommend")
def api_model3_recommend(req: Model3RecommendRequest):
    """
    碳感知工作负载调度推荐。
    综合任务特征（类型/优先级/可延迟性）和区域当前碳强度/电价，
    给出最优调度时间窗口和区域建议。
    业务逻辑封装在 model3_service.recommend()。
    """
    try:
        return model3_recommend(req.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"模型3推荐失败: {e}")


if __name__ == "__main__":
    import uvicorn

    print("🚀 Carbon System V8 (Ultimate Edition) Started...")
    uvicorn.run(app, host="localhost", port=8000)
