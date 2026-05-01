from fastapi import FastAPI, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse  # [新增] 用于返回 HTML 文件
from sqlalchemy import create_engine, text
from datetime import datetime
import uvicorn
import pandas as pd
import os  # [新增] 用于路径处理

# ==========================================
# ⚙️ 数据库配置 (保持与主项目一致)
# ==========================================
VM_IP = '192.168.19.100'
DB_USER = 'root'
DB_PASS = '123456'
DB_PORT = '3306'
DB_NAME = 'carbon_db'

DATABASE_URL = f"mysql+pymysql://{DB_USER}:{DB_PASS}@{VM_IP}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"

app = FastAPI(title="Project Progress Tracker API")

# 允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 数据库连接引擎
try:
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    print(f"✅ Successfully connected to database: {DB_NAME}")
except Exception as e:
    print(f"❌ Database connection failed: {e}")


# ==========================================
# 🛠️ 辅助函数
# ==========================================
def query_db(sql):
    try:
        df = pd.read_sql(sql, engine)
        df = df.where(pd.notnull(df), None)
        # 转换时间格式为字符串，避免 JSON 序列化错误
        if 'completed_at' in df.columns:
            df['completed_at'] = df['completed_at'].astype(str).replace('None', None)
        if 'created_at' in df.columns:
            df['created_at'] = df['created_at'].astype(str).replace('None', None)
        return df.to_dict(orient='records')
    except Exception as e:
        print(f"SQL Error: {e}")
        return []


# ==========================================
# 🚀 API 接口
# ==========================================

# [核心修改] 根路径现在直接返回 static/todo_list.html 页面
@app.get("/")
def root():
    # 获取当前脚本所在的目录 (.../backend/app/api)
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # [修改] 指向 static 子目录下的 todo_list.html
    html_path = os.path.join(base_dir, "static", "todo_list.html")

    if os.path.exists(html_path):
        return FileResponse(html_path)
    else:
        # 如果找不到文件，提示错误，并打印尝试寻找的路径以便调试
        return {
            "error": "todo_list.html not found.",
            "searched_path": html_path,
            "hint": "Please make sure 'todo_list.html' is inside the 'static' folder next to 'todo_api.py'."
        }


# 1. 获取所有任务
@app.get("/api/todos")
def get_todos():
    # [修改] ORDER BY is_completed DESC: 让已完成(1)排在最前面，未完成(0)在后面
    sql = "SELECT * FROM sys_todo_tasks ORDER BY is_completed DESC, category ASC, id ASC"
    return query_db(sql)


# 2. 添加新任务
@app.post("/api/todos")
def add_todo(category: str = Form(...), title: str = Form(...), description: str = Form(...)):
    try:
        with engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO sys_todo_tasks (category, title, description, is_completed) 
                VALUES (:c, :t, :d, 0)
            """), {"c": category, "t": title, "d": description})
            conn.commit()
        return {"msg": "Task added successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 3. 切换任务状态 (打钩/取消)
@app.put("/api/todos/{id}/toggle")
def toggle_todo(id: int):
    # 先查询当前状态
    tasks = query_db(f"SELECT is_completed FROM sys_todo_tasks WHERE id={id}")
    if not tasks:
        raise HTTPException(status_code=404, detail="Task not found")

    current_status = tasks[0]['is_completed']
    new_status = not current_status
    # 如果变为完成，记录当前时间；否则清空时间
    completed_at = datetime.now() if new_status else None

    try:
        with engine.connect() as conn:
            conn.execute(text("""
                UPDATE sys_todo_tasks 
                SET is_completed = :s, completed_at = :t 
                WHERE id = :id
            """), {"s": new_status, "t": completed_at, "id": id})
            conn.commit()
        return {
            "msg": "Status updated",
            "is_completed": new_status,
            "completed_at": str(completed_at) if completed_at else None
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 4. 删除任务
@app.delete("/api/todos/{id}")
def delete_todo(id: int):
    try:
        with engine.connect() as conn:
            conn.execute(text("DELETE FROM sys_todo_tasks WHERE id = :id"), {"id": id})
            conn.commit()
        return {"msg": "Task deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 5. 编辑任务内容
@app.put("/api/todos/{id}")
def update_todo(id: int, title: str = Form(...), description: str = Form(...)):
    try:
        with engine.connect() as conn:
            conn.execute(text("""
                UPDATE sys_todo_tasks 
                SET title = :t, description = :d 
                WHERE id = :id
            """), {"t": title, "d": description, "id": id})
            conn.commit()
        return {"msg": "Task updated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    print("🚀 Starting Independent Todo API on port 8001...")
    # 监听 0.0.0.0 允许外部访问，端口 8001
    uvicorn.run(app, host="localhost", port=8001)