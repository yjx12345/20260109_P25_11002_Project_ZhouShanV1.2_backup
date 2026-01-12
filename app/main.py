import sys
import os

# --- 新增代码开始 ---
# 获取当前文件的目录 (app/)
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (bridge_disease_pipeline/)，即当前目录的上一级
project_root = os.path.dirname(current_dir)
# 将根目录加入 sys.path
sys.path.append(project_root)
# --- 新增代码结束 ---

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.endpoints import router as api_router
from app.core.config import settings
from app.core.logging_setup import setup_logging

# 1. 在 App 创建前初始化日志
setup_logging()

# 初始化 FastAPI 应用
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION, # v1.0
    description="舟山大桥病害识别系统后端 API"
)

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(api_router)

@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION
    }

if __name__ == "__main__":
    import uvicorn
    # uvicorn.run(app, host="0.0.0.0", port=8000)
    uvicorn.run(app, host="0.0.0.0", port=12348)
    # uvicorn.run(app, host="10.14.197.84", port=12345)