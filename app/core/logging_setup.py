import os
import sys
import logging
from logging.handlers import RotatingFileHandler
from app.core.config import settings


def setup_logging():
    # 1. 确保日志目录存在
    log_dir = os.path.join(settings.BASE_DIR, "logs")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 2. 定义日志格式
    # 格式示例: 2025-12-30 12:00:01 | INFO | pipeline_service.py:45 | [Task-ID] 消息内容
    log_format = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-7s | %(filename)s:%(lineno)d | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 3. 获取根日志记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # 清除旧的 handlers 防止重复打印
    if root_logger.handlers:
        root_logger.handlers = []

    # 4. Handler 1: 控制台输出 (Stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)
    console_handler.setLevel(logging.INFO)
    root_logger.addHandler(console_handler)

    # 5. Handler 2: 文件输出 (Rotating File)
    # 每天一个文件，或者按大小切割 (这里用按大小 10MB，保留 10 个备份)
    file_handler = RotatingFileHandler(
        filename=os.path.join(log_dir, "app.log"),
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=10,
        encoding='utf-8'
    )
    file_handler.setFormatter(log_format)
    file_handler.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)

    # 6. 专门设置第三方库的日志级别，防止刷屏
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # 记录一条启动日志
    logging.info(">>> 全局日志系统初始化完成 <<<")