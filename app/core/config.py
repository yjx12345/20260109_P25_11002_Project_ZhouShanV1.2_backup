import os
from typing import Dict, List

# 适配 Pydantic v2: BaseSettings 被移到了 pydantic_settings 包
try:
    from pydantic_settings import BaseSettings
except ImportError:
    # 回退逻辑: 如果是 Pydantic v1，或者未安装 pydantic-settings 但环境允许
    try:
        from pydantic import BaseSettings
    except ImportError:
        raise ImportError(
            "未能导入 BaseSettings。如果您使用的是 Pydantic v2，请运行 `pip install pydantic-settings`。"
        )


class Settings(BaseSettings):
    # ================= 项目基础信息 =================
    PROJECT_NAME: str = "舟山病害识别工程服务"
    VERSION: str = "v1.0"
    API_V1_STR: str = "/api/v1"
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # ================= 模型路径配置 =================
    # 建议使用绝对路径或基于 BASE_DIR 的路径
    YOLO_MODEL_PATH: str = os.path.join(BASE_DIR, "models", "1230", "damege_detector_epoches300.pt")
    DEEPLAB_MODEL_PATH: str = os.path.join(BASE_DIR, "models", "1230", "crack_model.pth.tar")

    # ================= 外部服务接口 =================
    # 数据服务器接收结果的接口
    DATA_SERVER_URL: str = os.getenv(
        "DATA_SERVER_URL",
        # "http://192.168.20.201:30754/sysapi/Task/writeDiseaseData"
        "http://119.36.93.100:9567/sysapi/Task/writeDiseaseData"
    )

    # 文件服务器 (MinIO) 配置
    FILE_SERVER_BASE_IP: str = os.getenv("FILE_SERVER_BASE_IP", "119.36.93.101:18101")

    # 上传接口
    FILE_SERVER_UPLOAD_URL: str = f"http://{FILE_SERVER_BASE_IP}/api/minio/upload"
    # 获取预签名URL接口
    FILE_SERVER_GET_URL: str = f"http://{FILE_SERVER_BASE_IP}/api/MinIO/getpresignedurl"

    DEFAULT_BUCKET_NAME: str = os.getenv("DEFAULT_BUCKET_NAME", "ZhouShan2025")

    # ================= 可视化配置 =================
    # 字体路径：优先使用项目根目录下的 SimHei.ttf
    FONT_PATH: str = os.path.join(BASE_DIR, "SimHei.ttf")
    VIS_MASK_ALPHA: float = 0.4

    # ================= 核心业务逻辑阈值 (v1.5 核心) =================

    # [空间逻辑] 锚固区判定
    ANCHORAGE_EXPANSION_RATIO: float = 0.5  # 锚固区向外扩充 50% 用于判定 (原0.15)
    SPATIAL_IOA_THRESHOLD: float = 0.05     # 病害面积有 5% 在锚固区内即归属

    # [裂缝引擎]
    CRACK_BOX_PADDING: int = 10        # YOLO框与DeepLab求交集时的安全外扩像素
    MIN_CRACK_LENGTH_PIXELS: int = 20  # 过滤掉小于20像素的碎裂缝
    CROP_AREA_THRESHOLD: int = 2000    # 裂缝后处理裁剪面积阈值

    # [SAM 引擎]
    MIN_MASK_AREA_PIXELS: int = 1000     # SAM生成过小的碎片过滤掉
    SAM_BATCH_SIZE: int = 4            # 防止显存溢出 (原8改4)

    # ================= ID 映射表 (Class Mapping) =================
    # 对应 YOLO 模型的输出 ID (English Key for Logic)
    CLASS_ID_MAP: Dict[int, str] = {
        0: "anchorage_zone",          # 伸缩缝及锚固区
        1: "concrete_crack",          # 混凝土裂缝
        2: "concrete_rebar",          # 混凝土露筋
        3: "concrete_spalling",       # 混凝土破损
        4: "expansion_joint_damage",  # 伸缩缝损坏
        5: "pavement_pothole",        # 路桥面坑槽
        6: "steel_rust",              # 钢结构锈蚀
        7: "steel_spalling",          # 钢结构涂层脱落
        8: "bolt_lose",               # 高强螺栓脱落
        9: "bolt"
    }

    # 中文映射表 (用于可视化展示)
    CLASS_ID_MAP_CHINESE: Dict[int, str] = {
        0: "伸缩缝及锚固区",
        1: "混凝土裂缝",
        2: "混凝土露筋",
        3: "混凝土破损",
        4: "伸缩缝损坏",
        5: "路桥面坑槽",
        6: "钢结构锈蚀",
        7: "钢结构涂层脱落",
        8: "高强螺栓脱落",
        9: "正常螺栓"
    }

    # ================= 分流组定义 =================
    # 用于 Pipeline 分发
    # SAM组: [2, 3, 4, 5, 6, 7] (注意: 8 bolt_lose 去了 Direct组)
    SAM_TARGET_IDS: List[int] = [2, 3, 4, 5, 6, 7]
    CRACK_TARGET_IDS: List[int] = [1]

    class Config:
        case_sensitive = True
        env_file = ".env"


# 单例模式
settings = Settings()