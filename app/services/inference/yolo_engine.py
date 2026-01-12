import logging
import numpy as np
from typing import List, Dict, Any
from collections import Counter
from ultralytics import YOLO
from app.core.config import settings

logger = logging.getLogger(__name__)


# @功能描述: 封装 YOLOv8/v10 检测模型。
class YOLOEngine:

    def __init__(self):
        self.model_path = settings.YOLO_MODEL_PATH
        self.model = self._load_model()

    def _load_model(self):
        try:
            logger.info(f"[YOLOEngine] 正在加载模型: {self.model_path}")
            model = YOLO(self.model_path)
            logger.info("[YOLOEngine] ✅ 模型加载成功")
            return model
        except Exception as e:
            logger.error(f"[YOLOEngine] ❌ 模型加载失败: {e}")
            raise RuntimeError(f"YOLO Init Failed: {e}")

    def detect(self, image_input: Any, conf_thres: float = 0.25) -> List[Dict[str, Any]]:
        results = []
        try:
            logger.debug(f"[YOLOEngine] 开始推理 (conf={conf_thres})...")
            # imgsz=1984 是针对高分辨率裂缝图像的经验值
            preds = self.model(image_input, conf=conf_thres, imgsz=1984, verbose=False)

            if not preds:
                logger.info("[YOLOEngine] 未检测到任何目标")
                return results

            res = preds[0]

            # 类别统计，方便调试日志
            cls_counter = Counter()

            for box in res.boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())

                class_name = settings.CLASS_ID_MAP.get(cls_id, res.names.get(cls_id, f"unknown_{cls_id}"))
                cls_counter[class_name] += 1

                detection = {
                    "class_id": cls_id,
                    "class_name": class_name,
                    "confidence": round(conf, 4),
                    "bbox": xyxy,
                    "geometry_type": "box"
                }
                results.append(detection)

            # 输出统计日志
            summary = ", ".join([f"{k}:{v}" for k, v in cls_counter.items()])
            logger.info(f"[YOLOEngine] 检测完成 | 总数: {len(results)} | 详情: [{summary}]")

        except Exception as e:
            logger.error(f"[YOLOEngine] 推理过程发生异常: {e}", exc_info=True)

        return results