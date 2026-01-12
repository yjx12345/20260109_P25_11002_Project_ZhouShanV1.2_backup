import logging
import os
import cv2
import numpy as np
import torch
import time
import sys
import traceback  # [Add] 用于打印完整堆栈
from torchvision import transforms
from PIL import Image
from typing import List, Dict, Any

# -----------------------------------------------------------
# [Fix] 动态添加项目根目录到 sys.path
# 解决在不同目录下运行脚本导致无法找到 crack_utils 的问题
from pathlib import Path

# 当前文件: app/services/inference/crack_engine.py
# 向上回溯4级找到项目根目录 (bridge_disease_pipeline/)
ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))
    # print(f"[Debug] Added root to path: {ROOT_DIR}")
# -----------------------------------------------------------

from app.core.config import settings
from app.utils.geometry import clamp

# [Fix] 提早初始化 Logger，确保在 import 阶段报错能被记录
logger = logging.getLogger(__name__)

try:
    from crack.utils.deeplab import DeepLab
except ImportError:
    DeepLab = None

try:
    # 尝试导入 crack_utils
    # 注意: 该库依赖 cupy, scipy, scikit-image 等
    from crack_utils.utils import (
        filtering, Short_Crack_Connection_cupy, crop_contour_regions,
        sort_by_rectangle_area, wide_band_width_measurement_cupy,
        curve_fitting, calculate_crack_lengths
    )

    HAS_CRACK_UTILS = True
    logger.info("✅ crack_utils 模块导入成功 (高级后处理模式已激活)")
except ImportError as e:
    # [Fix] 打印完整堆栈，精准定位是哪个依赖包出了问题
    logger.error(f"⚠️ 无法导入 crack_utils: {e}")
    logger.error("============= 导入错误堆栈 (Traceback) =============")
    logger.error(traceback.format_exc())
    logger.error("====================================================")
    HAS_CRACK_UTILS = False


class CrackEngine:

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.crop_size = 512
        logger.info(f"[CrackEngine] 初始化中... Device: {self.device}")

        self.model = self._load_model()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

    def _load_model(self):
        if DeepLab is None:
            logger.error("[CrackEngine] ❌ 无法导入 DeepLab 模块")
            return None

        checkpoint_path = settings.DEEPLAB_MODEL_PATH
        if not os.path.exists(checkpoint_path):
            logger.error(f"[CrackEngine] ❌ 权重文件不存在: {checkpoint_path}")
            return None

        try:
            model = DeepLab(num_classes=2, backbone='mobilenet', output_stride=16, sync_bn=False, freeze_bn=False)
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint['state_dict'])
            model = model.to(self.device)
            model.eval()
            logger.info("[CrackEngine] ✅ DeepLab 模型加载成功")
            return model
        except Exception as e:
            logger.error(f"[CrackEngine] ❌ DeepLab 加载异常: {e}")
            return None

    def process(self, img_path: str, yolo_boxes: List[List[int]]) -> List[Dict[str, Any]]:
        if self.model is None or not yolo_boxes:
            return []

        t0 = time.time()

        img_bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        img_pil = Image.open(img_path).convert('RGB')
        width, height = img_pil.size

        # 1. DeepLab 全图推理 (获取原始 Mask)
        raw_mask = self._inference_sliding_window(img_pil, width, height)

        # === [调试功能] 保存原始分割结果 (RawMask) ===
        try:
            dir_name = os.path.dirname(img_path)
            file_name = os.path.basename(img_path)
            image_id = os.path.splitext(file_name)[0]
            raw_vis_path = os.path.join(dir_name, f"{image_id}_crack_pre.jpg")
            cv2.imwrite(raw_vis_path, raw_mask)
            logger.info(f"[CrackEngine] 原始分割 Mask (RawMask) 已保存: {os.path.basename(raw_vis_path)}")
        except Exception as e:
            logger.warning(f"[CrackEngine] 保存 RawMask 失败: {e}")

        # 2. 约束
        constrained_mask = self._apply_box_constraint(raw_mask, yolo_boxes, width, height)

        # 3. 后处理
        if HAS_CRACK_UTILS:
            results = self._advanced_post_process(img_bgr, constrained_mask)
        else:
            logger.warning("[CrackEngine] crack_utils 不可用，使用基础后处理")
            results = self._basic_post_process(constrained_mask)

        logger.debug(f"[CrackEngine] 单图处理耗时: {time.time() - t0:.3f}s")
        return results

    def _inference_sliding_window(self, img_pil: Image.Image, w: int, h: int) -> np.ndarray:
        full_mask = np.zeros((h, w), dtype=np.float32)
        crop_size = self.crop_size

        with torch.no_grad():
            for y in range(0, h, crop_size):
                for x in range(0, w, crop_size):
                    x_end = min(x + crop_size, w)
                    y_end = min(y + crop_size, h)
                    crop_img = img_pil.crop((x, y, x_end, y_end))
                    if crop_img.size[0] == 0 or crop_img.size[1] == 0: continue
                    tensor = self.transform(crop_img).unsqueeze(0).float().to(self.device)
                    output = self.model(tensor)
                    pred = np.argmax(output.data.cpu().numpy(), axis=1)[0, :, :]
                    full_mask[y:y_end, x:x_end] = pred
        return (full_mask * 255).astype(np.uint8)

    def _apply_box_constraint(self, mask: np.ndarray, boxes: List[List[int]], w: int, h: int) -> np.ndarray:
        box_mask = np.zeros_like(mask)
        pad = settings.CRACK_BOX_PADDING
        for box in boxes:
            x1, y1, x2, y2 = box
            safe_x1 = clamp(x1 - pad, 0, w)
            safe_y1 = clamp(y1 - pad, 0, h)
            safe_x2 = clamp(x2 + pad, 0, w)
            safe_y2 = clamp(y2 + pad, 0, h)
            box_mask[safe_y1:safe_y2, safe_x1:safe_x2] = 255
        return cv2.bitwise_and(mask, box_mask)

    def _advanced_post_process(self, img_bgr: np.ndarray, mask: np.ndarray) -> List[Dict[str, Any]]:
        results = []
        try:
            filter_res = filtering(
                original_image=mask, coarse_extension_length=30, coarse_line_width=5, coarse_angle_max_diff=60,
                precise_extension_length=200, precise_line_width=5, precise_angle_max_diff=10,
                early_line_coverage_width=3, early_min_coverage_ratio=0.75,
                final_line_coverage_width=5, final_min_coverage_ratio=0.6,
                connect_kernel_size=3, small_area_threshold=settings.CROP_AREA_THRESHOLD,
                medium_area_threshold=8000, large_area_use_grid=True,
                final_small_area_threshold=500, final_medium_area_threshold=5000, final_large_area_threshold=15000,
                second_filter_area_threshold=200, second_filter_region_count_threshold=15
            )
            processed_mask = filter_res['final_mask']

            gray_conn = cv2.cvtColor(processed_mask, cv2.COLOR_BGR2GRAY) if len(
                processed_mask.shape) == 3 else processed_mask
            _, bin_conn = cv2.threshold(gray_conn, 200, 255, cv2.THRESH_BINARY)
            conn_res = Short_Crack_Connection_cupy(input_image=processed_mask, min_area=200, connection_threshold=200)

            img_crops, mask_crops, rects = crop_contour_regions(conn_res, img_bgr, mask,
                                                                area_threshold=settings.CROP_AREA_THRESHOLD)
            img_crops, mask_crops, rects = sort_by_rectangle_area(img_crops, mask_crops, rects)

            if len(rects) > 0:
                logger.debug(f"[CrackEngine] 发现 {len(rects)} 个潜在裂缝区域")

            for i in range(len(rects)):
                rect = rects[i]
                x_min, x_max, y_min, y_max = rect
                _, max_w, avg_w, _ = wide_band_width_measurement_cupy(
                    original_path=img_crops[i], binary_path=mask_crops[i],
                    width_threshold=3, small_width_ratio=0.8, large_width_ratio=0.5
                )

                fit_res = curve_fitting(
                    input_path=Short_Crack_Connection_cupy(input_image=mask_crops[i], min_area=1,
                                                           connection_threshold=30, line_width=5),
                    line_width=int(round(avg_w)), min_area_1=100, y_threshold_1=300, x_threshold_1=300
                )
                curve = fit_res['result_only_curve']
                lengths = calculate_crack_lengths(curve)
                total_len = sum(lengths) if lengths else 0.0

                if total_len < settings.MIN_CRACK_LENGTH_PIXELS: continue

                skel_pts = []
                if curve is not None:
                    if len(curve.shape) == 3: curve = cv2.cvtColor(curve, cv2.COLOR_BGR2GRAY)
                    pts_yx = np.argwhere(curve > 0)
                    for pt in pts_yx:
                        skel_pts.append([int(x_min + pt[1]), int(y_min + pt[0])])
                if len(skel_pts) > 200: skel_pts = skel_pts[::(len(skel_pts) // 200)]

                results.append({
                    "class_id": 1,
                    "class_name": "concrete_crack",
                    "bbox": [int(x_min), int(y_min), int(x_max), int(y_max)],  # Safe
                    "geometry_type": "line",
                    "measurements": {
                        "length_pixels": round(total_len, 2),
                        "max_width_pixels": round(max_w, 2),
                        "avg_width_pixels": round(avg_w, 2),
                        "count": 1
                    },
                    "skeleton_points": skel_pts
                })

        except Exception as e:
            logger.error(f"[CrackEngine] crack_utils 后处理异常: {e}", exc_info=True)
        return results

    def _basic_post_process(self, mask: np.ndarray) -> List[Dict[str, Any]]:
        # 基础回退逻辑 (解决 JSON 序列化报错)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        results = []
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] < settings.MIN_CRACK_LENGTH_PIXELS: continue

            # stats 包含的是 numpy.int32，必须显式转换为 int
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])

            results.append({
                "class_id": 1,
                "class_name": "concrete_crack",
                "bbox": [x, y, x + w, y + h],  # 已转换为 int
                "geometry_type": "line",
                "measurements": {
                    "length_pixels": float(w),  # 显式转 float
                    "max_width_pixels": 0.0,
                    "count": 1
                },
                "skeleton_points": []
            })
        return results