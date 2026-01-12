import logging
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from app.core.config import settings

logger = logging.getLogger(__name__)


# @功能描述: 并查集数据结构，用于高效合并重叠区域。
class DSU:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_j] = root_i


# @功能描述: Mask 处理引擎。
#           职责:
#           1. 原子化: 将 SAM 输出的 bitmap 转换为 OpenCV 轮廓。
#           2. 过滤: 剔除噪点。
#           3. 合并: 使用 DSU 合并物理上重叠的同类病害。
class MaskProcessor:

    # @功能描述: 核心入口。
    # @参数:
    #   masks: SAM 输出的二值图列表。
    #   class_ids: 对应的类别ID。
    #   orig_shape: 原图尺寸 (h, w)。
    @staticmethod
    def process_masks(masks: List[np.ndarray], class_ids: List[int], orig_shape: Tuple[int, int]) -> List[
        Dict[str, Any]]:
        if not masks or len(masks) != len(class_ids):
            return []

        # 1. 原子化与初步过滤
        atomic_defects = MaskProcessor._atomize_and_filter(masks, class_ids)
        if not atomic_defects:
            return []

        # 2. 合并重叠区域
        merged_results = MaskProcessor._merge_overlapping(atomic_defects, orig_shape)

        return merged_results

    @staticmethod
    def _atomize_and_filter(masks: List[np.ndarray], class_ids: List[int]) -> List[Dict[str, Any]]:
        atomic_defects = []
        min_area = settings.MIN_MASK_AREA_PIXELS

        for i, mask in enumerate(masks):
            if np.sum(mask) == 0: continue

            mask_u8 = mask.astype(np.uint8)
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_area: continue

                # 必须至少是三角形
                if len(contour) >= 3:
                    bbox = cv2.boundingRect(contour)  # x, y, w, h
                    atomic_defects.append({
                        "cv_contour": contour,
                        "area": int(area),
                        "bbox_rect": bbox,
                        "class_id": class_ids[i]
                    })
        return atomic_defects

    @staticmethod
    def _merge_overlapping(defects: List[Dict[str, Any]], shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        num = len(defects)
        dsu = DSU(num)

        # 优化: 预先提取 BBox 以加速碰撞检测
        bboxes = [d['bbox_rect'] for d in defects]

        # 两两比较
        for i in range(num):
            for j in range(i + 1, num):
                # 规则1: 不同类不合并
                if defects[i]['class_id'] != defects[j]['class_id']:
                    continue

                # 规则2: Box 不重叠则 Mask 必不重叠 (快速剪枝)
                xi, yi, wi, hi = bboxes[i]
                xj, yj, wj, hj = bboxes[j]

                # 判断矩形是否有交集
                if (xi + wi < xj) or (xj + wj < xi) or (yi + hi < yj) or (yj + hj < yi):
                    continue

                # 规则3: 精细像素检测
                # 在全黑画布上绘制两个轮廓，检测是否有 AND 像素
                # 优化: 仅在相交区域的小画布上绘制，但为代码简洁性，此处使用全图掩膜
                # (生产环境可优化为只绘制 ROI)
                mask_i = np.zeros(shape, dtype=np.uint8)
                mask_j = np.zeros(shape, dtype=np.uint8)
                cv2.drawContours(mask_i, [defects[i]['cv_contour']], -1, 1, -1)
                cv2.drawContours(mask_j, [defects[j]['cv_contour']], -1, 1, -1)

                if np.any((mask_i & mask_j)):
                    dsu.union(i, j)

        # 收集分组
        groups = {}
        for i in range(num):
            root = dsu.find(i)
            if root not in groups: groups[root] = []
            groups[root].append(defects[i])

        merged_output = []

        for group in groups.values():
            if not group: continue

            # 以组内第一个元素的类别为准
            cls_id = group[0]['class_id']
            cls_name = settings.CLASS_ID_MAP.get(cls_id, f"unknown_{cls_id}")

            # 在空画布上绘制该组所有轮廓
            group_mask = np.zeros(shape, dtype=np.uint8)
            for d in group:
                cv2.drawContours(group_mask, [d['cv_contour']], -1, 255, -1)

            # 重新提取合并后的大轮廓
            final_contours, _ = cv2.findContours(group_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 通常取最大的外轮廓，或保留所有
            # 这里逻辑: 取最大的一个作为主轮廓 (简化)
            if not final_contours: continue

            main_contour = max(final_contours, key=cv2.contourArea)
            final_area = int(cv2.contourArea(main_contour))

            if final_area < settings.MIN_MASK_AREA_PIXELS: continue

            # 获取最终 BBox
            fx, fy, fw, fh = cv2.boundingRect(main_contour)

            # 多边形近似 (减少点数)
            epsilon = 0.005 * cv2.arcLength(main_contour, True)
            approx = cv2.approxPolyDP(main_contour, epsilon, True)
            points_list = approx.reshape(-1, 2).tolist()  # [[x,y], [x,y]]

            merged_output.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "bbox": [fx, fy, fx + fw, fy + fh],
                "geometry_type": "area",
                "segmentation": points_list,
                "measurements": {
                    "area_pixels": final_area,
                    "count": 1
                }
            })

        return merged_output