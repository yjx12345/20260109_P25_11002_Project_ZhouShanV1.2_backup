import logging
from typing import List, Tuple, Union
import numpy as np

logger = logging.getLogger(__name__)


# @功能描述: 将数值限制在 [min_val, max_val] 范围内。
#           这是边界安全的核心函数。
def clamp(value: int, min_val: int, max_val: int) -> int:
    return max(min_val, min(value, max_val))


# @功能描述: 安全地扩充矩形框。
#           1. 根据 ratio 扩充宽高。
#           2. 确保扩充后的坐标不超出图像边界 (img_w, img_h)。
# @参数说明:
#   box: [x1, y1, x2, y2]
#   ratio: 扩充比例 (e.g. 0.15 表示宽高各增加 15%)
#   img_w, img_h: 图像宽高
# @返回: [nx1, ny1, nx2, ny2] (int)
def safe_expand_box(box: List[int], ratio: float, img_w: int, img_h: int) -> List[int]:
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1

    pad_x = int(w * ratio)
    pad_y = int(h * ratio)

    nx1 = clamp(x1 - pad_x, 0, img_w)
    ny1 = clamp(y1 - pad_y, 0, img_h)
    nx2 = clamp(x2 + pad_x, 0, img_w)
    ny2 = clamp(y2 + pad_y, 0, img_h)

    return [nx1, ny1, nx2, ny2]


# @功能描述: 计算 Intersection over Area (IoA)。
#           计算 target (病害) 有多少比例位于 zone (锚固区) 内。
#           公式: Area(Intersection) / Area(Target)
# @参数说明:
#   target_geo: 目标几何体。可以是 Box [x1, y1, x2, y2] 或 Mask (np.ndarray)。
#   zone_box: 区域 Box [x1, y1, x2, y2]。
# @返回: float (0.0 ~ 1.0)
def calculate_ioa(target_geo: Union[List[int], np.ndarray], zone_box: List[int]) -> float:
    zx1, zy1, zx2, zy2 = zone_box

    # 模式 A: Target 是 Box
    if isinstance(target_geo, list) and len(target_geo) == 4:
        tx1, ty1, tx2, ty2 = target_geo

        # 计算交集矩形
        ix1 = max(tx1, zx1)
        iy1 = max(ty1, zy1)
        ix2 = min(tx2, zx2)
        iy2 = min(ty2, zy2)

        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)

        inter_area = inter_w * inter_h
        target_area = (tx2 - tx1) * (ty2 - ty1)

        if target_area <= 0: return 0.0
        return inter_area / target_area

    # 模式 B: Target 是 Mask (更精细，v1.5 推荐)
    elif isinstance(target_geo, np.ndarray):
        # 假设 target_geo 是二值 mask (255/1 为前景)
        # 这里的 zone_box 需要转换为 mask 形式
        mask_h, mask_w = target_geo.shape[:2]

        # 创建 zone 的 mask
        zone_mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
        # 确保 zone 坐标在 mask 范围内
        czx1 = clamp(zx1, 0, mask_w)
        czy1 = clamp(zy1, 0, mask_h)
        czx2 = clamp(zx2, 0, mask_w)
        czy2 = clamp(zy2, 0, mask_h)

        zone_mask[czy1:czy2, czx1:czx2] = 1

        # 将 target 归一化为 0/1
        target_bin = (target_geo > 0).astype(np.uint8)

        # 计算交集
        intersection = np.logical_and(target_bin, zone_mask)

        target_area = np.sum(target_bin)
        inter_area = np.sum(intersection)

        if target_area <= 0: return 0.0
        return inter_area / target_area

    return 0.0