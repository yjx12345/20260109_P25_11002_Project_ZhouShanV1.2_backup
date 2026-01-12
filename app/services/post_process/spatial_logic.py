import logging
from typing import List, Dict, Any
from app.core.config import settings
from app.utils.geometry import calculate_ioa, safe_expand_box

logger = logging.getLogger(__name__)


# @功能描述: 空间逻辑分析器 (v1.5 Post-Correction).
#           负责判定病害是否位于锚固区内，并重写 ID。
class SpatialLogic:

    # @功能描述: 应用上下文规则。
    # @参数:
    #   detections: 合并后的所有检测结果 (Crack + Area + Direct).
    # @返回: 修正后的结果列表.
    @staticmethod
    def apply_context_rules(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not detections:
            return []

        # 1. 提取上下文区域 (Context)
        # 假设 ID 0 是 anchorage_zone
        anchorage_zones = [d for d in detections if d['class_id'] == 0]

        # 如果没有锚固区，无需处理，直接返回
        if not anchorage_zones:
            return detections

        # 2. 准备扩充后的锚固区几何体
        # 我们需要知道图像尺寸来做 safe_expand，但在 result dict 中通常没有 image_shape。
        # v1.5 约定: PipelineService 会确保在处理前，所有 bbox 已经是合法的。
        # 这里为了简化，假设图像很大，或者我们能容忍 expand 稍微越界(IoA计算会自适应)。
        # *更好的做法是在 Pipeline 传入 img_shape，这里暂取 10000 作为极大值做 clamp 上限

        expanded_zones = []
        ratio = settings.ANCHORAGE_EXPANSION_RATIO

        for zone in anchorage_zones:
            # 扩充 Box
            # 注意: 这里假设了 4096x4096 这种足够大的边界，实际应由 Pipeline 传入 shape
            ex_box = safe_expand_box(zone['bbox'], ratio, 10000, 10000)
            expanded_zones.append(ex_box)

        # 3. 核心判定循环
        refined_results = []

        for det in detections:
            # 跳过锚固区本身
            if det['class_id'] == 0:
                refined_results.append(det)
                continue

            # 仅处理特定的 Target (裂缝、破损)
            # 1: concrete_crack, 3: concrete_spalling
            target_ids = [1, 3]
            if det['class_id'] not in target_ids:
                refined_results.append(det)
                continue

            # 获取目标几何体 (优先使用 Mask，没有则使用 Box)
            # CrackEngine 输出的是 skeleton_points, 但 calculate_ioa 目前主要支持 box/mask
            # 简单起见，v1.5 第一阶段统一使用 bbox 计算 IoA
            target_geo = det['bbox']

            is_inside = False
            max_ioa = 0.0

            for z_box in expanded_zones:
                ioa = calculate_ioa(target_geo, z_box)
                if ioa > max_ioa:
                    max_ioa = ioa

            if max_ioa > settings.SPATIAL_IOA_THRESHOLD:
                is_inside = True

            # 4. ID 重写规则
            if is_inside:
                original_name = det['class_name']
                new_name = original_name  # default

                if det['class_id'] == 1:  # crack
                    new_name = "anchorage_crack"
                    logger.info(f"空间修正: {original_name} -> {new_name} (IoA={max_ioa:.2f})")
                elif det['class_id'] == 3:  # spalling
                    new_name = "anchorage_spalling"
                    logger.info(f"空间修正: {original_name} -> {new_name} (IoA={max_ioa:.2f})")

                # 更新名称，ID 可保持或根据需求映射
                det['class_name'] = new_name
                # det['disease_type'] = new_name # 后续 Reporting 使用此字段

            refined_results.append(det)

        return refined_results