import os
import time
import uuid
import logging
import cv2
import json
import math
import asyncio
from typing import Dict, Any, List

from app.core.config import settings
from app.services.inference.yolo_engine import YOLOEngine
from app.services.inference.sam_engine import SAMEngine
from app.services.inference.crack_engine import CrackEngine
from app.services.storage_service import StorageService
from app.services.reporting_service import ReportingService
from app.services.post_process.spatial_logic import SpatialLogic
from app.services.post_process.mask_processor import MaskProcessor
from app.services.post_process.visualizer import Visualizer

logger = logging.getLogger(__name__)


# @功能描述: 核心管道服务，负责串联检测、分割、逻辑判定、可视化和数据上报全流程。
class DiseaseRecognitionPipeline:

    def __init__(self):
        # 1. 初始化推理引擎 (单例)
        logger.info(">>> [Pipeline] 正在初始化算法管道...")
        self.yolo_engine = YOLOEngine()
        self.sam_engine = SAMEngine()
        self.crack_engine = CrackEngine()

        # 2. 初始化辅助服务
        self.visualizer = Visualizer()

        # 3. 准备临时目录
        self.temp_dir = os.path.join(settings.BASE_DIR, "temp_inference")
        if not os.path.exists(self.temp_dir):
            os.makedirs(self.temp_dir)
            logger.info(f">>> [Pipeline] 创建临时目录: {self.temp_dir}")

    # @功能描述: 执行完整的病害识别流程。
    async def process(self, project_name: str, image_bytes: bytes, filename: str) -> Dict[str, Any]:
        start_time = time.time()
        image_id = str(uuid.uuid4())

        logger.info(f"========== [Task: {image_id}] 开始处理图片: {filename} ==========")

        # 1. 保存临时文件
        temp_img_path = os.path.join(self.temp_dir, f"{image_id}.jpg")
        with open(temp_img_path, "wb") as f:
            f.write(image_bytes)

        logger.debug(f"[{image_id}] 图片已保存至: {temp_img_path}")

        try:
            # 2. Phase 1: YOLO 全量检测
            # ------------------------------------------------
            t0 = time.time()
            logger.info(f"[{image_id}] Step 1: 执行 YOLO 全量检测...")
            raw_detections = self.yolo_engine.detect(temp_img_path)
            logger.info(f"[{image_id}] YOLO 检测完成 | 耗时: {time.time() - t0:.3f}s | 发现目标: {len(raw_detections)}")

            # === [调试功能] 可视化 YOLO 中间结果 ===
            if raw_detections:
                yolo_vis_path = self.visualizer.draw_and_save(
                    temp_img_path,
                    raw_detections,
                    self.temp_dir,
                    suffix="_yolo"  # 生成 uuid_yolo.jpg
                )
                logger.info(f"[{image_id}] YOLO 中间结果已可视化: {os.path.basename(yolo_vis_path)}")

            # 3. Phase 2: 数据分流 (Data Splitting)
            # ------------------------------------------------
            crack_group = []
            sam_group = []
            direct_group = []

            for det in raw_detections:
                cid = det['class_id']
                if cid in settings.CRACK_TARGET_IDS:  # [1]
                    crack_group.append(det)
                elif cid in settings.SAM_TARGET_IDS:  # [2, 3, 4, 5, 6, 8]
                    sam_group.append(det)
                else:
                    direct_group.append(det)  # [0, 7, others]

            logger.info(f"[{image_id}] Step 2: 数据分流结果 -> "
                        f"Crack组: {len(crack_group)}, "
                        f"SAM组: {len(sam_group)}, "
                        f"直出组: {len(direct_group)}")

            # 4. Phase 3: 专用引擎精细化
            # ------------------------------------------------

            # 4.1 裂缝处理
            final_cracks = []
            if crack_group:
                t1 = time.time()
                logger.info(f"[{image_id}] Step 3.1: 启动 CrackEngine 处理 {len(crack_group)} 个裂缝目标...")
                crack_boxes = [d['bbox'] for d in crack_group]

                # 获取精细化结果 (可能少于输入数量)
                refined_cracks = self.crack_engine.process(temp_img_path, crack_boxes)
                logger.info(f"[{image_id}] CrackEngine 原始输出: {len(refined_cracks)} 个精细裂缝")

                # === [核心策略] 执行 IoU 匹配与回填 ===
                logger.info(
                    f"[{image_id}] 执行回填策略 (YOLO基础池: {len(crack_group)} vs 精修池: {len(refined_cracks)})...")
                final_cracks = self._match_and_backfill(crack_group, refined_cracks)
                logger.info(f"[{image_id}] 回填完成 | 最终裂缝数: {len(final_cracks)} (含降级结果)")

                logger.info(f"[{image_id}] 裂缝处理总耗时: {time.time() - t1:.3f}s")

                # === [调试功能] 可视化 裂缝结果 (含回填) ===
                if final_cracks:
                    crack_vis_path = self.visualizer.draw_and_save(
                        temp_img_path,
                        final_cracks,
                        self.temp_dir,
                        suffix="_crack"  # 生成 uuid_crack.jpg
                    )
                    logger.info(f"[{image_id}] 裂缝最终结果已可视化: {os.path.basename(crack_vis_path)}")

            # 4.2 区域处理 (SAM)
            refined_areas = []
            if sam_group:
                t2 = time.time()
                logger.info(f"[{image_id}] Step 3.2: 启动 SAMEngine 处理 {len(sam_group)} 个区域目标...")
                sam_boxes = [d['bbox'] for d in sam_group]
                sam_ids = [d['class_id'] for d in sam_group]

                masks = self.sam_engine.segment_batch(temp_img_path, sam_boxes)

                if masks:
                    img_shape = cv2.imread(temp_img_path).shape[:2]
                    logger.info(f"[{image_id}] 正在执行 Mask 后处理 (DSU合并)...")
                    refined_areas = MaskProcessor.process_masks(masks, sam_ids, img_shape)
                    logger.info(
                        f"[{image_id}] SAMEngine & 后处理完成 | 耗时: {time.time() - t2:.3f}s | 合并为: {len(refined_areas)}")
                else:
                    logger.warning(f"[{image_id}] SAMEngine 返回了空 Mask 列表")

            # 5. Phase 4: 结果合并与逻辑修正
            # ------------------------------------------------
            combined_detections = direct_group + final_cracks + refined_areas
            logger.info(f"[{image_id}] Step 4: 结果池合并，当前总目标数: {len(combined_detections)}")

            # 空间逻辑修正 (v1.5 Post-Correction)
            logger.info(f"[{image_id}] Step 5: 执行空间逻辑修正 (SpatialLogic)...")
            refined_detections = SpatialLogic.apply_context_rules(combined_detections)

            # 6. Phase 5: 可视化与上报
            # ------------------------------------------------
            t3 = time.time()
            logger.info(f"[{image_id}] Step 6: 生成可视化结果图...")
            vis_path = self.visualizer.draw_and_save(temp_img_path, refined_detections, self.temp_dir, suffix="_vis")
            logger.debug(f"[{image_id}] 可视化耗时: {time.time() - t3:.3f}s")

            # 7. 上传到文件服务器
            logger.info(f"[{image_id}] Step 7: 上传图片至 MinIO...")
            final_img_name = StorageService.upload_to_file_server(vis_path, image_id)
            if not final_img_name:
                logger.error(f"[{image_id}] 图片上传失败，将在报告中使用空文件名")
                final_img_name = ""

            # 8. 构建最终报告数据
            verified_list = ReportingService.build_payload({
                "image_id": image_id,
                "project_name": project_name,
                "final_img_result": final_img_name,
                "detections": refined_detections
            })['verified_diseases']

            report_data = {
                "image_id": image_id,
                "project_name": project_name,
                "final_img_result": final_img_name,
                "verified_diseases": verified_list
            }
            print("report_data:", report_data)

            # [修复]: 使用 default=str 防止 numpy 类型导致 crash
            try:
                debug_json = json.dumps(report_data, ensure_ascii=False, default=str)
                logger.debug(f"[{image_id}] 准备上报的数据概览: {debug_json[:200]}...")
            except Exception as e:
                logger.warning(f"[{image_id}] 日志序列化警告: {e}")

            # 9. 异步上报
            logger.info(f"[{image_id}] Step 8: 异步发送数据报告...")
            await ReportingService.send_report_to_server(report_data)

            total_time = round(time.time() - start_time, 3)
            logger.info(
                f"========== [Task: {image_id}] 处理完成 | 总耗时: {total_time}s | 最终目标数: {len(refined_detections)} ==========")

            return {
                "status": "success",
                "image_id": image_id,
                "processing_time": total_time,
                "final_img_name": final_img_name,
                "description": f"检测完成，共发现 {len(refined_detections)} 个目标。"
            }

        except Exception as e:
            logger.error(f"[{image_id}] !!! 管道处理发生严重异常 !!!: {e}", exc_info=True)
            return {
                "status": "error",
                "image_id": image_id,
                "message": str(e)
            }

    # @功能描述: 匹配精修结果与原始检测框，并执行未匹配项的回填逻辑。
    # @策略: 优先保留精修结果。对于没有被任何精修结果覆盖(IoA匹配)的原始框，
    #       降级为 Box 模式保留，并设置宽度为 -1。
    def _match_and_backfill(self, original_dets: List[Dict], refined_dets: List[Dict]) -> List[Dict]:
        final_list = []
        matched_indices = set()

        # 1. 先把所有精修结果加入最终列表，并标记它们对应了哪些原始框
        for refined in refined_dets:
            final_list.append(refined)

            best_ioa = 0
            best_idx = -1
            r_box = refined['bbox']

            for i, original in enumerate(original_dets):
                if i in matched_indices: continue

                o_box = original['bbox']
                ioa = self._calculate_ioa_match(r_box, o_box)

                if ioa > 0.5:
                    if ioa > best_ioa:
                        best_ioa = ioa
                        best_idx = i

            if best_idx != -1:
                matched_indices.add(best_idx)

        # 2. 遍历原始框，将被遗漏的 (未匹配的) 捡回来 (Backfill)
        backfill_count = 0
        for i, original in enumerate(original_dets):
            if i not in matched_indices:
                # 执行降级回填
                backfill_item = original.copy()

                x1, y1, x2, y2 = original['bbox']
                w = x2 - x1
                h = y2 - y1
                diag_len = math.sqrt(w ** 2 + h ** 2)

                # 强制属性重置
                backfill_item['geometry_type'] = 'box'
                backfill_item['skeleton_points'] = []  # 无骨架

                # [关键修正] 将 maskPath (segmentation) 填充为 Box 的四个角点
                # 顺序：左上 -> 右上 -> 右下 -> 左下 (顺时针)
                box_points = [
                    [int(x1), int(y1)],
                    [int(x2), int(y1)],
                    [int(x2), int(y2)],
                    [int(x1), int(y2)]
                ]
                backfill_item['segmentation'] = box_points

                # 保留原有 count，重写其他测量值
                old_meas = backfill_item.get('measurements', {})
                backfill_item['measurements'] = {
                    'length_pixels': round(diag_len, 2),
                    'max_width_pixels': -1.0,  # 核心业务标记: 宽度未知
                    'area_pixels': w * h,
                    'count': old_meas.get('count', 1)
                }

                # 添加标记以便调试
                backfill_item['_is_backfill'] = True

                final_list.append(backfill_item)
                backfill_count += 1

        if backfill_count > 0:
            logger.info(f"    -> [回填策略] 触发! 找回 {backfill_count} 个漏检裂缝 (Width=-1, Mask=Box)")

        return final_list

    # @功能描述: 计算 Box A (Refined) 在 Box B (Original) 中的重叠比例。
    # @返回: Intersection / Area(A)
    def _calculate_ioa_match(self, boxA: List[int], boxB: List[int]) -> float:
        # Intersection rect
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter_w = max(0, xB - xA)
        inter_h = max(0, yB - yA)
        inter_area = inter_w * inter_h

        # Area of Box A (Refined)
        boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])

        if boxA_area <= 0: return 0.0

        return inter_area / boxA_area