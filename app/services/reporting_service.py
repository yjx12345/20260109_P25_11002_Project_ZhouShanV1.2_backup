import logging
import json
import aiohttp
import asyncio
from typing import Dict, Any, List
from app.core.config import settings

logger = logging.getLogger(__name__)


# @功能描述: 负责将 Pipeline 的结果转换为后端接口所需的 JSON 格式。
class ReportingService:

    # @功能描述: 构建上报 Payload。
    @staticmethod
    def build_payload(report_data: Dict[str, Any]) -> Dict[str, Any]:
        image_id = report_data.get("image_id", "Unknown")
        final_img = report_data.get("final_img_result", "")

        payload = {
            "image_id": image_id,
            "final_img_result": final_img,
            "verified_diseases": []
        }

        # 按病害类型分组
        grouped = {}
        # 展平所有检测结果
        all_dets = report_data.get("detections", [])

        for det in all_dets:
            # 优先使用 class_name 作为 disease_type
            d_type = det.get("class_name", "unknown")
            if d_type not in grouped:
                grouped[d_type] = []
            grouped[d_type].append(det)

        def bbox_to_str(bbox):
            if not bbox:
                return ""
            return ", ".join(str(v) for v in bbox)

        # 组装 verified_diseases
        for dtype, items in grouped.items():
            rebuilt_items = []
            for item in items:
                meas = item.get("measurements", {})

                # --- v1.5 核心映射逻辑 ---
                param1 = 0.0
                param2 = 0.0
                param3 = meas.get("count", 1)

                # 区分 Line (裂缝) 和 Area (区域)
                geo_type = item.get("geometry_type", "box")

                if geo_type == "line":
                    # 裂缝: Param1=Length, Param2=MaxWidth
                    param1 = meas.get("length_pixels", 0.0)
                    param2 = meas.get("max_width_pixels", 0.0)
                else:
                    # 区域: Param1=Area, Param2=0
                    param1 = meas.get("area_pixels", 0.0)
                    param2 = 0.0  # 区域通常没有宽度定义

                # 构造 maskPath 字符串
                mask_str = "[]"
                if "segmentation" in item:
                    mask_str = json.dumps(item["segmentation"])
                elif "skeleton_points" in item:
                    mask_str = json.dumps(item["skeleton_points"])

                rebuilt_items.append({
                    "param1": int(param1),
                    "param2": int(param2),
                    "param3": int(param3),
                    "param4": int(0),
                    "param5": int(0),
                    # "box": json.dumps(item.get("bbox", [])),
                    "box": bbox_to_str(item.get("bbox")) ,
                    "maskPath": mask_str,
                    "ownership": report_data.get("project_name", "")
                })

            payload["verified_diseases"].append({
                "disease_type": dtype,
                "detections": rebuilt_items
            })

        return payload

    # @staticmethod
    # async def send_report_to_server(report_data: Dict[str, Any]):
    #     image_id = report_data.get("image_id", "Unknown")
    #     payload = ReportingService.build_payload(report_data)
    #     url = settings.DATA_SERVER_URL
    #
    #     try:
    #         async with aiohttp.ClientSession() as session:
    #             async with session.post(url, json=payload, timeout=30) as resp:
    #                 resp.raise_for_status()
    #                 logger.info(f"[{image_id}] 数据上报成功: {resp.status}")
    #     except Exception as e:
    #         logger.error(f"[{image_id}] 数据上报失败: {e}")
    @staticmethod
    async def send_report_to_server(report_data: Dict[str, Any]):
        image_id = report_data.get("image_id", "Unknown")
        payload = ReportingService.build_payload(report_data)
        url = settings.DATA_SERVER_URL

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=30) as resp:
                    status = resp.status

                    # 1. 尝试读取响应文本（一定要先读）
                    resp_text = await resp.text()

                    # 2. 尝试解析 JSON（失败不抛异常）
                    try:
                        resp_json = await resp.json(content_type=None)
                    except Exception:
                        resp_json = None

                    # 3. HTTP 层失败
                    if status >= 400:
                        logger.error(
                            f"[{image_id}] HTTP 上报失败 | status={status} | response={resp_text}"
                        )
                        return

                    # 4. 业务层判断（根据你们真实返回结构调整）
                    if isinstance(resp_json, dict):
                        code = resp_json.get("code")
                        msg = resp_json.get("msg", "")
                        success = resp_json.get("success")

                        # 示例判断逻辑
                        if (code is not None and code != 0) or success is False:
                            logger.error(
                                f"[{image_id}] 业务上报失败 | status={status} | code={code} | msg={msg} | response={resp_json}"
                            )
                            return

                    # 5. 成功日志（保留返回信息，便于排查）
                    logger.info(
                        f"[{image_id}] 数据上报成功 | status={status} | response={resp_json or resp_text}"
                    )

        except aiohttp.ClientError as e:
            logger.error(f"[{image_id}] 网络异常，数据上报失败: {e}")

        except asyncio.TimeoutError:
            logger.error(f"[{image_id}] 数据上报超时")

        except Exception as e:
            logger.exception(f"[{image_id}] 未知异常，数据上报失败")
