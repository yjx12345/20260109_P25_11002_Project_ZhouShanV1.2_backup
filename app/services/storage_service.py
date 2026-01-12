import os
import requests
import logging
from typing import Optional
from app.core.config import settings

logger = logging.getLogger(__name__)


# @功能描述: 封装文件服务器 (MinIO) 的交互逻辑。
#           主要用于上传可视化结果图，并获取服务器返回的文件名。
class StorageService:

    # @功能描述: 上传本地文件到文件服务器。
    # @使用方法: filename = StorageService.upload_to_file_server("/tmp/res.jpg", "img_001")
    # @参数说明:
    #   file_path (str): 本地文件的绝对路径。
    #   image_id (str):  图片唯一ID，用于日志追踪。
    # @返回:
    #   Optional[str]: 成功时返回服务器生成的文件名 (如 "20251229_xxx.jpg")，失败返回 None。
    @staticmethod
    def upload_to_file_server(file_path: str, image_id: str) -> Optional[str]:
        if not os.path.exists(file_path):
            logger.error(f"[{image_id}] 无法找到要上传的文件: {file_path}")
            return None

        # 拼接上传接口 URL
        upload_url = f"{settings.FILE_SERVER_UPLOAD_URL}?bucketname={settings.DEFAULT_BUCKET_NAME}"

        try:
            with open(file_path, 'rb') as f:
                # 注意: 接口通常要求 form-data 中文件的 key 为 'file'
                filename = os.path.basename(file_path)
                # 显式指定 MIME type 为 image/jpeg，防止服务器无法预览
                files = {'file': (filename, f, 'image/jpeg')}

                logger.info(f"[{image_id}] 开始上传文件到: {upload_url}")

                # 设置 30s 超时，防止网络卡死阻塞主线程
                # 注意: requests 是同步库，在极高并发下建议改用 aiohttp 或 run_in_executor
                response = requests.post(upload_url, files=files, timeout=30)
                response.raise_for_status()

                # 根据接口定义，响应体即为 objectName (文件名)
                # 需过滤掉可能的 XML 错误信息或空响应
                object_name = response.text.strip()

                if object_name and not object_name.startswith("<") and "error" not in object_name.lower():
                    logger.info(f"[{image_id}] 上传成功, 新文件名: {object_name}")
                    return object_name
                else:
                    logger.error(f"[{image_id}] 文件服务器响应无效: {response.text[:200]}")
                    return None

        except requests.exceptions.RequestException as e:
            logger.error(f"[{image_id}] 上传网络错误: {e}")
            return None
        except Exception as e:
            logger.error(f"[{image_id}] 上传未知错误: {e}", exc_info=True)
            return None

    # @功能描述: 获取文件的完整访问 URL (预签名URL)。
    # @参数说明: object_name (str): 上传成功后返回的文件名。
    @staticmethod
    def get_file_url(object_name: str) -> Optional[str]:
        if not object_name:
            return None

        params = {
            "bucketName": settings.DEFAULT_BUCKET_NAME,
            "objectName": object_name
        }

        try:
            response = requests.get(settings.FILE_SERVER_GET_URL, params=params, timeout=10)
            response.raise_for_status()

            # 尝试解析 JSON {"url": "..."} 或直接返回文本
            try:
                data = response.json()
                return data.get("url", response.text.strip())
            except ValueError:
                return response.text.strip()

        except Exception as e:
            logger.warning(f"获取文件URL失败: {e}")
            return None