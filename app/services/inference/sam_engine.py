import logging
import torch
import numpy as np
import cv2
from typing import List, Any
from PIL import Image
from torchvision.transforms import ToTensor

from app.core.config import settings

try:
    from EfficientSAM.efficient_sam.build_efficient_sam import build_efficient_sam_vits
except ImportError:
    build_efficient_sam_vits = None

logger = logging.getLogger(__name__)


class SAMEngine:

    def __init__(self):
        if build_efficient_sam_vits is None:
            logger.error("[SAMEngine] ❌ 无法导入 EfficientSAM，该功能将不可用")
            self.model = None
            return

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            logger.info(f"[SAMEngine] 初始化中... Device: {self.device}")
            self.model = build_efficient_sam_vits().eval().to(self.device)
            logger.info("[SAMEngine] ✅ EfficientSAM 模型加载完成")
        except Exception as e:
            logger.error(f"[SAMEngine] ❌ EfficientSAM 模型加载失败: {e}")
            self.model = None

    def segment_batch(self, img_input: Any, boxes_array: List[List[int]]) -> List[np.ndarray]:
        if self.model is None or not boxes_array:
            return []

        logger.info(f"[SAMEngine] 接收到 {len(boxes_array)} 个 Prompts")

        # 1. 预处理
        try:
            if isinstance(img_input, str):
                image_np = cv2.imdecode(np.fromfile(img_input, dtype=np.uint8), cv2.IMREAD_COLOR)
            elif isinstance(img_input, np.ndarray):
                image_np = img_input
            else:
                return []
            img_pil = Image.fromarray(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
            img_tensor = ToTensor()(img_pil).to(self.device)
        except Exception as e:
            logger.error(f"[SAMEngine] 图像预处理失败: {e}")
            return []

        # 2. 批处理循环
        n_boxes = len(boxes_array)
        formatted_pts = [[[x1, y1], [x2, y2]] for x1, y1, x2, y2 in boxes_array]
        point_labels = torch.tensor([[2, 3]] * n_boxes, device=self.device, dtype=torch.float32).reshape(n_boxes, 1, -1)

        masks = []
        max_batch = settings.SAM_BATCH_SIZE

        for i in range(0, n_boxes, max_batch):
            end = min(i + max_batch, n_boxes)
            curr_size = end - i
            logger.debug(f"[SAMEngine] Batch Processing {i}-{end} ({curr_size} items)...")

            curr_pts_list = formatted_pts[i:end]
            pts_sampled = torch.tensor(curr_pts_list, device=self.device, dtype=torch.float32).reshape(curr_size, 1, -1,
                                                                                                       2)
            pts_labels = point_labels[i:end]
            curr_img_batch = img_tensor.unsqueeze(0).repeat(curr_size, 1, 1, 1)

            try:
                with torch.no_grad():
                    logits, _ = self.model(curr_img_batch, pts_sampled, pts_labels)
                for j in range(curr_size):
                    mask_tensor = torch.ge(logits[j, 0, 0, :, :], 0)
                    masks.append(mask_tensor.cpu().numpy().astype(np.uint8) * 255)
            except Exception as e:
                logger.error(f"[SAMEngine] Batch推理失败: {e}")
                for _ in range(curr_size):
                    masks.append(np.zeros((image_np.shape[0], image_np.shape[1]), dtype=np.uint8))

        return masks