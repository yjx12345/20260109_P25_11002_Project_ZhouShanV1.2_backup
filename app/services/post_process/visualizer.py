import os
import cv2
import numpy as np
import logging
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Any, Tuple
from app.core.config import settings

logger = logging.getLogger(__name__)


# @功能描述: 结果可视化引擎。
#           负责在原图上绘制检测框、分割 Mask、裂缝骨架以及带有背景的中文标签。
class Visualizer:

    def __init__(self):
        self.font_path = settings.FONT_PATH
        self.mask_alpha = settings.VIS_MASK_ALPHA
        self.color_map = {
            # BGR for OpenCV, RGB for PIL.
            # 这里统一使用 RGB (R, G, B)
            "default": (0, 255, 0),  # 绿色 (未知类别兜底)

            # --- 0. Context ---
            "anchorage_zone": (0, 191, 255),  # 深天蓝 (Context: 锚固区)

            # --- 1. Crack Group ---
            "concrete_crack": (255, 0, 0),  # 纯红 (普通裂缝)
            "anchorage_crack": (255, 69, 0),  # 红橙色 (锚固区裂缝 - 更醒目)

            # --- 2. Concrete Group ---
            "concrete_rebar": (138, 43, 226),  # 蓝紫色 (露筋)
            "concrete_spalling": (255, 20, 147),  # 深粉色 (普通破损)
            "anchorage_spalling": (199, 21, 133),  # 中紫罗兰红 (锚固区破损)

            # --- 3. Steel Group ---
            "steel_rust": (255, 140, 0),  # 深橙色 (锈蚀)
            "steel_spalling": (0, 206, 209),  # 暗青色 (涂层脱落 - 与锈蚀区分)

            # --- 4. Road & Joint ---
            "expansion_joint_damage": (255, 215, 0),  # 金色 (伸缩缝损坏)
            "pavement_pothole": (139, 69, 19),  # 鞍褐色 (坑槽 - 类似泥土色)
            "bolt_lose": (255, 0, 255),  # 洋红色 (螺栓脱落 - 高亮)
        }

    # @功能描述: 绘制检测结果并保存到临时文件。
    # @参数说明:
    #   image_path (str): 原图路径。
    #   results (List[Dict]): 包含所有病害信息的列表。
    #   output_dir (str): 输出目录。
    #   suffix (str): 文件名后缀，默认 "_vis"。
    # @返回:
    #   str: 保存后的可视化图片路径。
    def draw_and_save(self, image_path: str, results: List[Dict[str, Any]], output_dir: str,
                      suffix: str = "_vis") -> str:
        if not os.path.exists(image_path):
            logger.error(f"可视化失败: 原图不存在 {image_path}")
            return image_path  # Fallback

        try:
            # 1. 读取图片 (OpenCV BGR -> PIL RGB)
            img_bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None: raise ValueError("无法解码图像")

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)

            # 准备绘图对象
            mask_layer = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
            mask_draw = ImageDraw.Draw(mask_layer)
            main_draw = ImageDraw.Draw(pil_img)
            font = self._load_font(img_bgr.shape[0])

            # 2. 遍历绘制
            for item in results:
                self._draw_item(main_draw, mask_draw, item, font)

            # 3. 合并图层
            pil_img = pil_img.convert('RGBA')
            pil_img = Image.alpha_composite(pil_img, mask_layer)
            pil_img = pil_img.convert('RGB')

            # 4. 保存
            image_id = os.path.splitext(os.path.basename(image_path))[0]
            # 支持自定义后缀，如 "_yolo.jpg"
            save_name = f"{image_id}{suffix}.jpg"
            save_path = os.path.join(output_dir, save_name)

            # OpenCV 保存 (转回 BGR)
            result_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            cv2.imencode('.jpg', result_bgr)[1].tofile(save_path)

            # logger.debug(f"可视化已保存: {save_path}")
            return save_path

        except Exception as e:
            logger.error(f"可视化绘制过程出错: {e}", exc_info=True)
            return image_path

    def _draw_item(self, main_draw: ImageDraw.ImageDraw, mask_draw: ImageDraw.ImageDraw,
                   item: Dict[str, Any], font: ImageFont.FreeTypeFont):

        cls_name = item.get("class_name", "unknown")
        cls_id = item.get("class_id")

        # 颜色映射 (仍使用英文 Key)
        color = self.color_map.get(cls_name, self.color_map["default"])

        bbox = item.get("bbox")  # [x1, y1, x2, y2]
        geo_type = item.get("geometry_type", "box")

        # 1. 绘制几何体
        if geo_type == "line":
            pts = item.get("skeleton_points", [])
            if pts and len(pts) > 1:
                flat_pts = [coord for pt in pts for coord in pt]
                main_draw.line(flat_pts, fill=color, width=2)

        elif geo_type == "area":
            pts = item.get("segmentation", [])
            if pts and len(pts) > 2:
                poly_pts = [tuple(pt) for pt in pts]
                fill_color = color + (int(255 * self.mask_alpha),)
                outline_color = color + (255,)
                mask_draw.polygon(poly_pts, fill=fill_color, outline=outline_color)

        # 2. 绘制 BBox (所有类型都画一个框作为提示)
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            main_draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # 3. 绘制标签 (使用中文)
            measurements = item.get("measurements", {})

            # --- 中文标签映射逻辑 ---
            if cls_id is not None and cls_id in settings.CLASS_ID_MAP_CHINESE:
                cn_name = settings.CLASS_ID_MAP_CHINESE[cls_id]
                # 特殊处理：如果是锚固区修正后的裂缝
                if cls_name == "anchorage_crack" and cn_name == "混凝土裂缝":
                    cn_name = "锚固区裂缝"
                elif cls_name == "anchorage_spalling" and cn_name == "混凝土破损":
                    cn_name = "锚固区破损"

                label_text = cn_name
            else:
                label_text = cls_name  # 回退到英文

            # 补充量化信息
            if "length_pixels" in measurements:
                label_text += f" L:{int(measurements['length_pixels'])}"
            elif "area_pixels" in measurements:
                label_text += f" A:{int(measurements['area_pixels'])}"

            self._draw_label(main_draw, label_text, (x1, y1), color, font)

    def _draw_label(self, draw: ImageDraw.ImageDraw, text: str, pos: Tuple[int, int],
                    color: Tuple[int, int, int], font: ImageFont.FreeTypeFont):
        x, y = pos
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        bg_x1, bg_y1 = x, y - text_h - 10
        if bg_y1 < 0: bg_y1 = y + 5

        bg_x2 = bg_x1 + text_w + 10
        bg_y2 = bg_y1 + text_h + 5

        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(255, 255, 255), outline=color)
        draw.text((bg_x1 + 5, bg_y1 + 2), text, fill=(0, 0, 0), font=font)

    def _load_font(self, img_height: int) -> ImageFont.FreeTypeFont:
        size = max(12, int(img_height * 0.02))
        try:
            return ImageFont.truetype(self.font_path, size)
        except IOError:
            logger.warning(f"无法加载字体 {self.font_path}，将使用默认字体(不支持中文)")
            return ImageFont.load_default()