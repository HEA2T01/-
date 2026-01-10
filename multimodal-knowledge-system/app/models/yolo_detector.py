"""
YOLOv8 文本区域检测模块
"""
import numpy as np
from PIL import Image
from ultralytics import YOLO
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLOTextDetector:
    """基于YOLOv8的文本检测器"""

    def __init__(self, model_path: str = None, confidence_threshold: float = 0.5):
        """
        初始化YOLOv8检测器

        Args:
            model_path: YOLO模型路径，默认使用yolov8n.pt
            confidence_threshold: 置信度阈值
        """
        try:
            if model_path:
                self.model = YOLO(model_path)
            else:
                # 使用预训练的YOLOv8n模型
                self.model = YOLO('yolov8n.pt')
            self.confidence_threshold = confidence_threshold
            logger.info("YOLOv8模型加载成功")
        except Exception as e:
            logger.error(f"YOLOv8模型加载失败: {e}")
            raise

    def detect_text_regions(self, image_path: str) -> List[Tuple[int, int, int, int]]:
        """
        检测图像中的文本区域

        Args:
            image_path: 图像路径

        Returns:
            检测到的文本区域列表，每个区域格式为(x1, y1, x2, y2)
        """
        try:
            # 运行推理
            results = self.model(image_path, conf=self.confidence_threshold, verbose=False)

            text_regions = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # 获取边界框坐标
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])

                        if confidence >= self.confidence_threshold:
                            text_regions.append((int(x1), int(y1), int(x2), int(y2)))

            logger.info(f"检测到 {len(text_regions)} 个文本区域")
            return text_regions

        except Exception as e:
            logger.error(f"文本区域检测失败: {e}")
            return []

    def crop_text_regions(self, image_path: str, save_dir: str = None) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        裁剪图像中的文本区域

        Args:
            image_path: 图像路径
            save_dir: 保存裁剪图像的目录，如果为None则不保存

        Returns:
            裁剪后的文本图像及其坐标列表
        """
        try:
            image = Image.open(image_path)
            regions = self.detect_text_regions(image_path)

            cropped_images = []
            for idx, (x1, y1, x2, y2) in enumerate(regions):
                # 裁剪文本区域
                cropped = image.crop((x1, y1, x2, y2))
                cropped_np = np.array(cropped)

                cropped_images.append((cropped_np, (x1, y1, x2, y2)))

                # 保存裁剪图像
                if save_dir:
                    from pathlib import Path
                    save_path = Path(save_dir)
                    save_path.mkdir(parents=True, exist_ok=True)
                    cropped.save(save_path / f"text_region_{idx}.png")

            logger.info(f"成功裁剪 {len(cropped_images)} 个文本区域")
            return cropped_images

        except Exception as e:
            logger.error(f"裁剪文本区域失败: {e}")
            return []

    def detect_from_pil_image(self, pil_image: Image.Image) -> List[Tuple[int, int, int, int]]:
        """
        从PIL图像对象检测文本区域

        Args:
            pil_image: PIL图像对象

        Returns:
            检测到的文本区域列表
        """
        try:
            # 将PIL图像转换为numpy数组
            image_array = np.array(pil_image)

            # 运行推理
            results = self.model(image_array, conf=self.confidence_threshold, verbose=False)

            text_regions = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])

                        if confidence >= self.confidence_threshold:
                            text_regions.append((int(x1), int(y1), int(x2), int(y2)))

            return text_regions

        except Exception as e:
            logger.error(f"从PIL图像检测文本区域失败: {e}")
            return []


# 全局实例，延迟加载
_detector_instance = None


def get_detector(confidence_threshold: float = 0.5) -> YOLOTextDetector:
    """获取全局检测器实例"""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = YOLOTextDetector(confidence_threshold=confidence_threshold)
    return _detector_instance
