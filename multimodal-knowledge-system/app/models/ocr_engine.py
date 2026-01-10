"""
OCR 文字识别模块 - 基于PaddleOCR
"""
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
from typing import List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCREngine:
    """基于PaddleOCR的文字识别引擎"""

    def __init__(self, use_angle_cls: bool = True, lang: str = "ch"):
        """
        初始化OCR引擎

        Args:
            use_angle_cls: 是否使用方向分类器
            lang: 识别语言 ('ch'为中文, 'en'为英文)
        """
        try:
            self.ocr = PaddleOCR(
                use_angle_cls=use_angle_cls,
                lang=lang,
                show_log=False,
                use_gpu=False  # 默认使用CPU
            )
            self.lang = lang
            logger.info(f"PaddleOCR引擎初始化成功 (语言: {lang})")
        except Exception as e:
            logger.error(f"PaddleOCR引擎初始化失败: {e}")
            raise

    def recognize_text(self, image_path: str) -> List[Dict]:
        """
        识别图像中的文字

        Args:
            image_path: 图像路径

        Returns:
            识别结果列表，每个结果包含:
            - text: 识别的文字内容
            - confidence: 置信度
            - box: 文本框坐标 [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
        """
        try:
            result = self.ocr.ocr(image_path, cls=True)

            recognized_texts = []
            if result and result[0]:
                for line in result[0]:
                    if line:
                        box = line[0]
                        text_info = line[1]

                        recognized_texts.append({
                            "text": text_info[0],
                            "confidence": text_info[1],
                            "box": [[int(x), int(y)] for x, y in box]
                        })

            logger.info(f"识别到 {len(recognized_texts)} 段文字")
            return recognized_texts

        except Exception as e:
            logger.error(f"文字识别失败: {e}")
            return []

    def recognize_from_numpy(self, image_array: np.ndarray) -> List[Dict]:
        """
        从numpy数组识别文字

        Args:
            image_array: 图像numpy数组

        Returns:
            识别结果列表
        """
        try:
            result = self.ocr.ocr(image_array, cls=True)

            recognized_texts = []
            if result and result[0]:
                for line in result[0]:
                    if line:
                        box = line[0]
                        text_info = line[1]

                        recognized_texts.append({
                            "text": text_info[0],
                            "confidence": text_info[1],
                            "box": [[int(x), int(y)] for x, y in box]
                        })

            return recognized_texts

        except Exception as e:
            logger.error(f"从numpy数组识别文字失败: {e}")
            return []

    def extract_text_as_string(self, image_path: str) -> str:
        """
        提取图像中的文字为字符串

        Args:
            image_path: 图像路径

        Returns:
            合并后的文字字符串
        """
        results = self.recognize_text(image_path)
        text_lines = [item["text"] for item in results]
        return "\n".join(text_lines)

    def extract_text_from_regions(self, image_path: str,
                                   regions: List[Tuple[int, int, int, int]]) -> List[Dict]:
        """
        从指定的图像区域识别文字

        Args:
            image_path: 图像路径
            regions: 文本区域列表，每个区域为(x1, y1, x2, y2)

        Returns:
            每个区域的识别结果
        """
        try:
            image = Image.open(image_path)
            image_array = np.array(image)

            region_results = []

            for idx, (x1, y1, x2, y2) in enumerate(regions):
                # 裁剪区域
                cropped = image_array[y1:y2, x1:x2]

                # 识别文字
                texts = self.recognize_from_numpy(cropped)

                if texts:
                    # 合并该区域的所有文字
                    region_text = "\n".join([t["text"] for t in texts])

                    region_results.append({
                        "region_id": idx,
                        "region_box": (x1, y1, x2, y2),
                        "text": region_text,
                        "details": texts
                    })

            logger.info(f"从 {len(regions)} 个区域中识别到 {len(region_results)} 个有效结果")
            return region_results

        except Exception as e:
            logger.error(f"从指定区域识别文字失败: {e}")
            return []

    def recognize_with_layout_analysis(self, image_path: str) -> Dict:
        """
        结合布局分析进行文字识别

        Args:
            image_path: 图像路径

        Returns:
            包含布局信息的识别结果
        """
        try:
            result = self.ocr.ocr(image_path, cls=True)

            layout_result = {
                "full_text": "",
                "text_lines": [],
                "layout_info": []
            }

            if result and result[0]:
                for line in result[0]:
                    if line:
                        box = line[0]
                        text_info = line[1]

                        text_line = {
                            "text": text_info[0],
                            "confidence": text_info[1],
                            "position": {
                                "left": int(min(p[0] for p in box)),
                                "top": int(min(p[1] for p in box)),
                                "right": int(max(p[0] for p in box)),
                                "bottom": int(max(p[1] for p in box)),
                                "width": int(max(p[0] for p in box) - min(p[0] for p in box)),
                                "height": int(max(p[1] for p in box) - min(p[1] for p in box))
                            }
                        }

                        layout_result["text_lines"].append(text_line)

                # 按位置排序文本行
                layout_result["text_lines"].sort(key=lambda x: (x["position"]["top"], x["position"]["left"]))

                # 构建完整文本
                layout_result["full_text"] = "\n".join([line["text"] for line in layout_result["text_lines"]])

                # 简单的布局分析
                if layout_result["text_lines"]:
                    avg_height = sum(line["position"]["height"] for line in layout_result["text_lines"]) / len(layout_result["text_lines"])

                    # 判断是否为标题（比平均行高显著大）
                    for line in layout_result["text_lines"]:
                        line["is_title"] = line["position"]["height"] > avg_height * 1.5

                    # 判断段落（行间距大于平均行高）
                    for i in range(1, len(layout_result["text_lines"])):
                        gap = layout_result["text_lines"][i]["position"]["top"] - layout_result["text_lines"][i-1]["position"]["bottom"]
                        layout_result["text_lines"][i]["new_paragraph"] = gap > avg_height * 1.2

            logger.info("布局分析完成")
            return layout_result

        except Exception as e:
            logger.error(f"布局分析失败: {e}")
            return {"full_text": "", "text_lines": [], "layout_info": []}


# 全局实例，延迟加载
_ocr_instance = None


def get_ocr_engine(lang: str = "ch") -> OCREngine:
    """获取全局OCR引擎实例"""
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = OCREngine(lang=lang)
    return _ocr_instance
