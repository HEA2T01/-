"""
文档解析工具 - 处理各种格式的文档
"""
import os
from pathlib import Path
from typing import Dict, List, Optional
import logging
from PyPDF2 import PdfReader
from docx import Document
from PIL import Image
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentParser:
    """文档解析器，支持多种格式"""

    @staticmethod
    def parse_pdf(file_path: str) -> Dict:
        """
        解析PDF文档

        Args:
            file_path: PDF文件路径

        Returns:
            解析结果，包含文本和元数据
        """
        try:
            reader = PdfReader(file_path)
            text_content = []

            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text.strip():
                        text_content.append(f"【第{page_num + 1}页】\n{page_text}")
                except Exception as e:
                    logger.warning(f"解析PDF第{page_num + 1}页失败: {e}")

            full_text = "\n\n".join(text_content)

            metadata = {
                "file_type": "pdf",
                "num_pages": len(reader.pages),
                "file_name": Path(file_path).name,
                "file_size": os.path.getsize(file_path)
            }

            return {
                "text": full_text,
                "metadata": metadata,
                "success": True
            }

        except Exception as e:
            logger.error(f"解析PDF失败: {e}")
            return {
                "text": "",
                "metadata": {},
                "success": False,
                "error": str(e)
            }

    @staticmethod
    def parse_docx(file_path: str) -> Dict:
        """
        解析Word文档

        Args:
            file_path: Word文件路径

        Returns:
            解析结果
        """
        try:
            doc = Document(file_path)
            text_content = []

            # 提取段落文本
            for para in doc.paragraphs:
                if para.text.strip():
                    text_content.append(para.text)

            full_text = "\n".join(text_content)

            metadata = {
                "file_type": "docx",
                "num_paragraphs": len(doc.paragraphs),
                "file_name": Path(file_path).name,
                "file_size": os.path.getsize(file_path)
            }

            return {
                "text": full_text,
                "metadata": metadata,
                "success": True
            }

        except Exception as e:
            logger.error(f"解析Word文档失败: {e}")
            return {
                "text": "",
                "metadata": {},
                "success": False,
                "error": str(e)
            }

    @staticmethod
    def parse_txt(file_path: str) -> Dict:
        """
        解析纯文本文件

        Args:
            file_path: 文本文件路径

        Returns:
            解析结果
        """
        try:
            # 尝试多种编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
            text = ""
            encoding_used = None

            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        text = f.read()
                    encoding_used = encoding
                    break
                except UnicodeDecodeError:
                    continue

            if not text:
                raise ValueError("无法解码文件")

            metadata = {
                "file_type": "txt",
                "encoding": encoding_used,
                "file_name": Path(file_path).name,
                "file_size": os.path.getsize(file_path)
            }

            return {
                "text": text,
                "metadata": metadata,
                "success": True
            }

        except Exception as e:
            logger.error(f"解析文本文件失败: {e}")
            return {
                "text": "",
                "metadata": {},
                "success": False,
                "error": str(e)
            }

    @staticmethod
    def parse_image(file_path: str, ocr_engine=None) -> Dict:
        """
        解析图像文件（使用OCR提取文字）

        Args:
            file_path: 图像文件路径
            ocr_engine: OCR引擎实例

        Returns:
            解析结果
        """
        try:
            # 检查图像是否可打开
            img = Image.open(file_path)
            img.verify()  # 验证图像完整性

            # 如果有OCR引擎，提取文字
            text = ""
            if ocr_engine:
                text = ocr_engine.extract_text_as_string(file_path)

            metadata = {
                "file_type": "image",
                "image_format": img.format,
                "image_size": img.size,
                "file_name": Path(file_path).name,
                "file_size": os.path.getsize(file_path)
            }

            return {
                "text": text,
                "metadata": metadata,
                "success": True
            }

        except Exception as e:
            logger.error(f"解析图像文件失败: {e}")
            return {
                "text": "",
                "metadata": {},
                "success": False,
                "error": str(e)
            }

    @classmethod
    def parse_document(cls, file_path: str, ocr_engine=None) -> Dict:
        """
        自动识别并解析文档

        Args:
            file_path: 文件路径
            ocr_engine: OCR引擎（用于图像）

        Returns:
            解析结果
        """
        try:
            # 根据文件扩展名选择解析方法
            suffix = Path(file_path).suffix.lower()

            parsers = {
                '.pdf': cls.parse_pdf,
                '.docx': cls.parse_docx,
                '.doc': cls.parse_docx,
                '.txt': cls.parse_txt,
                '.png': lambda x: cls.parse_image(x, ocr_engine),
                '.jpg': lambda x: cls.parse_image(x, ocr_engine),
                '.jpeg': lambda x: cls.parse_image(x, ocr_engine),
                '.bmp': lambda x: cls.parse_image(x, ocr_engine),
                '.tiff': lambda x: cls.parse_image(x, ocr_engine),
            }

            parser = parsers.get(suffix)
            if parser:
                return parser(file_path)
            else:
                return {
                    "text": "",
                    "metadata": {},
                    "success": False,
                    "error": f"不支持的文件类型: {suffix}"
                }

        except Exception as e:
            logger.error(f"文档解析失败: {e}")
            return {
                "text": "",
                "metadata": {},
                "success": False,
                "error": str(e)
            }

    @staticmethod
    def get_file_extension(file_path: str) -> str:
        """
        获取文件扩展名

        Args:
            file_path: 文件路径

        Returns:
            文件扩展名（小写）
        """
        return Path(file_path).suffix.lower()

    @staticmethod
    def is_supported_file(file_path: str) -> bool:
        """
        检查文件是否支持

        Args:
            file_path: 文件路径

        Returns:
            True表示支持
        """
        supported_extensions = {
            '.pdf', '.docx', '.doc', '.txt',
            '.png', '.jpg', '.jpeg', '.bmp', '.tiff'
        }
        return Path(file_path).suffix.lower() in supported_extensions
