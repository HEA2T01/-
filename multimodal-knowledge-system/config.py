"""
配置文件
"""
import os
from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent

# 数据目录
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

# 创建必要的目录
DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)

# YOLOv8模型配置
YOLO_MODEL_PATH = "yolov8n.pt"  # 使用轻量级模型

# OCR配置
OCR_LANGUAGE = "ch"  # 中文识别

# 向量搜索配置
VECTOR_DIM = 768  # BERT的向量维度
MAX_RETRIEVE_DOCS = 5  # 最多检索5篇文档
CHUNK_SIZE = 500  # 文本分块大小
CHUNK_OVERLAP = 50  # 分块重叠

# FAISS索引文件
FAISS_INDEX_PATH = VECTOR_DB_DIR / "faiss.index"

# Ollama配置
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2:7b"  # 使用轻量级模型

# API配置
API_HOST = "0.0.0.0"
API_PORT = int(os.getenv("DEPLOY_RUN_PORT", "8000"))

# 文件上传配置
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.pdf', '.docx', '.txt'}
