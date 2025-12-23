import os
import fitz 
from docx import Document
import numpy as np
import faiss
import pymysql
import requests
import json
import logging
from datetime import datetime
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter
from contextlib import contextmanager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置类
class Config:
    # Ollama 配置
    OLLAMA_API_URL = "http://localhost:11434/api/embeddings"
    OLLAMA_MODEL = "nomic-embed-text"
    OLLAMA_TIMEOUT = 30
    
    # 数据库配置（增强版）
    MYSQL_CONFIG = {
        "host": "localhost",
        "user": "root",
        "password": "123456",
        "database": "knowledge_base1",
        "connect_timeout": 10,
        "charset": "utf8mb4",
        "autocommit": False  # 显式控制事务
    }
    
    # 文件存储
    FAISS_INDEX_PATH = "local_data/faiss_index.bin"
    UPLOAD_FOLDER = "local_data/uploads"

# 初始化应用
app = FastAPI(title="知识库管理系统")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 数据库模型
class DocumentModel(BaseModel):
    file_name: str
    file_path: str 
    file_type: str
    created_at: datetime = datetime.now()

class ChunkModel(BaseModel):
    doc_id: int
    chunk_text: str
    embedding: List[float]

class QueryRequest(BaseModel):
    question: str

# 文档解析器（保持不变）
class DocumentParser:
    @staticmethod
    def parse_pdf(file_path: str) -> str:
        try:
            text = ""
            with fitz.open(file_path) as doc:
                for page in doc:
                    text += page.get_text("text", flags=fitz.TEXT_PRESERVE_LIGATURES)
            if not text.strip():
                raise ValueError("提取的文本为空，可能是扫描版PDF")
            return text
        except Exception as e:
            logger.error(f"PDF解析失败: {str(e)}")
            raise ValueError(f"PDF解析错误: {str(e)}")

    @staticmethod
    def parse_docx(file_path: str) -> str:
        try:
            doc = Document(file_path)
            return "\n".join(para.text for para in doc.paragraphs)
        except Exception as e:
            logger.error(f"DOCX解析失败: {str(e)}")
            raise ValueError(f"DOCX解析错误: {str(e)}")

    @staticmethod
    def parse_txt(file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"TXT解析失败: {str(e)}")
            raise ValueError(f"文本文件读取错误: {str(e)}")

# 向量数据库服务（保持不变）
class VectorDB:
    EMBEDDING_DIM = 768
    
    def __init__(self):
        self.index = None
        self.load_index()

    def load_index(self):
        try:
            if os.path.exists(Config.FAISS_INDEX_PATH):
                self.index = faiss.read_index(Config.FAISS_INDEX_PATH)
                if self.index.d != self.EMBEDDING_DIM:
                    self._create_new_index()
            else:
                self._create_new_index()
        except Exception as e:
            logger.error(f"索引加载失败: {str(e)}")
            self._create_new_index()

    def _create_new_index(self):
        self.index = faiss.IndexFlatL2(self.EMBEDDING_DIM)
        os.makedirs(os.path.dirname(Config.FAISS_INDEX_PATH), exist_ok=True)
        faiss.write_index(self.index, Config.FAISS_INDEX_PATH)

    def add_embeddings(self, embeddings: List[List[float]]):
        np_embeddings = np.array(embeddings).astype('float32')
        self.index.add(np_embeddings)
        faiss.write_index(self.index, Config.FAISS_INDEX_PATH)

    def search(self, query_embedding: List[float], k: int = 3) -> List[Dict]:
        distances, indices = self.index.search(
            np.array([query_embedding]).astype('float32'), k)
        return [
            {"chunk_id": int(idx), "score": float(score)}
            for idx, score in zip(indices[0], distances[0])
        ]

# 数据库工具（关键修复）
class Database:
    @staticmethod
    @contextmanager
    def get_connection():
        """增强的连接管理"""
        conn = None
        try:
            conn = pymysql.connect(**Config.MYSQL_CONFIG)
            yield conn
        except pymysql.Error as e:
            logger.error(f"数据库连接失败: {e.args[1]} (错误代码: {e.args[0]})")
            raise HTTPException(
                status_code=500,
                detail=f"数据库连接错误: {e.args[1]}"
            )
        finally:
            if conn:
                conn.close()

    @staticmethod
    def init_db():
        """增强的表初始化"""
        with Database.get_connection() as conn:
            try:
                with conn.cursor() as cursor:
                    # 创建支持事务的InnoDB表
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS documents (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            file_name VARCHAR(255) NOT NULL,
                            file_path VARCHAR(255) NOT NULL,
                            file_type VARCHAR(50) NOT NULL,
                            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                            UNIQUE KEY (file_name)
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                    """)
                    
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS chunks (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            doc_id INT NOT NULL,
                            chunk_text TEXT NOT NULL,
                            embedding JSON NOT NULL,
                            FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE,
                            INDEX (doc_id)
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                    """)
                    
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS qa_records (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            question TEXT NOT NULL,
                            answer TEXT NOT NULL,
                            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                            INDEX (created_at)
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                    """)
                conn.commit()
                logger.info("数据库表初始化/验证完成")
            except pymysql.Error as e:
                conn.rollback()
                logger.error(f"数据库初始化失败: {e.args[1]} (错误代码: {e.args[0]})")
                raise HTTPException(
                    status_code=500,
                    detail=f"数据库初始化失败: {e.args[1]}"
                )

# 嵌入服务（保持不变）
class EmbeddingService:
    @staticmethod
    async def get_embeddings(texts: List[str]) -> List[List[float]]:
        embeddings = []
        for text in texts:
            response = requests.post(
                Config.OLLAMA_API_URL,
                json={
                    "model": Config.OLLAMA_MODEL,
                    "prompt": text,
                    "options": {"embedding_only": True}
                },
                timeout=Config.OLLAMA_TIMEOUT
            )
            response.raise_for_status()
            result = response.json()
            embeddings.append(result["embedding"])
        return embeddings

# API端点（关键修复）
@app.post("/upload", response_model=Dict[str, str])
async def upload_file(file: UploadFile):
    """增强的文件上传处理"""
    try:
        # 1. 验证文件
        if not file.filename.lower().endswith(('.pdf', '.docx', '.txt')):
            raise HTTPException(400, detail="仅支持PDF/DOCX/TXT格式")
        
        # 2. 保存文件
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        file_path = os.path.join(Config.UPLOAD_FOLDER, file.filename)
        
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # 3. 解析内容
        try:
            if file.filename.endswith(".pdf"):
                text = DocumentParser.parse_pdf(file_path)
            elif file.filename.endswith(".docx"):
                text = DocumentParser.parse_docx(file_path)
            else:
                text = DocumentParser.parse_txt(file_path)
        except ValueError as e:
            raise HTTPException(400, detail=str(e))

        # 4. 文本分块
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", " ", ""]
        )
        chunks = splitter.split_text(text)

        # 5. 获取嵌入
        try:
            embeddings = await EmbeddingService.get_embeddings(chunks)
        except Exception as e:
            raise HTTPException(500, detail=f"嵌入生成失败: {str(e)}")

        # 6. 存储数据（关键修复部分）
        with Database.get_connection() as conn:
            try:
                with conn.cursor() as cursor:
                    # 插入文档记录
                    cursor.execute(
                        "INSERT INTO documents (file_name, file_path, file_type) "
                        "VALUES (%s, %s, %s)",
                        (file.filename, file_path, file.content_type)
                    )
                    doc_id = cursor.lastrowid
                    
                    # 批量插入chunks（提高性能）
                    chunk_data = [
                        (doc_id, chunk[:65535], json.dumps(embedding))  # 限制文本长度
                        for chunk, embedding in zip(chunks, embeddings)
                    ]
                    cursor.executemany(
                        "INSERT INTO chunks (doc_id, chunk_text, embedding) "
                        "VALUES (%s, %s, %s)",
                        chunk_data
                    )
                
                # 更新向量索引
                VectorDB().add_embeddings(embeddings)
                conn.commit()
                
                return {
                    "status": "success",
                    "chunks": len(chunks),
                    "document_id": doc_id
                }
                
            except pymysql.Error as e:
                conn.rollback()
                error_mapping = {
                    1146: "表不存在，请检查数据库初始化",
                    1364: "缺少必填字段",
                    1452: "无效的文档引用",
                    1406: "数据过长，已自动截断"
                }
                detail = error_mapping.get(e.args[0], f"数据库错误: {e.args[1]}")
                logger.error(f"数据库操作失败: {detail} (代码:{e.args[0]})")
                raise HTTPException(500, detail=detail)
            except Exception as e:
                conn.rollback()
                logger.error(f"存储过程失败: {str(e)}", exc_info=True)
                raise HTTPException(500, detail="数据处理失败")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"上传处理失败: {str(e)}", exc_info=True)
        raise HTTPException(500, detail=f"文件处理错误: {str(e)}")

# 其他端点保持不变（/query, /health）

# 应用启动
@app.on_event("startup")
async def startup():
    logger.info("应用启动初始化...")
    try:
        Database.init_db()
        logger.info("✅ 服务初始化完成")
    except Exception as e:
        logger.critical(f"❌ 启动失败: {str(e)}")
        raise RuntimeError(f"启动失败: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)