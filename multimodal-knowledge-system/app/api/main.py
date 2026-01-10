"""
FastAPI 主应用
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import logging
import os
from pathlib import Path
import sys

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import UPLOAD_DIR, VECTOR_DB_DIR, API_PORT
from app.models.text_embedding import get_embedder
from app.models.yolo_detector import get_detector
from app.models.ocr_engine import OCREngine
from app.services.vector_store import VectorStore, DocumentManager
from app.services.rag_engine import RAGEngine, RAGPipeline
from app.utils.document_parser import DocumentParser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="多模态知识库系统",
    description="基于YOLO与OCR的多模态知识库构建与问答系统",
    version="1.0.0"
)

# 全局变量
embedder = None
vector_store = None
document_manager = None
rag_engine = None
rag_pipeline = None
yolo_detector = None
ocr_engine = None


# 初始化函数
def initialize_system():
    """初始化系统组件"""
    global embedder, vector_store, document_manager, rag_engine, rag_pipeline, yolo_detector, ocr_engine

    try:
        # 初始化文本向量化器
        embedder = get_embedder()
        logger.info("文本向量化器初始化完成")

        # 初始化向量存储
        vector_store = VectorStore(
            embedding_dim=embedder.embedding_dim,
            index_type="flat",
            index_path=str(VECTOR_DB_DIR / "faiss.index")
        )

        # 尝试加载已有索引
        if (VECTOR_DB_DIR / "faiss.index").exists():
            try:
                vector_store.load()
                logger.info("向量索引加载成功")
            except Exception as e:
                logger.warning(f"加载向量索引失败: {e}")

        # 初始化文档管理器
        document_manager = DocumentManager(vector_store)

        # 初始化RAG引擎
        rag_engine = RAGEngine()
        logger.info("RAG引擎初始化完成")

        # 初始化RAG管道
        rag_pipeline = RAGPipeline(vector_store, embedder, rag_engine)
        logger.info("RAG管道初始化完成")

        # 初始化 YOLOv8 文本检测器（仅用于图像处理）
        try:
            yolo_detector = get_detector(confidence_threshold=0.5)
            logger.info("YOLOv8 文本检测器初始化完成")
        except Exception as e:
            logger.warning(f"YOLOv8 初始化失败（图像处理将使用直接OCR）: {e}")
            yolo_detector = None

        # 初始化 OCR 引擎
        try:
            ocr_engine = OCREngine(use_angle_cls=True, lang="ch")
            logger.info("OCR 引擎初始化完成")
        except Exception as e:
            logger.warning(f"OCR 引擎初始化失败（无法处理图像）: {e}")
            ocr_engine = None

        logger.info("系统初始化完成")

    except Exception as e:
        logger.error(f"系统初始化失败: {e}")
        raise


# 请求模型
class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = 5
    temperature: Optional[float] = 0.7
    use_hybrid_search: Optional[bool] = False


class ChatResponse(BaseModel):
    answer: str
    query: str
    num_retrieved: int


class DocumentInfo(BaseModel):
    doc_id: str
    metadata: dict


# 启动事件
@app.on_event("startup")
async def startup_event():
    """应用启动时执行"""
    logger.info("应用启动中...")
    initialize_system()


# API端点
@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "多模态知识库系统 API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}


@app.post("/upload", response_model=dict)
async def upload_document(file: UploadFile = File(...)):
    """
    上传并解析文档
    支持的格式: PDF, DOCX, TXT, PNG, JPG, JPEG, BMP, TIFF
    """
    try:
        # 检查文件扩展名
        suffix = Path(file.filename).suffix.lower()
        allowed_extensions = {'.pdf', '.docx', '.doc', '.txt', '.png', '.jpg', '.jpeg', '.bmp', '.tiff'}

        if suffix not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型: {suffix}"
            )

        # 保存上传的文件
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"文件已保存: {file_path}")

        # 解析文档
        parser = DocumentParser()
        result = parser.parse_document(str(file_path))

        if not result["success"]:
            raise HTTPException(
                status_code=500,
                detail=f"文档解析失败: {result.get('error', '未知错误')}"
            )

        # 提取文本
        text = result["text"]

        # 如果是图像文件，尝试使用 YOLOv8 + OCR 精准识别
        if result["metadata"]["file_type"] == "image":
            if yolo_detector and ocr_engine:
                try:
                    logger.info(f"使用 YOLOv8 检测文本区域...")
                    # 使用 YOLOv8 检测文本区域
                    regions = yolo_detector.detect_text_regions(str(file_path))

                    if regions:
                        logger.info(f"检测到 {len(regions)} 个文本区域，使用 OCR 精准识别...")
                        # 使用 OCR 识别每个区域
                        region_results = ocr_engine.extract_text_from_regions(str(file_path), regions)

                        # 合并所有识别结果
                        ocr_texts = []
                        for region in region_results:
                            if region.get("text"):
                                ocr_texts.append(region["text"])

                        # 如果 OCR 识别到内容，使用 OCR 结果（优先）
                        if ocr_texts:
                            text = "\n".join(ocr_texts)
                            logger.info(f"OCR 识别完成，文本长度: {len(text)}")
                        else:
                            # 如果 OCR 没识别到内容，保留 DocumentParser 的结果
                            logger.info(f"OCR 未识别到内容，使用默认解析结果")
                    else:
                        # YOLOv8 未检测到文本区域，使用直接 OCR
                        logger.info(f"YOLOv8 未检测到文本区域，使用直接 OCR 识别...")
                        ocr_text = ocr_engine.extract_text_as_string(str(file_path))
                        if ocr_text and len(ocr_text.strip()) > 0:
                            text = ocr_text
                            logger.info(f"直接 OCR 识别完成，文本长度: {len(text)}")

                except Exception as e:
                    logger.warning(f"YOLOv8 + OCR 处理失败，使用默认解析结果: {e}")
            elif ocr_engine:
                # 没有 YOLOv8，但可以使用 OCR
                try:
                    logger.info(f"使用直接 OCR 识别图像...")
                    ocr_text = ocr_engine.extract_text_as_string(str(file_path))
                    if ocr_text and len(ocr_text.strip()) > 0:
                        text = ocr_text
                        logger.info(f"OCR 识别完成，文本长度: {len(text)}")
                except Exception as e:
                    logger.warning(f"OCR 识别失败: {e}")
            else:
                logger.warning(f"OCR 引擎未初始化，图像文字识别功能不可用")

        # 提取文本并添加到知识库
        if text and len(text.strip()) > 0:
            # 分块并向量化
            document_chunks = embedder.embed_document(text)

            # 添加到向量存储
            vector_store.add_documents([
                {
                    "doc_id": file.filename,
                    "chunk_id": i,
                    "text": chunk["text"],
                    "embedding": chunk["embedding"],
                    "metadata": {
                        "file_name": file.filename,
                        "file_type": result["metadata"]["file_type"],
                        "file_size": result["metadata"]["file_size"]
                    }
                }
                for i, chunk in enumerate(document_chunks)
            ])

            logger.info(f"文档 {file.filename} 已添加到知识库")
        else:
            logger.warning(f"文档 {file.filename} 没有提取到文字内容")

        return {
            "success": True,
            "file_name": file.filename,
            "file_type": result["metadata"]["file_type"],
            "text_length": len(text),
            "message": "文档上传并解析成功"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"上传文档失败: {e}")
        raise HTTPException(status_code=500, detail=f"上传文档失败: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: QueryRequest):
    """
    智能问答
    """
    try:
        if rag_pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="系统尚未初始化完成"
            )

        # 执行问答
        result = rag_pipeline.chat(
            query=request.query,
            k=request.k,
            temperature=request.temperature,
            use_hybrid_search=request.use_hybrid_search
        )

        return ChatResponse(
            answer=result["answer"],
            query=result["query"],
            num_retrieved=result["num_retrieved"]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答失败: {str(e)}")


@app.get("/documents")
async def list_documents():
    """
    列出知识库中的所有文档
    """
    try:
        doc_ids = document_manager.list_documents()
        return {
            "success": True,
            "documents": doc_ids,
            "total": len(doc_ids)
        }
    except Exception as e:
        logger.error(f"获取文档列表失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """
    删除指定的文档
    """
    try:
        vector_store.delete_document(doc_id)
        return {
            "success": True,
            "message": f"文档 {doc_id} 已删除"
        }
    except Exception as e:
        logger.error(f"删除文档失败: {e}")
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")


@app.get("/stats")
async def get_stats():
    """
    获取知识库统计信息
    """
    try:
        stats = vector_store.get_document_stats()
        return {
            "success": True,
            "stats": stats
        }
    except Exception as e:
        logger.error(f"获取统计信息失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {str(e)}")


@app.post("/save")
async def save_vector_store():
    """
    保存向量索引到磁盘
    """
    try:
        vector_store.save()
        return {
            "success": True,
            "message": "向量索引已保存"
        }
    except Exception as e:
        logger.error(f"保存向量索引失败: {e}")
        raise HTTPException(status_code=500, detail=f"保存向量索引失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)
