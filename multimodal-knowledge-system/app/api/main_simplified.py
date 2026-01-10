"""
FastAPI 主应用 - 简化版本（用于快速演示）
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import logging
import os
from pathlib import Path
import sys
import numpy as np
import pickle

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import UPLOAD_DIR, VECTOR_DB_DIR, API_PORT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="多模态知识库系统",
    description="基于YOLO与OCR的多模态知识库构建与问答系统",
    version="1.0.0"
)

# 内存存储
knowledge_base = []
document_store = {}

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


# 启动事件
@app.on_event("startup")
async def startup_event():
    """应用启动时执行"""
    logger.info("应用启动中...")
    logger.info("简化模式启动（不依赖重型AI模型）")


# API端点
@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "多模态知识库系统 API (简化模式)",
        "version": "1.0.0",
        "status": "running",
        "mode": "simplified"
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}


@app.post("/upload", response_model=dict)
async def upload_document(file: UploadFile = File(...)):
    """
    上传并解析文档（简化版本）
    支持的格式: TXT
    """
    try:
        # 检查文件扩展名
        suffix = Path(file.filename).suffix.lower()
        allowed_extensions = {'.txt'}

        if suffix not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"简化模式仅支持TXT文件: {suffix}"
            )

        # 保存上传的文件
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # 读取文本内容
        text_content = content.decode('utf-8', errors='ignore')

        # 存储到知识库
        doc_id = file.filename
        document_store[doc_id] = {
            "text": text_content,
            "metadata": {
                "file_name": file.filename,
                "file_size": len(content),
                "file_type": "txt"
            }
        }

        # 简单分块
        chunks = []
        chunk_size = 500
        for i in range(0, len(text_content), chunk_size):
            chunk_text = text_content[i:i+chunk_size]
            chunks.append({
                "doc_id": doc_id,
                "chunk_id": len(chunks),
                "text": chunk_text
            })
            knowledge_base.append({
                "doc_id": doc_id,
                "chunk_id": len(chunks),
                "text": chunk_text
            })

        logger.info(f"文件已保存: {file_path}")
        logger.info(f"文档 {file.filename} 已添加到知识库，共 {len(chunks)} 个文本块")

        return {
            "success": True,
            "file_name": file.filename,
            "file_type": "txt",
            "text_length": len(text_content),
            "chunks": len(chunks),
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
    智能问答（简化版本 - 基于关键词匹配）
    """
    try:
        query = request.query.lower()

        # 简单的关键词匹配
        relevant_chunks = []
        for chunk in knowledge_base:
            text = chunk["text"].lower()
            score = 0.0

            # 简单的匹配策略
            if query in text:
                score = 1.0 - (text.find(query) / len(text))
            elif any(word in text for word in query.split() if len(word) > 1):
                score = 0.5

            if score > 0:
                relevant_chunks.append({
                    "score": score,
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"]
                })

        # 按分数排序
        relevant_chunks.sort(key=lambda x: x["score"], reverse=True)
        top_chunks = relevant_chunks[:request.k]

        # 生成回答
        if top_chunks:
            context = "\n\n".join([chunk["text"] for chunk in top_chunks])
            answer = f"根据知识库，我找到了以下相关信息（相关度 {top_chunks[0]['score']:.2f}）：\n\n{context}\n\n注意：这是简化版本，基于关键词匹配。完整版本需要安装AI模型。"
        else:
            answer = "抱歉，我在知识库中没有找到与您问题相关的信息。请尝试其他关键词。"

        return ChatResponse(
            answer=answer,
            query=request.query,
            num_retrieved=len(top_chunks)
        )

    except Exception as e:
        logger.error(f"问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答失败: {str(e)}")


@app.get("/documents")
async def list_documents():
    """
    列出知识库中的所有文档
    """
    try:
        doc_ids = list(document_store.keys())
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
        if doc_id not in document_store:
            raise HTTPException(status_code=404, detail=f"文档 {doc_id} 不存在")

        del document_store[doc_id]

        # 从知识库中删除相关块
        knowledge_base[:] = [chunk for chunk in knowledge_base if chunk["doc_id"] != doc_id]

        return {
            "success": True,
            "message": f"文档 {doc_id} 已删除"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除文档失败: {e}")
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")


@app.get("/stats")
async def get_stats():
    """
    获取知识库统计信息
    """
    try:
        return {
            "success": True,
            "stats": {
                "total_documents": len(document_store),
                "total_chunks": len(knowledge_base),
                "embedding_dim": 0,
                "index_type": "simple_keyword_match",
                "mode": "simplified"
            }
        }
    except Exception as e:
        logger.error(f"获取统计信息失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {str(e)}")


@app.post("/save")
async def save_vector_store():
    """
    保存知识库到磁盘（简化版本）
    """
    try:
        save_path = VECTOR_DB_DIR / "simple_knowledge_base.pkl"
        with open(save_path, 'wb') as f:
            pickle.dump({
                "knowledge_base": knowledge_base,
                "document_store": document_store
            }, f)

        return {
            "success": True,
            "message": f"知识库已保存到 {save_path}"
        }
    except Exception as e:
        logger.error(f"保存知识库失败: {e}")
        raise HTTPException(status_code=500, detail=f"保存知识库失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)
