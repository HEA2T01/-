"""
FAISS 向量检索系统
"""
import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """基于FAISS的向量存储与检索系统"""

    def __init__(self, embedding_dim: int = 768, index_type: str = "flat",
                 index_path: Optional[str] = None):
        """
        初始化向量存储

        Args:
            embedding_dim: 向量维度
            index_type: 索引类型 ('flat', 'ivf', 'hnsw')
            index_path: 索引文件路径
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.index_path = index_path

        # 存储文档元数据
        self.documents = []  # 存储所有文档的元数据
        self.document_chunks = []  # 存储文档块的元数据

        # 创建FAISS索引
        if index_type == "flat":
            # 最精确的索引，适合小规模数据
            self.index = faiss.IndexFlatIP(embedding_dim)  # 内积索引
        elif index_type == "ivf":
            # IVF索引，适合中等规模数据
            quantizer = faiss.IndexFlatIP(embedding_dim)
            nlist = 100  # 聚类中心数量
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dim, nlist)
        elif index_type == "hnsw":
            # HNSW索引，适合大规模数据
            self.index = faiss.IndexHNSWFlat(embedding_dim, 32)
        else:
            raise ValueError(f"不支持的索引类型: {index_type}")

        logger.info(f"FAISS索引初始化成功 (类型: {index_type}, 维度: {embedding_dim})")

    def add_documents(self, documents: List[Dict],
                       embeddings: Optional[np.ndarray] = None):
        """
        添加文档到向量存储

        Args:
            documents: 文档列表，每个文档包含:
                - doc_id: 文档ID
                - text: 文本内容
                - embedding: 向量 (如果embeddings为None)
                - metadata: 元数据
            embeddings: 预计算的向量矩阵
        """
        if not documents:
            logger.warning("没有文档需要添加")
            return

        # 如果没有提供向量，从文档中提取
        if embeddings is None:
            embeddings = np.array([doc["embedding"] for doc in documents])
        else:
            embeddings = np.array(embeddings)

        # 归一化向量（用于内积索引）
        faiss.normalize_L2(embeddings)

        # 添加向量到索引
        start_idx = self.index.ntotal
        self.index.add(embeddings)
        end_idx = self.index.ntotal

        # 存储文档元数据
        for i, doc in enumerate(documents):
            doc_chunk = {
                "index_id": start_idx + i,
                "doc_id": doc.get("doc_id", f"doc_{start_idx + i}"),
                "chunk_id": doc.get("chunk_id", i),
                "text": doc["text"],
                "embedding": doc["embedding"],
                "metadata": doc.get("metadata", {})
            }
            self.document_chunks.append(doc_chunk)

        logger.info(f"成功添加 {len(documents)} 个文档块到向量存储")

    def search(self, query_embedding: np.ndarray,
               k: int = 5,
               doc_ids: Optional[List[str]] = None) -> List[Dict]:
        """
        相似度搜索

        Args:
            query_embedding: 查询向量
            k: 返回前k个结果
            doc_ids: 可选，限制搜索范围到特定文档

        Returns:
            搜索结果列表，每个结果包含:
            - score: 相似度分数
            - text: 文本内容
            - doc_id: 文档ID
            - chunk_id: 块ID
            - metadata: 元数据
        """
        if self.index.ntotal == 0:
            logger.warning("向量存储为空，无法搜索")
            return []

        # 归一化查询向量
        query_vector = np.array(query_embedding).reshape(1, -1)
        faiss.normalize_L2(query_vector)

        # 执行搜索
        scores, indices = self.index.search(query_vector, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS返回-1表示没有找到
                continue

            # 获取文档块元数据
            if idx < len(self.document_chunks):
                chunk = self.document_chunks[idx]

                # 如果指定了doc_ids，过滤结果
                if doc_ids and chunk["doc_id"] not in doc_ids:
                    continue

                results.append({
                    "score": float(score),
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                    "index_id": idx,
                    "metadata": chunk["metadata"]
                })

        logger.info(f"搜索返回 {len(results)} 个结果")
        return results

    def save(self, index_path: Optional[str] = None,
             metadata_path: Optional[str] = None):
        """
        保存索引和元数据到文件

        Args:
            index_path: 索引文件路径
            metadata_path: 元数据文件路径
        """
        if index_path is None:
            index_path = self.index_path

        if index_path is None:
            raise ValueError("必须指定索引文件路径")

        # 保存FAISS索引
        faiss.write_index(self.index, index_path)

        # 保存元数据
        if metadata_path is None:
            metadata_path = str(Path(index_path).parent / f"{Path(index_path).stem}_metadata.pkl")

        metadata = {
            "documents": self.documents,
            "document_chunks": self.document_chunks,
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type
        }

        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)

        logger.info(f"向量存储已保存: {index_path}")

    def load(self, index_path: Optional[str] = None,
             metadata_path: Optional[str] = None):
        """
        从文件加载索引和元数据

        Args:
            index_path: 索引文件路径
            metadata_path: 元数据文件路径
        """
        if index_path is None:
            index_path = self.index_path

        if index_path is None:
            raise ValueError("必须指定索引文件路径")

        # 加载FAISS索引
        self.index = faiss.read_index(index_path)

        # 加载元数据
        if metadata_path is None:
            metadata_path = str(Path(index_path).parent / f"{Path(index_path).stem}_metadata.pkl")

        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)

        self.documents = metadata["documents"]
        self.document_chunks = metadata["document_chunks"]
        self.embedding_dim = metadata["embedding_dim"]
        self.index_type = metadata["index_type"]

        logger.info(f"向量存储已加载: {index_path}")

    def delete_document(self, doc_id: str):
        """
        删除指定文档的所有块

        注意: FAISS不支持直接删除，需要重建索引

        Args:
            doc_id: 要删除的文档ID
        """
        # 过滤掉要删除的文档块
        remaining_chunks = [chunk for chunk in self.document_chunks
                           if chunk["doc_id"] != doc_id]

        if len(remaining_chunks) == len(self.document_chunks):
            logger.warning(f"未找到文档ID: {doc_id}")
            return

        # 重建索引
        self.index.reset()
        for chunk in remaining_chunks:
            embedding = np.array(chunk["embedding"]).reshape(1, -1)
            faiss.normalize_L2(embedding)
            self.index.add(embedding)

        # 更新元数据
        self.document_chunks = remaining_chunks

        logger.info(f"已删除文档: {doc_id}")

    def get_document_stats(self) -> Dict:
        """
        获取向量存储的统计信息

        Returns:
            统计信息字典
        """
        doc_ids = set(chunk["doc_id"] for chunk in self.document_chunks)

        return {
            "total_chunks": len(self.document_chunks),
            "total_documents": len(doc_ids),
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type
        }

    def hybrid_search(self, query_embedding: np.ndarray,
                      keyword: str = "",
                      k: int = 5,
                      keyword_weight: float = 0.3) -> List[Dict]:
        """
        混合搜索：语义检索 + 关键词匹配

        Args:
            query_embedding: 查询向量
            keyword: 关键词
            k: 返回结果数量
            keyword_weight: 关键词权重 (0-1)

        Returns:
            混合搜索结果
        """
        # 获取语义检索结果
        semantic_results = self.search(query_embedding, k=k*2)  # 获取更多候选

        # 计算关键词匹配分数
        for result in semantic_results:
            keyword_score = 0.0
            if keyword:
                text_lower = result["text"].lower()
                keyword_lower = keyword.lower()

                # 精确匹配
                if keyword_lower in text_lower:
                    keyword_score = 1.0
                # 部分匹配
                elif any(word in text_lower for word in keyword_lower.split()):
                    keyword_score = 0.5

            # 混合分数
            result["hybrid_score"] = (
                (1 - keyword_weight) * result["score"] +
                keyword_weight * keyword_score
            )

        # 按混合分数排序
        semantic_results.sort(key=lambda x: x["hybrid_score"], reverse=True)

        return semantic_results[:k]


class DocumentManager:
    """文档管理器，用于管理文档的增删改查"""

    def __init__(self, vector_store: VectorStore):
        """
        初始化文档管理器

        Args:
            vector_store: 向量存储实例
        """
        self.vector_store = vector_store

    def add_document(self, doc_id: str, text: str,
                     embeddings: List[np.ndarray],
                     metadata: Optional[Dict] = None):
        """
        添加文档（可能包含多个块）

        Args:
            doc_id: 文档ID
            text: 完整文本
            embeddings: 文档块的向量列表
            metadata: 文档元数据
        """
        # 创建文档块
        documents = []
        for chunk_id, embedding in enumerate(embeddings):
            documents.append({
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "text": text,  # 简化版本，实际应该分块
                "embedding": embedding,
                "metadata": metadata or {}
            })

        # 添加到向量存储
        self.vector_store.add_documents(documents)

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """
        获取文档的所有块

        Args:
            doc_id: 文档ID

        Returns:
            文档块列表
        """
        chunks = [chunk for chunk in self.vector_store.document_chunks
                 if chunk["doc_id"] == doc_id]

        # 按chunk_id排序
        chunks.sort(key=lambda x: x["chunk_id"])

        return chunks

    def list_documents(self) -> List[str]:
        """
        列出所有文档ID

        Returns:
            文档ID列表
        """
        doc_ids = set(chunk["doc_id"] for chunk in self.vector_store.document_chunks)
        return sorted(list(doc_ids))
