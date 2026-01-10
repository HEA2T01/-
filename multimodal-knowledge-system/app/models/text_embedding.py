"""
文本向量化模块 - 基于Sentence-BERT
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextEmbedder:
    """基于Sentence-BERT的文本向量化器"""

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
                 device: str = None):
        """
        初始化文本向量化器

        Args:
            model_name: 预训练模型名称
                - paraphrase-multilingual-MiniLM-L12-v2: 多语言轻量级模型
                - all-MiniLM-L6-v2: 英文轻量级模型
                - shibing624/text2vec-base-chinese: 中文优化模型
            device: 运行设备 ('cpu' 或 'cuda')
        """
        try:
            # 默认使用CPU，根据需要可以改为cuda
            if device is None:
                device = 'cpu'

            self.model = SentenceTransformer(model_name, device=device)
            self.model_name = model_name
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"文本向量化模型加载成功: {model_name}, 维度: {self.embedding_dim}")
        except Exception as e:
            logger.error(f"文本向量化模型加载失败: {e}")
            raise

    def embed_text(self, text: str) -> np.ndarray:
        """
        将单段文本转换为向量

        Args:
            text: 输入文本

        Returns:
            文本向量 (numpy array)
        """
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"文本向量化失败: {e}")
            return np.zeros(self.embedding_dim)

    def embed_texts(self, texts: List[str],
                    batch_size: int = 32,
                    show_progress: bool = False) -> np.ndarray:
        """
        批量将文本转换为向量

        Args:
            texts: 文本列表
            batch_size: 批处理大小
            show_progress: 是否显示进度

        Returns:
            文本向量矩阵 (N x embedding_dim)
        """
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=show_progress
            )
            return embeddings
        except Exception as e:
            logger.error(f"批量文本向量化失败: {e}")
            return np.zeros((len(texts), self.embedding_dim))

    def compute_similarity(self, embedding1: Union[np.ndarray, str],
                          embedding2: Union[np.ndarray, str]) -> float:
        """
        计算两个文本向量之间的余弦相似度

        Args:
            embedding1: 向量1或文本1
            embedding2: 向量2或文本2

        Returns:
            余弦相似度 (0-1之间)
        """
        try:
            # 如果输入是文本，先转换为向量
            if isinstance(embedding1, str):
                embedding1 = self.embed_text(embedding1)
            if isinstance(embedding2, str):
                embedding2 = self.embed_text(embedding2)

            # 归一化
            embedding1 = embedding1 / np.linalg.norm(embedding1)
            embedding2 = embedding2 / np.linalg.norm(embedding2)

            # 计算余弦相似度
            similarity = np.dot(embedding1, embedding2)
            return float(similarity)
        except Exception as e:
            logger.error(f"相似度计算失败: {e}")
            return 0.0

    def compute_similarities(self, query_embedding: Union[np.ndarray, str],
                           corpus_embeddings: np.ndarray) -> np.ndarray:
        """
        计算查询向量与多个向量之间的相似度

        Args:
            query_embedding: 查询向量或查询文本
            corpus_embeddings: 语料库向量矩阵

        Returns:
            相似度数组
        """
        try:
            # 如果输入是文本，先转换为向量
            if isinstance(query_embedding, str):
                query_embedding = self.embed_text(query_embedding)

            # 归一化
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
            corpus_embeddings = corpus_embeddings / np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)

            # 计算余弦相似度
            similarities = np.dot(corpus_embeddings, query_embedding)
            return similarities
        except Exception as e:
            logger.error(f"批量相似度计算失败: {e}")
            return np.zeros(len(corpus_embeddings))

    def chunk_text(self, text: str, chunk_size: int = 500,
                   overlap: int = 50) -> List[str]:
        """
        将长文本分块

        Args:
            text: 输入文本
            chunk_size: 块大小（字符数）
            overlap: 块之间的重叠字符数

        Returns:
            文本块列表
        """
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]

            # 如果不是最后一个块，尝试在句子边界处分割
            if end < text_len:
                # 寻找最近的句号、问号、感叹号
                separators = ['.', '。', '!', '！', '?', '？', '\n']
                for sep in separators:
                    last_sep = chunk.rfind(sep)
                    if last_sep > chunk_size * 0.7:  # 至少保留70%的内容
                        chunk = chunk[:last_sep + 1]
                        break

            chunks.append(chunk.strip())

            # 计算下一个块的起始位置（考虑重叠）
            start = end - overlap

        # 过滤空块
        chunks = [c for c in chunks if len(c) > 10]

        return chunks

    def embed_document(self, text: str, chunk_size: int = 500,
                      overlap: int = 50) -> List[dict]:
        """
        将文档分块并向量化

        Args:
            text: 文档文本
            chunk_size: 块大小
            overlap: 重叠大小

        Returns:
            文档块列表，每个包含:
            - chunk_id: 块ID
            - text: 文本内容
            - embedding: 向量
            - start_pos: 起始位置
        """
        chunks = self.chunk_text(text, chunk_size, overlap)
        embeddings = self.embed_texts(chunks, show_progress=False)

        documents = []
        start_pos = 0
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            documents.append({
                "chunk_id": idx,
                "text": chunk,
                "embedding": embedding,
                "start_pos": start_pos,
                "end_pos": start_pos + len(chunk)
            })
            # 更新下一个块的起始位置（简单估计）
            start_pos += len(chunk) - overlap

        return documents


# 全局实例，延迟加载
_embedder_instance = None


def get_embedder(model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> TextEmbedder:
    """获取全局向量化器实例"""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = TextEmbedder(model_name=model_name)
    return _embedder_instance
