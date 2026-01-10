"""
文本向量化模块 - 基于Ollama
"""
import requests
import numpy as np
from typing import List, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextEmbedderOllama:
    """基于Ollama的文本向量化器"""

    def __init__(self, ollama_base_url: str = "http://localhost:11434",
                 model_name: str = "nomic-embed-text"):
        """
        初始化文本向量化器

        Args:
            ollama_base_url: Ollama服务地址
            model_name: Ollama embedding模型名称
                - nomic-embed-text: 推荐，轻量级，多语言支持（274MB）
                - mxbai-embed-large: 高质量（669MB）
                - all-minilm: 极轻量级（中文支持一般）
        """
        self.ollama_base_url = ollama_base_url.rstrip('/')
        self.model_name = model_name
        self.embedding_dim = None

        # 检查 Ollama 连接
        if not self._check_connection():
            raise ConnectionError(f"无法连接到 Ollama 服务: {ollama_base_url}")

        # 检查模型是否存在
        if not self._check_model():
            raise ValueError(f"Ollama 中不存在模型: {model_name}\n"
                           f"请先下载: ollama pull {model_name}")

        # 获取向量维度
        self.embedding_dim = self._get_embedding_dim()
        logger.info(f"Ollama文本向量化器初始化成功: {model_name}, 维度: {self.embedding_dim}")

    def _check_connection(self) -> bool:
        """检查Ollama服务连接"""
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Ollama连接失败: {e}")
            return False

    def _check_model(self) -> bool:
        """检查模型是否存在"""
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model.get('name', '').split(':')[0] for model in models]
                return self.model_name in model_names or any(self.model_name in m for m in model_names)
            return False
        except Exception as e:
            logger.error(f"检查模型失败: {e}")
            return False

    def _get_embedding_dim(self) -> int:
        """获取向量维度（通过测试一次嵌入）"""
        try:
            embedding = self.embed_text("test")
            return len(embedding)
        except Exception as e:
            logger.error(f"获取向量维度失败: {e}")
            return 768  # 默认值

    def embed_text(self, text: str) -> np.ndarray:
        """
        将单段文本转换为向量

        Args:
            text: 输入文本

        Returns:
            文本向量 (numpy array)
        """
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/embeddings",
                json={
                    "model": self.model_name,
                    "prompt": text
                },
                timeout=30
            )
            response.raise_for_status()

            embedding = response.json().get('embedding', [])
            return np.array(embedding, dtype=np.float32)

        except requests.exceptions.Timeout:
            logger.error("Ollama embedding API 调用超时")
            return np.zeros(self.embedding_dim or 768)
        except Exception as e:
            logger.error(f"文本向量化失败: {e}")
            return np.zeros(self.embedding_dim or 768)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        批量将文本转换为向量

        Args:
            texts: 文本列表

        Returns:
            文本向量矩阵 (N x embedding_dim)
        """
        embeddings = []
        for i, text in enumerate(texts):
            if i % 10 == 0:
                logger.debug(f"处理进度: {i}/{len(texts)}")
            embedding = self.embed_text(text)
            embeddings.append(embedding)

        return np.array(embeddings, dtype=np.float32)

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
        """
        # 分块
        chunks = self.chunk_text(text, chunk_size, overlap)

        # 批量向量化
        embeddings = self.embed_texts(chunks)

        # 组装结果
        results = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            results.append({
                "chunk_id": i,
                "text": chunk,
                "embedding": embedding
            })

        logger.info(f"文档已分块并向量化，共 {len(results)} 个块")
        return results


# 使用示例
if __name__ == "__main__":
    # 初始化（需要先下载模型: ollama pull nomic-embed-text）
    embedder = TextEmbedderOllama(
        ollama_base_url="http://localhost:11434",
        model_name="nomic-embed-text"
    )

    # 单文本嵌入
    text = "这是一个测试文本"
    embedding = embedder.embed_text(text)
    print(f"向量维度: {len(embedding)}")

    # 相似度计算
    text1 = "人工智能是未来"
    text2 = "机器学习很重要"
    similarity = embedder.compute_similarity(text1, text2)
    print(f"相似度: {similarity:.4f}")
