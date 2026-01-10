"""
RAG (Retrieval-Augmented Generation) 智能问答引擎
整合向量检索与Ollama本地大语言模型
"""
import requests
import json
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGEngine:
    """基于检索增强生成的问答引擎"""

    def __init__(self, ollama_base_url: str = "http://localhost:11434",
                 ollama_model: str = "qwen2:7b"):
        """
        初始化RAG引擎

        Args:
            ollama_base_url: Ollama服务地址
            ollama_model: 使用的模型名称
        """
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.conversation_history = []  # 对话历史

        # 系统提示词
        self.system_prompt = """你是一个专业的知识库问答助手。请根据提供的上下文信息回答用户的问题。

回答时请注意：
1. 尽量使用上下文中的信息回答
2. 如果上下文中没有相关信息，请明确告知
3. 回答要准确、简洁、有条理
4. 可以适当引用上下文中的原文
5. 保持专业和友好的语气

现在，请根据以下上下文回答用户的问题：
"""

        logger.info(f"RAG引擎初始化成功 (模型: {ollama_model})")

    def generate_prompt(self, query: str, context_docs: List[Dict]) -> str:
        """
        生成提示词

        Args:
            query: 用户查询
            context_docs: 检索到的上下文文档

        Returns:
            完整的提示词
        """
        # 构建上下文
        context_text = ""
        for i, doc in enumerate(context_docs, 1):
            context_text += f"\n【上下文 {i}】（相关度：{doc.get('score', 0):.2f}）\n"
            context_text += f"{doc['text']}\n"

        # 组合提示词
        prompt = f"{self.system_prompt}\n\n"
        prompt += f"上下文信息：\n{context_text}\n\n"
        prompt += f"用户问题：{query}\n\n"
        prompt += "请回答："

        return prompt

    def call_ollama(self, prompt: str, temperature: float = 0.7,
                    max_tokens: int = 1000) -> str:
        """
        调用Ollama API生成回答

        Args:
            prompt: 输入提示词
            temperature: 温度参数，控制随机性
            max_tokens: 最大生成token数

        Returns:
            生成的回答
        """
        try:
            url = f"{self.ollama_base_url}/api/generate"
            payload = {
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }

            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()

            result = response.json()
            answer = result.get("response", "").strip()

            return answer

        except requests.exceptions.Timeout:
            logger.error("Ollama API调用超时")
            return "抱歉，生成回答超时，请稍后重试。"
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API调用失败: {e}")
            return "抱歉，无法连接到模型服务，请检查Ollama是否正常运行。"
        except Exception as e:
            logger.error(f"生成回答失败: {e}")
            return "抱歉，生成回答时发生错误。"

    def query(self, query: str, context_docs: List[Dict],
             temperature: float = 0.7,
             use_history: bool = True) -> Dict:
        """
        执行问答查询

        Args:
            query: 用户查询
            context_docs: 检索到的上下文文档
            temperature: 温度参数
            use_history: 是否使用对话历史

        Returns:
            问答结果，包含:
            - answer: 回答内容
            - context_docs: 使用的上下文文档
            - query: 用户查询
        """
        try:
            # 如果没有上下文文档
            if not context_docs:
                return {
                    "answer": "抱歉，我在知识库中没有找到相关信息。请尝试重新表述您的问题。",
                    "context_docs": [],
                    "query": query
                }

            # 生成提示词
            prompt = self.generate_prompt(query, context_docs)

            # 添加对话历史
            if use_history and self.conversation_history:
                history_prompt = "\n\n之前的对话：\n"
                for i, (q, a) in enumerate(self.conversation_history[-3:], 1):
                    history_prompt += f"问{i}：{q}\n答{i}：{a}\n"
                prompt = history_prompt + "\n\n" + prompt

            # 调用Ollama生成回答
            answer = self.call_ollama(prompt, temperature=temperature)

            # 更新对话历史
            if use_history:
                self.conversation_history.append((query, answer))
                # 保持历史长度不超过10轮
                if len(self.conversation_history) > 10:
                    self.conversation_history = self.conversation_history[-10:]

            return {
                "answer": answer,
                "context_docs": context_docs,
                "query": query
            }

        except Exception as e:
            logger.error(f"查询失败: {e}")
            return {
                "answer": f"抱歉，查询时发生错误：{str(e)}",
                "context_docs": context_docs,
                "query": query
            }

    def clear_history(self):
        """清空对话历史"""
        self.conversation_history = []
        logger.info("对话历史已清空")

    def get_history(self) -> List[Dict]:
        """
        获取对话历史

        Returns:
            对话历史列表
        """
        return [
            {"query": q, "answer": a}
            for q, a in self.conversation_history
        ]

    def query_with_citations(self, query: str, context_docs: List[Dict],
                            temperature: float = 0.7) -> Dict:
        """
        带引用的问答，在回答中标注来源

        Args:
            query: 用户查询
            context_docs: 上下文文档
            temperature: 温度参数

        Returns:
            问答结果，包含引用信息
        """
        # 修改系统提示词，要求标注引用
        original_prompt = self.system_prompt
        self.system_prompt = """你是一个专业的知识库问答助手。请根据提供的上下文信息回答用户的问题。

回答时请注意：
1. 尽量使用上下文中的信息回答
2. 在引用的具体内容后标注来源，格式为【上下文X】
3. 如果上下文中没有相关信息，请明确告知
4. 回答要准确、简洁、有条理
5. 保持专业和友好的语气

现在，请根据以下上下文回答用户的问题：
"""

        # 执行查询
        result = self.query(query, context_docs, temperature=temperature)

        # 恢复原始提示词
        self.system_prompt = original_prompt

        # 添加引用信息
        result["citations"] = [
            {
                "id": i + 1,
                "doc_id": doc.get("doc_id"),
                "text": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
                "score": doc.get("score", 0)
            }
            for i, doc in enumerate(context_docs)
        ]

        return result

    def check_ollama_connection(self) -> bool:
        """
        检查Ollama服务是否可用

        Returns:
            True表示服务可用
        """
        try:
            url = f"{self.ollama_base_url}/api/tags"
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Ollama服务不可用: {e}")
            return False

    def list_ollama_models(self) -> List[str]:
        """
        获取Ollama可用的模型列表

        Returns:
            模型名称列表
        """
        try:
            url = f"{self.ollama_base_url}/api/tags"
            response = requests.get(url, timeout=5)
            response.raise_for_status()

            data = response.json()
            models = [model["name"] for model in data.get("models", [])]

            return models

        except Exception as e:
            logger.error(f"获取模型列表失败: {e}")
            return []


class RAGPipeline:
    """完整的RAG管道，整合向量检索和问答生成"""

    def __init__(self, vector_store, text_embedder, rag_engine: RAGEngine):
        """
        初始化RAG管道

        Args:
            vector_store: 向量存储实例
            text_embedder: 文本向量化器
            rag_engine: RAG问答引擎
        """
        self.vector_store = vector_store
        self.text_embedder = text_embedder
        self.rag_engine = rag_engine

    def chat(self, query: str, k: int = 5,
             temperature: float = 0.7,
             use_hybrid_search: bool = False) -> Dict:
        """
        完整的问答流程

        Args:
            query: 用户查询
            k: 检索文档数量
            temperature: 温度参数
            use_hybrid_search: 是否使用混合搜索

        Returns:
            问答结果
        """
        try:
            # 1. 将查询向量化
            query_embedding = self.text_embedder.embed_text(query)

            # 2. 检索相关文档
            if use_hybrid_search:
                # 提取关键词
                keywords = query.split()[:3]
                keyword = " ".join(keywords)
                context_docs = self.vector_store.hybrid_search(
                    query_embedding,
                    keyword=keyword,
                    k=k
                )
            else:
                context_docs = self.vector_store.search(query_embedding, k=k)

            # 3. 如果没有检索到文档
            if not context_docs:
                return {
                    "answer": "抱歉，我在知识库中没有找到与您问题相关的信息。请尝试：
1. 重新表述您的问题
2. 使用不同的关键词
3. 确认知识库中是否包含相关内容",
                    "context_docs": [],
                    "query": query,
                    "num_retrieved": 0
                }

            # 4. 生成回答
            result = self.rag_engine.query(
                query,
                context_docs,
                temperature=temperature
            )

            # 添加检索信息
            result["num_retrieved"] = len(context_docs)

            return result

        except Exception as e:
            logger.error(f"RAG问答失败: {e}")
            return {
                "answer": f"抱歉，问答过程中发生错误：{str(e)}",
                "context_docs": [],
                "query": query,
                "num_retrieved": 0
            }

    def add_document_to_knowledge_base(self, doc_id: str, text: str,
                                       metadata: Optional[Dict] = None):
        """
        添加文档到知识库

        Args:
            doc_id: 文档ID
            text: 文档文本
            metadata: 元数据
        """
        try:
            # 分块并向量化
            document_chunks = self.text_embedder.embed_document(text)

            # 添加到向量存储
            self.vector_store.add_documents(document_chunks)

            logger.info(f"文档 {doc_id} 已添加到知识库")

        except Exception as e:
            logger.error(f"添加文档到知识库失败: {e}")
            raise
