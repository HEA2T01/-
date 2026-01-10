"""
Streamlit 前端界面
"""
import streamlit as st
import requests
from pathlib import Path
import json
from typing import List
import os

# 配置
API_URL = os.getenv("API_URL", "http://localhost:8000")

# 页面配置
st.set_page_config(
    page_title="多模态知识库系统",
    page_icon="📚",
    layout="wide"
)


def api_request(endpoint: str, method: str = "GET", data: dict = None, files: dict = None):
    """
    发送API请求

    Args:
        endpoint: API端点
        method: 请求方法
        data: 请求数据
        files: 上传文件

    Returns:
        响应数据
    """
    url = f"{API_URL}{endpoint}"

    try:
        if method == "GET":
            response = requests.get(url, timeout=30)
        elif method == "POST":
            if files:
                response = requests.post(url, files=files, timeout=60)
            else:
                response = requests.post(url, json=data, timeout=30)
        elif method == "DELETE":
            response = requests.delete(url, timeout=30)
        else:
            raise ValueError(f"不支持的请求方法: {method}")

        response.raise_for_status()
        return response.json()

    except requests.exceptions.Timeout:
        st.error("请求超时，请稍后重试")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"请求失败: {str(e)}")
        return None


def main():
    """主函数"""

    # 侧边栏
    st.sidebar.title("📚 多模态知识库系统")
    st.sidebar.markdown("---")

    # 页面选择
    page = st.sidebar.radio(
        "选择功能",
        ["📤 文档上传", "💬 智能问答", "📊 知识库管理"]
    )

    # 文档上传页面
    if page == "📤 文档上传":
        st.title("📤 文档上传")

        st.markdown("""
        支持上传以下格式的文档：
        - 📄 PDF文档
        - 📝 Word文档 (DOCX)
        - 📃 纯文本文件 (TXT)
        - 🖼️ 图像文件 (PNG, JPG, JPEG, BMP, TIFF)
        """)

        # 文件上传
        uploaded_file = st.file_uploader(
            "选择文件",
            type=['pdf', 'docx', 'txt', 'png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="支持PDF、Word、TXT和图像格式"
        )

        if uploaded_file is not None:
            # 显示文件信息
            st.info(f"文件名: {uploaded_file.name}")
            st.info(f"文件大小: {uploaded_file.size / 1024:.2f} KB")

            # 上传按钮
            if st.button("上传并解析", type="primary"):
                with st.spinner("正在上传和解析文档..."):
                    files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
                    result = api_request("/upload", method="POST", files=files)

                    if result and result.get("success"):
                        st.success(f"✅ 文档上传成功！")
                        st.info(f"文档类型: {result['file_type']}")
                        st.info(f"文本长度: {result['text_length']} 字符")
                    else:
                        st.error("❌ 文档上传失败")

    # 智能问答页面
    elif page == "💬 智能问答":
        st.title("💬 智能问答")

        # 检索参数
        with st.expander("⚙️ 检索参数设置", expanded=False):
            k = st.slider("检索文档数量", min_value=1, max_value=10, value=5, step=1)
            temperature = st.slider("生成温度", min_value=0.0, max_value=1.0, value=0.7, step=0.1)
            use_hybrid = st.checkbox("使用混合检索", value=False)

        # 对话历史
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # 显示对话历史
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # 用户输入
        if user_input := st.chat_input("请输入您的问题..."):
            # 显示用户消息
            with st.chat_message("user"):
                st.markdown(user_input)
            st.session_state.messages.append({"role": "user", "content": user_input})

            # 发送API请求
            with st.chat_message("assistant"):
                with st.spinner("正在思考..."):
                    request_data = {
                        "query": user_input,
                        "k": k,
                        "temperature": temperature,
                        "use_hybrid_search": use_hybrid
                    }
                    result = api_request("/chat", method="POST", data=request_data)

                    if result:
                        # 显示回答
                        st.markdown(result["answer"])
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": result["answer"]
                        })

                        # 显示检索信息
                        if result.get("num_retrieved", 0) > 0:
                            st.info(f"📚 检索到 {result['num_retrieved']} 篇相关文档")
                    else:
                        st.error("抱歉，无法获取回答")

        # 清空对话
        if st.button("清空对话历史"):
            st.session_state.messages = []
            st.rerun()

    # 知识库管理页面
    elif page == "📊 知识库管理":
        st.title("📊 知识库管理")

        # 获取统计信息
        stats = api_request("/stats")

        if stats and stats.get("success"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("总文档数", stats["stats"]["total_documents"])

            with col2:
                st.metric("总文档块数", stats["stats"]["total_chunks"])

            with col3:
                st.metric("向量维度", stats["stats"]["embedding_dim"])

        st.markdown("---")

        # 文档列表
        st.subheader("📋 文档列表")

        documents = api_request("/documents")

        if documents and documents.get("success"):
            docs = documents["documents"]

            if docs:
                for doc_id in docs:
                    col1, col2, col3 = st.columns([4, 1, 1])

                    with col1:
                        st.text(doc_id)

                    with col2:
                        if st.button("查看", key=f"view_{doc_id}"):
                            # TODO: 实现查看文档详情
                            st.info(f"查看文档: {doc_id}")

                    with col3:
                        if st.button("删除", key=f"delete_{doc_id}"):
                            result = api_request(f"/documents/{doc_id}", method="DELETE")
                            if result and result.get("success"):
                                st.success(f"✅ 文档 {doc_id} 已删除")
                                st.rerun()
            else:
                st.info("知识库中没有文档")
        else:
            st.error("获取文档列表失败")

        st.markdown("---")

        # 保存向量索引
        if st.button("💾 保存向量索引", type="primary"):
            result = api_request("/save", method="POST")
            if result and result.get("success"):
                st.success("✅ 向量索引已保存")
            else:
                st.error("保存失败")

        # 健康检查
        st.markdown("---")
        st.subheader("🔍 系统状态")

        health = api_request("/health")

        if health:
            if health.get("status") == "healthy":
                st.success("✅ 系统运行正常")
            else:
                st.error("❌ 系统异常")
        else:
            st.error("⚠️ 无法连接到API服务")


if __name__ == "__main__":
    main()
