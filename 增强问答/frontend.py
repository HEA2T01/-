import streamlit as st
import requests
import pymysql
from datetime import datetime

# 页面配置
st.set_page_config(page_title="智能知识库系统", layout="wide")
st.title("🧠 智能知识库管理系统")

# 数据库连接
def get_db():
    return pymysql.connect(
        host="localhost",
        user="root",
        password="123456",
        database="knowledge_base1",
        charset='utf8mb4',
        cursorclass=pymysql.cursors.DictCursor
    )

# 三场景选项卡
tab_upload, tab_qa, tab_status = st.tabs(["📤 知识库构建", "❓ 智能问答", "📊 知识库状态"])

# ========== 场景1：知识库构建 ==========
with tab_upload:
    st.header("文档上传与处理")
    with st.expander("📝 支持文档类型说明", expanded=True):
        cols = st.columns(3)
        cols[0].info("PDF文档\n\n• 完整格式保留\n• 支持多页解析")
        cols[1].info("Word文档\n\n• 标题结构识别\n• 表格内容提取") 
        cols[2].info("文本文件\n\n• 快速处理\n• 纯文本解析")

    uploaded_file = st.file_uploader("选择待处理的文档", type=["pdf", "docx", "txt"])
    if uploaded_file and st.button("开始处理"):
        with st.status("文档处理中...", expanded=True) as status:
            st.write("上传文件中...")
            response = requests.post(
                "http://localhost:8000/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())}
            )
            
            if response.status_code == 200:
                res = response.json()
                st.success(f"✅ 处理完成！共生成 {res['chunks']} 个知识块")
                st.json(res, expanded=False)
            else:
                st.error(f"❌ 处理失败: {response.text}")
            status.update(label="处理完成", state="complete")

# ========== 场景2：智能问答 ========== 
with tab_qa:
    st.header("知识检索增强问答")
    query = st.text_area("输入您的问题:", height=100, 
                        placeholder="例如：北京市朝阳区人才引进政策的具体条件有哪些？")
    
    if st.button("获取答案", type="primary"):
        if not query:
            st.warning("请输入问题")
        else:
            with st.spinner("正在检索知识库并生成回答..."):
                response = requests.post(
                    "http://localhost:8000/query",
                    json={"question": query}
                )
                
            if response.status_code == 200:
                result = response.json()
                
                # 显示回答
                st.subheader("AI回答")
                st.markdown(f"```\n{result['answer']}\n```")
                
                # 场景3：显示知识块来源
                st.subheader("📌 参考知识块")
                with get_db() as conn:
                    with conn.cursor() as cursor:
                        for ref in result['references']:
                            cursor.execute(
                                "SELECT d.file_name, c.chunk_text FROM chunks c "
                                "JOIN documents d ON c.doc_id = d.id "
                                "WHERE c.id = %s", (ref['chunk_id'],)
                            )
                            data = cursor.fetchone()
                            
                            with st.expander(f"📄 文档来源: {data['file_name']}"):
                                st.markdown(f"**相关性得分:** {ref['score']:.3f}")
                                st.divider()
                                st.text(data['chunk_text'])
            else:
                st.error(f"查询失败: {response.text}")

# ========== 场景3：知识库状态 ==========
with tab_status:
    st.header("知识库统计分析")
    
    with get_db() as conn:
        with conn.cursor() as cursor:
            # 1. 首先检查表结构
            cursor.execute("DESCRIBE documents")
            doc_columns = [row['Field'] for row in cursor.fetchall()]
            name_column = 'file_name' if 'file_name' in doc_columns else (
                'filename' if 'filename' in doc_columns else doc_columns[1]  # 默认取第二列
            )
            
            # 2. 统计卡片
            cols = st.columns(3)
            cursor.execute("SELECT COUNT(*) as count FROM documents")
            cols[0].metric("📑 文档总数", cursor.fetchone()['count'])
            
            cursor.execute("SELECT COUNT(*) as count FROM chunks") 
            cols[1].metric("🧱 知识块总数", cursor.fetchone()['count'])
            
            cursor.execute("SELECT COUNT(DISTINCT file_type) as count FROM documents")
            cols[2].metric("📚 文档类型", cursor.fetchone()['count'])
            
            # 3. 最近文档
            st.subheader("最近上传的文档")
            cursor.execute(f"""
                SELECT {name_column} as display_name, file_type, created_at 
                FROM documents ORDER BY created_at DESC LIMIT 5
            """)
            recent_docs = cursor.fetchall()
            st.dataframe(
                recent_docs,
                column_config={
                    "created_at": st.column_config.DatetimeColumn("上传时间"),
                    "file_type": "文档类型",
                    "display_name": "文件名"
                },
                hide_index=True
            )
            
            # 4. 知识块分布（修复后的版本）
            st.subheader("知识块分布")
            cursor.execute(f"""
                SELECT 
                    d.{name_column} AS file_name,
                    COUNT(c.id) AS chunks 
                FROM documents d 
                LEFT JOIN chunks c ON d.id = c.doc_id
                GROUP BY d.{name_column}
                HAVING COUNT(c.id) > 0  # 只显示有知识块的文档
                ORDER BY chunks DESC
                LIMIT 10
            """)
            chunk_dist = cursor.fetchall()
            
            if chunk_dist:
                st.bar_chart(
                    data=chunk_dist,
                    x="file_name",
                    y="chunks"
                )
            else:
                st.info("暂无足够数据生成分布图")