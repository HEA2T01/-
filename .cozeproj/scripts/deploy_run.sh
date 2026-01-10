#!/bin/bash
set -eo pipefail

WORK_DIR="/workspace/projects"
PROJECT_DIR="${WORK_DIR}/multimodal-knowledge-system"

# 后端端口（固定为5001，避免与前端端口冲突）
BACKEND_PORT=5001
# 前端端口（使用预览端口）
FRONTEND_PORT=${DEPLOY_RUN_PORT:-8000}

echo "========================================="
echo "准备启动服务"
echo "工作目录: ${WORK_DIR}"
echo "项目目录: ${PROJECT_DIR}"
echo "后端端口: ${BACKEND_PORT}"
echo "前端端口: ${FRONTEND_PORT}"
echo "========================================="

cd "${PROJECT_DIR}" || exit 1

# 清理端口函数
kill_port_if_listening() {
    local port=$1
    local pids
    pids=$(ss -H -lntp 2>/dev/null | awk -v port="${port}" '$4 ~ ":"port"$"' | grep -o 'pid=[0-9]*' | cut -d= -f2 | paste -sd' ' - || true)
    if [[ -z "${pids}" ]]; then
      echo "端口 ${port} 是空闲的。"
      return
    fi
    echo "端口 ${port} 正被以下进程占用: ${pids} (SIGKILL)"
    echo "${pids}" | xargs -I {} kill -9 {} 2>/dev/null || true
    sleep 1
    pids=$(ss -H -lntp 2>/dev/null | awk -v port="${port}" '$4 ~ ":"port"$"' | grep -o 'pid=[0-9]*' | cut -d= -f2 | paste -sd' ' - || true)
    if [[ -n "${pids}" ]]; then
        echo "警告: 发送SIGKILL后端口 ${port} 仍被占用, PIDs: ${pids}"
    else
        echo "端口 ${port} 已清理。"
    fi
}

echo "清理端口..."
kill_port_if_listening ${BACKEND_PORT}
kill_port_if_listening ${FRONTEND_PORT}

echo "启动 FastAPI 后端服务（简化模式）在端口 ${BACKEND_PORT}..."
uvicorn app.api.main_simplified:app \
    --host 0.0.0.0 \
    --port ${BACKEND_PORT} \
    --log-level info > backend.log 2>&1 &

BACKEND_PID=$!
echo "后端服务已启动 (PID: ${BACKEND_PID})"

# 等待后端服务就绪
sleep 3

echo "启动 Streamlit 前端服务在端口 ${FRONTEND_PORT}..."
export API_URL="http://localhost:${BACKEND_PORT}"
python3 -m streamlit run frontend.py \
    --server.port ${FRONTEND_PORT} \
    --server.address 0.0.0.0 \
    --server.headless true > frontend.log 2>&1 &

FRONTEND_PID=$!
echo "前端服务已启动 (PID: ${FRONTEND_PID})"
echo "========================================="
echo "服务已启动"
echo "后端服务: http://0.0.0.0:${BACKEND_PORT}"
echo "前端服务: http://0.0.0.0:${FRONTEND_PORT}"
echo "========================================="

# 保持脚本运行
wait
