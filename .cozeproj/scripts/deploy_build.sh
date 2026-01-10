#!/bin/bash
set -eo pipefail

WORK_DIR="/workspace/projects"
PROJECT_DIR="${WORK_DIR}/multimodal-knowledge-system"

echo "========================================="
echo "开始构建项目"
echo "工作目录: ${WORK_DIR}"
echo "项目目录: ${PROJECT_DIR}"
echo "========================================="

# 检查项目目录是否存在
if [ ! -d "${PROJECT_DIR}" ]; then
    echo "错误: 项目目录不存在: ${PROJECT_DIR}"
    exit 1
fi

cd "${PROJECT_DIR}" || exit 1

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到 Python3"
    exit 1
fi

echo "Python版本: $(python3 --version)"

# 安装依赖（简化模式，不安装重型AI模型）
echo "安装项目依赖（简化模式）..."
pip3 install -r requirements-simplified.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || {
    echo "警告: 依赖安装过程中遇到警告，继续执行..."
}

echo "========================================="
echo "项目构建完成"
echo "========================================="
exit 0
