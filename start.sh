#!/usr/bin/env bash
# DeepLab 一键启动脚本（WSL / Linux / macOS）
# 用法：  bash start.sh            （默认 python3）
#         PYTHON=python bash start.sh
# Windows 下也可以直接在 PyCharm 里运行 deep_lab/app.py。
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
echo "启动 DeepLab：$PY deep_lab/app.py"
exec "$PY" deep_lab/app.py
