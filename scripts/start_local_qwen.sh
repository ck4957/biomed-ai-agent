#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL="${1:-${BIOMED_MODEL:-mlx-community/Qwen3-4B-Instruct-2507-4bit}}"
PORT="${2:-8090}"

if [[ -n "${PYTHON_MLX_BIN:-}" ]]; then
  PYTHON_BIN="${PYTHON_MLX_BIN}"
elif [[ -x "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3" ]]; then
  PYTHON_BIN="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

exec "${PYTHON_BIN}" \
  "${PROJECT_ROOT}/src/biomed_agent/local_server.py" \
  --model "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}"
