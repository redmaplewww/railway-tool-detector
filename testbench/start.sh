#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-$HERE/../model}"
PORT="${PORT:-8091}"

export MODEL_DIR PORT DEVICE="${DEVICE:-cpu}"
echo "工具识别测试台：http://127.0.0.1:${PORT}"
exec python "$HERE/app.py"
