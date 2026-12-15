#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/min-hack"
UV_BIN="${HOME}/.local/bin/uv"

if [ ! -x "${UV_BIN}" ]; then
  echo "uv not found at ${UV_BIN}" >&2
  exit 1
fi

"${UV_BIN}" venv --python 3.12 .venv --clear
"${UV_BIN}" pip install --python .venv/bin/python \
  "semtwin[mcp,gym] @ git+https://github.com/daguiam/semtwin-hackathon" \
  numpy pillow pydantic httpx gymnasium \
  opencv-python-headless scipy scikit-image networkx \
  python-dotenv anthropic pytest timm \
  vllm
"${UV_BIN}" pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
.venv/bin/python -c "import torch, vllm, semtwin, sem_agent; print('Kodiak setup OK:', torch.__version__, vllm.__version__)"
