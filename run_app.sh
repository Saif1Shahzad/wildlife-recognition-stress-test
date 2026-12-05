#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONPATH="$PWD/.app-deps:$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${WILDLIFE_PYTHON:-}" ]]; then
  python_path="$WILDLIFE_PYTHON"
elif [[ -x .venv/bin/python ]]; then
  python_path="$PWD/.venv/bin/python"
elif [[ -x ../wildwatch/.venv/improved/bin/python ]]; then
  python_path="$PWD/../wildwatch/.venv/improved/bin/python"
else
  python_path=python3
fi
# For a long demo: caffeinate -dimsu "$python_path" app/main.py "$@"
exec "$python_path" app/main.py "$@"
