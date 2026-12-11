#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="${MAGENTA_VENV_PY:-$HOME/.venvs/magenta-rt/bin/python}"
PORT="${MRT3_PORT:-7868}"

export MAGENTA_HOME="$APP_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE="false"
export PYTHONUTF8="1"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export MRT3_PORT="$PORT"

# Reuse existing D:\AI\tool-cache\jax-mrt3-cache if present; otherwise store locally in .cache/jax
if [ -z "${JAX_COMPILATION_CACHE_DIR:-}" ]; then
  if [ -d "/mnt/d/AI/tool-cache/jax-mrt3-cache" ]; then
    export JAX_COMPILATION_CACHE_DIR="/mnt/d/AI/tool-cache/jax-mrt3-cache"
  else
    export JAX_COMPILATION_CACHE_DIR="$APP_DIR/.cache/jax"
  fi
fi

if [ ! -x "$VENV_PY" ]; then
  echo "[ERROR] WSL2 virtual environment not found at $VENV_PY"
  echo "Run: bash \"$APP_DIR/setup_wsl_env.sh\""
  exit 1
fi

cd "$APP_DIR"
echo "[INFO] Starting Magenta Fluid Studio on http://127.0.0.1:${PORT} ..."
exec "$VENV_PY" "$APP_DIR/studio_server.py"
