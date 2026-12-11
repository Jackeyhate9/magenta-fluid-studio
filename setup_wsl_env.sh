#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"
export MAGENTA_HOME="$APP_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "[INFO] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

mkdir -p "$HOME/.venvs"

echo "[1/3] Creating Python 3.12 virtualenv at $HOME/.venvs/magenta-rt ..."
uv venv --python 3.12 "$HOME/.venvs/magenta-rt" --clear

PIP_INDEX_ARGS=()
if [ "${USE_CN_MIRROR:-0}" = "1" ]; then
  PIP_INDEX_ARGS=(--default-index https://pypi.tuna.tsinghua.edu.cn/simple)
fi

echo "[2/3] Installing magenta-rt[jax], jax[cuda13], FastAPI, WebSockets, and CPU llama-cpp-python ..."
if [ -d "$APP_DIR/magenta-realtime" ]; then
  MRT_PKG="-e $APP_DIR/magenta-realtime[jax]"
else
  MRT_PKG="magenta-rt[jax]"
fi

# shellcheck disable=SC2086
uv pip install --python "$HOME/.venvs/magenta-rt/bin/python" \
  "${PIP_INDEX_ARGS[@]}" \
  $MRT_PKG "jax[cuda13]" fastapi uvicorn websockets httpx scipy llama-cpp-python

echo "[3/3] Verifying JAX GPU and llama_cpp CPU imports ..."
"$HOME/.venvs/magenta-rt/bin/python" -c "
import jax, magenta_rt, fastapi, websockets, llama_cpp
print('JAX version:', jax.__version__, '| devices:', jax.devices())
print('magenta_rt:', magenta_rt.__file__)
print('llama_cpp: OK')
"
echo "DONE"
