#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="127.0.0.1"
PORT="7860"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      if [[ $# -lt 2 ]]; then
        echo "Error: --port requires a port number." >&2
        exit 2
      fi
      PORT="$2"
      EXTRA_ARGS+=("--port" "$2")
      shift 2
      ;;
    --host)
      if [[ $# -lt 2 ]]; then
        echo "Error: --host requires a hostname or IP." >&2
        exit 2
      fi
      HOST="$2"
      EXTRA_ARGS+=("--host" "$2")
      shift 2
      ;;
    --no-browser|--browser)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    -h|--help)
      echo "Usage: ./start.sh [--port 7860] [--host 127.0.0.1] [--no-browser|--browser]"
      exit 0
      ;;
    *)
      echo "Error: Unknown option '$1'. Use --help for supported options." >&2
      exit 2
      ;;
  esac
done

if [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "Error: Python 3.11 or 3.12 was not found." >&2
  if command -v uv >/dev/null 2>&1; then
    echo "Create the environment with: uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -e ." >&2
  else
    echo "Install Python 3.11 or 3.12 (and optionally uv), then create .venv (see docs/installation.md)." >&2
  fi
  exit 1
fi

if ! "$PYTHON_BIN" -c "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12)" >/dev/null 2>&1; then
  PY_VER="$("$PYTHON_BIN" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" 2>/dev/null || echo "unknown")"
  echo "Warning: LaunderLab targets Python 3.11 or 3.12 (detected $PY_VER via $PYTHON_BIN)." >&2
  if [[ ! -d ".venv" ]]; then
    if command -v uv >/dev/null 2>&1; then
      echo "Recommended setup: uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -e ." >&2
    else
      echo "Create a Python 3.11/3.12 virtual environment at .venv (see docs/installation.md)." >&2
    fi
  fi
fi

if ! "$PYTHON_BIN" -c "import launderlab" >/dev/null 2>&1; then
  echo "Error: launderlab is not installed in '$PYTHON_BIN'." >&2
  if [[ ! -d ".venv" ]]; then
    echo "No .venv directory found in $SCRIPT_DIR." >&2
  fi
  if command -v uv >/dev/null 2>&1; then
    echo "Run: uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -e ." >&2
  else
    echo "Run: python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ." >&2
  fi
  exit 1
fi

if ! "$PYTHON_BIN" -c "import socket, sys; s = socket.socket(); s.bind((sys.argv[1], int(sys.argv[2]))); s.close()" "$HOST" "$PORT" >/dev/null 2>&1; then
  echo "Error: Port $PORT on $HOST is already in use." >&2
  echo "Try another port: ./start.sh --port $((PORT + 1))" >&2
  exit 1
fi

echo "Starting LaunderLab local interface on http://${HOST}:${PORT} ..."
exec "$PYTHON_BIN" -m launderlab ui "${EXTRA_ARGS[@]}"
