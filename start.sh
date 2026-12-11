#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="127.0.0.1"
PORT="7860"
AUTO_BOOTSTRAP=1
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
    --no-browser|--browser|--no-auth|--insecure-lan)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --auth-token)
      if [[ $# -lt 2 ]]; then
        echo "Error: --auth-token requires a token value." >&2
        exit 2
      fi
      EXTRA_ARGS+=("--auth-token" "$2")
      shift 2
      ;;
    --no-bootstrap)
      AUTO_BOOTSTRAP=0
      shift
      ;;
    -h|--help)
      echo "Usage: ./start.sh [--port 7860] [--host 127.0.0.1] [--no-browser|--browser] [--no-bootstrap] [--no-auth] [--auth-token TOKEN] [--insecure-lan]"
      exit 0
      ;;
    *)
      echo "Error: Unknown option '$1'. Use --help for supported options." >&2
      exit 2
      ;;
  esac
done

_bootstrap_venv() {
  echo "First-time setup: preparing local virtual environment (.venv)..." >&2
  if command -v uv >/dev/null 2>&1; then
    if [[ ! -x ".venv/bin/python" ]]; then
      if ! uv venv .venv --python 3.12 >/dev/null 2>&1; then
        if ! uv venv .venv --python 3.11 >/dev/null 2>&1; then
          uv venv .venv
        fi
      fi
    fi
    echo "Installing LaunderLab dependencies via uv..." >&2
    if uv pip install --help 2>/dev/null | grep -q -- '--torch-backend'; then
      uv pip install --python .venv/bin/python --torch-backend=auto -e .
    else
      uv pip install --python .venv/bin/python -e .
    fi
    return 0
  fi

  local sys_py=""
  local candidate
  for candidate in python3.12 python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12)" >/dev/null 2>&1; then
        sys_py="$candidate"
        break
      fi
    fi
  done

  if [[ -z "$sys_py" ]]; then
    echo "Error: Neither 'uv' nor Python 3.11/3.12 was found to create .venv." >&2
    echo "Install uv (https://docs.astral.sh/uv/) or Python 3.11/3.12, then re-run ./start.sh." >&2
    exit 1
  fi

  if [[ ! -x ".venv/bin/python" ]]; then
    "$sys_py" -m venv .venv
  fi
  echo "Installing LaunderLab dependencies via pip..." >&2
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -e .
}

PYTHON_BIN=""
if [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
fi

if [[ -z "$PYTHON_BIN" ]] || ! "$PYTHON_BIN" -c "import launderlab" >/dev/null 2>&1; then
  if [[ "$AUTO_BOOTSTRAP" -eq 1 ]]; then
    _bootstrap_venv
    PYTHON_BIN=".venv/bin/python"
  fi
fi

if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "Error: Python 3.11 or 3.12 was not found." >&2
    exit 1
  fi
fi

if ! "$PYTHON_BIN" -c "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12)" >/dev/null 2>&1; then
  PY_VER="$("$PYTHON_BIN" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" 2>/dev/null || echo "unknown")"
  echo "Warning: LaunderLab targets Python 3.11 or 3.12 (detected $PY_VER via $PYTHON_BIN)." >&2
fi

if ! "$PYTHON_BIN" -c "import launderlab" >/dev/null 2>&1; then
  echo "Error: launderlab is not installed in '$PYTHON_BIN'." >&2
  if command -v uv >/dev/null 2>&1; then
    echo "Run: uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install --torch-backend=auto -e ." >&2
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
