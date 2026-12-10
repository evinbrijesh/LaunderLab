#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "Error: Python 3.11 or 3.12 was not found. Create a virtual environment first (see docs/installation.md)." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c "import launderlab" >/dev/null 2>&1; then
  echo "Error: launderlab is not installed in '$PYTHON_BIN'." >&2
  echo "Set up the environment first:" >&2
  echo "  uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -e ." >&2
  exit 1
fi

echo "Starting LaunderLab local interface on http://127.0.0.1:7860 ..."
exec "$PYTHON_BIN" -m launderlab ui "$@"
