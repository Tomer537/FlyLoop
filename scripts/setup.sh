#!/usr/bin/env bash
set -euo pipefail

MODE=""
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: ./scripts/setup.sh [--habitat|--demo|--flight|--walk] [main.py options]"
    echo "No flag installs dependencies only. The other modes install and run."
    exit 0
fi
case "${1:-}" in
    --habitat|--demo|--flight|--walk) MODE="${1#--}"; shift ;;
    "") ;;
    *) echo "[ERROR] Unknown option: $1" >&2; exit 2 ;;
esac
if [[ -z "$MODE" && "$#" -gt 0 ]]; then
    echo "[ERROR] Runtime options require --habitat, --demo, --flight or --walk." >&2
    exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VENV_PYTHON="$ROOT_DIR/.venv/bin/python"

echo "=========================================="
echo "           FLYLOOP SETUP"
echo "=========================================="

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "[ERROR] Only Linux is currently supported."
    exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
    echo "[ERROR] Install curl using your package manager."
    exit 1
fi

# Install UV if necessary.
if ! command -v uv >/dev/null 2>&1; then
    echo "[SETUP] Installing UV..."
    curl -LsSf https://astral.sh/uv/install.sh | sh

    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] UV could not be found."
    exit 1
fi

uv --version

# Install managed Python.
echo "[SETUP] Preparing Python 3.12..."
uv python install 3.12

# Create .venv if missing.
if [[ ! -x "$VENV_PYTHON" ]]; then
    uv venv --python 3.12 .venv
else
    PYTHON_VERSION="$("$VENV_PYTHON" -c \
        'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

    if [[ "$PYTHON_VERSION" != "3.12" ]]; then
        echo "[ERROR] Existing .venv uses Python $PYTHON_VERSION."
        echo "Recreate .venv with Python 3.12 before continuing."
        exit 1
    fi
fi

# Install dependencies and automatically choose CUDA or CPU PyTorch.
echo "[SETUP] Installing dependencies..."

uv pip install \
    --python "$VENV_PYTHON" \
    --torch-backend=auto \
    -r requirements.txt

echo "[SETUP] Checking dependencies..."
uv pip check --python "$VENV_PYTHON"

echo "[SETUP] Running installation tests..."
"$VENV_PYTHON" scripts/test_install.py

echo
echo "=========================================="
echo "        INSTALLATION SUCCESSFUL"
echo "=========================================="

echo
if [[ "$MODE" == "walk" ]]; then
    bash scripts/download_banc.sh
    "$VENV_PYTHON" scripts/build_connectome.py
fi

if [[ -n "$MODE" ]]; then
    exec "$VENV_PYTHON" main.py --mode "$MODE" "$@"
fi
echo "Next commands:"
echo "  .venv/bin/python main.py         # Interactive habitat, no BANC download."
echo "  .venv/bin/python main.py --mode demo"
echo "  .venv/bin/python main.py --mode flight"
echo "  ./scripts/setup.sh --walk         # Downloads and builds the BANC connectome."
