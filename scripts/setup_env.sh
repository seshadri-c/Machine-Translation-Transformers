#!/usr/bin/env bash
# Usage: bash scripts/setup_env.sh [venv_dir]   (Python 3.10, CUDA 12.1 wheels)
set -euo pipefail
venv="${1:-.venv}"
python3 -m venv "$venv"
"$venv/bin/pip" install --upgrade pip
"$venv/bin/pip" install -r requirements.txt
echo "done: source $venv/bin/activate"
