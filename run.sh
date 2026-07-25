#!/usr/bin/env bash
# One-shot launcher: sets up a venv, installs deps, runs the full PoC.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "[run.sh] creating virtual environment..."
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[run.sh] installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "[run.sh] launching Eco-Loop Building Agents..."
python -m src.main "$@"

echo "[run.sh] done. Open results/dashboard.html"
