#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
echo "AeroSight v4.0 - Objects + land cover"
if ! grep -q 'v4.0' web/index.html; then
  echo "Incorrect project version. Pull the latest main branch or extract the current release."
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python_bin=""
  for candidate in python3.12 python3.11 /opt/homebrew/opt/python@3.12/bin/python3.12 /usr/local/opt/python@3.12/bin/python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,12)))'; then
      python_bin="$candidate"
      break
    fi
  done
  if [[ -z "$python_bin" ]]; then
    echo "Python 3.11 or 3.12 required. On Mac: brew install python@3.12"
    exit 1
  fi
  "$python_bin" -m venv .venv
fi
echo "Checking project dependencies..."
if [[ "$(uname -s)" == "Linux" ]]; then
  .venv/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r requirements-ml.txt
export PORT=8603
echo "Starting AeroSight v4.0 at http://127.0.0.1:8603"
echo "Open port 8603 (the old v3.0 app used port 8602)."
exec .venv/bin/python web_server.py
