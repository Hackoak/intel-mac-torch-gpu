#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
exec "${PYTHON:-$PWD/.venv/bin/python}" cuda/check.py "$@"
