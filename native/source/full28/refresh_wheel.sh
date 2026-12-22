#!/bin/bash
# Re-bundle the current toolkit libraries into the CUDA wheel and reinstall it
# into the test venv (no PyTorch rebuild). Usage: refresh_wheel.sh [venv]
set -euo pipefail
native="$(cd "$(dirname "$0")/../.." && pwd)"
W="$native/build/cache/torch28-full"
venv="${1:-$W/venv-cuda-test}"
export TMPDIR="$W/tmp" UV_CACHE_DIR="$W/tmp/uv-cache"
mkdir -p "$TMPDIR"
rm -f "$W"/dist-cuda-bundled/*.whl
"$native/source/full28/package_wheel.sh" "$W"/dist-cuda/torch-*.whl "$W/dist-cuda-bundled" | tail -1
VIRTUAL_ENV="$venv" uv pip install -q --reinstall --no-deps "$W"/dist-cuda-bundled/torch-*.whl
echo "installed into $venv"
