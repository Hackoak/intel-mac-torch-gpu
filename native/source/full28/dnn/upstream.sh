#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
b="$(cd ../../.. && pwd)/build/cache/torch28-full/dnn"
b="${TINYDNN_TEST_ROOT:-$b}"
export PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TMPDIR="$b/../tmp" UV_CACHE_DIR="$b/uv-cache"
if [[ ! -d "$b/test-deps/expecttest" ]]; then
  uv pip install --target "$b/test-deps" --python "$b/venv/bin/python" pytest expecttest psutil packaging pyyaml requests hypothesis
fi
"$b/venv/bin/python" -I -u -c 'import sys,runpy;sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name="__main__")' "$b/test-deps" verify_upstream.py "$@"
