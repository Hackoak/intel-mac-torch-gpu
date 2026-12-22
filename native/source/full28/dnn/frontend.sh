#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
native=$(cd ../../.. && pwd)
work="$native/build/cache/torch28-full"
b="${TINYDNN_TEST_ROOT:-$work/dnn}"
lib=("$b"/venv/lib/python*/site-packages/torch/lib)
export TMPDIR="$work/tmp" PATH="$work/venv/bin:$PATH"
cmake -S frontend -B "$b/frontend-cmake" -G Ninja \
  -DTORCH_SOURCE="$work/src" -DCUDA_TOOLKIT_ROOT_DIR="$native/build/cache/toolchain/cudapath" \
  -DCUDNN_INCLUDE_PATH="$work/dnn/include" -DCUDNN_LIBRARY_PATH="$lib/libtinycudnn.dylib"
cmake --build "$b/frontend-cmake" --target frontend
"$b/venv/bin/python" -I verify_frontend.py "$b/frontend-cmake/frontend.dylib"
