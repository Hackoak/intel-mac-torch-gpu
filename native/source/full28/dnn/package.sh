#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work="$(cd ../../.. && pwd)/build/cache/torch28-full"
b="$work/dnn"
export TMPDIR="$work/tmp"
mkdir -p "$b/dist"
"$work/venv/bin/python" -m wheel pack --build-number 7tinydnn "$b"/stage/torch-* -d "$b/dist"
if [[ ! -x "$b/venv/bin/python" ]]; then
    uv venv --offline --python "$work/venv/bin/python" "$b/venv"
fi
uv pip freeze --python "$work/venv-final/bin/python" | grep -v '^torch ' > "$b/deps.txt"
UV_CACHE_DIR="$b/uv-cache" uv pip install --python "$b/venv/bin/python" -r "$b/deps.txt"
UV_CACHE_DIR="$b/uv-cache" uv pip install --offline --no-deps --python "$b/venv/bin/python" --reinstall-package torch "$b"/dist/*-7tinydnn-*.whl
shasum -a 256 "$b"/dist/*-7tinydnn-*.whl
