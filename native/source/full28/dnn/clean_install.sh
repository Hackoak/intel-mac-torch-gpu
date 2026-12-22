#!/bin/bash
# Install only a wheel from the private clean build directory.
set -euo pipefail
cd "$(dirname "$0")"
w="$(cd ../../.. && pwd)/build/cache/torch28-full"
b="$w/dnn"
d="$b/clean"
py="$w/venv/bin/python"
export PATH="$w/venv/bin:$PATH" TMPDIR="$d/tmp"
# Optional staging directory on another volume: uv unpacks the wheel there
# (about 1 GB) before replacing the installed copy.
if [[ -n "${TINYDNN_STAGE:-}" ]]; then mkdir -p "$TINYDNN_STAGE/tmp"; export TMPDIR="$TINYDNN_STAGE/tmp"; fi
wheel="${1:?missing wheel path}"
[[ "$wheel" == "$d"/dist/torch-*-*tinydnn-*.whl && -f "$wheel" ]]
[[ "$(cd "$(dirname "$wheel")" && pwd -P)" == "$(cd "$d/dist" && pwd -P)" ]]
if [[ ! -x "$d/venv/bin/python" ]];then uv venv --offline --python "$py" "$d/venv";fi
UV_CACHE_DIR="$b/uv-cache" uv pip install --python "$d/venv/bin/python" -r "$b/deps.txt"
uv pip install --no-cache --offline --no-deps --python "$d/venv/bin/python" --reinstall-package torch "$wheel"
"$d/venv/bin/python" -I verify_version.py
"$d/venv/bin/python" -I -c 'import torch,importlib.metadata as m; assert torch.__version__ == m.version("torch") and torch.version.git_version.startswith("ba56102")'
shasum -a 256 "$wheel" | tee "$d/wheel.sha256"
