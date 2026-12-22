#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work="$(cd ../../.. && pwd)/build/cache/torch28-full"
b="$work/dnn"
py="$work/venv/bin/python"
export TMPDIR="$work/tmp" PATH="$work/venv/bin:$PATH"
mkdir -p "$TMPDIR" "$b/stage"
wheel=("$work"/dist-cuda-bundled/*.whl)
[[ ${#wheel[@]} == 1 ]]
echo "e0ae2ef542762830451c904faf4c304163e493eeb886ec399935deb4182b74ac  ${wheel[0]}" | shasum -a 256 -c -
"$py" -I headers.py
./build.sh
if [[ ! -d "$b/stage/torch-2.8.0a0+gitba56102/torch/lib" ]]; then
    "$py" -m wheel unpack "${wheel[0]}" -d "$b/stage"
fi
"$py" -I probe_upstream.py
"$py" -I dropout_build.py
"$py" -I relink.py
"$py" -I python_bindings.py
./package.sh
./test.sh 2>&1 | tee "$b/suite.log"
"$py" -I report.py
"$py" -I audit.py > "$b/tinycudnn28-coverage.json"
"$b/venv/bin/python" -I verify_imports.py
./upstream.sh
"$b/venv/bin/python" -I collect.py
