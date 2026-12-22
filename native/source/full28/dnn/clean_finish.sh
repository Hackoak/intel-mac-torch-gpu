#!/bin/bash
# Resume a clean build, link the new graph runtime, package and test locally.
set -euo pipefail
cd "$(dirname "$0")"
w="$(cd ../../.. && pwd)/build/cache/torch28-full"
d="$w/dnn/clean"
[[ -d "$d/src" && ! "$d/src" -ef "$w/src" ]]
trap 'echo "Stopped at line $LINENO, inspect $d/finish.log" >&2' ERR
./clean.sh configure
# CMake's install_name_tool can leave an empty library without failing Ninja.
./clean.sh install 2>&1 | tee "$d/install.log"
if grep -E 'install_name_tool: .*error|error: .*install_name_tool|No space left on device' "$d/install.log"; then
  exit 1
fi
for lib in libtorch_cpu libtorch_cuda libtorch_python; do
  file "$d/src/torch/lib/$lib.dylib" | grep -F 'Mach-O'
done
./clean_package.sh
./clean_verify.sh
