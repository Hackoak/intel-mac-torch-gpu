#!/bin/bash
# Make the CUDA wheel self-contained: bundle the TinyGPU CUDA runtime, cuBLAS
# and stand-in libraries into torch/lib (PyTorch resolves @rpath via
# @loader_path), and drop the build-tree rpath into the toolchain cache.
# Usage: package_wheel.sh IN.whl OUT_DIR
set -euo pipefail
in="$1" out="$2"
native="$(cd "$(dirname "$0")/../.." && pwd)"
P="$native/build/cache/toolchain/cudapath"
py="$native/build/cache/torch28-full/venv/bin/python"
mkdir -p "$native/build/cache/torch28-full/tmp"
work="$(mktemp -d "$native/build/cache/torch28-full/tmp/wheel.XXXXXX")" # large: keep off the system volume
trap 'rm -rf -- "$work"' EXIT
"$py" -m wheel unpack "$in" -d "$work" >/dev/null
root="$(echo "$work"/torch-*)"
lib="$root/torch/lib"
for f in libcudart.12 libcublas.12 libcublasLt.12 libcufft.11 libcurand.10 \
  libcusparse.12 libcusolver.11 libnvrtc.12 libcuda.1; do
  cp "$P/lib/$f.dylib" "$lib/"
  chmod 755 "$lib/$f.dylib"
done
# Any Mach-O in the package that still carries the absolute toolchain rpath.
while IFS= read -r -d '' f; do
  if otool -l "$f" 2>/dev/null | grep -q "path $P/lib "; then
    install_name_tool -delete_rpath "$P/lib" "$f"
    codesign --force -s - "$f" 2>/dev/null || true
  fi
done < <(find "$root/torch" \( -name '*.dylib' -o -name '*.so' -o -perm -u+x -type f \) -print0)
if grep -rlq "$P" "$root/torch/lib" 2>/dev/null && \
   otool -L "$lib"/*.dylib | grep -q "$P"; then
  echo "toolchain path still referenced" >&2; exit 1
fi
mkdir -p "$out"
"$py" -m wheel pack "$root" -d "$out"
