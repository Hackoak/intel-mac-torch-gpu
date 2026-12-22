#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cache=$(cd ../../../build/cache && pwd)
t="$cache/toolchain"
r="$t/shim-src/vendor/macuda/cuda-shim"
out="$cache/torch28-full/dnn/clean/capture"
mkdir -p "$out"
"$cache/torch28-full/venv/bin/python" -I capture.py "$r/libtinycudart" "$out"
cc=("$t/clang21/bin/clang" -isysroot "$(xcrun --show-sdk-path)")
for name in graph compat_newer cudart extra; do
  "${cc[@]}" -std=c11 -O2 -fPIC -Wall -Wno-unused-parameter -I"$r/include" \
    -I"$r/libtinycudart" -I"$t/cudapath/include" -c "$out/$name.c" -o "$out/$name.o"
done
cp "$r/build/shim/libtinycudart.a" "$out/runtime.a"
ar rcs "$out/runtime.a" "$out"/{graph,compat_newer,cudart}.o
"${cc[@]}" -dynamiclib -install_name @rpath/libcudart.12.dylib \
  -compatibility_version 12.0 -current_version 12.8 \
  "$out/extra.o" "$t/scratch/timing.o" -Wl,-force_load,"$out/runtime.a" \
  -Wl,-force_load,"$r/build/shim/nv/libtinynv.a" "$t/demangle/libLLVMDemangle.a" \
  -lc++ -o "$out/libcudart.12.dylib"
