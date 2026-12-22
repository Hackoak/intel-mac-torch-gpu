#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
native=$(cd ../../.. && pwd)
tool="$native/build/cache/toolchain/cudapath"
work="$native/build/cache/torch28-full"
out="$work/dnn"
lib="${TINYDNN_OUTPUT:-$out/libtinycudnn.dylib}"
export TMPDIR="$work/tmp"
mkdir -p "$out"
# No build-machine paths in the library (P3.1): __FILE__ and debug paths start at /localllm/native.
flags=(-std=c++17 -fPIC -O2 -Wno-deprecated-declarations -ffile-prefix-map="$native"=/localllm/native -I"$out/include")
if [[ ! -e "$out/kernels.o" || element.cuh -nt "$out/kernels.o" || transforms.cuh -nt "$out/kernels.o" || direct.cuh -nt "$out/kernels.o" || kernels.cu -nt "$out/kernels.o" || recurrent.cuh -nt "$out/kernels.o" || sequence.cuh -nt "$out/kernels.o" || mha.cuh -nt "$out/kernels.o" || fused.cuh -nt "$out/kernels.o" || internal.h -nt "$out/kernels.o" ]]; then
  ../bin/clang-cuda "${flags[@]}" -c "$PWD/kernels.cu" -o "$out/kernels.o"
fi
clang++ "${flags[@]}" -I"$tool/include" -c api.cpp -o "$out/api.o"
clang++ -dynamiclib -install_name @rpath/libtinycudnn.dylib -Wl,-rpath,@loader_path \
  "$out/api.o" "$out/kernels.o" -L"$tool/lib" -lcublas.12 -lcudart.12 -o "$lib"
