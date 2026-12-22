#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
native=$(cd ../../.. && pwd)
full="$native/source/full28"
W="$native/build/cache/torch28-full"
P="$native/build/cache/toolchain/cudapath"
b="$W/dnn"
d="$b/clean"
py="$W/venv/bin/python"
export TMPDIR="$d/tmp" PATH="$W/venv/bin:$P/bin:$PATH"
export CC=/usr/bin/clang CXX=/usr/bin/clang++ CUDA_HOME="$P" CUDA_PATH="$P" TORCH_CUDA_ARCH_LIST=8.6
export LDFLAGS="-L$P/lib -Wl,-rpath,$P/lib -Wl,-rpath,$d -Wl,-ld_classic -Wl,-rename_section,__NV_CUDA,__fatbin,__DATA,__nv_fatbinwrap"
[[ -d "$d/src" && ! "$d/src" -ef "$W/src" ]]
if [[ "${1:-}" == configure ]];then
  TINYDNN_OUTPUT="$d/libtinycudnn.dylib" ./build.sh
  "$py" -I clean_source.py
  cmake -S "$d/src" -B "$d/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$d/src/torch" \
    -DCMAKE_PREFIX_PATH="$W/venv/lib/python3.12/site-packages" -DPython_EXECUTABLE="$py" \
    -DBUILD_PYTHON=ON -DTORCH_BUILD_VERSION=2.8.0a0+gitba56102 \
    -DCMAKE_C_FLAGS="-ffile-prefix-map=$native=/localllm/native" \
    -DCMAKE_CXX_FLAGS="-DUSE_TINYDNN=1 -I$b/include -ffile-prefix-map=$native=/localllm/native" \
    -DCMAKE_CUDA_FLAGS="-DUSE_TINYDNN=1 -I$b/include -ffile-prefix-map=$native=/localllm/native" \
    -DUSE_CUDA=ON -DUSE_CUDNN=ON -DCUDNN_INCLUDE_PATH="$b/include" -DCUDNN_LIBRARY_PATH="$d/libtinycudnn.dylib" \
    -DCUDA_TOOLKIT_ROOT_DIR="$P" -DCUDAToolkit_ROOT="$P" -DCUDA_NVCC_EXECUTABLE="$P/bin/nvcc" \
    -DCMAKE_CUDA_COMPILER="$full/bin/clang-cuda" -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared \
    -DCMAKE_INSTALL_NAME_TOOL="$native/build/cache/toolchain/clang21/bin/llvm-install-name-tool" \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DTORCH_CUDA_ARCH_LIST=8.6 \
    -DUSE_CUSPARSELT=OFF -DUSE_CUDSS=OFF -DUSE_CUFILE=OFF -DUSE_NCCL=OFF -DUSE_MAGMA=OFF \
    -DUSE_FLASH_ATTENTION=OFF -DUSE_MEM_EFF_ATTENTION=ON -DTINYDNN_FLASH=ON -DUSE_KINETO=OFF -DUSE_ROCM=OFF -DUSE_MPS=OFF \
    -DUSE_DISTRIBUTED=OFF -DUSE_GLOO=OFF -DUSE_TENSORPIPE=OFF -DUSE_MPI=OFF -DBUILD_TEST=OFF \
    -DUSE_MKLDNN=OFF -DUSE_FBGEMM=OFF -DUSE_XNNPACK=OFF -DUSE_NNPACK=OFF -DUSE_PYTORCH_QNNPACK=OFF \
    -DUSE_ITT=OFF -DUSE_OPENMP=OFF -DUSE_KLEIDIAI=OFF -DUSE_NUMA=OFF -DBUILD_FUNCTORCH=ON
  grep -Fx 'USE_CUDNN:BOOL=ON' "$d/build/CMakeCache.txt"
  grep -Fx '#define AT_CUDNN_ENABLED() 1' "$d/src/aten/src/ATen/cuda/CUDAConfig.h"
  exit
fi
exec ninja -C "$d/build" -j"${MAX_JOBS:-4}" "${@:-install}"
