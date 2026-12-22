#!/bin/bash
# CUDA-enabled PyTorch 2.8.0 wheel for Intel macOS + RTX 3060 (sm_86).
# Prerequisites: build_toolkit.sh (Clang 21, CUDA 12.8 headers, TinyGPU
# runtime libraries, stubs) and the compiler VM (native/cuda/setup.sh).
#
#   native/source/full28/build_cuda.sh            full wheel
#   native/source/full28/build_cuda.sh --cmake    fresh configure only
#   native/source/full28/build_cuda.sh --reconfigure  re-run CMake, keep cache
#   native/source/full28/build_cuda.sh --ninja ARGS   ninja in the build env
set -euo pipefail
umask 022
cd "$(dirname "$0")/../.."
native="$PWD"
full="$native/source/full28"
W="$native/build/cache/torch28-full"
src="$W/src"
py="$W/venv/bin/python"
P="$native/build/cache/toolchain/cudapath"
[[ $(git -C "$src" rev-parse HEAD) == ba56102387ef21a3b04b357e5b183d48f0afefc7 ]] ||
  { echo "Expected PyTorch v2.8.0 ba56102" >&2; exit 1; }
[[ -f "$P/lib/libcudart.12.dylib" && -x "$P/bin/ptxas" ]] ||
  { echo "Run native/source/full28/build_toolkit.sh first" >&2; exit 1; }
[[ -S /tmp/tinygpu-fw.sock ]] || echo "note: TinyGPU firmware socket missing; build works, GPU tests will not"
for p in "$full"/patches/pytorch/*.patch; do
  if patch -d "$src" -p1 -R --dry-run -s -f <"$p" >/dev/null 2>&1; then
    echo "already applied: $(basename "$p")"
  else
    patch -d "$src" -p1 -s <"$p"
  fi
done
mkdir -p "$W/tmp" "$W/dist-cuda"
export TMPDIR="$W/tmp"
export PATH="$W/venv/bin:$P/bin:$PATH"
export CC=/usr/bin/clang CXX=/usr/bin/clang++
# CUDA libraries are linked by name from C++-linked targets; the rpath serves
# build-tree binaries (the wheel bundles these libraries); ld-prime (Xcode 26)
# segfaults linking libtorch_cuda, ld-classic does not.
# The fatbin wrappers need rebase fixups; move them out of the ~481 MB
# __NV_CUDA segment (over the 65535-page chained-fixup limit). LDFLAGS only
# seeds a fresh configure, so this is untested; the shipped wheel relies on
# patches/shim/tinycudart-chained-fixup.patch instead.
export LDFLAGS="-L$P/lib -Wl,-rpath,$P/lib -Wl,-ld_classic -Wl,-rename_section,__NV_CUDA,__fatbin,__DATA,__nv_fatbinwrap"
export CMAKE_BUILD_TYPE=Release MAX_JOBS="${MAX_JOBS:-4}" CMAKE_GENERATOR=Ninja
# CUDA via Clang; nvcc in cudapath/bin only answers --version for discovery.
export USE_CUDA=1 CUDA_HOME="$P" CUDA_PATH="$P" CUDAToolkit_ROOT="$P" \
  CUDA_NVCC_EXECUTABLE="$P/bin/nvcc" TORCH_CUDA_ARCH_LIST=8.6 \
  CMAKE_CUDA_COMPILER="$full/bin/clang-cuda" CMAKE_CUDA_RUNTIME_LIBRARY=Shared \
  CMAKE_CUDA_ARCHITECTURES=86
# Not available on macOS / this driver: vendor DNN, sparse-LT, solver-DSS,
# GPUDirect storage, multi-GPU collectives, flash attention (needs Clang fixes
# across flash-attention; memory-efficient attention is built), CUPTI.
export USE_CUDNN=0 USE_CUSPARSELT=0 USE_CUDSS=0 USE_CUFILE=0 USE_NCCL=0 \
  USE_MAGMA=0 USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=1 USE_KINETO=0 \
  USE_ROCM=0 USE_MPS=0 USE_DISTRIBUTED=0 USE_GLOO=0 USE_TENSORPIPE=0 \
  USE_MPI=0 BUILD_TEST=0 USE_MKLDNN=0 USE_FBGEMM=0 USE_XNNPACK=0 \
  USE_NNPACK=0 USE_QNNPACK=0 USE_PYTORCH_QNNPACK=0 USE_ITT=0 USE_OPENMP=0 \
  USE_KLEIDIAI=0 USE_NUMA=0 BUILD_FUNCTORCH=1
cd "$src"
if [[ "${1:-}" == --ninja ]]; then
  # Run ninja in this environment, so a CMake re-run it triggers sees the same
  # settings as the original configure. Extra arguments go to ninja.
  shift
  exec ninja -C "$(pwd -P)/build" "$@"
fi
if [[ "${1:-}" == --reconfigure ]]; then
  # Re-run CMake on the existing cache with this environment (CUDA_HOME etc.
  # are read by PyTorch's CMake), keeping generated sources and objects.
  cmake "$(pwd -P)/build"
  exit 0
fi
if [[ "${1:-}" == --cmake ]]; then
  # Discard any earlier (CPU-only) cache so the CUDA options take effect.
  CMAKE_FRESH=1 "$py" setup.py build --cmake-only
  exit 0
fi
"$py" setup.py bdist_wheel --dist-dir "$W/dist-cuda"
ls -l "$W/dist-cuda"
