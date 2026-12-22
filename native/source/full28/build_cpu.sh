#!/bin/bash
# CPU-only PyTorch 2.8.0 wheel for Intel macOS, built from the pinned upstream
# tree. Stage one of the full CUDA build: proves the CPU core, torchgen
# operators and Python bindings build here before CUDA is switched on.
# Usage: native/source/full28/build_cpu.sh   (from LocalLLM)
set -euo pipefail
umask 022
cd "$(dirname "$0")/../.."
native="$PWD"
W="$native/build/cache/torch28-full" # symlink to the large data volume
src="$W/src"
py="$W/venv/bin/python"
[[ $(git -C "$src" rev-parse HEAD) == ba56102387ef21a3b04b357e5b183d48f0afefc7 ]] ||
  { echo "Expected PyTorch v2.8.0 ba56102" >&2; exit 1; }
[[ $(df -k "$W/" | awk 'END {print $4}') -gt $((8 * 1024 * 1024)) ]] ||
  { echo "Need 8 GiB free on the build volume" >&2; exit 1; }
mkdir -p "$W/tmp" "$W/dist-cpu"
export TMPDIR="$W/tmp"
export PATH="$W/venv/bin:$PATH" # CMake 3.31.6, Ninja 1.11.1 in the build venv
export CC=/usr/bin/clang CXX=/usr/bin/clang++
export CMAKE_BUILD_TYPE=Release MAX_JOBS="${MAX_JOBS:-4}" CMAKE_GENERATOR=Ninja
export USE_CUDA=0 USE_ROCM=0 USE_MPS=0 USE_DISTRIBUTED=0 USE_GLOO=0 \
  USE_TENSORPIPE=0 USE_NCCL=0 USE_MPI=0 BUILD_TEST=0 USE_MKLDNN=0 \
  USE_FBGEMM=0 USE_KINETO=0 USE_XNNPACK=0 USE_NNPACK=0 USE_QNNPACK=0 \
  USE_PYTORCH_QNNPACK=0 USE_ITT=0 USE_OPENMP=0 USE_FLASH_ATTENTION=0 \
  USE_MEM_EFF_ATTENTION=0 USE_KLEIDIAI=0 USE_NUMA=0 BUILD_FUNCTORCH=1
cd "$src"
"$py" setup.py bdist_wheel --dist-dir "$W/dist-cpu"
ls -l "$W/dist-cpu"
