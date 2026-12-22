#!/bin/bash
# Assemble the macOS "CUDA toolkit" the PyTorch 2.8 CUDA build compiles and
# links against. Everything lands under native/build/cache/toolchain (a
# symlink to the data volume). Re-running is safe; finished steps are kept.
#
#   clang21/     conda-forge Clang 21.1.8 (osx-64) with the NVPTX backend
#   cuda128/     CUDA 12.8 headers and libdevice (conda-forge linux-64 -dev
#                packages; headers only, their .so links are never used)
#   cudapath/    --cuda-path layout: include, nvvm, bin/{ptxas,fatbinary}
#                wrappers (VM ptxas), lib/ Mach-O runtime libraries
#   demangle/    LLVM 21.1.8 Itanium demangler (libtinycudart needs it)
#   shim-src/    intel-mac-cuda 8e730e5 cuda-shim + driver/fw-server, patched
set -euo pipefail
cd "$(dirname "$0")/../.."
native="$PWD"
T="$native/build/cache/toolchain"
full="$native/source/full28"
mkdir -p "$T/bin" "$T/scratch"
export MAMBA_ROOT_PREFIX="$T/mamba" TMPDIR="$T/scratch"
mm="$T/bin/micromamba"
SDK="$(xcrun --sdk macosx --show-sdk-path)"

if [[ ! -x "$mm" ]]; then
  curl -fsSL https://micro.mamba.pm/api/micromamba/osx-64/2.10.0 -o "$T/mm.tar.bz2"
  tar -xjf "$T/mm.tar.bz2" -C "$T" bin/micromamba
fi
if [[ ! -x "$T/clang21/bin/clang++" ]]; then
  "$mm" create -y -q -p "$T/clang21" -c conda-forge --override-channels \
    clangxx=21.1.8 clang=21.1.8 llvm-tools=21.1.8
fi
"$T/clang21/bin/llc" -version | grep -q nvptx64 || { echo "Clang lacks NVPTX" >&2; exit 1; }

if [[ ! -f "$T/cuda128/nvvm/libdevice/libdevice.10.bc" ]]; then
  rm -rf "$T/cuda128"
  # Header-only packages; the solver's glibc/CUDA checks describe Linux hosts.
  CONDA_OVERRIDE_GLIBC=2.28 CONDA_OVERRIDE_CUDA=12.8 "$mm" create -y -q \
    -p "$T/cuda128" --platform linux-64 --no-deps -c conda-forge --override-channels \
    "cuda-version=12.8" "cuda-cudart-dev_linux-64=12.8.*" "cuda-crt-dev_linux-64=12.8.*" \
    "cuda-nvvm-dev_linux-64=12.8.*" "cuda-nvvm-impl=12.8.*" "cuda-nvvm-tools=12.8.*" \
    "cuda-cccl_linux-64=12.8.*" "cuda-driver-dev_linux-64=12.8.*" "libcublas-dev=12.8.*" \
    "libcufft-dev=11.3.*" "libcurand-dev=10.3.9.*" "libcusparse-dev=12.5.*" \
    "libcusolver-dev=11.7.*" "cuda-nvrtc-dev=12.8.*" "cuda-nvtx-dev=12.8.*" \
    "cuda-profiler-api=12.8.*" "cuda-nvml-dev=12.8.90"
fi
P="$T/cudapath"
mkdir -p "$P/bin" "$P/lib"
ln -sfn "$T/cuda128/targets/x86_64-linux/include" "$P/include"
ln -sfn "$T/cuda128/nvvm" "$P/nvvm"
ln -sfn "$full/bin/ptxas" "$P/bin/ptxas"
ln -sfn "$full/bin/fatbinary" "$P/bin/fatbinary"

D="$T/demangle"
if [[ ! -f "$D/libLLVMDemangle.a" ]]; then
  mkdir -p "$D/include/llvm/Demangle" "$D/src"
  B=https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-21.1.8/llvm
  for f in Demangle.h DemangleConfig.h ItaniumDemangle.h ItaniumNodes.def StringViewExtras.h Utility.h; do
    curl -fsSL "$B/include/llvm/Demangle/$f" -o "$D/include/llvm/Demangle/$f"
  done
  curl -fsSL "$B/lib/Demangle/ItaniumDemangle.cpp" -o "$D/src/ItaniumDemangle.cpp"
  "$T/clang21/bin/clang++" -isysroot "$SDK" -std=c++17 -O2 -fPIC -I"$D/include" \
    -c "$D/src/ItaniumDemangle.cpp" -o "$D/ItaniumDemangle.o"
  ar rcs "$D/libLLVMDemangle.a" "$D/ItaniumDemangle.o"
fi

S="$T/shim-src/vendor/macuda/cuda-shim"
stamp="8e730e5 fw=/usr/local/share/tinygpu-fw/firmware $(shasum -a 256 "$full"/patches/shim/*.patch | shasum -a 256 | cut -c1-16)"
if [[ "$(cat "$T/shim-src/.stamp" 2>/dev/null)" != "$stamp" ]]; then
  # Extracting over the tree restores every pinned file before patching.
  mkdir -p "$T/shim-src"
  git -C "${INTEL_MAC_CUDA:-$HOME/workspace/intel-mac-cuda}" archive 8e730e5 \
    vendor/macuda/cuda-shim driver/fw-server | tar -x -C "$T/shim-src"
  for f in "$full"/patches/shim/*.patch; do patch -d "$S" -p4 <"$f"; done
  echo "$stamp" >"$T/shim-src/.stamp"
fi
make -C "$S" -j4 TINYNV_FW_DEFAULT_DIR=/usr/local/share/tinygpu-fw/firmware LLVM_PREFIX="$T/clang21" DEMANGLE="$D/libLLVMDemangle.a" \
  LLVM_INC="$D/include" CUBIN_ARCH=sm_86 CUDA_INC="$P/include" \
  build/shim/link_smoke # builds libtinycudart, libtinycublas and libtinynv
L="$S/build/shim"

# Mach-O runtime libraries. One libcudart owns the device session; cuBLAS
# links to it rather than carrying a second copy of the runtime.
CC="$T/clang21/bin/clang"
CF=(-isysroot "$SDK" -std=c11 -O2 -fPIC -Wall -Wno-unused-parameter
  -D_ALLOW_UNSUPPORTED_LIBCPP -I"$P/include")
# Device code for the runtime itself (event timestamps), built like PyTorch's .cu.
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -c "$full/timing.cu" -o "$T/scratch/timing.o"
# The runtime is built from the same sources as the wheel's (dnn/capture.sh):
# tinycudart with PyTorch's capture changes and the hand-built graph API
# (dnn/capture.py, P2.7 27-C), so extensions link against what they run with.
rt="$T/scratch/runtime-src"
mkdir -p "$rt"
(cd "$full/dnn" && python3 -I capture.py "$S/libtinycudart" "$rt")
for name in graph compat_newer cudart extra; do
  "$CC" -isysroot "$SDK" -std=c11 -O2 -fPIC -Wall -Wno-unused-parameter -I"$S/include" \
    -I"$S/libtinycudart" -I"$P/include" -c "$rt/$name.c" -o "$rt/$name.o"
done
cp "$L/libtinycudart.a" "$rt/runtime.a"
ar rcs "$rt/runtime.a" "$rt"/{graph,compat_newer,cudart}.o
"$CC" -isysroot "$SDK" -dynamiclib -install_name @rpath/libcudart.12.dylib \
  -compatibility_version 12.0 -current_version 12.8 \
  "$rt/extra.o" "$T/scratch/timing.o" -Wl,-force_load,"$rt/runtime.a" \
  -Wl,-force_load,"$L/nv/libtinynv.a" "$D/libLLVMDemangle.a" -lc++ -o "$P/lib/libcudart.12.dylib"
"$CC" "${CF[@]}" -c "$full/cublas_extra.c" -o "$T/scratch/cublas_extra.o"
"$CC" -isysroot "$SDK" -O1 -w -c "$full/cublas_unsupported.c" -o "$T/scratch/cublas_unsupported.o"
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -c "$full/blas_kernels.cu" -o "$T/scratch/blas_kernels.o"
# TRSM and batched LU (P2.7 27-E); shares solve_kernels.cuh with cuSOLVER.
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -I"$full" -c "$full/blas_solve.cu" -o "$T/scratch/blas_solve.o"
"$CC" "${CF[@]}" -c "$full/blas_solve_api.c" -o "$T/scratch/blas_solve_api.o"
"$CC" "${CF[@]}" -c "$full/blas_api.c" -o "$T/scratch/blas_api.o"
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -c "$full/cublaslt.cu" -o "$T/scratch/cublaslt.o"
"$CC" "${CF[@]}" -c "$full/lt_api.c" -o "$T/scratch/lt_api.o"
"$CC" -isysroot "$SDK" -dynamiclib -install_name @rpath/libcublas.12.dylib \
  -compatibility_version 12.0 -current_version 12.8 \
  "$T/scratch/cublas_extra.o" "$T/scratch/cublas_unsupported.o" "$T/scratch/blas_kernels.o" "$T/scratch/blas_solve.o" "$T/scratch/blas_solve_api.o" "$T/scratch/blas_api.o" "$T/scratch/cublaslt.o" "$T/scratch/lt_api.o" \
  -Wl,-force_load,"$L/libtinycublas.a" \
  -L"$P/lib" -lcudart.12 -lc++ -Wl,-rpath,@loader_path -o "$P/lib/libcublas.12.dylib"
# cuBLASLt (cublaslt.cu) lives in libcublas; libcublasLt re-exports it.
"$CC" -isysroot "$SDK" -dynamiclib -install_name @rpath/libcublasLt.12.dylib \
  -compatibility_version 12.0 -current_version 12.8 \
  -Wl,-reexport_library,"$P/lib/libcublas.12.dylib" -o "$P/lib/libcublasLt.12.dylib"
for n in cudart cublas cublasLt; do ln -sfn "lib$n.12.dylib" "$P/lib/lib$n.dylib"; done
ls -l "$P/lib"

# Stand-ins for CUDA libraries without a macOS build (see gen_stubs.py).
python3 "$full/gen_stubs.py" "$CC" "$SDK" "$P/include" "$T/scratch/stubs"
# cuFFT: the subset PyTorch uses is implemented (cufft.cu); the rest stays stubbed.
fft_impl='cufftCreate|cufftDestroy|cufftSetAutoAllocation|cufftSetStream|cufftSetWorkArea|cufftGetVersion|cufftXtMakePlanMany|cufftXtExec'
grep -vE "^(int|void|const char|unsigned long long|void \*) ?\*?($fft_impl)\(" "$T/scratch/stubs/cufft_stub.c" >"$T/scratch/stubs/cufft_rest.c"
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -c "$full/cufft.cu" -o "$T/scratch/cufft.o"
"$CC" -isysroot "$SDK" -O1 -w -c "$T/scratch/stubs/cufft_rest.c" -o "$T/scratch/cufft_rest.o"
"$CC" -isysroot "$SDK" -dynamiclib -install_name @rpath/libcufft.11.dylib \
  "$T/scratch/cufft.o" "$T/scratch/cufft_rest.o" -L"$P/lib" -lcudart.12 -lc++ \
  -Wl,-rpath,@loader_path -o "$P/lib/libcufft.11.dylib"
ln -sfn libcufft.11.dylib "$P/lib/libcufft.dylib"
# cuSOLVER: the dense routines in cusolver.cu are implemented (P2.7 27-E); the rest stays stubbed.
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -I"$full" -c "$full/cusolver.cu" -o "$T/scratch/cusolver.o"
solver_impl=$(nm -gU "$T/scratch/cusolver.o" | awk '{print $3}' | sed 's/^_//' | grep '^cusolver' | paste -sd'|' -)
grep -vE "^(int|void|const char|unsigned long long|void \*) ?\*?($solver_impl)\(" "$T/scratch/stubs/cusolver_stub.c" >"$T/scratch/stubs/cusolver_rest.c"
"$CC" -isysroot "$SDK" -O1 -w -c "$T/scratch/stubs/cusolver_rest.c" -o "$T/scratch/cusolver_rest.o"
"$CC" -isysroot "$SDK" -dynamiclib -install_name @rpath/libcusolver.11.dylib \
  "$T/scratch/cusolver.o" "$T/scratch/cusolver_rest.o" -L"$P/lib" -lcudart.12 -lc++ \
  -Wl,-rpath,@loader_path -o "$P/lib/libcusolver.11.dylib"
ln -sfn libcusolver.11.dylib "$P/lib/libcusolver.dylib"
# cuSPARSE: every function PyTorch imports is implemented (cusparse.cu, P2.7 27-F);
# the rest stays stubbed. Kernels that address their own by-value parameters
# through generic pointers (PTX cvta.param) needed constant bank 0's address at
# c[0x0][0x40], which the runtime only writes since P2.7 27-D
# (tinynv-param-address.patch); the build still refuses them so these libraries
# also run on wheel 25's and older runtimes.
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -Wno-deprecated-declarations -c "$full/cusparse.cu" -o "$T/scratch/cusparse.o"
"$full/bin/clang-cuda" -std=c++17 -O2 -Wno-deprecated-declarations --cuda-device-only -S "$full/cusparse.cu" -o "$T/scratch/cusparse.ptx"
if grep -q 'cvta\.param' "$T/scratch/cusparse.ptx"; then echo "cusparse.cu: kernel uses cvta.param" >&2; exit 1; fi
sparse_impl=$(nm -gU "$T/scratch/cusparse.o" | awk '{print $3}' | sed 's/^_//' | grep '^cusparse' | paste -sd'|' -)
grep -vE "^(int|void|const char|unsigned long long|void \*) ?\*?($sparse_impl)\(" "$T/scratch/stubs/cusparse_stub.c" >"$T/scratch/stubs/cusparse_rest.c"
"$CC" -isysroot "$SDK" -O1 -w -c "$T/scratch/stubs/cusparse_rest.c" -o "$T/scratch/cusparse_rest.o"
"$CC" -isysroot "$SDK" -dynamiclib -install_name @rpath/libcusparse.12.dylib \
  "$T/scratch/cusparse.o" "$T/scratch/cusparse_rest.o" -L"$P/lib" -lcudart.12 -lc++ \
  -Wl,-rpath,@loader_path -o "$P/lib/libcusparse.12.dylib"
ln -sfn libcusparse.12.dylib "$P/lib/libcusparse.dylib"
# cuRAND host API (P2.7 27-G): curand.cu on NVIDIA's device-API headers, with
# Sobol direction numbers generated from the vendored Joe-Kuo D(6) table.
mkdir -p "$T/scratch/gen"
python3 "$full/gen_joekuo.py" "$full/third_party/joe-kuo/new-joe-kuo-6.20000" "$T/scratch/gen/curand_joekuo.h"
"$full/bin/clang-cuda" -std=c++17 -O2 -fPIC -Wno-deprecated-declarations -I"$T/scratch/gen" -c "$full/curand.cu" -o "$T/scratch/curand.o"
"$full/bin/clang-cuda" -std=c++17 -O2 -Wno-deprecated-declarations -I"$T/scratch/gen" --cuda-device-only -S "$full/curand.cu" -o "$T/scratch/curand.ptx"
if grep -q 'cvta\.param' "$T/scratch/curand.ptx"; then echo "curand.cu: kernel uses cvta.param" >&2; exit 1; fi
rand_impl=$(nm -gU "$T/scratch/curand.o" | awk '{print $3}' | sed 's/^_//' | grep '^curand' | paste -sd'|' -)
grep -vE "^(int|void|const char|unsigned long long|void \*) ?\*?($rand_impl)\(" "$T/scratch/stubs/curand_stub.c" >"$T/scratch/stubs/curand_rest.c"
"$CC" -isysroot "$SDK" -O1 -w -c "$T/scratch/stubs/curand_rest.c" -o "$T/scratch/curand_rest.o"
"$CC" -isysroot "$SDK" -dynamiclib -install_name @rpath/libcurand.10.dylib \
  "$T/scratch/curand.o" "$T/scratch/curand_rest.o" -L"$P/lib" -lcudart.12 -lc++ \
  -Wl,-rpath,@loader_path -o "$P/lib/libcurand.10.dylib"
ln -sfn libcurand.10.dylib "$P/lib/libcurand.dylib"
# NVRTC and the driver API calls its users make (P2.7 27-H): nvrtc.c compiles with the toolkit's Clang and the VM's
# ptxas (tinyjit.h), cuda_driver.c loads and launches modules over tinycudart. The rest of each stays stubbed.
# No build-machine paths in the libraries: tools come from TINYJIT_CLANG / TINYJIT_PTXAS, $CUDA_HOME/bin or PATH.
ln -sfn "$full/bin/clang-cuda" "$P/bin/clang-cuda"
jit=()
"$CC" -isysroot "$SDK" -std=c11 -O2 -fPIC -Wall -Wextra -Wno-unused-parameter ${jit[@]+"${jit[@]}"} -I"$full" \
  -c "$full/nvrtc.c" -o "$T/scratch/nvrtc.o"
"$CC" -isysroot "$SDK" -std=c11 -O2 -fPIC -Wall -Wextra -Wno-unused-parameter ${jit[@]+"${jit[@]}"} -I"$full" \
  -I"$P/include" -I"$S/include" -c "$full/cuda_driver.c" -o "$T/scratch/cuda_driver.o"
for spec in nvrtc:12:nvrtc cuda:1:cuda_driver; do
  IFS=: read -r n v obj <<<"$spec"
  impl=$(nm -gU "$T/scratch/$obj.o" | awk '{print $3}' | sed 's/^_//' | grep -E '^(nvrtc|cu)' | paste -sd'|' -)
  grep -vE "^(int|void|const char|unsigned long long|void \*) ?\*?($impl)\(" "$T/scratch/stubs/${n}_stub.c" >"$T/scratch/stubs/${n}_rest.c"
  extra=(); [[ $n == cuda ]] && extra=(-L"$P/lib" -lcudart.12)
  "$CC" -isysroot "$SDK" -O1 -w -dynamiclib -install_name "@rpath/lib$n.$v.dylib" \
    "$T/scratch/$obj.o" "$T/scratch/stubs/${n}_rest.c" ${extra[@]+"${extra[@]}"} -lc++ -Wl,-rpath,@loader_path \
    -o "$P/lib/lib$n.$v.dylib"
  ln -sfn "lib$n.$v.dylib" "$P/lib/lib$n.dylib"
done
# CMake links the CUDA device runtime by default; dynamic parallelism is unsupported.
echo '/* CUDA dynamic parallelism is unsupported. */' >"$T/scratch/devrt.c"
"$CC" -isysroot "$SDK" -c "$T/scratch/devrt.c" -o "$T/scratch/devrt.o"
ar rcs "$P/lib/libcudadevrt.a" "$T/scratch/devrt.o"
# P3.1: the toolkit's libraries use the system libc++ (as PyTorch's do) and carry no rpath into this machine.
for f in "$P"/lib/*.dylib; do
  [[ -L "$f" ]] && continue
  args=()
  while IFS= read -r path; do
    [[ "$path" =~ ^/(Users|Volumes)/ ]] && args+=(-delete_rpath "$path")
  done < <(otool -l "$f" | awk '$1=="path"{sub(/^ *path /,""); sub(/ \(offset [0-9]+\)$/,""); print}')
  otool -L "$f" | grep -q "@rpath/libc++.1.dylib" && args+=(-change @rpath/libc++.1.dylib /usr/lib/libc++.1.dylib)
  ((${#args[@]})) && install_name_tool "${args[@]}" "$f"
  strip -S "$f" 2>/dev/null   # the debug map names every object file by its full path on this machine
  codesign --force -s - "$f"
done
ln -sfn lib "$P/lib64"
ln -sfn "$full/bin/nvcc" "$P/bin/nvcc"
cat >"$P/version.json" <<'J'
{
   "cuda" : { "name" : "CUDA SDK", "version" : "12.8.1" },
   "cuda_cudart" : { "name" : "CUDA Runtime (cudart)", "version" : "12.8.90" },
   "cuda_nvcc" : { "name" : "CUDA NVCC", "version" : "12.8.93" }
}
J
ls "$P/lib"
