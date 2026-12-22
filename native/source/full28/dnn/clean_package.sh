#!/bin/bash
# Package only a completed isolated install. The verified wheel is never unpacked.
set -euo pipefail
cd "$(dirname "$0")"
native=$(cd ../../.. && pwd)
w="$native/build/cache/torch28-full"
b="$w/dnn"
d="$b/clean"
p="$native/build/cache/toolchain/cudapath"
py="$w/venv/bin/python"
export PATH="$w/venv/bin:$PATH" TMPDIR="$d/tmp"
# Optional staging directory on another volume (the data volume runs near full):
# bdist_wheel's uncompressed staging tree and temporary files go there; the
# finished wheel still goes to $d/dist.
stage=()
if [[ -n "${TINYDNN_STAGE:-}" ]]; then
  mkdir -p "$TINYDNN_STAGE/tmp"
  export TMPDIR="$TINYDNN_STAGE/tmp"
  stage=(--bdist-dir "$TINYDNN_STAGE/bdist")
fi
export PYTORCH_BUILD_VERSION=2.8.0a0+gitba56102 PYTORCH_BUILD_NUMBER=1
export CUDA_HOME="$p" USE_CUDA=1 USE_CUDNN=1
lib="$d/src/torch/lib"
# Include sources updated after Ninja created the first build plan.
if [[ "$d/src/aten/src/ATen/native/quantized/cudnn/Pooling.cpp" -nt "$d/build/caffe2/CMakeFiles/torch_cuda.dir/__/aten/src/ATen/native/quantized/cudnn/Pooling.cpp.o" ]]; then
  ./clean.sh install
fi
[[ ! "$d/src" -ef "$w/src" && -f "$lib/libtorch_python.dylib" ]]
grep -Fx 'USE_CUDNN:BOOL=ON' "$d/build/CMakeCache.txt"
grep -Fx '#define AT_CUDNN_ENABLED() 1' "$d/src/torch/include/ATen/cuda/CUDAConfig.h"
otool -L "$lib/libtorch_cuda.dylib" | grep -F '@rpath/libtinycudnn.dylib'
./capture.sh
cp "$d/capture/libcudart.12.dylib" "$lib/"
for f in libcublas.12 libcublasLt.12 libcufft.11 libcurand.10 \
  libcusparse.12 libcusolver.11 libnvrtc.12 libcuda.1; do
  cp "$p/lib/$f.dylib" "$lib/"
done
cp "$d/libtinycudnn.dylib" "$lib/"
for file in "$lib"/*.dylib "$d/src/torch/bin/"*; do
  [[ -f "$file" ]] || continue
  paths=$(otool -l "$file" 2>/dev/null | awk '$1=="path"{sub(/^ *path /,""); sub(/ \(offset [0-9]+\)$/,""); print}' || true)
  args=()
  for path in "$p/lib" "$b" "$d";do
    if grep -Fxq "$path" <<<"$paths"; then args+=(-delete_rpath "$path");fi
  done
  # P3.1: no rpath into this machine (the toolkit's Clang directory, which held its own libc++), and the system
  # libc++ that PyTorch's AppleClang-built libraries use, so one libc++ serves the process on any Mac.
  while IFS= read -r path; do
    [[ -n "$path" && "$path" =~ ^/(Users|Volumes)/ ]] || continue
    grep -Fxq "$path" <<<"$p/lib"$'\n'"$b"$'\n'"$d" || args+=(-delete_rpath "$path")
  done <<<"$paths"
  if otool -L "$file" 2>/dev/null | grep -q "@rpath/libc++.1.dylib"; then
    args+=(-change @rpath/libc++.1.dylib /usr/lib/libc++.1.dylib)
  fi
  if ((${#args[@]}));then
    if [[ "$file" == "$lib"/* ]] && ! grep -Fxq '@loader_path' <<<"$paths"; then
      args+=(-add_rpath @loader_path)
    fi
    # LLVM's tool: Apple's fails on libtorch_cuda once flash attention's kernels make its __NV_CUDA data this large
    # ("can't write output file ... No space left on device" with the disk not full).
    if (( $(stat -f %z "$file") > 200000000 )); then
      "$native/build/cache/toolchain/clang21/bin/llvm-install-name-tool" "${args[@]}" "$file"
    else
      install_name_tool "${args[@]}" "$file"   # LLVM's refuses re-export load commands (libcublasLt)
    fi
    codesign --force -s - "$file"
  fi
done
# P3.1: no build-machine paths in the wheel. -ffile-prefix-map covers __FILE__ and debug paths; PyTorch's
# build-configuration text (torch.__config__.show(), the compile flags) still names the native directory, so that
# path is rewritten in place to /localllm/native padded with slashes to the same length (offsets do not move), and
# any library still holding a /Users or /Volumes path stops the packaging.
for file in "$lib"/*.dylib "$d/src/torch/bin/"*; do
  [[ -f "$file" ]] || continue
  if "$py" -I - "$file" "$native" <<'SCRUB'
import sys
path, native = sys.argv[1], sys.argv[2].encode()
data = open(path, "rb").read()
new = b"/localllm/native"
new += b"/" * (len(native) - len(new))
assert len(new) == len(native)
if native in data:
    open(path, "wb").write(data.replace(native, new))
    sys.exit(0)
sys.exit(1)
SCRUB
  then codesign --force -s - "$file"; fi
  if LC_ALL=C grep -aqE "/Users/|/Volumes/" "$file"; then
    strip -S "$file" 2>/dev/null && codesign --force -s - "$file"   # debug-map object paths
  fi
  if LC_ALL=C grep -aqE "/Users/|/Volumes/" "$file"; then echo "build-machine path left in $file" >&2; exit 1; fi
done
cp tinydnn.py "$d/src/torch/tinydnn.py"
mkdir -p "$d/dist"
(
  cd "$d/src"
  [[ -e build ]] || ln -s ../build build
  [[ build -ef "$d/build" ]]
  # The snapshot excludes .git. Record the base commit from the pinned checkout.
  sha=$(git -C "$w/src" rev-parse HEAD)
  [[ "$sha" == ba56102387ef21a3b04b357e5b183d48f0afefc7 ]]
  "$py" tools/generate_torch_version.py --is-debug 0 --cuda-version 12.8
  "$py" -I - "$sha" <<'PYVER'
from pathlib import Path
import sys,os
p=Path("torch/version.py")
text=p.read_text().replace("git_version = 'Unknown'",f"git_version = '{sys.argv[1]}'")
assert repr(os.environ["PYTORCH_BUILD_VERSION"]) in text and sys.argv[1] in text
p.write_text(text)
PYVER
  # setup.py's egg_info mode skips the CMake dependency build already installed by ninja.
  "$py" setup.py egg_info bdist_wheel ${stage[@]+"${stage[@]}"} --build-number "${TINYDNN_BUILD:-28}tinydnn" --dist-dir "$d/dist"
)
wheel=("$d"/dist/torch-*-"${TINYDNN_BUILD:-28}"tinydnn-*.whl)
[[ ${#wheel[@]} == 1 && -f "${wheel[0]}" ]]
# bdist_wheel links the extensions and copies headers, CMake configs and .pyc files after the scrub above;
# check the finished wheel member by member. The clean tree may be a symlink to another volume, which the
# build sees under its real (firmlinked) path: map both spellings back to $d first.
real=$(cd "$d" && pwd -P)
"$py" -I wheel_scrub.py "${wheel[0]}" "$native" "$real=$d" "${real/ - Data/}=$d"
if [[ "${TINYDNN_PACK_ONLY:-0}" == 1 ]]; then
  shasum -a 256 "${wheel[0]}" | tee "$d/staged-wheel.sha256"
  exit 0
fi
exec ./clean_install.sh "${wheel[0]}"
