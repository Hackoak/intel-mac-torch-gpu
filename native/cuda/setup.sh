#!/bin/bash
# Host tools and compiler inputs stay under native/build/cuda.
set -euo pipefail
cd "$(dirname "$0")/.."
build="$PWD/build/cuda"
py="${PYTHON:-$PWD/.venv/bin/python}"
repo="${INTEL_MAC_CUDA:-$PWD/../../intel-mac-cuda}"
commit=8e730e551ea6927782b4db6de6a6ea94587d0b70
if [[ "$(uname -sm)" != "Darwin x86_64" || "$(sysctl -n kern.hv_support)" != 1 ]]; then
    echo "This compiler requires Intel macOS and hardware virtualization." >&2
    exit 1
fi
if ! git -C "$repo" cat-file -e "$commit^{commit}" 2>/dev/null; then
    echo "Set INTEL_MAC_CUDA to a checkout of buyddy/intel-mac-cuda containing $commit." >&2
    exit 1
fi
"$py" -c 'import sys; assert sys.version_info >= (3, 10), "Use Python 3.10 or later"'
mkdir -p "$build/host"
cmake="$build/tools/cmake/data/bin/cmake"
ninja="$build/tools/bin/ninja"
if [[ ! -x "$cmake" || ! -x "$ninja" || ! -d "$build/tools/cmake-3.31.6.dist-info" || ! -d "$build/tools/ninja-1.11.1.4.dist-info" ]]; then
    "$py" -m pip install --only-binary=:all: --no-cache-dir --upgrade --target "$build/tools" cmake==3.31.6 ninja==1.11.1.4
fi
"$cmake" --version
"$ninja" --version
# Extract the committed client and matching protocol, ignoring local driver edits.
git -C "$repo" archive "$commit" vendor/macuda/cuda-shim/{libtinynv,include,build/sdk.sh} driver/fw-server/fw_proto.h | tar -xf - -C "$build/host"
driver="$build/host/vendor/macuda/cuda-shim/libtinynv"
sh "$driver/tools/fetch_nv_headers.sh"
make -C "$driver" -j3 BUILD_ID="${commit:0:7}" build/libtinynv.a
clang -fobjc-arc -O2 -framework Foundation -framework Virtualization cuda/guest.m -o "$build/compiler-vm"
codesign -s - --entitlements cuda/guest.entitlements --force "$build/compiler-vm"
"$py" cuda/fetch.py
"$py" cuda/image.py
"$cmake" -S cuda -B "$build/launcher" -G Ninja -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_BUILD_TYPE=Release
"$cmake" --build "$build/launcher"
echo "Compiler ready. Run native/cuda/test.sh from the project root."
