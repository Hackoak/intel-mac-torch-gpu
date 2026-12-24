# Building the CUDA-enabled PyTorch 2.8 wheel for Intel macOS

How to go from a clean Intel Mac to an installed, verified `torch-2.8.0a0+gitba56102-<n>tinydnn` wheel. The wheel's
contents and limits are in [README.md](README.md), [P2.7.md](P2.7.md) and [RELEASES.md](RELEASES.md).

## Requirements

| What | Version or size |
|---|---|
| Mac | Intel x86_64 with hardware virtualization (`sysctl -n kern.hv_support` prints 1) |
| GPU | NVIDIA RTX 30-series (GA10x, sm_86), on the intel-mac-cuda driver kit |
| macOS and Xcode command-line tools | the SDK the toolkit finds with `xcrun --show-sdk-path` |
| Python | 3.12 (the build and test environments are made with `uv`) |
| intel-mac-cuda | a checkout containing commit `8e730e551ea6927782b4db6de6a6ea94587d0b70`, set as `INTEL_MAC_CUDA` (default `~/workspace/intel-mac-cuda`), with its firmware server and kext installed as its [docs/kext-install.md](https://github.com/buyddy/intel-mac-cuda/blob/8e730e551ea6927782b4db6de6a6ea94587d0b70/docs/kext-install.md) describes |
| Disk | about 25 GB for the PyTorch source and build trees, the toolchain and one wheel |
| Time | about 4–6 hours for a full PyTorch build on a quad-core Intel Mac |

CUDA IPC (`torch.multiprocessing` with CUDA tensors) also needs the firmware server built with
[patches/fw-server/vram-ipc.patch](patches/fw-server/vram-ipc.patch) applied to intel-mac-cuda.

## Steps

All commands run from `native/`, outside any sandbox: the compiler VM needs Virtualization.framework.

```sh
# 1. The compiler VM (NVIDIA ptxas in a network-free Linux guest) and the host driver client.
#    It uses native/.venv/bin/python unless PYTHON names another Python 3.10+ interpreter.
PYTHON=python3.12 cuda/setup.sh

# 2. Toolkit: Clang 21, CUDA 12.8 headers, the runtime and the CUDA libraries (a few minutes)
source/full28/build_toolkit.sh

# 3. PyTorch source at ba56102 with the macOS patches, configured and built once (see README.md "Build")
source/full28/build_cuda.sh --cmake
source/full28/build_cuda.sh --ninja -k 0 -j4 all

# 4. The TinyDNN build: a separate source snapshot on a volume with room, built, packaged and verified
cd source/full28/dnn
./prepare_clean.sh /path/to/a/volume/with/space
./clean.sh configure
MAX_JOBS=6 ./clean.sh                       # resumable: run again to continue after an interruption
TINYDNN_STAGE=/path/to/scratch ./clean_package.sh   # writes dist/ and installs into the clean venv
./clean_verify.sh                           # suites, 98 upstream tests, CIFAR-10
```

`clean_verify.sh` ends with "Clean wheel and selected PyTorch tests verified" when every gate passes.

## Using the wheel

- Install the wheel into a Python 3.12 environment. `import torch` works without the GPU service;
  `torch.cuda.is_available()` needs the firmware server's socket (`/tmp/tinygpu-fw.sock`).
- Run-time compilation (TorchScript's GPU fuser, `torch.cuda.jiterator`, NVRTC users) needs the toolkit from step 2:
  set `CUDA_HOME` to `native/build/cache/toolchain/cudapath`, or put its `bin` on `PATH`. Everything precompiled works
  without it.
- CUDA extensions (`torch.utils.cpp_extension`) need the same `CUDA_HOME`, plus `ninja` and `setuptools`.
