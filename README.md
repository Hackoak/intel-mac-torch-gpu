<h1 align="center">intel-mac-torch-gpu</h1>

<p align="center">
  <strong>PyTorch 2.8 with CUDA on Intel Macs with an NVIDIA RTX 30-series GPU.</strong>
</p>

<p align="center">
  <a href="https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest"><img src="https://img.shields.io/github/v/release/Hackoak/intel-mac-torch-gpu?label=release&color=08C" alt="Latest release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-08C" alt="License: BSD-3-Clause" /></a>
  <img src="https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.8.0" />
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/macOS-x86__64-555?logo=apple&logoColor=white" alt="macOS x86_64" />
  <img src="https://img.shields.io/badge/GPU-RTX%2030--series%20(sm__86)-76B900" alt="GPU: RTX 30-series, sm_86" />
</p>

<p align="center">
  <a href="https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest"><b>Download</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="native/source/full28/BUILDING.md"><b>Build from source</b></a> ·
  <a href="CHANGELOG.md"><b>Changelog</b></a> ·
  <a href="native/source/full28/RELEASES.md"><b>Known issues</b></a>
</p>

---

Apple stopped shipping NVIDIA drivers years ago, so an RTX card in an Intel Mac normally does nothing for PyTorch.
This project builds a **stock-API PyTorch 2.8.0 wheel** (upstream commit `ba56102`) that runs on that GPU. You
install it with `pip`, and ordinary PyTorch code runs on `device="cuda"`. There's nothing extra to import and nothing
patched at runtime.

```python
import torch

torch.cuda.is_available()                  # True
x = torch.randn(1024, 1024, device="cuda")
y = x @ x                                  # matches CPU float64 within 2.2e-4
```

## Features

| Area | What runs on the GPU |
|---|---|
| **Core** | CUDA tensors, autograd, optimizers, AMP (FP16, BF16), streams and events |
| **cuDNN** (TinyDNN) | Convolutions (direct, FFT, Winograd), batch and spatial normalization, pooling, RNN/LSTM/GRU, CTC, multi-head attention and the graph API: all 220 cuDNN 9.10.2 functions exported |
| **Attention** | `scaled_dot_product_attention` with flash, memory-efficient and native fused kernels; grouped and variable-length attention |
| **Linear algebra** | `torch.linalg` (LU, Cholesky, QR, eigensolvers, SVD, LDLᵀ, least squares) through cuSOLVER and cuBLAS |
| **Sparse** | CSR, COO and BSR products and solves through cuSPARSE |
| **FFT and random** | `torch.fft` including FP16; the cuRAND host API for extensions |
| **CUDA graphs** | Capture, replay, hand-built graphs and `torch.cuda.make_graphed_callables` |
| **Memory** | Caching allocator, `backend:cudaMallocAsync` memory pools, managed memory |
| **Run-time compilation** | NVRTC, `torch.cuda.jiterator`, TorchScript's GPU fuser, `torch.utils.cpp_extension` |
| **Multiprocessing** | CUDA IPC: `torch.multiprocessing` shares CUDA tensors between processes |

Every build is checked by more than 2,000 GPU-versus-CPU comparisons, selected upstream PyTorch test suites and a
CIFAR-10 training run (93.46%, with all 10,000 predictions agreeing between the cuDNN and fallback paths).

## Compatibility

| | Supported |
|---|---|
| Mac | Intel x86_64 with hardware virtualization |
| GPU | NVIDIA RTX 30-series (GA10x, compute capability 8.6), tested on an RTX 3060 |
| Driver | [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda) driver kit and firmware server |
| macOS | 26 (the wheel's platform tag is `macosx_26_0_x86_64`) |
| Python | 3.12 |
| PyTorch | 2.8.0 (`2.8.0a0+gitba56102`), CUDA 12.8 API |

Apple Silicon Macs aren't supported; use PyTorch's MPS backend there.

## Quick start

1. Install intel-mac-cuda's driver kit and start its firmware server (see its
   [installation guide](https://github.com/buyddy/intel-mac-cuda/blob/8e730e551ea6927782b4db6de6a6ea94587d0b70/docs/kext-install.md)).
2. Download the wheel and its `.sha256` file from the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).
3. Check and install it into a Python 3.12 environment:

   ```sh
   python3.12 -m venv .venv && source .venv/bin/activate
   shasum -a 256 -c torch-*.whl.sha256
   pip install torch-2.8.0a0+gitba56102-*tinydnn-cp312-cp312-macosx_26_0_x86_64.whl
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
   ```

Without the firmware server (`/tmp/tinygpu-fw.sock`), `import torch` still works and `torch.cuda.is_available()`
returns `False`.

**Optional extras:**
- **Run-time compilation** (jiterator, TorchScript's fuser, NVRTC, CUDA extensions) needs the toolkit and compiler VM
  from [BUILDING.md](native/source/full28/BUILDING.md). Set `CUDA_HOME` to the toolkit, or put its `bin` on `PATH`.
- **CUDA IPC** needs the firmware server built with
  [vram-ipc.patch](native/source/full28/patches/fw-server/vram-ipc.patch).

## How it works

```
 your PyTorch code
        │
 torch 2.8.0 wheel ─── libtorch_cuda, built with Clang 21 for sm_86
        │
        ├── TinyDNN ─────────── an independent implementation of the cuDNN 9 API
        ├── CUDA libraries ──── cuBLAS/cuBLASLt, cuSOLVER, cuSPARSE, cuFFT, cuRAND, NVRTC, driver API
        │
 CUDA runtime shim (intel-mac-cuda, with this project's patches)
        │
 firmware server ─────── drives the RTX card from macOS
```

Kernels are compiled ahead of time by Clang 21 and assembled by NVIDIA `ptxas`. `ptxas` runs inside a network-free
Linux guest under Apple's Virtualization.framework, because NVIDIA ships no macOS build of it.

## Build from source

A full build takes about 4–6 hours and 25 GB of disk on a quad-core Intel Mac:

```sh
cd native
PYTHON=python3.12 cuda/setup.sh          # compiler VM and driver client
source/full28/build_toolkit.sh           # Clang 21, CUDA 12.8 headers, runtime and libraries
# then the PyTorch and TinyDNN build, packaging and verification
```

[BUILDING.md](native/source/full28/BUILDING.md) has every step.

## Documentation

| Document | Contents |
|---|---|
| [BUILDING.md](native/source/full28/BUILDING.md) | Requirements and the full build, package and verify procedure |
| [RELEASES.md](native/source/full28/RELEASES.md) | Known issues by build, checksums, run-time requirements |
| [CHANGELOG.md](CHANGELOG.md) | What changed in every build |
| [P2.7.md](native/source/full28/P2.7.md) | CUDA library coverage, evidence and accepted limits |
| [P2.6.md](native/source/full28/dnn/P2.6.md) | TinyDNN (cuDNN) coverage, evidence and accepted limits |
| [native/source/full28/README.md](native/source/full28/README.md) | The base PyTorch build and the patches it applies |

## Release history

| Build | Date | Highlights | Download |
|---|---|---|---|
| [28](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-28) | 2026-12-25 | First public wheel: no build-machine paths, portable runtime libraries | **Wheel** |
| [27](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-27) | 2026-12-24 | Flash attention, CUDA IPC, managed memory, jiterator | Notes only |
| [26](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-26) | 2026-12-24 | Runtime fixes (hangs, stalls, OOM), NVRTC and driver API | Notes only |
| [20–25](CHANGELOG.md) | 2026-12-23 | cuSOLVER, cuSPARSE, cuRAND, FP16 FFT, memory pools, hand-built graphs | Notes only |
| [16–19](CHANGELOG.md) | 2026-12-22 – 23 | FFT and Winograd convolution, all 220 cuDNN functions, FP16 attention | Notes only |
| [8–15](CHANGELOG.md) | — | First clean TinyDNN wheel; attention, graphs, direct convolution | Notes only |

Builds before 28 contain paths from the build machine, so only their release notes are published.

## Contributing

Bug reports and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. Bug reports need your macOS
version, GPU, firmware-server commit and wheel build; the [issue form](https://github.com/Hackoak/intel-mac-torch-gpu/issues/new/choose)
asks for them.

To report a security problem, follow [SECURITY.md](SECURITY.md). Please don't open a public issue for it.

## Licence

BSD 3-Clause, see [LICENSE](LICENSE). Third-party components and what is and isn't redistributed from NVIDIA are
listed in [NOTICE](native/source/full28/NOTICE).

## Acknowledgements

- [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda), the driver kit, firmware server and CUDA runtime shim this
  project builds on.
- [PyTorch](https://github.com/pytorch/pytorch), and [LLVM/Clang](https://llvm.org) for CUDA compilation.
- Stephen Joe and Frances Kuo for the Sobol direction numbers.

<sub>PyTorch is a trademark of The Linux Foundation. NVIDIA, CUDA, cuDNN and GeForce are trademarks of NVIDIA
Corporation. This project is not affiliated with or endorsed by either.</sub>
