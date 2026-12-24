# Build 27 · Flash attention, IPC, managed memory and jiterator

<sub>Released 24 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 27 completes the CUDA library work (P2.7).

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **Flash attention.** PyTorch's flash-attention kernels are built and run.
- **CUDA IPC.** `torch.multiprocessing` shares CUDA tensors between processes, with the IPC-capable firmware server.
- **Managed memory.** `cudaMallocManaged`, as zero-copy host memory.
- **`torch.cuda.jiterator`.** User kernel strings compile at run time.
- **Matching dropout.** Eager dropout uses PyTorch's Philox kernel, so eager and graphed masks agree.

## What's new

### Runtime

- CUDA IPC: memory handles and interprocess events.
- Managed memory.

### CUDA libraries

- `torch.cuda.jiterator` user API.

### PyTorch build

- Flash attention (`TINYDNN_FLASH`).
- Eager dropout on PyTorch's Philox kernel (D-1).

## Fixes

- Eager and graphed dropout draw the same masks (`test_graph_rng_functional`).

## Known issues

- Runtime compilation (TorchScript's GPU fuser, `torch.cuda.jiterator`, NVRTC) needs the toolkit Clang and the compiler VM; see [BUILDING.md](https://github.com/Hackoak/intel-mac-torch-gpu/blob/main/native/source/full28/BUILDING.md).
- Accepted limits are listed in [P2.7.md](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-27/native/source/full28/P2.7.md).

## Verification

- Full pipeline: 98 core and 3 extended upstream tests, 0 failures; CIFAR-10 93.46% with 10,000/10,000 agreement.
- Managed memory: 14 checks; jiterator and flash attention: 41 checks; CUDA IPC: 6 checks.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-27tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `c21aa8ee05a5c0238ad3ac1fb9a5bacdfb1884e717dd2407832a406df58ee35c`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-27/native/source/full28/P2.7.md)

---

[← Build 26](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-26) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-27/CHANGELOG.md) · [Build 28 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-28)
