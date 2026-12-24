# Build 26 · Runtime fixes and NVRTC

<sub>Released 24 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 26 fixes four runtime defects found through upstream `test_cuda.py`, and adds runtime compilation.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **No more hangs.** `torch.poisson`, `torch.kaiser_window(dtype=float64)` and `torch.sparse.softmax` run.
- **No 30 s stalls.** `torch.cuda.empty_cache()` after small uploads no longer stalls the GPU.
- **NVRTC and the driver API.** TorchScript's GPU fuser works when the toolkit and compiler VM are installed.

## What's new

### Runtime

- Kernel parameter addresses (PTX `cvta.param`) are written for every launch.
- A full device reports out-of-memory, so PyTorch frees its cache and retries.
- Held uploads into freed memory are dropped instead of faulting.
- Event record nodes replay, so `torch.cuda.Event(external=True)` times a replayed graph.
- Cross-thread capture, frees during execution and kernel attributes behave as CUDA's.

### CUDA libraries

- NVRTC and the driver API.

## Fixes

- `torch.poisson`, `torch.kaiser_window(dtype=float64)` and `torch.sparse.softmax` no longer hang the GPU.
- GPU work after `torch.cuda.empty_cache()` no longer stalls for 30 s.
- A full device reports out-of-memory, so PyTorch frees its cache and retries.
- `torch.jit.script` CUDA functions keep working after their first call (with the toolkit and compiler VM installed).
- Events recorded during graph capture replay, so `torch.cuda.Event(external=True)` can time a graph.

## Known issues

- Eager and graphed dropout draw different masks (`test_graph_rng_functional`). *Fixed in 27.*
- `cudaMallocManaged` is unsupported. *Fixed in 27.*
- CUDA IPC (`torch.multiprocessing` with CUDA tensors) is unsupported. *Fixed in 27, with the IPC-capable firmware server.*
- Flash attention and `torch.cuda.jiterator` are not built. *Fixed in 27.*
- Runtime compilation (TorchScript's GPU fuser, `torch.cuda.jiterator`, NVRTC) needs the toolkit Clang and the compiler VM; see [BUILDING.md](https://github.com/Hackoak/intel-mac-torch-gpu/blob/main/native/source/full28/BUILDING.md).
- Accepted limits are listed in [P2.7.md](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-26/native/source/full28/P2.7.md).

## Not yet in this build

- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- Full pipeline: 98 upstream tests, 0 failures; CIFAR-10 93.46% with 10,000/10,000 agreement.
- `verify_runtime_fixes.py` (25 checks) and `verify_graph_runtime.py` (33 checks).
- Upstream memory, stream and graph filter runs all 102 tests (build 25 stalled after 31).

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-26tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `c9dd202d3b972435c8eef724a173a31d6402fe973dad6ebfcda882d7ac0a0442`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-26/native/source/full28/P2.7.md)

---

[← Build 25](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-25) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-26/CHANGELOG.md) · [Build 27 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-27)
