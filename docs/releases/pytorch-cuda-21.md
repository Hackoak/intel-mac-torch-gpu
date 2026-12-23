# Build 21 · Multi-launch LDLᵀ and batched least squares

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 21 makes the last two long solver kernels multi-launch.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **sytrf.** Runs multi-launch, with its Bunch–Kaufman state in device memory.
- **gelsBatched.** Runs through the multi-launch QR, apply and triangular-solve runners.

## What's new

### CUDA libraries

- Multi-launch sytrf and gelsBatched (E-1).

## Known issues

- `torch.poisson`, `torch.kaiser_window(dtype=float64)` and `torch.sparse.softmax` hang the GPU (kernels that take the address of a by-value argument read an address the runtime never wrote). *Fixed in 26.*
- After `torch.cuda.empty_cache()` frees a block that just received small host-to-device copies, the next GPU work can stall for 30 s. *Fixed in 26.*
- A full device reports a generic "tinycudart error" instead of out-of-memory, so PyTorch does not free its cache and retry. *Fixed in 26.*
- `torch.jit.script` functions on CUDA fail from their second call (TorchScript's GPU fuser needs NVRTC). Workaround: `torch._C._jit_override_can_fuse_on_gpu(False)`. *Fixed in 26, on a machine with the toolkit and compiler VM.*
- Events recorded during CUDA graph capture are not replayed, so `torch.cuda.Event(external=True)` cannot time a graph. *Fixed in 26.*
- Eager and graphed dropout draw different masks (`test_graph_rng_functional`). *Fixed in 27.*
- `cudaMallocManaged` is unsupported. *Fixed in 27.*
- CUDA IPC (`torch.multiprocessing` with CUDA tensors) is unsupported. *Fixed in 27, with the IPC-capable firmware server.*
- Flash attention and `torch.cuda.jiterator` are not built. *Fixed in 27.*
- `svd_lowrank` with sparse input errors (needs cuSPARSE). *Fixed in 22.*
- Householder QR can lose accuracy near underflow (E-7). *Fixed in 22.*
- Upstream `test_sparse_csr.py` gives 101 errors against the cuSPARSE stub. *Fixed in 22.*

## Not yet in this build

- sparse tensors (cuSPARSE) (build 22)
- cuRAND host API and half-precision FFT (build 23)
- stream-ordered allocation and memory pools (build 24)
- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- Full pipeline passed; every TinyDNN result unchanged.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-21tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `676c2a930a5c1f557ff58614944d12579b8adc1a73d17bab4018f53700c5e7ff`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-21/native/source/full28/P2.7.md)

---

[← Build 20](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-20) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-21/CHANGELOG.md) · [Build 22 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-22)
