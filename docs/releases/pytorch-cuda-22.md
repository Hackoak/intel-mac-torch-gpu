# Build 22 · Sparse tensors (cuSPARSE)

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 22 adds sparse operations and fixes QR near underflow.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **Sparse on the GPU.** SpMM, SpMV, SDDMM, SpGEMM, triangular solves and BSR, in half, bfloat16, float, double and both complex types.
- **QR fix.** Householder QR rescales each column by an exact power of two before its norm, as LAPACK does.

## What's new

### CUDA libraries

- cuSPARSE: all 98 functions PyTorch imports (CSR and COO, 32- and 64-bit indices, strided batches).

## Fixes

- Householder QR near underflow (E-7).
- Sparse `svd_lowrank` now runs.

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

## Not yet in this build

- cuRAND host API and half-precision FFT (build 23)
- stream-ordered allocation and memory pools (build 24)
- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- `verify_sparse.py`: 478 checks; upstream `test_sparse_csr.py`: 4,856 ran, 0 failures.
- `verify_linalg.py`: 1,410 checks; upstream `test_linalg`: 359 ran, 127 passed, 232 skipped, 0 errors.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-22tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `8856d6681f79820f76ae5bdd3b14ee44af61a261bee391d4382a7f36e97d2600`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-22/native/source/full28/P2.7.md)

---

[← Build 21](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-21) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-22/CHANGELOG.md) · [Build 23 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-23)
