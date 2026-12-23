# Build 20 · GPU linear algebra (cuSOLVER)

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 20 starts the CUDA library work (P2.7) with dense linear algebra. TinyDNN is unchanged.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **`torch.linalg` on the GPU.** LU, Cholesky, QR, Hermitian eigensolvers, all four SVD drivers and symmetric LDLᵀ, in S, D, C and Z.
- **Short launches.** Every O(n³) routine runs as many short, wide launches, because long single kernels stall this GPU.

## What's new

### CUDA libraries

- cuSOLVER: all 143 functions PyTorch imports.
- cuBLAS: trsm, trsmBatched, getrfBatched, getrsBatched, geqrfBatched and gelsBatched.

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

## Not yet in this build

- sparse tensors (cuSPARSE) (build 22)
- cuRAND host API and half-precision FFT (build 23)
- stream-ordered allocation and memory pools (build 24)
- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- `verify_linalg.py`: 1,390 GPU-versus-CPU checks, including 512×512 SVD and 600×600 LDLᵀ.
- Upstream `test_linalg`: 359 ran, 125 passed, 232 skipped (MAGMA guards), 2 errors (sparse `svd_lowrank`).

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-20tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `a96f0967d91419af7d94b2906aae3eff2d61a0e1212dc72611d51098c4e74b1e`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-20/native/source/full28/P2.7.md)

---

[← Build 19](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-19) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-20/CHANGELOG.md) · [Build 21 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-21)
