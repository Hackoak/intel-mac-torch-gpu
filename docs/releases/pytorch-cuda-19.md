# Build 19 · cuDNN coverage complete

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 19 completes the TinyDNN work (P2.6): every remaining item is implemented and verified, or recorded as an accepted limit or as CUDA runtime work for the builds that follow.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **Operator coverage.** OpTensor NOT, ReduceTensor MUL_NO_ZEROS and MIN/MAX indices, even LRN and divisive windows.
- **Backend graphs.** Reductions over any axes and rank-3 batched products with broadcast batch dimensions.
- **Recurrent v8 API.** Any number of layers, one or two directions, LSTM projection, per-sequence lengths and all three data layouts.

## What's new

### TinyDNN (cuDNN)

- Operator coverage (F1–F5).
- Backend graph reductions over any axes and rank-3 batched products (J1–J2).
- Recurrent v8 API.
- Attention parity limits recorded.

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

- GPU linear algebra (cuSOLVER, cuBLAS triangular solves) (build 20)
- sparse tensors (cuSPARSE) (build 22)
- cuRAND host API and half-precision FFT (build 23)
- stream-ordered allocation and memory pools (build 24)
- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- Full clean pipeline passed.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-19tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `bfde9b2cee64c293da907f252bd9f9446948e391018221b7d6471ab79e1f4749`

## Documentation

- [Build 19 notes](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-19/native/source/full28/dnn/BUILD19.md)
- [P2.6 checklist (TinyDNN)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-19/native/source/full28/dnn/P2.6.md)

---

[← Build 18](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-18) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-19/CHANGELOG.md) · [Build 20 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-20)
