# Build 15 · Fused normalization fixes

<sub>PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 15 fixes the four fused cases build 14 broke. PyTorch's filter-layout expected failure now passes.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **Fused normalization fixed.** All fused spatial-normalization cases match the reference again.
- **Layout test passes.** The upstream filter-layout test that PyTorch marks as an expected failure now passes (an unexpected success).

## What's new

### TinyDNN (cuDNN)

- Corrected the four fused spatial-normalization cases.

## Fixes

- Four fused spatial-normalization cases from build 14.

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

- all 220 cuDNN 9.10.2 functions exported (build 17)
- FP16 multi-head attention (build 18)
- GPU linear algebra (cuSOLVER, cuBLAS triangular solves) (build 20)
- sparse tensors (cuSPARSE) (build 22)
- cuRAND host API and half-precision FFT (build 23)
- stream-ordered allocation and memory pools (build 24)
- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- Summarized in the [TinyDNN build history](https://github.com/Hackoak/intel-mac-torch-gpu/blob/main/native/source/full28/dnn/CLEAN.md).
- Recorded results for this build: [`native/results/builds/build-15`](https://github.com/Hackoak/intel-mac-torch-gpu/tree/pytorch-cuda-15/native/results/builds/build-15).

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-15tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `055fed13d4fa14d97c73ddb1c8674ba2cc9967824d88a1399264794e792e8a40`

## Documentation

- [Convolution notes](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-15/native/source/full28/dnn/CONVOLUTION.md)
- [TinyDNN build history](https://github.com/Hackoak/intel-mac-torch-gpu/blob/main/native/source/full28/dnn/CLEAN.md)

---

[← Build 14](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-14) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-15/CHANGELOG.md) · [Build 16 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-16)
