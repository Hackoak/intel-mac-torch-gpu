# Build 16 · FFT and Winograd convolution, FX fusion, packed RNNs

<sub>Released 22 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 16 adds new convolution algorithms, an opt-in module fusion pass and packed recurrent training, and removes TinyDNN's fixed limits on descriptors and allocations.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **Tiled FFT and Winograd convolution.** Forward and gradient, chosen by the algorithm search.
- **Opt-in FX fusion.** Batch normalization folds into the preceding convolution, with residual gradients and fallbacks.
- **Packed and projected RNNs.** Packed sequences and projected LSTMs dispatch natively, with gradients.
- **No fixed limits.** Graph storage is sized dynamically.

## What's new

### TinyDNN (cuDNN)

- Tiled FFT and Winograd convolution.
- Opt-in automatic FX module fusion.
- Packed and projected recurrent dispatch.
- Dynamically sized graph storage.
- Exports 101 of the 220 functions in the cuDNN 9.10.2 headers.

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

- Upstream neural-network, convolution and dropout tests: 98 passed, 7 skipped, 1 unexpected success, 0 failures.
- 113 CUDA regression checks passed, including a freshly compiled CUDA extension.
- CIFAR-10: 93.46% on both paths, 10,000/10,000 predictions agree.
- All 77 cuDNN symbols PyTorch imports resolve in the installed libraries.
- Recorded results for this build: [`native/results/builds/build-16`](https://github.com/Hackoak/intel-mac-torch-gpu/tree/pytorch-cuda-16/native/results/builds/build-16).

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-16tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `98869c10ae61bdf53f718cee007e849aaaaab2c4962f4fbded8a7eb8a502a846`

## Documentation

- [Build 16 notes](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-16/native/source/full28/dnn/BUILD16.md)
- [TinyDNN build history](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-16/native/source/full28/dnn/CLEAN.md)

---

[← Build 15](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-15) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-16/CHANGELOG.md) · [Build 17 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-17)
