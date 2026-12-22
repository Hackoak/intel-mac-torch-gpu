# Build 17 · All 220 cuDNN functions exported

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 17 exports every function declared in the cuDNN 9.10.2 headers and records the behaviour of each one.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **Complete symbol coverage.** All 220 declared functions are exported (build 16: 101).
- **New APIs.** Tensor, reduction, LRN and normalization APIs, FP32 average pooling, LSTM cell clipping and the dynamic persistent RNN algorithm.

## What's new

### TinyDNN (cuDNN)

- The 119 missing cuDNN functions, each with a recorded behaviour status.
- FP32 average pooling; tensor, reduction, LRN and normalization APIs.
- Divisive normalization uses a spatial window.
- LSTM cell clipping and the dynamic persistent algorithm.

## Fixes

- Divisive normalization now uses a spatial window.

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
- Conv-scale-bias-add-activation, bitmask generation and dactivation-fork-dbatchnorm return NOT_SUPPORTED (recorded limit).

## Not yet in this build

- FP16 multi-head attention (build 18)
- GPU linear algebra (cuSOLVER, cuBLAS triangular solves) (build 20)
- sparse tensors (cuSPARSE) (build 22)
- cuRAND host API and half-precision FFT (build 23)
- stream-ordered allocation and memory pools (build 24)
- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- Upstream, CIFAR-10 and regression results unchanged from build 16.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-17tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `5314dda073c518385f40fdeeafe60c178077dfc396c242e04ac7cb9db79286a0`

## Documentation

- [Build 17 notes](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-17/native/source/full28/dnn/BUILD17.md)
- [P2.6 checklist (TinyDNN)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-17/native/source/full28/dnn/P2.6.md)

---

[← Build 16](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-16) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-17/CHANGELOG.md) · [Build 18 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-18)
