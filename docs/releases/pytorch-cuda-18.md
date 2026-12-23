# Build 18 · FP16 multi-head attention

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 18 changes only multi-head attention: it adds FP16 data.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **FP16 multi-head attention.** All four projections, windows, beams and ragged lengths, over three memory layouts.

## What's new

### TinyDNN (cuDNN)

- FP16 multi-head attention (`cudnnMultiHeadAttnForward` and backward).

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

- Full clean pipeline passed; upstream, CIFAR-10 and regression results unchanged.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-18tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `2d0fc69bb508395033ade5855d56076236801a85d489b8cd57e16f8897510889`

## Documentation

- [Build 18 notes](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-18/native/source/full28/dnn/BUILD18.md)
- [P2.6 checklist (TinyDNN)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-18/native/source/full28/dnn/P2.6.md)

---

[← Build 17](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-17) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-18/CHANGELOG.md) · [Build 19 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-19)
