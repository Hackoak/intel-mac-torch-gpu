# Build 8 · First clean TinyDNN wheel

<sub>PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

The first PyTorch 2.8 wheel built from an isolated source snapshot with TinyDNN, an independent implementation of the cuDNN API, as its cuDNN. It was compiled with CUDA 12.8 headers, Clang 21 and the TinyGPU runtime on an RTX 3060.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **TinyDNN as cuDNN.** PyTorch's cuDNN calls go to TinyDNN in a stock-API wheel; `torch.backends.cudnn.is_available()` is true.
- **Isolated build.** Its own source snapshot, CMake cache, install prefix and Python environment.

## What's new

### Packaging

- Clean, reproducible build tree separate from the earlier PyTorch builds.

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
- Recorded results for this build: [`native/results/builds/build-8`](https://github.com/Hackoak/intel-mac-torch-gpu/tree/pytorch-cuda-8/native/results/builds/build-8).

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-8tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `493aab69cdfdcd3d2b91b570eaff232cf9fb4fee0517aa69952033794cd9dbca`

## Documentation

- [TinyDNN build history](https://github.com/Hackoak/intel-mac-torch-gpu/blob/main/native/source/full28/dnn/CLEAN.md)
- [P2.6 checklist (TinyDNN)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/main/native/source/full28/dnn/P2.6.md)

---

[Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-8/CHANGELOG.md) · [Build 9 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-9)
