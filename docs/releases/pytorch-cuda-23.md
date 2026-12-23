# Build 23 · cuRAND and half-precision FFT

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 23 adds the cuRAND host API for extensions and FP16 FFTs.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **cuRAND.** All 29 functions in curand.h, laid out like NVIDIA's host API: XORWOW, MRG32k3a, MTGP32, Philox, Sobol32 and Sobol64.
- **FP16 FFT.** `torch.fft` on float16 and complex32 tensors.

## What's new

### CUDA libraries

- cuRAND host API.
- cuFFT accepts CUDA_C_16F and CUDA_R_16F.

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

- stream-ordered allocation and memory pools (build 24)
- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- `verify_curand.py`: 108 cases bit-exact against libcurand 10.3.9 reference outputs; normal-family cases within 2.6e-6 (float) and 2.1e-7 (double).

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-23tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `b7790ffd93bea26020bf3218d376fed22605258efe54fd55adc9b67dfa3593ca`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-23/native/source/full28/P2.7.md)

---

[← Build 22](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-22) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-23/CHANGELOG.md) · [Build 24 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-24)
