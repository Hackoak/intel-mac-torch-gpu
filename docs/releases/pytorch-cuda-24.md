# Build 24 · Memory pools and cudaMallocAsync

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 24 adds stream-ordered allocation and memory pools to the runtime.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **`backend:cudaMallocAsync`.** PyTorch's async allocator trains identically to the native one, across streams, with graph capture and replay.

## What's new

### Runtime

- cudaMallocAsync, cudaFreeAsync, cudaMallocFromPoolAsync, default and created pools, trimming and attributes.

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

- hand-built CUDA graphs (build 25)
- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- `verify_mempool.py`: 32 runtime checks.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-24tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `1eebdf1e4328d6556907085d9df70fcfc48bd1ef6f327dfd1650b3408bf23c57`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-24/native/source/full28/P2.7.md)

---

[← Build 23](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-23) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-24/CHANGELOG.md) · [Build 25 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-25)
