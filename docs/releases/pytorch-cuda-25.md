# Build 25 · Hand-built CUDA graphs

<sub>Released 23 December 2026 · PyTorch 2.8.0 (`ba56102`) · Python 3.12 · macOS x86_64 · NVIDIA RTX 30-series</sub>

Build 25 adds the graph-building API, so graphs can be assembled node by node, not only captured.

> [!NOTE]
> **Release notes only.** This build's wheel is not distributed: builds before 28 contain paths from the build machine. For a download, use the [latest release](https://github.com/Hackoak/intel-mac-torch-gpu/releases/latest).

## Highlights

- **Graph API.** Kernel, memcpy, memset, empty and child-graph nodes, dependencies, capture into an existing graph, cloning and parameter updates.
- **TinyDNN into graphs.** `cudnnBackendPopulateCudaGraph` and `UpdateCudaGraph` now capture a plan into the caller's graph.

## What's new

### Runtime

- cudaGraphCreate and node APIs; cudaStreamBeginCaptureToGraph; executable updates.

### TinyDNN (cuDNN)

- Graph population and update verified.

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

- NVRTC, the driver API and the TorchScript GPU fuser (build 26)
- flash attention, CUDA IPC, managed memory and `torch.cuda.jiterator` (build 27)

## Verification

- `verify_graph_build.py`: 18 checks.

## Checksum

SHA-256 of `torch-2.8.0a0+gitba56102-25tinydnn-cp312-cp312-macosx_26_0_x86_64.whl` (not distributed): `010ec4757a816a0651355eaa885b3fa0e5d1d5e0bf68b0a9c242ef7d451fbcb6`

## Documentation

- [P2.7 checklist (CUDA libraries)](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-25/native/source/full28/P2.7.md)

---

[← Build 24](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-24) · [Changelog](https://github.com/Hackoak/intel-mac-torch-gpu/blob/pytorch-cuda-25/CHANGELOG.md) · [Build 26 →](https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-26)
