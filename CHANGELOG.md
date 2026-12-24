# Changelog

All notable changes to each build. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); builds are numbered (the wheel's build tag is `<n>tinydnn`) rather than semantically versioned.

Only build 28 and later are distributed. Earlier builds are documented for reference; their wheels contain paths from the build machine.

The repository history was imported from the development tree when the project was published (26 December 2026): one commit per build, dated when that build was completed, with each file in its published form.

## [28] - 25 December 2026

First public wheel.

### Changed

- Sources compile with `-ffile-prefix-map`; PyTorch's build-configuration text is rewritten to that prefix.
- Debug maps and machine-specific rpaths are stripped from every library.
- `wheel_scrub.py` checks the finished wheel and stops the build if any file still names a local path.
- NVRTC and the driver API find Clang and ptxas through `TINYJIT_CLANG`/`TINYJIT_PTXAS`, `$CUDA_HOME/bin` or `PATH`.
- Default firmware directory: `/usr/local/share/tinygpu-fw/firmware`.

## [27] - 24 December 2026

Flash attention, IPC, managed memory and jiterator.

### Added

- CUDA IPC: memory handles and interprocess events.
- Managed memory.
- `torch.cuda.jiterator` user API.
- Flash attention (`TINYDNN_FLASH`).
- Eager dropout on PyTorch's Philox kernel (D-1).

### Fixed

- Eager and graphed dropout draw the same masks (`test_graph_rng_functional`).

## [26] - 24 December 2026

Runtime fixes and NVRTC.

### Added

- Kernel parameter addresses (PTX `cvta.param`) are written for every launch.
- A full device reports out-of-memory, so PyTorch frees its cache and retries.
- Held uploads into freed memory are dropped instead of faulting.
- Event record nodes replay, so `torch.cuda.Event(external=True)` times a replayed graph.
- Cross-thread capture, frees during execution and kernel attributes behave as CUDA's.
- NVRTC and the driver API.

### Fixed

- `torch.poisson`, `torch.kaiser_window(dtype=float64)` and `torch.sparse.softmax` no longer hang the GPU.
- GPU work after `torch.cuda.empty_cache()` no longer stalls for 30 s.
- A full device reports out-of-memory, so PyTorch frees its cache and retries.
- `torch.jit.script` CUDA functions keep working after their first call (with the toolkit and compiler VM installed).
- Events recorded during graph capture replay, so `torch.cuda.Event(external=True)` can time a graph.

## [25] - 23 December 2026

Hand-built CUDA graphs.

### Added

- cudaGraphCreate and node APIs; cudaStreamBeginCaptureToGraph; executable updates.
- Graph population and update verified.

## [24] - 23 December 2026

Memory pools and cudaMallocAsync.

### Added

- cudaMallocAsync, cudaFreeAsync, cudaMallocFromPoolAsync, default and created pools, trimming and attributes.

## [23] - 23 December 2026

cuRAND and half-precision FFT.

### Added

- cuRAND host API.
- cuFFT accepts CUDA_C_16F and CUDA_R_16F.

## [22] - 23 December 2026

Sparse tensors (cuSPARSE).

### Added

- cuSPARSE: all 98 functions PyTorch imports (CSR and COO, 32- and 64-bit indices, strided batches).

### Fixed

- Householder QR near underflow (E-7).
- Sparse `svd_lowrank` now runs.

## [21] - 23 December 2026

Multi-launch LDLᵀ and batched least squares.

### Added

- Multi-launch sytrf and gelsBatched (E-1).

## [20] - 23 December 2026

GPU linear algebra (cuSOLVER).

### Added

- cuSOLVER: all 143 functions PyTorch imports.
- cuBLAS: trsm, trsmBatched, getrfBatched, getrsBatched, geqrfBatched and gelsBatched.

## [19] - 23 December 2026

cuDNN coverage complete.

### Added

- Operator coverage (F1–F5).
- Backend graph reductions over any axes and rank-3 batched products (J1–J2).
- Recurrent v8 API.
- Attention parity limits recorded.

## [18] - 23 December 2026

FP16 multi-head attention.

### Added

- FP16 multi-head attention (`cudnnMultiHeadAttnForward` and backward).

## [17] - 23 December 2026

All 220 cuDNN functions exported.

### Added

- The 119 missing cuDNN functions, each with a recorded behaviour status.
- FP32 average pooling; tensor, reduction, LRN and normalization APIs.
- Divisive normalization uses a spatial window.
- LSTM cell clipping and the dynamic persistent algorithm.

### Fixed

- Divisive normalization now uses a spatial window.

## [16] - 22 December 2026

FFT and Winograd convolution, FX fusion, packed RNNs.

### Added

- Tiled FFT and Winograd convolution.
- Opt-in automatic FX module fusion.
- Packed and projected recurrent dispatch.
- Dynamically sized graph storage.
- Exports 101 of the 220 functions in the cuDNN 9.10.2 headers.

## [15]

Fused normalization fixes.

### Added

- Corrected the four fused spatial-normalization cases.

### Fixed

- Four fused spatial-normalization cases from build 14.

## [14]

Direct convolution and workspace recovery.

### Added

- Direct convolution.
- Workspace-aware algorithm search and out-of-memory recovery.
- Filter layout selection.
- Fused spatial normalization.

## [13]

Independent key and value heads.

### Added

- Independent key and value head grouping, with singleton transposes.

## [12]

Variable-length attention.

### Added

- Variable-length attention: each sequence of a nested batch runs as its own forward and backward.

## [11]

Larger operation graphs.

### Added

- Extended operation graph; attention and capture changes from build 10 retained.

## [10]

Grouped attention.

### Added

- Grouped attention.
- Private build of the graph runtime.

## [9]

Runtime hardening and direct kernels.

### Added

- Direct single-plane convolution for filters up to 49 elements.
- INT8 max pooling for contiguous and channels-last inputs with unit dilation.
- Serialized TinyBLAS handle creation.
- Large sequence launches split into time steps with parallel hidden units.

## [8]

First clean TinyDNN wheel.

### Added

- Clean, reproducible build tree separate from the earlier PyTorch builds.

[28]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-28
[27]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-27
[26]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-26
[25]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-25
[24]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-24
[23]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-23
[22]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-22
[21]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-21
[20]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-20
[19]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-19
[18]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-18
[17]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-17
[16]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-16
[15]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-15
[14]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-14
[13]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-13
[12]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-12
[11]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-11
[10]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-10
[9]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-9
[8]: https://github.com/Hackoak/intel-mac-torch-gpu/releases/tag/pytorch-cuda-8
