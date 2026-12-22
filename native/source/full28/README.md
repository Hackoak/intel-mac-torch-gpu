# CUDA-enabled PyTorch 2.8 for Intel macOS

A stock-API PyTorch 2.8.0 wheel (upstream commit ba56102) for this Intel Mac and its RTX 3060 (GA106, sm_86). In a fresh virtual environment, `import torch` reports `torch.cuda.is_available() == True` and runs CUDA tensors, autograd, optimizers, cuBLAS/cuBLASLt, FFT and fused attention on the GPU. There is no `torch_macuda` import and no patching at runtime. [Results](../../results/full28-cuda.txt).

```python
import torch
torch.cuda.is_available()                       # True
x = torch.randn(1024, 1024, device="cuda")
y = x @ x                                       # matches CPU float64 within 2.2e-4
```

Install `build/cache/torch28-full/dist-cuda-bundled/torch-*.whl` into a Python 3.12 environment. The wheel of the same name in `dist-cuda` lacks the bundled CUDA libraries, and the CPU wheel in `dist-cpu` also shares the filename. Runs need the TinyGPU firmware service at `/tmp/tinygpu-fw.sock` (intel-mac-cuda's firmware server). Without it, `import torch` still works and `is_available()` is False.

## Build

From `native/`, outside any process sandbox: the compiler VM needs Virtualization.framework, and the build writes to `build/cache` (a link to a volume with space is fine).

```sh
source/full28/build_cpu.sh            # optional: CPU-only wheel (1 h)
source/full28/build_toolkit.sh        # Clang 21, CUDA 12.8 headers, TinyGPU runtime + libraries (3 min)
source/full28/build_cuda.sh --cmake   # fresh configure (applies patches/pytorch)
source/full28/build_cuda.sh --ninja -k 0 -j4 all   # compile (about 2 h)
source/full28/build_cuda.sh           # setup.py bdist_wheel
source/full28/package_wheel.sh build/cache/torch28-full/dist-cuda/torch-*.whl build/cache/torch28-full/dist-cuda-bundled
python -I source/full28/verify_cuda.py   # in a fresh venv with the bundled wheel
```

This sequence was run from a pristine source tree and an empty toolkit directory. After the CUTLASS version-macro fix to clang-cuda, all CUDA objects were recompiled and the CUDA libraries rebuilt with the same scripts (results file). Use `--ninja` and `--reconfigure` rather than plain `ninja` or `cmake`. Any CMake re-run regenerates the ATen headers, and a re-run with a different environment or a symlinked build path changes compile flags. Either way, most of the tree rebuilds. After changing only the CUDA libraries (`build_toolkit.sh`), `refresh_wheel.sh` re-bundles and reinstalls without touching PyTorch.

CUDA extensions (`torch.utils.cpp_extension`, `load_inline`) build with `CUDA_HOME=native/build/cache/toolchain/cudapath`, `ninja` and `setuptools` installed, the toolchain and the compiler VM. See [test_extension.py](test_extension.py).

## How it works

| Piece | What it does |
|---|---|
| [clang-cuda](bin/clang-cuda) | `CMAKE_CUDA_COMPILER`. Clang 21 (conda-forge osx-64) compiles host Mach-O and NVPTX device code from each `.cu`, so template and lambda kernel names agree. It translates nvcc-only flags and pins SDK libc++ with Clang's `cuda_wrappers`, `-fclang-abi-compat=17` (AppleClang template mangling), `-target-sdk-version=12.8` (modern launch ABI) and nvcc's `__CUDACC_VER_*` macros. CUTLASS gates its sm80 tensor-core MMA on those macros, and without them builds a stub that hangs. |
| [ptxas](bin/ptxas), [fatbinary](bin/fatbinary) | Clang's CUDA tools. NVIDIA `ptxas` assembles PTX to sm_86 cubins in the Linux VM ([ptxas.py](../../cuda/ptxas.py)): two guest slots, RAM sized to the input. |
| [nvcc](bin/nvcc) | Answers `--version` for CMake and `cpp_extension`, and compiles by translating nvcc options for clang-cuda. |
| libcudart | intel-mac-cuda 8e730e5 `libtinycudart` with [patches](patches/shim): lazy module upload (no GPU contact at import), GPU event timestamps ([timing.cu](timing.cu)), no cuBLASLt stubs, and a fallback that recovers fatbin pointers dyld left unrebased. [cudart_extra.c](cudart_extra.c) adds the entry points c10/ATen need. |
| libcublas, libcublasLt | `libtinycublas` FP32/FP16/BF16 GEMM, with TF32 only when PyTorch allows it. [blas_kernels.cu](blas_kernels.cu): float64 and complex GEMM, batched GEMM, GEMV, dot, DotEx. [cublaslt.cu](cublaslt.cu): the cuBLASLt API PyTorch uses (descriptors, heuristic, matmul with BIAS / RELU / GELU epilogues). A cuBLASLt handle is a cuBLAS handle, as PyTorch assumes. |
| libcufft | [cufft.cu](cufft.cu): C2C, R2C and C2R in FP32/FP64, any rank, any size, advanced layouts. Power-of-two lengths use radix-2; other lengths use a direct O(n²) DFT. |
| [Stand-ins](gen_stubs.py) | cuRAND host API, cuSPARSE, cuSOLVER, NVRTC and the driver API, generated from the CUDA 12.8 headers. Calls return the library's "not supported" status. A few driver queries PyTorch makes at startup return real answers. |
| [PyTorch patches](patches/pytorch) | Clang as CUDA compiler. Jiterator off (no NVRTC). Hopper-only CUTLASS kernels guarded out. CUTLASS `size_t` fix. i1/i1e Half fallback in opmath. NVTX include kept on re-configure. macOS names for lazily loaded driver/NVRTC libraries. Memory-efficient attention fixes for Clang (`typename`/`template`, `<tuple>`). |
| Link | `-Wl,-ld_classic`: Xcode 26's linker segfaults on libtorch_cuda. It is deprecated, so a future Xcode may break this link. The fatbin wrappers are moved into `__DATA` (`-rename_section`), because the 481 MB `__NV_CUDA` segment exceeds the 65,535-page chained-fixup limit. |

## Scope and limits

Verified against the CPU on the RTX 3060 in a fresh venv:
- 32 checks in `verify_cuda.py`, 20 in `test_cublaslt.py` (default and Lt-preferred), 40 in `test_fft.py`, and `test_extension.py`.
- Elementwise, reductions, CUB sort and scan, indexing, conv2d.
- FP32/FP16/BF16/FP64/complex GEMM, GEMV and dot, strided too.
- `nn.Linear` forward and backward through cuBLASLt, plus ReLU/GELU epilogues.
- FFT, memory-efficient SDPA forward and backward (FP16/BF16/FP32), event timing.
- AdamW training and CUDA extensions.

Costs:
- FP64 runs at 1/64 of the FP32 rate on GA106.
- Non-power-of-two FFT lengths are O(n²).
- Host callbacks run synchronously.
- One GPU, one stream priority.

These fail with an explicit error:
- **Not possible on this GPU:** FP8 `_scaled_mm` and the Hopper grouped/rowwise GEMMs need sm_90 hardware.
- **cuDNN** · The preserved wheel uses ATen CUDA kernels for conv2d. A [separate experimental build](dnn/README.md) registers TinyDNN 0.6.0 and implements selected cuDNN operations locally. See the [native cuDNN investigation](CUDNN.md) and [dispatch probe](probe_cudnn.py).
- **Not implemented here:** flash attention (its sources need Clang fixes beyond what was attempted; SDPA uses the memory-efficient kernel instead), cuSPARSE, cuSOLVER, batched LU/QR/least squares and TRSM, cuRAND's host API, NVRTC/jiterator, half-precision FFT, IPC, memory pools, `cudaMallocAsync`, hand-built CUDA graphs, cross-thread graph capture, frees during graph execution and unsupported kernel attributes in captured graphs. The runtime records graphs only by stream capture. It has no `cudaGraphCreate`, `cudaGraphAdd*Node`, `cudaGraphAddDependencies`, child graph nodes or `cudaStreamBeginCaptureToGraph`. These are P2.7 work, and cuDNN's `cudnnBackendPopulateCudaGraph` and `UpdateCudaGraph` wait on them.
