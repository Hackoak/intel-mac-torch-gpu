# P2.6 · Native cuDNN compatibility on Intel macOS

**Implementation update** · The [isolated clean source build](dnn/CLEAN.md) uses `USE_CUDNN=ON` with TinyDNN 0.6.0, a local CUDA implementation of selected operations. Version 600 identifies this runtime. The [incremental build](dnn/README.md) remains separate. The measurements below describe the preserved original wheel.

**Original decision on 21 December 2026** — Keep the verified wheel at `USE_CUDNN=0`. Native PyTorch CUDA convolution and training work on this machine. NVIDIA does not supply the required cuDNN backend for this host. The investigation is complete. cuDNN acceleration remains unavailable.

## What is missing

The RTX 3060 reports GA106, compute capability 8.6. Ampere and CUDA 12.8 appear in the [NVIDIA cuDNN support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html). NVIDIA's [backend installation guide](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/index.html) lists Linux and Windows. As a concrete packaging check, the [cuDNN 9.10.2 distribution manifest](https://developer.download.nvidia.com/compute/cudnn/redist/redistrib_9.10.2.json) contains CUDA 12 packages for Linux and Windows and no Darwin package. A Linux ELF shared object or a Windows DLL cannot be linked directly as a macOS Mach-O library. NVIDIA's [CUDA 10.2 release notes](https://docs.nvidia.com/cuda/archive/10.2/cuda-toolkit-release-notes/index.html) mark the end of official macOS CUDA support. The project's custom CUDA runtime does not supply cuDNN.

The [NVIDIA frontend](https://github.com/NVIDIA/cudnn-frontend) header is already present in the local PyTorch checkout. Its presence does not provide the backend. The checkout's frontend shim calls backend functions such as `cudnnCreate` and `cudnnGetVersion`. PyTorch's [handle implementation](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/cudnn/Handle.cpp) also binds the current CUDA stream with `cudnnSetStream`.

## Local evidence

The [read-only probe](probe_cudnn.py) ran on macOS 26.7.3 x86_64 with PyTorch 2.8.0a0+gitba56102 and the TinyGPU CUDA 12.8 interface. See [raw results](../../results/cudnn28.json).

| Check | Finding |
|---|---|
| [Build script](build_cuda.sh) and CMake cache | `USE_CUDNN=0` and `USE_CUDNN:BOOL=OFF` |
| Installed header | `AT_CUDNN_ENABLED() 0` |
| PyTorch CMake discovery in two temporary build directories | Both shared and static searches failed to locate `cudnn.h` and a backend library |
| Mach-O dependencies | No cuDNN dependency among 18 bundled dynamic libraries inspected with `otool -L` |
| Python runtime | `torch.cuda.is_available()` true, `torch.backends.cudnn.is_available()` false, `version()` returned `None` |
| Direct cuDNN convolution | Expected failure with `ATen not compiled with cuDNN support` |

The default `torch.backends.cudnn.enabled` value is true. This is a dispatch preference. [PyTorch's convolution selector](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/Convolution.cpp#L423) checks compiled support before using that preference. The explicit cuDNN operator hits a [placeholder](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cudnn/ConvPlaceholders.cpp). Installing a Python frontend or toggling the preference cannot add compiled support to the existing wheel.

## GPU correctness checks

Six convolution shapes at batch two covered four [CIFAR-10](../../../training/native28/cifar90.py) layer geometries, one strided convolution and one depthwise convolution. Each ran in three dtypes with the preference off and on. All 36 forward and backward runs kept results and gradients on CUDA. Each flag pair matched bit for bit. CPU FP32 references used inputs rounded to the tested dtype. Values below are the largest relative L2 errors across shapes.

| Dtype | Output | Input gradient | Weight gradient | Bias gradient |
|---|---:|---:|---:|---:|
| FP32 | 7.11e-7 | 3.24e-7 | 5.94e-7 | 1.91e-7 |
| FP16 | 2.10e-4 | 2.95e-4 | 2.56e-4 | 2.41e-4 |
| BF16 | 1.67e-3 | 2.39e-3 | 2.21e-3 | 1.93e-3 |

The selector reported `Slow2d` for 30 cases and `CudaDepthwise2d` for six. The profiler confirmed ATen operators in both paths. Despite the name, the [Slow2d CUDA implementation](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cuda/ConvolutionMM2d.cu) uses GPU kernels and matrix multiplication. This is a correctness and dispatch test. No cuDNN speedup can be measured on this stack.

## Conditions for revisiting native support

1. Obtain or implement a compatible x86_64 macOS backend with matching headers. PyTorch 2.8's [dependency check](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/cmake/Dependencies.cmake#L960) requires at least 8.5. The earlier 8.1 check alone is insufficient.
2. Validate handles, streams, descriptors, execution plans, workspace allocation, convolution and gradients on TinyGPU. A compatibility library would also need to handle the other API families the build links, including normalization and recurrent operations. A version stub is unsafe because it can route previously working calls to missing implementations.
3. Use a separate build tree with `USE_CUDNN=1` and explicit include and library paths. Verify the generated macro, linked dependencies and direct operator, then profile real cuDNN dispatch and rerun the existing acceptance tests. Keep the verified wheel until those checks pass.

For applications requiring NVIDIA's supported cuDNN binaries today, use a supported Linux or Windows installation with a compatible NVIDIA driver. No system, driver, wheel or firmware changes were made during this investigation.

## Repeat locally

Run from the project root with the build volume mounted. The diagnostic uses the existing source tree, its CMake environment and the native Jupyter interpreter. The internal ATen selector is specific to this PyTorch build.

```sh
work=native/build/cache/torch28-full
TMPDIR="$work/tmp" "$work/venv-jupyter/bin/python" -I native/source/full28/probe_cudnn.py
```

The JSON shape order is input channels, output channels, spatial side, kernel size, stride and groups. Error values follow the table column order.
