# P2.6 · Experimental cuDNN compatibility on Intel macOS

See the [isolated clean source build](CLEAN.md) for the latest verified wheel. The verified incremental build 7 is described below.

This separate PyTorch 2.8 build routes eligible CUDA convolutions and spatial batch normalization to a local Mach-O library, `libtinycudnn.dylib`. The [original wheel](../CUDNN.md) and Jupyter environment remain unchanged. [Test results](../../../results/tinycudnn28.json) include the experimental wheel hash.

## Run on this Mac

From the project root with the build volume mounted, use the isolated interpreter. The wheel has the same PyTorch version as the preserved build and a separate wheel build tag, `7tinydnn`.

```sh
work=native/build/cache/torch28-full/dnn
"$work/venv/bin/python" -I - <<'PY'
import torch
print(torch.backends.cudnn.is_available(), torch.backends.cudnn.version())
print(torch._C._cudnn.implementation, torch._C._cudnn.header_version)
model = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3), torch.nn.BatchNorm2d(16)).cuda()
x = torch.randn(4, 3, 32, 32, device="cuda", requires_grad=True)
with torch.autograd.profiler.profile(use_kineto=False) as trace:
    model(x).square().mean().backward()
    torch.cuda.synchronize()
ops = {event.name for event in trace.function_events}
assert {"aten::cudnn_convolution", "aten::cudnn_batch_norm"} <= ops
print(sorted(name for name in ops if "cudnn" in name))
PY
```

Use `with torch.backends.cudnn.flags(enabled=False):` around the forward and backward passes to compare with regular ATen dispatch. For normal Jupyter use, leave the selected kernel unchanged.

## Scope

- The library exports 94 C entry points. It uses the cuDNN 9.10.2 declarations, project CUDA kernels, TinyGPU cuBLAS and the current PyTorch CUDA stream. The C interface accepts contiguous NCHW tensors. The PyTorch bridge makes contiguous copies as needed.
- Convolution uses packed im2col, grouped matrix products and col2im. It supports forward, input and filter gradients, and a separate bias reduction. Only algorithm zero is implemented. Workspace grows with batch, output area and filter volume. No automatic retry on allocation failure is provided here.
- Automatic routing covers a bounded set of 4D FP32, FP16 and BF16 convolutions. There are separate selectors for 2D transposed convolution and 3D convolution using depth windows. Depthwise Conv2d, dilated and deterministic convolution requests stay on the existing PyTorch path. Direct operator calls bypass the automatic selector.
- Spatial batch normalization supports training, inference and gradients with FP32 affine parameters and running statistics. The selector requires contiguous bias and running statistics and epsilon of at least 1e-5.
- Eligible RNN, GRU and LSTM calls compose single-layer cells across layers and directions. Half and BF16 inputs use FP32 internally. Packed sequences and projections use fallback paths. Separate tests check spatial transforms and CTC dispatch.
- Contiguous FP32 dropout uses the local implementation for at least 256 elements outside stream capture, with a seed and offset from the CUDA generator. The existing CUDA kernel handles smaller tensors to avoid descriptor setup. The test checks RNG replay and gradient scaling.
- In this wheel, `torch.backends.cudnn.is_available()` returns true and `version()` returns 600 for TinyDNN 0.6.0. The binding exposes the separate header version 91002. Applications checking for a vendor runtime version may decline this backend. The [original wheel](../CUDNN.md) still reports unavailable.

## RTX 3060 results · 21 December 2026

The profiler showed the local convolution route in 21 of 48 comparisons. The other 27 exercised disabled routing or depthwise fallback. Another 24 calls tested the direct forward operator. Across the 21 automatically routed cases, maximum relative L2 errors against CPU for outputs and first gradients were 8.11e-7 in FP32, 2.99e-4 in FP16 and 2.40e-3 in BF16. Six batch-normalization comparisons covered training and evaluation. Separate checks exercised a nondefault stream and the C interface.

On the P2.4 checkpoint, both paths scored 93.46% and agreed on all 10,000 top predictions. Maximum absolute logit difference was 4.06e-6 or less. Both completed ten optimizer updates with finite gradients.

## Rebuild and verify

This incremental build requires the preserved bundled wheel, matching PyTorch commit ba56102 and Ninja build objects from [the local CUDA build](../README.md), its Python 3.12 environments, the Clang CUDA toolchain, uv and the mounted build volume. The CIFAR test requires the P2.4 dataset and `cifar90-jkIgsEgU/best.pt` in the original training setup.

```sh
native/source/full28/dnn/rebuild.sh
```

The script checks the original wheel digest, fetches checksum-pinned byte ranges for the NVIDIA headers, builds the library, and applies source edits to scratch copies of selected PyTorch sources. It compiles the CUDA dropout kernel, native dispatch, CUDA hooks and Python bindings and relinks CPU, CUDA and Python libraries in a separate staging tree, packs and installs the wheel under `torch28-full/dnn`, and runs the tests. Reuse the staging directory only with the same base wheel and build objects. The incremental build reuses objects from the original CMake configuration with USE_CUDNN off. No vendor binaries are installed. The final step checks the wheel and library digests across reports before refreshing the four JSON files in native/results.

To rerun checks without rebuilding, use Bash from the repository root.

```bash
set -o pipefail
work=native/build/cache/torch28-full/dnn
native/source/full28/dnn/test.sh 2>&1 | tee "$work/suite.log" &&
  "$work/venv/bin/python" -I native/source/full28/dnn/report.py &&
  native/source/full28/dnn/upstream.sh
```

The report checks dispatch, relative errors against CPU, direct C API behavior, disabled routing, nondefault streams and the original 113 CUDA checks. The CIFAR comparison starts both runs from the same checkpoint and requires identical predicted classes across 10,000 test images. Each path then runs ten BF16 AdamW steps on the same 1,280 examples. This is a training smoke test. Timings include warmup effects and should not be used to estimate speedup.


## Direct C interface in build 6

The following tests call the additional compiled entry points directly through ctypes. They use the current CUDA stream. CPU PyTorch is the numerical reference.

| Group | Verified behavior | Limits |
|---|---|---|
| Descriptors and algorithm queries | Tensor and filter dimensions, workspace queries, forward and two backward searches with measured elapsed time | Contiguous 3D or 4D tensors, 4D filters, 2D convolution. One algorithm. Search synchronizes the stream. |
| Bias and activation | Residual addition and ReLU, including output aliasing the residual | Separate CUDA postprocessing pass. No claim of kernel fusion. |
| Extended normalization | Forward training, running statistics, saved statistics, backward gradients | Spatial BN only. Fused BN operations are unsupported. |
| Spatial transforms | Affine grid, bilinear sampling and derivatives with respect to input, grid and transformation | FP32, zero padding and aligned corners. Input gradient accumulation uses atomic additions. |
| CTC | Host and GPU metadata, variable lengths, repeated targets, empty target, costs and gradients | Contiguous FP32 time-major, softmax normalization, blank zero. Metadata validation synchronizes and copies to the host. |
| Dropout | Forward mask, backward scaling, zero probability, exact next-mask replay from saved state | FP32. The local seed and counter format is specific to this implementation. Allocate a separate state per concurrent stream. |
| Recurrent cells | ReLU RNN, tanh RNN, LSTM and GRU. Inference and training outputs, initial state and input gradients, weight gradient replacement and accumulation | FP32, one layer, one direction, two biases, full equal lengths, sequence-major unpacked, no projection or interlayer dropout. Run backward data before backward weights on the same training reserve. The reference implementation prioritizes correctness over speed. |
| Backend execution | Explicit graph, engine zero, execution plan, workspace query, reordered input IDs, grouped convolution, scaling and replay | Static graphs of up to 32 operations. Convolution forward, identity, ReLU, addition and multiplication. Heuristic modes expose one engine. No general attention plans. |
| Diagnostics | Invalid parameters, unsupported shapes and operations, short buffers and bounded last-error retrieval | The library identifies itself as TinyDNN 0.6.0, built with CUDA 12.8. This is the project’s independent implementation version, well below the global vendor ABI requirement. |

## Remaining P2.6 work

The [API inventory](../../../results/tinycudnn28-coverage.json) matches declarations against literal references in two PyTorch source directories. The original 72 names are present. This test checks symbol names only. Coverage of argument combinations, semantics and dependencies pulled in by other headers needs separate testing.

[Upstream object inspection](../../../results/tinycudnn28-upstream.json) uses the checkout's Ninja compile commands with a scratch CUDAConfig.h enabling the cuDNN branches. It compiles unmodified source files into an isolated directory and compares their undefined cuDNN imports against the library. These objects are diagnostic only. They do not replace installed PyTorch objects. The probe includes the Python version bindings and CUDA runtime hooks. These query the local implementation version, which intentionally differs from the 9.10.2 headers.

Run these probes with the original checkout and build volume mounted.

```sh
work=native/build/cache/torch28-full
"$work/dnn/venv/bin/python" -I native/source/full28/dnn/audit.py
"$work/venv/bin/python" -I native/source/full28/dnn/probe_upstream.py
"$work/dnn/venv/bin/python" -I native/source/full28/dnn/verify_imports.py
```

The second command writes `dnn/upstream/probe.json` on the build volume. The third resolves all 81 unique imported names against the installed library and records its digest in `dnn/tinycudnn28-upstream.json`. The probe’s optional `--inspect-only` flag reuses existing objects when only the library exports changed. Recompile if sources, compiler settings or headers changed.

All 14 probed objects resolve their cuDNN imports. The [C++ frontend check](frontend.cpp) uses the pinned checkout’s FindCUDNN.cmake with explicit header and installed library paths. CMake derives 9.10.2 from the API headers. Runtime identity is checked separately. Run `native/source/full28/dnn/frontend.sh` to build this test alone. It constructs a convolution operation graph, requests a heuristic engine configuration, queries the selected engine and workspace, and launches the execution plan with a variant pack on a nondefault CUDA stream. The test compares the result to CPU PyTorch.

The [operator test report](../../../results/tinycudnn28-tests.json) lists the selected tests from PyTorch's test_nn, test_convolution and test_dropout modules. The selection includes fallback paths. Of 106 selected tests, 98 passed and seven were skipped by their own decorators. These cover one multi-GPU check, one flaky CTC case and five layout tests. PyTorch marks the remaining test, `test_conv_cudnn_memory_layout_dominance`, as an expected failure. It asks the filter layout to determine the output layout for mismatched input and filter formats. Run `native/source/full28/dnn/upstream.sh --list` to review discovery.

Build 7 uses a static graph engine. It cannot execute arbitrary frontend graphs, dynamic shapes or fused attention. Direct C entry points have the layout, type and training limits above. The incremental wheel has a narrower scope than a clean upstream build with USE_CUDNN enabled throughout. P2.7 stays on hold.
