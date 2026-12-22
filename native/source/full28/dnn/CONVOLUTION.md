# P2.6 convolution and spatial normalization

Build 15 uses the [isolated PyTorch 2.8 build](CLEAN.md) and the existing TinyDNN version identifier. Build 14 introduced direct convolution and fused normalization. Build 15 corrected a fused ReLU layout regression found in the first upstream run. These are the build 15 results. [Build 16](BUILD16.md) adds transform candidates and FX fusion.

## Convolution workspace

The [direct CUDA kernel](direct.cuh) assigns one output element to a thread and accumulates in FP32. Forward, input gradient and filter gradient each use a fixed loop order with no temporary matrices or atomic additions. This saves the im2col workspace at the cost of additional arithmetic, particularly for large filters and large filter-gradient reductions.

| Operation | Packed algorithm | Direct algorithm | Direct scratch |
|---|---|---|---:|
| Forward | IMPLICIT_GEMM (0) | DIRECT (3) | 0 bytes |
| Input gradient | ALGO_0 | ALGO_1 | 0 bytes |
| Filter gradient | ALGO_0 | ALGO_1 | 0 bytes |

The v7 queries list the packed implementation first and the direct implementation second when two slots are requested. The Ex benchmark skips candidates that exceed the caller’s workspace. It measures up to the requested count and orders measured results by elapsed time. Passing too little memory to an explicit packed launch remains an error.

The [ATen bridge](bridge.h) tries the packed workspace first. If allocating it raises a PyTorch out-of-memory exception, the bridge selects direct convolution. Allocation failures for inputs, outputs and model state still propagate. The allocator test uses a process-local limit to force both forward and backward allocations to fail, compares results to CPU PyTorch and checks a subsequent 82 MiB allocation after lifting the limit.

To exercise the direct path without inducing allocation failure, run the following from the project root.

```bash
d="$PWD/native/build/cache/torch28-full/dnn/clean"
TINYDNN_DIRECT_CONV=1 "$d/venv/bin/python" -I native/source/full28/dnn/verify_layout.py
"$d/venv/bin/python" -I native/source/full28/dnn/verify_workspace.py
```

The override affects the TinyDNN ATen convolution bridge in that process. It does not alter the default interpreter or the installed GPU service.

## Layout behavior

Regular 2D convolution and its transposed counterpart use the filter’s suggested memory format. Fused convolution with ReLU or residual addition and ReLU also considers the input layout when singleton filter dimensions make the stride choice ambiguous. Direct C tensors remain contiguous NCHW. ATen handles the conversions.

The pinned PyTorch suite marks `test_conv_cudnn_memory_layout_dominance` with `@unittest.expectedFailure`. Its four assertions now pass. The raw runner reports an unexpected success and prints `FAILED`. [The clean verifier](verify_upstream.py) requires exactly this unexpected success, zero failures, zero errors and zero expected failures. The separate JSON field preserves the distinction. The upstream tests and decorators are unmodified.

## Fused spatial normalization

The [training and backward Ex entry points](bn_extra.inc) support spatial batch normalization with ReLU or identity, with optional residual addition before activation. Normalization, residual addition and activation share one forward CUDA kernel. Backward applies the activation mask in both the statistics reduction and the gradient calculation. It returns input, scale, bias and optional residual gradients.

The caller supplies one byte of reserve space per element for fused operations and must keep it alive through backward. The workspace query returns zero. Inputs and residuals support FP32, FP16 and BF16. Affine parameters and statistics use FP32. The [direct tests](verify_fusion.py) compare all 12 combinations with CPU autograd, verify updated running statistics and check short reserve errors. This covers direct C API calls. See the [build 16 pass](BUILD16.md) for automatic matching of supported Python sequences.

## Independent coverage

[Complex64 tests](verify_complex.py) compare grouped and regular convolution to CPU complex128, including channels-last gradients. PyTorch decomposes the operation into real convolutions. [CTC comparisons](verify_ctc_lengths.py) use 64 examples, 101 labels, 50 or 150 input steps and four target-length patterns. These compare losses and analytical gradients with a double-precision reference. They do not replace the skipped upstream finite-difference test or establish that every CTC case uses TinyDNN.
