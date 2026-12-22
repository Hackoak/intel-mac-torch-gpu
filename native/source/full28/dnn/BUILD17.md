# P2.6 build 17 implementation notes

The [standing checklist](P2.6.md) defines the work. These notes describe what changed from [build 16](BUILD16.md). Everything is local to the isolated wheel and its source snapshot. The Jupyter interpreter and installed firmware service are separate.

## 26-B · The 119 missing cuDNN functions

Build 16 exported 101 of the 220 functions declared in the pinned cuDNN 9.10.2 headers. Build 17 exports all 220. Symbol coverage is counted separately from behaviour. Each of the 119 added functions has one status from a direct test against an independent PyTorch CPU computation:

| Status | Meaning | Added in compat.inc (80) | Added in missing.inc (39) | Total |
|---|---|---:|---:|---:|
| Verified | Numerical results match the CPU reference | 56 | 29 | 85 |
| Bounded | Verified inside a documented subset; other inputs are rejected | 24 | 8 | 32 |
| Unsupported | Validates arguments, then returns `CUDNN_STATUS_NOT_SUPPORTED` | 0 | 2 | 2 |

The per-function status and evidence are in the [behaviour report](../../../results/tinycudnn28-clean-api.json). [verify_compat.py](verify_compat.py) and [verify_missing.py](verify_missing.py) produce it and now run in [test.sh](test.sh).

### Sources

- [compat.inc](compat.inc) contains tensor arithmetic, reductions, activations, softmax, LRN, pooling backward, im2col, padding transforms, the Normalization API, descriptor getters and algorithm search. [compat_gen.py](compat_gen.py) generates it from [compat_sigs.json](compat_sigs.json). The generator was previously only in the build cache. It now lives here and reproduces the file byte for byte.
- [missing.inc](missing.inc) contains the callback, runtime-error query, device-version, LSTM clipping, dynamic persistent RNN, filter reorder, folded data-gradient descriptors and backend descriptor functions.
- [attention_mha.inc](attention_mha.inc) and [mha.cuh](mha.cuh) contain multi-head attention and sequence data descriptors.
- [fused_ops.inc](fused_ops.inc) and [fused.cuh](fused.cuh) contain the legacy fused operations API.

### Documented bounds

| Functions | Bound |
|---|---|
| `cudnnMultiHeadAttnForward`, `BackwardData`, `BackwardWeights`, `SetAttnDescriptor` | FP32 data and compute in this wheel. [Build 18](BUILD18.md) adds FP16 data. All four projections enabled with qProjSize equal to kProjSize. No attention or output dropout. Verified over three memory layouts, beams with both query maps, projection biases, attention windows, ragged lengths, residuals, SET and ADD weight gradients, and single-step inference. |
| `cudnnMakeFusedOpsPlan`, `cudnnFusedOpsExecute` | NCHW FP32, ReLU or identity activation. Supports scale-bias-activation convolution with output statistics, scale-bias-activation weight gradient, and both BN finalize modes. Conv-scale-bias-add-activation, bitmask generation and dactivation-fork-dbatchnorm report NOT_SUPPORTED at plan time. |
| `cudnnGetFoldedConvBackwardDataDescriptors` | Unit stride only, where the folded descriptors equal the inputs and every transform is the identity. Strided folding requires channel-folding transforms TinyDNN does not implement. |
| `cudnnReorderFilterAndBias` | Identity copy. TinyDNN kernels read the logical filter layout and have no INT8x32 interleaved layout. |
| `cudnnDivisiveNormalizationForward`, `Backward` | Odd n. Spatial n×n window, scaled by alpha/n², which extends cross-channel LRN's alpha/n to the window. NVIDIA's documentation defines the function as spatial. The proprietary library is unavailable on this platform, so the constant cannot be compared with it. |
| `cudnnOpTensor`, `ReduceTensor`, `LRNCrossChannel*`, `Normalization*`, `Im2Col`, transform and descriptor setters | Listed per function in the behaviour report. Examples include no `NOT` or `MUL_NO_ZEROS`, no reduction indices, odd LRN windows, per-channel normalization with group count 1, cross-correlation im2col and packed NCHW strides. |

### Runtime-blocked functions

`cudnnBackendPopulateCudaGraph` and `cudnnBackendUpdateCudaGraph` validate a finalized execution plan and variant pack, then return NOT_SUPPORTED. Adding nodes to a caller's graph needs `cudaGraphCreate`, `cudaGraphAdd*Node` or `cudaStreamBeginCaptureToGraph`. The tinycudart runtime has none of these. NVIDIA's cuDNN returns the same status for engines without native CUDA graph support. The missing runtime work is tracked in P2.7. Stream capture of `cudnnBackendExecute` remains the supported route ([26-K](P2.6.md)).

### Corrections found while testing

- **Divisive normalization was cross-channel.** The kernel normalized over neighbouring channels, which is cross-channel LRN. It now uses the documented spatial window.
- **Pooling ignored average modes.** The FP32 pooling path computed maximum pooling regardless of mode, and the descriptor setter rejected both average modes, so nothing returned wrong results. Both average modes now run on the FP32 path. INT8 pooling remains maximum only.
- **RNN algorithm was hard-coded.** `cudnnGetRNNDescriptor_v8` always reported the standard algorithm. It now returns the stored algorithm. The persistent algorithms share the reference kernel. `CUDNN_RNN_ALGO_PERSIST_DYNAMIC` requires `cudnnBuildRNNDynamic` with the exact batch.
- **LSTM cell clipping.** Clipping now clamps the cell state in the forward kernel and passes no gradient through clamped cells.
- **Error callback.** `cudnnSetCallback` routes every recorded error to the callback at error severity, with status, time and device.

## Verification on 23 December 2026

Build 17's wheel digest starts with `5314dda073c5` and its TinyDNN library with `c80d35687326`. Before packaging, the candidate library passed both new verifiers and ten existing direct-API verifiers. The installed wheel then passed the full [clean pipeline](clean_verify.sh):

| Check | Build 17 |
|---|---:|
| Declared functions exported | 220 / 220 |
| Required PyTorch imports resolved | 77 / 77 |
| Added functions verified, bounded, unsupported | 85, 32, 2 |
| Upstream core tests passed, skipped, failures | 98, 7, 0 |
| Upstream extended tests passed, skipped, failures | 3, 8, 0 |
| Unexpected success (known layout XPASS) | 1 |
| CIFAR-10 accuracy, TinyDNN on and off | 93.46%, 93.46% |
| Prediction agreement | 10,000 / 10,000 |

Upstream counts are unchanged from build 16. Build 16's wheel and library remain in `dist` and `build16-evidence` with their recorded digests.
