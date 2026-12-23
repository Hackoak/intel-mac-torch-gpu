# P2.6 build 18 implementation notes

The [standing checklist](P2.6.md) defines the work. Build 18 changes only multi-head attention relative to [build 17](BUILD17.md), and it records three decisions.

## 26-I · FP16 multi-head attention

`cudnnSetAttnDescriptor` now accepts the data and compute-precision pairs that cuDNN defines:

| Data type | Compute precision | Build 18 |
|---|---|---|
| FP32 | FP32 | Supported |
| FP16 | FP16 or FP32 | Supported. Both accumulate in FP32. |
| FP32 | FP16 | NOT_SUPPORTED |
| FP64 | FP64 | NOT_SUPPORTED |

- **Kernels:** the kernels in [mha.cuh](mha.cuh) that read or write caller tensors and weights are templated on the element type. Internal buffers, reserve space and workspace stay FP32, so their sizes are unchanged.
- **Weights:** weight buffers use the data type. `cudnnGetMultiHeadAttnWeights` reports FP16 descriptors and FP16 offsets.
- **Weight gradients in ADD mode:** these read the FP16 value, add in FP32 and round once.
- **Sequence data descriptors:** these must match the attention descriptor's data type, or the call returns BAD_PARAM. FP16 padding values now round-trip as binary16. Before this change they were stored as zero.

[verify_missing.py](verify_missing.py) now runs its three attention cases in FP32 and again in FP16. Two of the FP16 runs use FP16 compute precision and one uses FP32. Each run covers the forward pass, data and weight gradients (SET and ADD), single-step inference, beams, both query maps, windows, ragged lengths and residuals. The CPU reference uses FP16-rounded inputs and weights, so the 4×10⁻³ tolerance only has to cover output rounding. The attention functions remain bounded: dropout and disabled projections are still rejected.

## Decisions recorded on 23 December 2026

- **Runtime work moved to P2.7:** hand-built CUDA graphs (`cudaGraphCreate`, `cudaGraphAdd*Node`, dependencies, child graphs and `cudaStreamBeginCaptureToGraph`) are now P2.7 runtime work. `cudnnBackendPopulateCudaGraph` and `UpdateCudaGraph` stay unsupported until that work lands (26-B, 26-K).
- **Recorded as limits:**
  - Divisive normalization's alpha/n² constant, which can't be compared with NVIDIA's library on this platform, and its odd-window restriction (26-F).
  - Folded data-gradient descriptors support unit stride only (26-F).
  - Three of the seven FusedOps types are rejected (26-G).
  - Attention dropout (26-I).

## Verification on 23 December 2026

Build 18's wheel digest starts with `2d0fc69bb508` and its TinyDNN library with `d5c88c6af043`. The installed wheel passed the full [clean pipeline](clean_verify.sh). The [behaviour report](../../../results/tinycudnn28-clean-api.json) was regenerated from the installed library.

| Check | Build 18 |
|---|---:|
| Declared functions exported | 220 / 220 |
| Required PyTorch imports resolved | 77 / 77 |
| Added functions verified, bounded, unsupported | 85, 32, 2 |
| Upstream core tests passed, skipped, failures | 98, 7, 0 |
| Upstream extended tests passed, skipped, failures | 3, 8, 0 |
| Unexpected success (known layout XPASS) | 1 |
| CIFAR-10 accuracy, TinyDNN on and off | 93.46%, 93.46% |
| Prediction agreement | 10,000 / 10,000 |

All counts match build 17. None of the changed functions is among PyTorch's 77 imports. Build 17's wheel remains in `dist` with digest `5314dda073c5`, and it contains library `c80d35687326`.

## 26-L · Upstream skip gates

Each skip comes from an unmodified upstream decorator. The gates were read from the pinned PyTorch sources in the clean snapshot.

| Tests | Count | Gate | Why it holds here |
|---|---:|---|---|
| `test_cudnn_attention_*` (7) and `test_scaled_dot_product_attention_cudnn_nested` | 8 | `PLATFORM_SUPPORTS_CUDNN_ATTENTION`: not ROCm, SM 8.0 or later, and `TEST_CUDNN_VERSION >= 90000` (`common_cuda.py`). The nested test also needs `TORCH_CUDNN_SDPA_NESTED_TENSOR_ENABLED`. | TinyDNN reports version 600 by design (26-B) and does not implement PyTorch's cuDNN SDPA graphs. |
| `test_grouped_conv_cudnn_nhwc_support`, `test_conv_cudnn_mismatch_memory_format`, `test_conv_cudnn_nhwc` (complex64, float16, float32) | 5 | `skipCUDAIfNotMiopenSuggestNHWC`: requires `PYTORCH_MIOPEN_SUGGEST_NHWC`, a ROCm MIOpen setting. | They are AMD-only and are skipped on NVIDIA systems too. TinyDNN's mixed-layout coverage is 26-E. |
| `test_cudnn_rnn_dropout_states_device` | 1 | `TEST_CUDNN and TEST_MULTIGPU` | The machine has one GPU. |
| `test_ctc_loss_cuda` | 1 | `skipCUDAIf(True, …)`: skipped unconditionally upstream as flaky (issue 34870). | CTC dispatch is checked separately by [verify_ctc_lengths.py](verify_ctc_lengths.py). |

The maintainer accepted these as recorded limits on 23 December 2026. Do not patch the guards.
