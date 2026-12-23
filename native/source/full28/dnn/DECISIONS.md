# P2.6 decisions and accepted limits

This register tracks everything P2.6 closed without implementing it. Each entry records the decision, why it was made, the evidence, and what implementing it later would take. Keep the IDs stable, and update entries in place when one is implemented, moved or reopened. The [checklist](P2.6.md) rows link here.

Statuses:
- **Accepted:** a limit the maintainer accepted; it can be reopened.
- **Moved:** the work continues in another phase.
- **Parity:** upstream PyTorch refuses NVIDIA's cuDNN in the same case.
- **Platform:** this hardware or the upstream tests make it impossible here.

## Decisions (23 December 2026)

| ID | Decision | Rows |
|---|---|---|
| D-1 | A row is Verified once everything left in it is either a limit the maintainer accepted or work tracked in P2.7. Before this decision, 26-B and 26-K could never close, because they depended on P2.7, which waited on P2.6. | All |
| D-2 | Building CUDA graphs by hand moves to P2.7. This is runtime work in tinycudart, not cuDNN work. | 26-B, 26-K |
| D-3 | 26-K's other runtime limits (cross-thread capture, frees during graph execution, unsupported kernel attributes) move to P2.7. | 26-K |
| D-4 | All 15 upstream test skips are recorded as limits. The upstream guards stay unmodified. | 26-L |
| D-5 | 26-F and 26-J got fixed closure lists. The listed items were implemented in build 19, and the rest became the limits below. | 26-F, 26-J |
| D-6 | The 26-H limits below are accepted. 26-B closes with 26-F and 26-I. | 26-H, 26-B |
| D-7 | 26-I's three attention items are recorded as parity limits instead of being implemented. | 26-I |
| D-8 | Divisive normalization's spatial-window, odd-window and constant questions, strided folding, FusedOps types 4–6 and multi-head attention dropout were recorded as limits. FP16 multi-head attention was implemented instead (build 18). | 26-F, 26-G, 26-I |

## Moved to P2.7

| ID | Item | Why it is blocked here | What implementing it needs |
|---|---|---|---|
| M-1 | `cudnnBackendPopulateCudaGraph`, `cudnnBackendUpdateCudaGraph` | tinycudart records graphs only by stream capture. | `cudaGraphCreate`, `cudaGraphAddKernelNode`/`AddMemcpyNode`/`AddMemsetNode`, `cudaGraphAddDependencies`, `cudaGraphAddChildGraphNode` or `cudaStreamBeginCaptureToGraph`. TinyDNN can then capture a plan into a child graph. | P2.7 27-C (wheel 25) implements this: Populate and Update now capture the plan into the caller's graph.
| M-2 | Cross-thread graph capture | Replay coverage is verified on the capturing thread only ([CLEAN.md](CLEAN.md#cuda-graph-capture)). The runtime cause is unconfirmed until P2.7 investigates. | Probably global capture modes and cross-thread stream joins in tinycudart. P2.7 27-D verifies it ([verify_graph_runtime.py](../verify_graph_runtime.py)): eager work on other threads during a capture, joins through events from another thread, replay on another thread and simultaneous captures. Capture modes are not enforced (proposed limit D-2). |
| M-3 | Frees during graph execution | Concurrent frees during execution are outside verified coverage. Ordered cross-thread frees after updates pass ([verify_update.py](verify_update.py)). | Probably deferred frees tied to graph completion. P2.7 27-D verifies 300 replays while another thread allocates and frees, and destroy-and-free right after replay. It also found and fixed held uploads into freed memory (tinynv-held-uploads.patch). |
| M-4 | Kernel attributes in captured graphs | Unsupported kernel attributes are outside verified coverage. tinycudart exports `cudaGraphKernelNodeGetAttribute`. | To be scoped in P2.7. P2.7 27-D verifies 96 KB dynamic shared memory in captured kernels and launch attributes in capture, and adds cudaGraphKernelNodeGetParams, Get/SetAttribute and CopyAttributes (proposed limit D-3). |

## Parity limits

PyTorch 2.8 also refuses NVIDIA's cuDNN in each of these cases, so TinyDNN's fallback matches vendor behaviour.

| ID | Item | Upstream gate | What implementing it needs |
|---|---|---|---|
| P-1 | Trainable attention bias | `check_attn_mask_shape` rejects a mask that requires grad. The cuDNN attention autograd formula (`derivatives.yaml`) has no bias output. | Changing an upstream ATen op signature and its autograd formula, plus a bias-gradient kernel. Large and divergent from upstream. |
| P-2 | Deterministic attention backward | `check_cudnn_deterministic` | A per-key backward kernel without atomics, plus a patched gate. |
| P-3 | Attention head width above 256 | `check_cudnn_tensor_shapes` (128 or 256) | Shared-memory rows in `attention.cu`, plus a patched gate. |

## Platform limits (26-L skips)

| ID | Tests | Gate |
|---|---|---|
| L-1 | 8 cuDNN attention tests | `TEST_CUDNN_VERSION >= 90000`. TinyDNN reports 600 (A-1) and doesn't implement PyTorch's cuDNN SDPA graphs (A-14). |
| L-2 | 5 MIOpen NHWC tests | ROCm-only `PYTORCH_MIOPEN_SUGGEST_NHWC` |
| L-3 | `test_cudnn_rnn_dropout_states_device` | Needs two GPUs |
| L-4 | `test_ctc_loss_cuda` | Skipped unconditionally upstream (issue 34870) |

## Accepted limits

| ID | Row | Limit | What implementing it needs |
|---|---|---|---|
| A-1 | 26-B | TinyDNN reports version 600, not 9.10.2. | A decision to claim vendor identity, which opens upstream cuDNN attention gates (L-1) and needs A-14 first. |
| A-2 | 26-F | Divisive normalization uses (k + α·S)^β with α/n². NVIDIA documents α/n^spatialDims, which matches, but describes the op as x/max(c, σ). | Comparison with NVIDIA's library on supported hardware. |
| A-3 | 26-F | OpTensor NOT is −A, from the documented word "negation". | Comparison with NVIDIA's library. |
| A-4 | 26-F | The direct C API accepts packed NCHW strides only. The PyTorch bridge copies other layouts. | Strided indexing in every element and convolution kernel. |
| A-5 | 26-F | No INT8 interleaved (NCHW_VECT_C) layouts. `cudnnReorderFilterAndBias` is an identity copy. | INT8x32 kernels. |
| A-6 | 26-F | Transform fold factors must be 1. Folded data-gradient descriptors support unit stride only. | Channel-folding transforms. |
| A-7 | 26-F | Normalization group counts must be 1. | Group-normalization kernels. |
| A-8 | 26-F | INT8 pooling uses unit dilation. | Dilated INT8 pooling. |
| A-9 | 26-F | CTC, dropout and spatial transformers are FP32 only. | Half and BF16 variants. |
| A-10 | 26-F | Per-activation mode in the fused Ex paths (activation, add-activation) has no dedicated test. | A test on the next wheel. |
| A-11 | 26-G | FusedOps types 4–6 (conv-scale-bias-add-activation, bitmask generation, dactivation-fork-dbatchnorm) return NOT_SUPPORTED. | Three fused kernels. |
| A-12 | 26-H | Direct RNN cells: FP32 only, double bias only, linear input only, no dropout between layers. | FP16 storage, bias-mode variants, skip-input mode and inter-layer dropout. |
| A-13 | 26-I | Multi-head attention: no dropout, all four projections required, qProjSize = kProjSize. | Dropout masks shared with the dropout descriptor, and projection-free paths. |
| A-14 | 26-I, 26-J | No ragged-offset SDPA ABI or fused SDPA graph patterns. These are PyTorch's cuDNN SDPA path. | Backend SDPA operation graphs, which also need A-1. |
| A-15 | 26-J | One engine with no heuristics beyond it, no arbitrary vendor execution plans, and no normalization, resampling or RNG operation families. | Additional graph operation families. |
| A-16 | 26-H | The v8 RNN engine launches per-step kernels. Performance against the old single-launch cell wasn't measured. | A benchmark, and a fused small-shape path if it's slower. |
