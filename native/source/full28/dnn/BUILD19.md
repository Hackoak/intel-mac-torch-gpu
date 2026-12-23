# P2.6 build 19 implementation notes

Build 19 completes the closure lists the maintainer approved on 23 December 2026 ([P2.6](P2.6.md)). Every remaining item is now either implemented and verified here, or recorded as an accepted limit or as P2.7 runtime work. Changes are relative to [build 18](BUILD18.md).

## 26-F · Operator coverage (F1–F5)

| Item | Change | Evidence |
|---|---|---|
| F1 | `cudnnOpTensor` NOT, implemented as −A from NVIDIA's one-word description ("negation"). This has not been compared with NVIDIA's library. `cudnnReduceTensor` adds MUL_NO_ZEROS, plus flattened 32-bit indices for MIN and MAX, relative to the reduced dimensions. `cudnnGetReductionIndicesSize` reports 4 bytes per output. | [verify_compat.py](verify_compat.py) |
| F2 | Even LRN and divisive-normalization windows, using NVIDIA's documented window `[c − floor((n−1)/2), c + n − 1 − floor((n−1)/2)]`. NVIDIA's documentation states that alpha is divided by `n^spatialDims` for divisive normalization, which matches TinyDNN's alpha/n². The same page describes the op as x/max(c, σ). TinyDNN's (k + α·S)^β form is its own reading and has not been compared with NVIDIA's library. | Forward and gradients against explicit CPU references |
| F3 | Per-activation batch normalization and the Normalization API's per-activation mode. The fused activation and add-activation Ex paths also accept it, but have no dedicated test. Statistics are computed over N for each (C, H, W) position, on an (N, C·H·W, 1, 1) view of the verified spatial kernels. | `F.batch_norm` on the flattened view, including running statistics and gradients |
| F4 | 3-D pooling: max and both average modes, forward and backward, on packed NCDHW FP32 tensors. Rank-5 tensors are stored outside the 4-D shape, so every 4-D operation rejects them. | `max_pool3d` and `avg_pool3d` autograd |
| F5 | Convolution-mode descriptors. `cudnnIm2Col` mirrors the filter taps. Convolutions reject this mode with NOT_SUPPORTED, so it can't produce silently wrong results. | `F.unfold` with flipped taps |

The compat verifier reports 68 verified and 12 bounded exports. The 12 are accepted limits: normalization group counts above 1, packed NCHW strides in the Ex setters, and fold factors other than 1.

## 26-J · Backend graphs (J1–J2)

- **J1:** graph reductions now work over any set of axes. Each output extent must equal the input's or be 1.
- **J2:** graph tensors accept rank 3, stored internally as `[1, B, M, N]`. Batched products broadcast their batch dimensions.

[verify_graph.py](verify_graph.py) checks sum, max and mean over six axis sets, and three rank-3 products with broadcast batches.

## 26-H · Recurrent v8 API

[recurrent.inc](recurrent.inc) and [recurrent.cuh](recurrent.cuh) replace the single-layer cell with an engine for the full v8 API:

- **Model shape:** any number of layers, one or two directions, and LSTM projection (`projSize < hiddenSize`, weight id 8).
- **Sequences:** per-sequence lengths in all three data layouts (sequence-major unpacked, sequence-major packed and batch-major unpacked), with padding fill.
- **Weights:** the weight space follows PyTorch's parameter order.

How the engine works:
- **Layouts and directions:** caller layouts are gathered into internal sequence-major buffers on the device, and the reverse direction reads time `len − 1 − s` at step `s`.
- **Lengths:** they come from `devSeqLengths` or, when all sequences have the same length, from a device fill. Either way the calls stay capturable in CUDA graphs.
- **Graph-capture fix:** the first build 19 attempt uploaded a host table with a synchronize, and `verify_scaled.py` caught the resulting capture failure. That design was replaced before packaging.

[verify_rnn_v8.py](verify_rnn_v8.py) compares seven configurations with CPU PyTorch over packed sequences:

| Mode | Layers | Directions | Projection | Layout |
|---|---:|---:|---:|---|
| LSTM | 2 | 2 | 4 | sequence-major |
| LSTM | 2 | 1 | 3 | packed |
| LSTM | 1 | 2 | — | batch-major |
| GRU | 2 | 2 | — | batch-major |
| GRU | 1 | 1 | — | packed |
| RNN tanh | 3 | 1 | — | packed |
| RNN ReLU | 2 | 2 | — | sequence-major |

Each configuration checks:
- Training and inference outputs
- Final states
- Padding fill, and that NaN inputs in padding positions are ignored
- Every weight-matrix position
- Data gradients
- SET and ADD weight gradients

LSTM cell clipping and the persistent-dynamic algorithm keep their build 17 behaviour.

Accepted limits: FP16 data, bias modes other than double, skip-input mode and dropout between layers.

## 26-I · Attention parity limits

The maintainer accepted three limits on 23 December 2026: trainable attention bias, deterministic backward, and head widths above 256. In each case upstream PyTorch 2.8 also refuses NVIDIA's cuDNN:

- `check_attn_mask_shape` rejects a bias that requires grad, and the cuDNN attention autograd formula has no bias output.
- `check_cudnn_deterministic` rejects deterministic mode.
- `check_cudnn_tensor_shapes` caps widths at 128 or 256.

[verify_attention_guards.py](verify_attention_guards.py) still checks that all three use the math backend and match CPU. Also accepted limits: multi-head attention dropout, the requirement that all four projections are enabled with qProjSize equal to kProjSize, and the ragged-offset SDPA ABI.

## Verification on 23 December 2026

Build 19's wheel digest starts with `bfde9b2cee64` and its TinyDNN library with `258de3f66cc9`. The installed wheel passed the full [clean pipeline](clean_verify.sh), and the [behaviour report](../../../results/tinycudnn28-clean-api.json) was regenerated from the installed library.

| Check | Build 19 | Build 18 |
|---|---:|---:|
| Declared functions exported | 220 / 220 | 220 / 220 |
| Required PyTorch imports resolved | 77 / 77 | 77 / 77 |
| Added functions verified, bounded, unsupported | 97, 20, 2 | 85, 32, 2 |
| Upstream core tests passed, skipped, failures | 98, 7, 0 | 98, 7, 0 |
| Upstream extended tests passed, skipped, failures | 3, 8, 0 | 3, 8, 0 |
| Unexpected success (known layout XPASS) | 1 | 1 |
| CIFAR-10 accuracy, TinyDNN on and off | 93.46%, 93.46% | same |
| Prediction agreement | 10,000 / 10,000 | same |

The 20 bounded functions all carry accepted limits. The 2 unsupported functions are P2.7 runtime work.
