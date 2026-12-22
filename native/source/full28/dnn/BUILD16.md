# P2.6 build 16 implementation notes

The [standing checklist](P2.6.md) defines the work. These notes describe what changed from build 15. All changes are local to the isolated wheel and its source snapshot. The Jupyter interpreter and installed firmware service are separate.

## 26-D · Convolution transforms

[The kernels](transforms.cuh) implement tiled FFT correlation and Winograd F(2×2,3×3). Both use FP32, contiguous NCHW, unit dilation and unit stride. The FFT path uses 16×16 tiles and accepts filters up to 9×9. It accumulates frequency products across channels, or across examples and spatial tiles for the filter gradient. The Winograd path uses 4×4 input tiles and requires a 3×3 filter. Each output location has a single writer. The kernels require no caller-provided workspace.

| C API direction | FFT_TILING | WINOGRAD | WINOGRAD_NONFUSED |
|---|---:|---:|---:|
| Forward | 5 | 6 | — |
| Backward data | 3 | 4 | — |
| Backward filter | 6 | — | 5 |

Use the v7 queries or Ex searches to enumerate supported algorithms for the input descriptors. The maximum-count API returns four. The first two candidates remain packed and direct. The implementation filters transform candidates by geometry and type. Ex returns measured results sorted by elapsed time, subject to workspace and the requested count. Ordinary PyTorch convolution retains the packed default and direct allocation fallback. There is no automatic transform speedup claim.

[The transform test](verify_transforms.py) forces 24 forward and gradient calls across five geometries. It checks grouping, padding, odd tile edges, rectangular filters, scaling, beta accumulation, rejection of unsupported filter sizes and search ordering against CPU PyTorch.

## 26-G · Opt-in automatic module fusion

Use the interpreter under `native/build/cache/torch28-full/dnn/clean/venv/bin/python` from the project root.

```python
import torch
from torch import nn
from torch.tinydnn import fuse

model = nn.Sequential(nn.BatchNorm2d(4), nn.ReLU()).cuda().train()
optimized = fuse(model)
x = torch.randn(3, 4, 7, 11, device="cuda", requires_grad=True)
y = optimized(x)
print(type(y.grad_fn).__name__)
y.square().mean().backward()
```

The [FX pass](tinydnn.py) returns a graph sharing the original parameters and running statistics. It recognizes adjacent, single-use BatchNorm2d → ReLU and BatchNorm2d → tensor addition → ReLU. It binds the active CUDA stream and calls the forward and backward Ex APIs. It supports first-order gradients. Use FX-traceable models with out-of-place activations. Evaluation, CPU, autocast, hooks, unsupported layouts, nonmatching residuals and unsupported statistics settings take the ordinary path. No global hooks or monkey patches are installed. [Tests](verify_fx.py) compare two models across three training steps and verify parameter identity, state keys, evaluation, hooks and multi-use exclusions.

## 26-H · Packed and projected recurrent training

[The ATen bridge](sequence_bridge.h) groups packed sequences of equal length for native calls and reassembles outputs in packed order. Projected LSTM uses a zero-extended recurrent matrix and hidden state for one native cell step, then applies the learned projection before the next step. This can require additional launches and temporary storage. The direct low-level ABI still uses single-layer FP32 cells. A projection may emit a warning about weight repacking.

[The recurrent tests](verify_packed.py) require both native forward and backward profiler events. They compare sequence outputs, hidden and cell states, initial-state gradients, input gradients and every parameter gradient to CPU PyTorch. Coverage includes unsorted lengths with ties, two-layer bidirectional RNN, GRU and LSTM, projection with and without packing, bias-free variants, FP16 GRU and BF16 LSTM. The separate [fallback test](verify_fallback.py) disables cuDNN explicitly to check the alternative route.

## 26-J and 26-K · Graph limits

The [operation scheduler](schedule.inc) sizes storage from the descriptor counts. [The graph test](verify_graph.py) supplies 100 operations in reverse dependency order and checks all outputs across 101 external tensors. The [capture adapter](capture.py) grows its allocation identity table at runtime and copies the table for each graph executable. [The lifetime test](verify_capture.py) captures 257 allocations, destroys the source graph, replays the executable, then checks that freeing the final allocation causes rejection. This verifies the previous boundary on one thread. It does not promise arbitrary graph support or safe concurrent frees.

## Supplemental checks on the installed wheel

[The ABI audit](verify_abi.py) compares Mach-O exports with declarations in the pinned 9.10.2 C headers. The [fixed baseline](abi-build16.json) lists 77 required imports and 101 exports across 220 declarations. The 119 missing names are grouped by header. The audit rejects header drift or the loss of any baseline export. Symbol presence alone says nothing about supported argument combinations.

[Full-size attention](verify_full_attention.py) forced the cuDNN attention backend and checked forward and backward profiler events. Chunked FP32 CPU comparisons passed for the output and all three input gradients in [four cases](../../../results/tinycudnn28-clean-attention.json).

| Batch | Q/K/V heads | Query × key length | QK / V width | Mode |
|---|---|---|---|---|
| 2 | 32/32/32 | 157 × 6404 | 128 / 128 | FP16 boolean mask |
| 4 | 32/8/4 | 512 × 1024 | 128 / 128 | BF16 causal |
| 32 | 16/16/16 | 640 × 640 | 128 / 64 | BF16 dense |
| 32 | 16/16/16 | 640 × 640 | 256 / 64 | BF16 dense |

[Graph updates](verify_update.py) replaced a captured memset twice, destroyed each source graph and freed superseded allocations on another thread. All three replays produced the expected bytes. After synchronization and release of the active allocation, replay returned error 17. There was no concurrent free during execution.

These supplemental checks ran separately after the original suite. Future runs of [clean verification](clean_verify.sh) include them and [compare](verify_evidence.py) the installed CUDA, runtime and TinyDNN libraries with the archived wheel before copying results.
