# P2.6 clean PyTorch 2.8 source build

Build 16 has its own source snapshot, CMake cache, install prefix, wheel and Python environment under `native/build/cache/torch28-full/dnn/clean`. That link points to a private directory on a writable data volume. The wheel under `dnn/dist` and the Jupyter interpreter remain separate. The CPU and CUDA object files from build 7 are excluded.

## Run the clean wheel

From the project root with the APFS build volume mounted, run the following commands.

```bash
d="$PWD/native/build/cache/torch28-full/dnn/clean"
shasum -a 256 -c "$d/wheel.sha256"
"$d/venv/bin/python" -I - <<'PY'
import torch
print(torch.__version__, torch.cuda.get_device_name())
print(torch._C._cudnn.implementation, torch.backends.cudnn.version())
print(torch.backends.cudnn.is_available())
assert "USE_CUDNN=ON" in torch.__config__.show()
PY
```

The clean tree was compiled with CUDA 12.8, Clang 21 and the TinyGPU runtime on the RTX 3060. Build 8 was the first clean wheel. Build 9 packages the same compiled PyTorch libraries with the updated local runtime. It serializes TinyBLAS handle creation and splits large sequence launches into time steps with parallel hidden units. Single-plane convolution uses a direct kernel for filters up to 49 elements. INT8 max pooling handles contiguous and channels-last inputs with unit dilation.

Build 10 added grouped attention and a private build of the graph runtime. Build 11 extended the operation graph and retained the attention and capture changes. Build 12 added variable-length attention. Build 13 added independent key and value head grouping. Builds 14 and 15 added [direct convolution, workspace recovery, filter layout selection and fused spatial normalization](CONVOLUTION.md). [Build 16](BUILD16.md) added tiled FFT and Winograd, an opt-in FX fusion pass, packed and projected recurrent dispatch and dynamically sized graph storage. See the [standing checklist](P2.6.md) for the status of each commitment. These updates reuse the isolated source build and compile the changed translation units. The original toolchain, installed GPU service and Jupyter wheel are unchanged.

## Verification on 22 December 2026

The [wheel report](../../../results/tinycudnn28-clean.json) records the SHA-256 digest and individual operator comparisons. The [installed library audit](../../../results/tinycudnn28-clean-imports.json) resolves 77 unique cuDNN imports across the CUDA and Python libraries. The 113 CUDA regressions passed, including a freshly compiled CUDA extension. On CIFAR-10 both paths reached 93.46%, agreed on all 10,000 predictions and completed ten BF16 AdamW updates each.

| Upstream selection | Passed | Skipped | Unexpected successes | Failures or errors |
|---|---:|---:|---:|---:|
| [Neural networks, convolution and dropout](../../../results/tinycudnn28-clean-tests.json) | 98 | 7 | 1 | 0 |
| [CUDA and transformers](../../../results/tinycudnn28-clean-extra.json) | 3 | 8 | 0 | 0 |

The first selection includes one multi-GPU skip, one flaky CTC case and five layout skips. PyTorch marks the filter layout test as an expected failure. Its assertions now pass. The raw unittest summary therefore says `FAILED (skipped=7, unexpected successes=1)`. The local verifier requires [this exact outcome](CONVOLUTION.md#layout-behavior) with no other failures or errors. PyTorch’s platform guards skipped the eight attention cases in the second selection. The [forced native attention checks](verify_native_attention.py) passed 33 forward and backward comparisons in FP32, FP16 and BF16. These include grouped queries, different key and value widths, boolean and additive masks, fully masked rows, causal attention and dropout. The dropout checks recover the sampled mask using identity values, compare gradients with CPU autograd and replay saved RNG state. The [layout checks](verify_attention_replay.py) cover all 24 permutations of a four-dimensional query. Separate [grouped convolution checks](verify_layout.py) compare layouts, outputs and both gradients across 24 combinations of layouts, precisions and transpose modes on each of the packed and direct paths. The [additional tests](CONVOLUTION.md) cover allocator failure recovery, 12 fused normalization cases, complex64 convolution and eight CTC length cases. These local tests do not change the upstream counts.

[Independent head grouping](verify_grouped.py) passed six gradient comparisons with 32/8/4 and 12/3/4 query, key and value heads, plus a singleton transpose check. Long masked comparisons used 157 queries against 6,404 keys at width 128 and 640 queries against 640 keys at query width 256 and value width 64. Both used one batch and two heads to bound CPU reference memory. [Build 16](BUILD16.md) subsequently passed four full-size forward and backward comparisons. The original upstream skips remain recorded.

[Variable-length attention](verify_nested.py) passed six gradient comparisons in three precisions plus a packed QKV inference test with eight sequences. The public SDPA implementation unbinds a strided nested batch, dispatches each sequence independently, then packs the result. The profiler verifies one CUDA forward and backward per sequence. This path needs equal batch counts and no explicit mask. It does not implement the vendor ragged buffer ABI.

[Fallback tests](verify_attention_guards.py) confirm that trainable bias, strict deterministic backward and widths above 256 use the math backend when that backend is available. They compare outputs and gradients to CPU references.

The [additional gradient checks](verify_scaled.py) exercise recurrent layers with 129 hidden units and single-plane convolutions at three filter sizes. They also verify that an LSTM with dropout generates different finite outputs on repeated graph replay with the same input.

## Monitor and resume

From the project root, run `native/source/full28/dnn/clean_status.sh`. Ninja steps have very different costs. CUDA compilation includes a separate compiler VM for PTX assembly. The remaining step count alone cannot predict the remaining time.

For a stopped build with the build disk mounted, inspect the log for the failing command and correct the cause first. After checking that no other Ninja process is using the tree, resume with Bash.

```bash
d="$PWD/native/build/cache/torch28-full/dnn/clean"
caffeinate -i native/source/full28/dnn/clean_finish.sh > "$d/finish.log" 2>&1
```

The script configures the tree, builds and installs into the private snapshot, packages the local runtime and runs the suites. Ninja reuses completed objects from this tree. Use `clean_package.sh` or `clean_verify.sh` individually to repeat just those stages. For staging during another verification run, use `TINYDNN_PACK_ONLY=1 ./clean_package.sh` from this directory. This writes `staged-wheel.sha256` and leaves the interpreter alone. After verification finishes, check the staged digest and use `./clean_install.sh` with the absolute wheel path under the project’s `dnn/clean/dist` directory. A failed test stops the pipeline. Check `finish.log`, `suite.log` and `upstream.log` for details.

## Reproduce on a fresh volume

Use the [original toolchain and source setup](../README.md) with the pinned macOS patches, the compiler VM and the build 7 prerequisites in [README.md](README.md). The scripts expect the original checkout at ba56102, the CUDA 12.8 toolkit, the matched API header files, the local Python environments and the CIFAR-10 checkpoint. The clean build reuses the installed toolchain and source inputs. It does not require a system cuDNN installation.

```bash
cd native/source/full28/dnn
./prepare_clean.sh /path/to/a/volume/with/space
./clean_finish.sh
```

The preparation script refuses to replace an existing build link. The snapshot uses the macOS sources and excludes compiled libraries, caches, the original build directory and Git metadata. `clean_source.py` applies the shared operator edits. CMake uses explicit paths for the local library and the 9.10.2 API headers. Configuration must produce both `USE_CUDNN:BOOL=ON` and `AT_CUDNN_ENABLED() 1`. The runtime identifies itself as TinyDNN 0.6.0.

## Operator coverage and open work

This section describes builds 8–16. [Build 19](BUILD19.md) and the [checklist](P2.6.md) supersede its limits where they differ.

* The [graph tests](verify_graph.py) exercise convolution forward and both gradients, broadcast batched matrix multiplication, stable softmax assembled from maximum, subtraction, exponential, sum and division, mean reduction and activations. The engine validates dependencies, workspace and concrete shapes before reusing a cached order. It passed a 100-operation graph using 101 external tensors. Storage grows with the graph. Matrix products require contiguous operands (rank 3 or 4 since build 19). Reductions operate on the final axis (any axes since build 19). Arbitrary vendor execution plans and algorithms remain unsupported.
* Dense SDPA uses online normalization, FP32 accumulation and recomputation in backward. Query and key widths must match. Value width can differ. Both widths are limited to 256. With grouped queries enabled, key and value head counts must each divide the query head count. Atomic gradient accumulation precludes strict deterministic backward. Trainable attention bias needs a backend that supplies a bias gradient. The local dropout generator uses PyTorch seed and offset state. Its sampled masks are specific to TinyDNN.
* [Direct API limits](README.md#scope) still apply unless covered here. They include restricted tensor layouts and algorithms, spatial batch normalization, and limits on direct recurrent cell calls. ATen composes native cells for eligible packed and projected LSTM inputs. FP32 tiled FFT and Winograd are available through the direct C API alongside packed and direct convolution. Fused spatial normalization supports identity and ReLU with optional residual addition through the Ex calls. The [FX pass](tinydnn.py) automatically fuses eligible sequences after explicit opt-in.
* TinyDNN reports version 600. Header compatibility with 9.10.2 does not establish NVIDIA runtime equivalence. Preserve upstream skips. P2.6 closed at build 19, and P2.7 is no longer on hold.

## CUDA graph capture

[The private runtime build](capture.sh) recompiles three objects from the pinned TinyGPU sources in a scratch directory. The installed wheel enumerates kernel, copy and fill nodes. [The runtime test](verify_capture.py) verifies the count, node types, replay after graph destruction and rejection of an allocation freed before replay. PyTorch owns relaxed-mode allocations across replays. The runtime checks their addresses and allocation identities before launching, including after an execution plan update. The tracking table grows dynamically and passed a 257-allocation replay test on the capturing thread. Other unrecorded operations retain diagnostics.

[The LSTM check](verify_replay.py) compares outputs and both states with CPU results across three input updates. [Attention replay](verify_attention_replay.py) matches three eager dropout calls exactly from the same RNG state. Coverage excludes arbitrary cross-thread allocation lifetimes, concurrent frees during execution and unsupported kernel attributes.
