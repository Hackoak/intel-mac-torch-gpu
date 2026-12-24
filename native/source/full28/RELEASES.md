# PyTorch 2.8 CUDA wheels (TinyDNN builds): release notes and known issues

For the versioned GitHub releases of `Hackoak/intel-mac-torch-gpu`. Every wheel is
`torch-2.8.0a0+gitba56102-<build>tinydnn-cp312-cp312-macosx_26_0_x86_64.whl`, for an Intel Mac with an NVIDIA
RTX 30-series card driven by the intel-mac-cuda firmware server.

## Where the wheels are

Each build is a GitHub release of this repository (`Hackoak/intel-mac-torch-gpu`), tagged `pytorch-cuda-<build>`, with the wheel
and its SHA-256 as assets. Builds before 28 contain the build machine's paths in PyTorch's error-message strings and in
default tool paths, so they stay as local archives and are not published; build 28 is the first public one.

## Known issues by build

| Builds | Known issue | Fixed in |
|---|---|---|
| 8–25 | `torch.poisson`, `torch.kaiser_window(dtype=float64)` and `torch.sparse.softmax` hang the GPU (kernels that take the address of a by-value argument read an address the runtime never wrote) | 26 |
| 8–25 | After `torch.cuda.empty_cache()` frees a block that just received small host-to-device copies, the next GPU work can stall for 30 s | 26 |
| 8–25 | A full device reports a generic "tinycudart error" instead of out-of-memory, so PyTorch does not free its cache and retry | 26 |
| 8–25 | `torch.jit.script` functions on CUDA fail from their second call (TorchScript's GPU fuser needs NVRTC). Workaround: `torch._C._jit_override_can_fuse_on_gpu(False)` | 26, on a machine with the toolkit and compiler VM (see below) |
| 8–25 | Events recorded during CUDA graph capture are not replayed, so `torch.cuda.Event(external=True)` cannot time a graph | 26 |
| 8–26 | Eager and graphed dropout draw different masks (`test_graph_rng_functional`) | 27 |
| 8–26 | `cudaMallocManaged` is unsupported | 27 |
| 8–26 | CUDA IPC (`torch.multiprocessing` with CUDA tensors) is unsupported | 27, with the IPC-capable firmware server |
| 8–26 | Flash attention and `torch.cuda.jiterator` are not built | 27 |

## Wheel 27

All P2.7 items: dense and sparse linear algebra, cuRAND, FP16 FFT, memory pools, hand-built graphs, graph capture
fixes, NVRTC and the driver API, `torch.cuda.jiterator`, flash attention, managed memory and CUDA IPC. Full pipeline:
98 upstream tests with no failures, CIFAR-10 93.46% with 10,000/10,000 agreement. In upstream `test_cuda.py`'s memory,
stream and graph tests (102), the four remaining failures are a Linux library name (`libnvrtc.so`), two that expect
concurrent hardware queues, and a Python stack-text check that also fails on wheel 25.

## Wheel 28

The first build meant for publication: the same code as wheel 27, rebuilt so that no member of the wheel names the
build machine. C, C++ and CUDA sources compile with `-ffile-prefix-map=<native>=/localllm/native`; PyTorch's
build-configuration text is rewritten in place to that prefix; libraries are stripped of their debug maps and of
`/Users` and `/Volumes` rpaths; the shim libraries link the system `/usr/lib/libc++.1.dylib`; NVRTC and the driver
library find Clang and ptxas through `TINYJIT_CLANG`/`TINYJIT_PTXAS`, `$CUDA_HOME/bin` or PATH; and
[wheel_scrub.py](dnn/wheel_scrub.py) checks every member of the finished wheel (dropping the build's `.pyc` files) and
stops the packaging if one still names `/Users/` or `/Volumes/`. Full pipeline: 98 upstream tests with no failures,
CIFAR-10 93.46% with 10,000/10,000 agreement; the verification log matches wheel 27's apart from timings and the
mapped source paths in PyTorch's warnings.

## Requirements that remain

- **Runtime compilation** (TorchScript's GPU fuser, `torch.cuda.jiterator`, NVRTC) needs this repository's toolkit
  Clang and the compiler VM on the machine (P2.7 limit H-1). Without them those features report the reason in the
  NVRTC log; every precompiled operation is unaffected.
- **CUDA IPC** needs the firmware server with `FW_RM_CAP_VRAM_IPC` (`patches/fw-server/vram-ipc.patch`).

## Checksums (SHA-256)

| Build | SHA-256 |
|---|---|
| 8 | `493aab69cdfdcd3d2b91b570eaff232cf9fb4fee0517aa69952033794cd9dbca` |
| 9 | `2f6ce535b01d16288db0827357333caf1dcb20f5ac05a49f141aff5677d4a4fa` |
| 10 | `b628c220ae3ed19eb0f90c49b591cf87b2e0f6f773576626870d42a1b8139b3e` |
| 11 | `9f2ead88a2eec7cab66dda527e662a81112d4425f64c25e1e94a51fbc1809251` |
| 12 | `77efd84ee0be297a87c435287b64470c84aee3a9e51aa1dc49d34e661baa2a3d` |
| 13 | `40909dc2f9287bd5b99355da4457407a8c8f9c5cf9965a011457f37331162de9` |
| 14 | `ba9820721d0e979dd35cd3b540259377f02bef159a0c5b21fa78ac99f4d73e2e` |
| 15 | `055fed13d4fa14d97c73ddb1c8674ba2cc9967824d88a1399264794e792e8a40` |
| 16 | `98869c10ae61bdf53f718cee007e849aaaaab2c4962f4fbded8a7eb8a502a846` |
| 17 | `5314dda073c518385f40fdeeafe60c178077dfc396c242e04ac7cb9db79286a0` |
| 18 | `2d0fc69bb508395033ade5855d56076236801a85d489b8cd57e16f8897510889` |
| 19 | `bfde9b2cee64c293da907f252bd9f9446948e391018221b7d6471ab79e1f4749` |
| 20 | `a96f0967d91419af7d94b2906aae3eff2d61a0e1212dc72611d51098c4e74b1e` |
| 21 | `676c2a930a5c1f557ff58614944d12579b8adc1a73d17bab4018f53700c5e7ff` |
| 22 | `8856d6681f79820f76ae5bdd3b14ee44af61a261bee391d4382a7f36e97d2600` |
| 23 | `b7790ffd93bea26020bf3218d376fed22605258efe54fd55adc9b67dfa3593ca` |
| 24 | `1eebdf1e4328d6556907085d9df70fcfc48bd1ef6f327dfd1650b3408bf23c57` |
| 25 | `010ec4757a816a0651355eaa885b3fa0e5d1d5e0bf68b0a9c242ef7d451fbcb6` |
| 26 | `c9dd202d3b972435c8eef724a173a31d6402fe973dad6ebfcda882d7ac0a0442` |
| 27 | `c21aa8ee05a5c0238ad3ac1fb9a5bacdfb1884e717dd2407832a406df58ee35c` |
| 28 | `ba113406e321d596ec975c2a4b8d6228e783daab1bd76df2147b1091c34c446d` |
