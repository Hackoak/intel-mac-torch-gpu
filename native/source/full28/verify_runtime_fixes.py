"""P2.7 27-D: runtime fixes found through upstream test_cuda.py.

1. Kernel parameter addresses. A kernel that takes the address of a by-value
   parameter (PTX cvta.param; LLVM emits it from PTX 7.7 when the address
   escapes, e.g. into a functor's out-of-line operator()) reads constant bank
   0's own address from c[0x0][0x40]. The runtime now writes it there
   (patches/shim/tinynv-param-address.patch); before, such kernels never
   completed, which hung eager torch.poisson in every wheel up to 25.
   Checked with a load_inline kernel built that way, with torch.poisson in
   every floating dtype, and with poisson captured in a CUDA graph.
2. Out-of-memory status. cudaMalloc reports cudaErrorMemoryAllocation when the
   device is full (patches/shim/tinycudart-oom-status.patch), so PyTorch frees
   its cache, retries and raises torch.cuda.OutOfMemoryError, and no error is
   left behind for the next call. Before, it reported a generic error that
   stayed set and failed the following unrelated operation.
3. Held uploads. cudaFree no longer unmaps memory that small host-to-device
   copies held for the next compute batch still target
   (patches/shim/tinynv-held-uploads.patch); before, the next batch faulted and
   the engine stalled (upstream test_graph_timing, run alone).
"""

import os

import torch
from torch.utils.cpp_extension import load_inline

checks = 0


def check(cond, what):
    global checks
    checks += 1
    assert cond, what


SOURCE = r"""
#include <torch/extension.h>
struct Args { float scale; int bias; long long pad[3]; };
// Not inlined, so the kernel must pass a generic pointer to its by-value parameter.
__device__ __noinline__ float apply(const Args *a, int i) { return a->scale * i + a->bias + (float)a->pad[2]; }
__global__ void param_address(float *out, Args a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = apply(&a, i);
}
torch::Tensor run_param_address(int64_t n, double scale, int64_t bias, int64_t tail) {
  auto out = torch::empty({n}, torch::dtype(torch::kFloat).device(torch::kCUDA));
  Args a{(float)scale, (int)bias, {0, 0, tail}};
  param_address<<<(n + 255) / 256, 256>>>(out.data_ptr<float>(), a, (int)n);
  return out;
}
"""
CPP = "torch::Tensor run_param_address(int64_t n, double scale, int64_t bias, int64_t tail);"

# -O3: at the wrapper's default -O0 the parameter is copied to local memory and no cvta.param is emitted.
ext = load_inline("param_address_check", CPP, cuda_sources=SOURCE, functions=["run_param_address"],
                  extra_cuda_cflags=["-O3"], build_directory=os.environ.get("EXT_BUILD") or None, verbose=False)

# 1a. The extension kernel, at several sizes and argument values.
for n, scale, bias, tail in [(1, 2.0, 3, 0), (1000, 0.5, -7, 11), (1 << 20, 3.0, 1, -2)]:
    got = ext.run_param_address(n, scale, bias, tail)
    torch.cuda.synchronize()
    want = scale * torch.arange(n, device="cuda", dtype=torch.float32) + bias + tail
    check(torch.equal(got, want), f"by-value parameter read through its address, n={n}")

# 1b. torch.poisson: integer samples whose means match the rates.
torch.manual_seed(0)
rates = torch.tensor([0.0, 0.5, 3.0, 10.0, 100.0])
for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
    lam = rates.to("cuda", dtype).repeat(40000)
    y = torch.poisson(lam)
    torch.cuda.synchronize()
    check(bool(torch.isfinite(y).all()) and bool((y == y.round()).all()) and bool((y >= 0).all()),
          f"poisson {dtype}: non-negative integers")
    mean = y.view(-1, 5).double().mean(0).cpu()
    sem = (rates.double().clamp(min=1e-3) / 40000).sqrt()
    check(bool(((mean - rates.double()).abs() <= 6 * sem + 1e-9).all()), f"poisson {dtype}: means {mean.tolist()}")
    check(float(y.view(-1, 5)[:, 0].abs().sum()) == 0.0, f"poisson {dtype}: rate 0 gives 0")

# 1b'. Other PyTorch kernels found by compiling every CUDA file to PTX (229 kernels in 15 files take a
# parameter's address) that hung on wheel 25 when reached from ordinary calls.
w = torch.kaiser_window(16, device="cuda", dtype=torch.float64)
check(torch.allclose(w.cpu(), torch.kaiser_window(16, dtype=torch.float64)), "kaiser_window float64 matches CPU")
sp = torch.sparse.softmax(torch.eye(64, device="cuda").to_sparse(), 1).to_dense()
check(torch.allclose(sp.cpu(), torch.sparse.softmax(torch.eye(64).to_sparse(), 1).to_dense()), "sparse softmax matches CPU")

# 1c. The same kernel captured in a graph and replayed: fresh samples each replay.
lam = torch.full((65536,), 4.0, device="cuda")
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
g = torch.cuda.CUDAGraph()
with torch.cuda.stream(s):
    g.capture_begin()
    out = torch.poisson(lam)
    g.capture_end()
torch.cuda.current_stream().wait_stream(s)
g.replay()
first = out.clone()
g.replay()
torch.cuda.synchronize()
check(abs(float(first.mean()) - 4.0) < 0.05 and abs(float(out.mean()) - 4.0) < 0.05, "captured poisson: means")
check(not torch.equal(first, out), "captured poisson: each replay draws new samples")

# 2. Out of memory: PyTorch raises OutOfMemoryError and the next operation is unaffected.
free, total = torch.cuda.mem_get_info()
raised = False
try:
    torch.empty(int(total * 2) // 4, dtype=torch.float32, device="cuda")
except torch.cuda.OutOfMemoryError:
    raised = True
check(raised, "an allocation larger than the device raises torch.cuda.OutOfMemoryError")
x = torch.arange(1024, device="cuda", dtype=torch.float32)
check(float((x * 2).sum()) == 2.0 * 1023 * 1024 / 2, "the next kernel launch after an OOM succeeds")
torch.cuda.synchronize()
# An allocation the caching allocator cannot satisfy from its cache, after cached blocks exist.
hold = [torch.empty(64 << 20, dtype=torch.uint8, device="cuda") for _ in range(4)]
del hold
raised = False
try:
    torch.empty(int(total * 2), dtype=torch.uint8, device="cuda")
except torch.cuda.OutOfMemoryError:
    raised = True
check(raised, "OOM with cached blocks present still raises OutOfMemoryError")
check(float(torch.ones(4096, device="cuda").sum()) == 4096.0, "launch after the second OOM succeeds")

# 3. Held uploads into freed memory (patches/shim/tinynv-held-uploads.patch). Small host-to-device copies are held for
# the next compute batch; a cudaFree of their destination used to unmap it first, and the batch then faulted and the
# engine stalled. In a fresh process, so the caching allocator really frees the block the copies went to. On wheel
# 25's runtime this stalls every run.
import subprocess, sys
HELD = """
import torch
a = torch.tensor([1.0], device="cuda"); b = torch.tensor([2.0], device="cuda"); torch.cuda.synchronize()
del a, b
torch.cuda.empty_cache()
x = torch.randn(10240000, device="cuda"); y = torch.ones(1 << 22).to("cuda"); torch.cuda.synchronize()
print("HELD-OK", float(y.sum()))
"""
for attempt in range(2):
    r = subprocess.run([sys.executable, "-I", "-c", HELD], capture_output=True, text=True, timeout=240)
    check("HELD-OK 4194304.0" in r.stdout, f"free after held uploads, then new allocations (run {attempt + 1}): {r.stdout[-200:]} {r.stderr[-300:]}")

print(f"Runtime fixes (parameter addresses, OOM status, held uploads): {checks} checks passed")
