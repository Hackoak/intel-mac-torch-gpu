"""P2.7 27-D: graph capture across threads, frees during replay, kernel attributes and event nodes.

The graph capture limits P2.6 moved here (M-2 to M-4) and the event part of C-1:
- M-2: eager work on another thread during a capture stays eager; another thread joins a capture through an event
  and its kernel is replayed; a graph captured on one thread replays on another; two threads capture at once.
- M-3: graphs replay correctly while another thread allocates and really frees memory (cudaFree), and a graph
  destroyed right after its replay leaves the replay's results intact.
- M-4: a kernel with 96 KB of dynamic shared memory (cudaFuncSetAttribute) captured and replayed; launch attributes
  through cudaLaunchKernelExC inside a capture; cudaGraphKernelNodeGetParams on captured and hand-built nodes;
  kernel node attributes set, read, copied, and refused where Ampere refuses them (cooperative, clusters).
- Events: cudaEventRecordWithFlags(..., cudaEventRecordExternal) in a capture is recorded at every replay, so
  torch.cuda.Event(external=True) times a replayed graph; hand-built event record and wait nodes.
"""

import os
import threading

import torch
from torch.utils.cpp_extension import load_inline

checks = 0


def check(cond, what):
    global checks
    checks += 1
    assert cond, what


dev = "cuda"
torch.cuda.init()

# ---- M-2: threads ---------------------------------------------------------------------------------------------
x = torch.ones(1 << 20, device=dev); out = torch.empty_like(x); yb = torch.ones(1 << 20, device=dev)
sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
g = torch.cuda.CUDAGraph()
started, done = threading.Event(), threading.Event(); berr = []


def eager_worker():
    try:
        started.wait()
        with torch.cuda.stream(sb):
            for _ in range(50):
                yb.mul_(1.0).add_(1.0)
        sb.synchronize()
    except Exception as e:  # noqa: BLE001
        berr.append(repr(e))
    done.set()


t = threading.Thread(target=eager_worker); t.start()
sa.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(sa):
    g.capture_begin(capture_error_mode="thread_local")
    started.set(); done.wait(60)
    out.copy_(x * 3)
    g.capture_end()
t.join(); torch.cuda.synchronize()
check(not berr and float(yb[0]) == 51.0, f"M-2: eager work on another thread during a capture ran eagerly {berr}")
out.zero_(); g.replay(); torch.cuda.synchronize()
check(float(out.sum()) == 3.0 * (1 << 20) and float(yb[0]) == 51.0, "M-2: the replay holds only the capturing thread's work")

x2 = torch.ones(4096, device=dev); y2 = torch.zeros(4096, device=dev)
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream(); g2 = torch.cuda.CUDAGraph()
e1, e2 = torch.cuda.Event(), torch.cuda.Event(); err = []
s1.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s1):
    g2.capture_begin(capture_error_mode="relaxed")
    x2.add_(1); e1.record(s1)

    def joiner():
        try:
            with torch.cuda.stream(s2):
                s2.wait_event(e1); y2.add_(x2); e2.record(s2)
        except Exception as e:  # noqa: BLE001
            err.append(repr(e))
    t = threading.Thread(target=joiner); t.start(); t.join()
    s1.wait_event(e2)
    g2.capture_end()
torch.cuda.synchronize(); x2.fill_(1); y2.zero_(); torch.cuda.synchronize()
g2.replay(); g2.replay(); torch.cuda.synchronize()
check(not err and float(x2[0]) == 3.0 and float(y2[0]) == 5.0, f"M-2: another thread joins a capture through an event {err}")

x3 = torch.zeros(4096, device=dev); s3 = torch.cuda.Stream(); g3 = torch.cuda.CUDAGraph()
s3.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s3):
    g3.capture_begin(); x3.add_(2); g3.capture_end()
torch.cuda.synchronize(); x3.zero_(); torch.cuda.synchronize()


def replayer():
    for _ in range(10):
        g3.replay()
    torch.cuda.synchronize()


t = threading.Thread(target=replayer); t.start(); t.join()
check(float(x3[0]) == 20.0, "M-2: a graph captured on one thread replays on another")

xs = [torch.zeros(4096, device=dev) for _ in range(2)]; gs = [torch.cuda.CUDAGraph() for _ in range(2)]
barrier = threading.Barrier(2); err = []


def capturer(i):
    try:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            gs[i].capture_begin(capture_error_mode="thread_local"); barrier.wait()
            for _ in range(i + 1):
                xs[i].add_(1)
            barrier.wait(); gs[i].capture_end()
    except Exception as e:  # noqa: BLE001
        err.append(repr(e))


ts = [threading.Thread(target=capturer, args=(i,)) for i in range(2)]
[t.start() for t in ts]; [t.join() for t in ts]
torch.cuda.synchronize(); [v.zero_() for v in xs]; torch.cuda.synchronize()
if not err:
    gs[0].replay(); gs[1].replay(); torch.cuda.synchronize()
check(not err and float(xs[0][0]) == 1.0 and float(xs[1][0]) == 2.0, f"M-2: two threads capture at the same time {err}")

# ---- M-3: frees during replay --------------------------------------------------------------------------------
x4 = torch.zeros(1 << 20, device=dev); s4 = torch.cuda.Stream(); g4 = torch.cuda.CUDAGraph()
s4.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s4):
    g4.capture_begin(); x4.add_(1); x4.mul_(1.0); g4.capture_end()
torch.cuda.synchronize(); x4.zero_(); torch.cuda.synchronize()
stop = threading.Event(); errs = []; churn = [0]


def churner():
    try:
        while not stop.is_set():
            ts_ = [torch.empty(int(n), device=dev).fill_(2.0) for n in (1 << 10, 1 << 16, 1 << 22)]
            assert all(float(v[-1]) == 2.0 for v in ts_)
            del ts_
            torch.cuda.empty_cache()
            churn[0] += 1
    except Exception as e:  # noqa: BLE001
        errs.append(repr(e)[:200])


t = threading.Thread(target=churner); t.start()
N = 300
try:
    for i in range(N):
        g4.replay()
        if i % 50 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
finally:
    stop.set(); t.join()
check(not errs and churn[0] > 0, f"M-3: another thread allocates and frees during replays {errs}")
check(float(x4[0]) == N and float(x4[-1]) == N, f"M-3: {N} replays correct while memory is freed ({float(x4[0])})")
y5 = torch.ones(1 << 22, device=dev); z5 = torch.empty_like(y5); g5 = torch.cuda.CUDAGraph()
s4.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s4):
    g5.capture_begin(); z5.copy_(y5 * 5); g5.capture_end()
torch.cuda.synchronize(); z5.zero_(); torch.cuda.synchronize()
g5.replay(); del g5; torch.cuda.empty_cache(); torch.cuda.synchronize()
check(float(z5[0]) == 5.0 and float(z5[-1]) == 5.0, "M-3: a graph destroyed right after its replay")

# ---- Events: external records replay ---------------------------------------------------------------------------
a6 = torch.randn(10240000, device=dev); b6 = torch.rand_like(a6)
g6 = torch.cuda.CUDAGraph(); start = torch.cuda.Event(enable_timing=True, external=True)
end = torch.cuda.Event(enable_timing=True, external=True)
s6 = torch.cuda.Stream(); s6.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s6):
    g6.capture_begin(); start.record(); c6 = a6 + b6; end.record(); g6.capture_end()
torch.cuda.current_stream().wait_stream(s6); torch.cuda.synchronize()
g6.replay(); torch.cuda.synchronize()
ms = start.elapsed_time(end)
check(ms > 0 and torch.allclose(c6, a6 + b6), f"external events time a replayed graph ({ms} ms)")

# ---- M-4 and hand-built event nodes (C++) ------------------------------------------------------------------------
SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>
extern __shared__ float dyn[];
__global__ void big_smem(float *out, int n) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) dyn[i] = (float)i;
  __syncthreads();
  float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += dyn[n - 1 - i];
  atomicAdd(out, s);
}
__global__ void addone(float *p) { p[threadIdx.x] += 1; }
__global__ void spin(float *p, int iters) { float v = p[threadIdx.x]; for (int i = 0; i < iters; i++) v = v * 1.0000001f + 1e-7f; p[threadIdx.x] = v; }
static std::vector<std::string> fails; static int nchecks;
#define EXPECT(c, what) do { nchecks++; if (!(c)) fails.push_back(what); } while (0)
std::vector<std::string> run() {
  fails.clear(); nchecks = 0;
  float *out, *p; cudaMalloc(&out, 4); cudaMalloc(&p, 1024); cudaMemset(p, 0, 1024);
  const int bytes = 96 * 1024, n = bytes / 4;
  const float want = (float)((double)n * (n - 1) / 2);
  EXPECT(cudaFuncSetAttribute(big_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess, "96 KB dynamic shared memory allowed");
  cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  cudaGraph_t g; cudaGraphExec_t ex;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
  cudaMemsetAsync(out, 0, 4, s); big_smem<<<1, 256, bytes, s>>>(out, n);
  EXPECT(cudaStreamEndCapture(s, &g) == cudaSuccess && cudaGraphInstantiate(&ex, g, 0) == cudaSuccess, "capture with 96 KB dynamic smem");
  for (int k = 0; k < 3; k++) cudaGraphLaunch(ex, s);
  cudaStreamSynchronize(s);
  float h = 0; cudaMemcpy(&h, out, 4, cudaMemcpyDeviceToHost);
  EXPECT(h == want, "replayed kernel used its 96 KB of dynamic shared memory");
  size_t nn = 0; cudaGraphGetNodes(g, nullptr, &nn);
  std::vector<cudaGraphNode_t> nodes(nn); cudaGraphGetNodes(g, nodes.data(), &nn);
  bool saw = false;
  for (size_t i = 0; i < nn; i++) {
    cudaGraphNodeType t; cudaGraphNodeGetType(nodes[i], &t);
    if (t != cudaGraphNodeTypeKernel) continue;
    saw = true;
    cudaKernelNodeParams kp = {};
    EXPECT(cudaGraphKernelNodeGetParams(nodes[i], &kp) == cudaSuccess && kp.func == (void *)big_smem &&
           kp.sharedMemBytes == (unsigned)bytes && kp.blockDim.x == 256 && kp.kernelParams &&
           *(float **)kp.kernelParams[0] == out && *(int *)kp.kernelParams[1] == n, "GetParams on a captured kernel node");
    cudaKernelNodeAttrValue v = {};
    EXPECT(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &v) == cudaSuccess &&
           v.clusterDim.x == 1 && v.clusterDim.y == 1 && v.clusterDim.z == 1, "default cluster dimension 1x1x1");
  }
  EXPECT(saw, "captured graph has a kernel node");
  cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
  // launch attributes inside a capture
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(1); cfg.blockDim = dim3(256); cfg.stream = s;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributePriority; at[0].val.priority = 0; cfg.attrs = at; cfg.numAttrs = 1;
  void *args[] = {&p};
  cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
  cudaError_t le = cudaLaunchKernelExC(&cfg, (const void *)addone, args);
  EXPECT(le == cudaSuccess && cudaStreamEndCapture(s, &g) == cudaSuccess, "cudaLaunchKernelExC with attributes in a capture");
  cudaGraphInstantiate(&ex, g, 0); cudaGraphLaunch(ex, s); cudaGraphLaunch(ex, s); cudaStreamSynchronize(s);
  cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
  float hp = 0; cudaMemcpy(&hp, p, 4, cudaMemcpyDeviceToHost);
  EXPECT(hp == 2.0f, "attributed launch replayed twice");
  // attributes on hand-built nodes
  cudaGraphCreate(&g, 0);
  cudaKernelNodeParams kp = {}; kp.func = (void *)addone; kp.gridDim = dim3(1); kp.blockDim = dim3(256); kp.kernelParams = args;
  cudaGraphNode_t kn, kn2; cudaGraphAddKernelNode(&kn, g, nullptr, 0, &kp); cudaGraphAddKernelNode(&kn2, g, &kn, 1, &kp);
  cudaKernelNodeAttrValue v = {}; v.priority = -1;
  EXPECT(cudaGraphKernelNodeSetAttribute(kn, cudaLaunchAttributePriority, &v) == cudaSuccess, "set priority");
  cudaKernelNodeAttrValue r = {}; cudaGraphKernelNodeGetAttribute(kn, cudaLaunchAttributePriority, &r);
  EXPECT(r.priority == -1, "priority reads back");
  EXPECT(cudaGraphKernelNodeCopyAttributes(kn2, kn) == cudaSuccess, "copy attributes");
  r = {}; cudaGraphKernelNodeGetAttribute(kn2, cudaLaunchAttributePriority, &r);
  EXPECT(r.priority == -1, "copied priority reads back");
  v = {}; v.cooperative = 1;
  EXPECT(cudaGraphKernelNodeSetAttribute(kn, cudaLaunchAttributeCooperative, &v) == cudaErrorNotSupported, "cooperative refused");
  v = {}; v.clusterDim.x = 2; v.clusterDim.y = 1; v.clusterDim.z = 1;
  EXPECT(cudaGraphKernelNodeSetAttribute(kn, cudaLaunchAttributeClusterDimension, &v) == cudaErrorNotSupported, "clusters refused");
  cudaGetLastError();
  cudaKernelNodeParams got = {};
  EXPECT(cudaGraphKernelNodeGetParams(kn, &got) == cudaSuccess && got.func == (void *)addone &&
         cudaGraphKernelNodeSetParams(kn2, &got) == cudaSuccess, "GetParams output feeds SetParams");
  // event record and wait nodes: start -> spin -> end, timed after replay
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaGraphNode_t r0, ks, r1, w;
  float *q; cudaMalloc(&q, 1024); cudaMemset(q, 0, 1024);
  int iters = 200000; void *sargs[] = {&q, &iters};
  cudaKernelNodeParams sp = {}; sp.func = (void *)spin; sp.gridDim = dim3(1); sp.blockDim = dim3(256); sp.kernelParams = sargs;
  EXPECT(cudaGraphAddEventRecordNode(&r0, g, &kn2, 1, e0) == cudaSuccess, "add event record node");
  cudaGraphAddKernelNode(&ks, g, &r0, 1, &sp);
  EXPECT(cudaGraphAddEventRecordNode(&r1, g, &ks, 1, e1) == cudaSuccess, "add second event record node");
  EXPECT(cudaGraphAddEventWaitNode(&w, g, &r1, 1, e1) == cudaSuccess, "add event wait node");
  cudaGraphNodeType ty; cudaGraphNodeGetType(r0, &ty);
  EXPECT(ty == cudaGraphNodeTypeEventRecord, "event record node type");
  cudaGraphNodeGetType(w, &ty);
  EXPECT(ty == cudaGraphNodeTypeWaitEvent, "event wait node type");
  cudaEvent_t back = nullptr; cudaGraphEventRecordNodeGetEvent(r1, &back);
  EXPECT(back == e1, "event record node returns its event");
  cudaGraphExec_t ex2;
  EXPECT(cudaGraphInstantiate(&ex2, g, 0) == cudaSuccess, "instantiate graph with event nodes");
  cudaGraphLaunch(ex2, s); cudaStreamSynchronize(s);
  float ms = -1; cudaError_t te = cudaEventElapsedTime(&ms, e0, e1);
  EXPECT(te == cudaSuccess && ms > 0, "hand-built event nodes time the kernel between them");
  hp = 0; cudaMemcpy(&hp, p, 4, cudaMemcpyDeviceToHost);
  EXPECT(hp == 4.0f, "hand-built kernel nodes ran (addone twice)");
  cudaGraphExecDestroy(ex2); cudaGraphDestroy(g);
  cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(q);
  cudaStreamDestroy(s); cudaFree(out); cudaFree(p);
  fails.insert(fails.begin(), std::to_string(nchecks));
  return fails;
}
"""
ext = load_inline("graph_runtime_check", "std::vector<std::string> run();", cuda_sources=SRC, functions=["run"],
                  extra_cuda_cflags=["-O3"], build_directory=os.environ.get("EXT_BUILD") or None, verbose=False)
result = ext.run()
n, failures = int(result[0]), result[1:]
checks += n
assert not failures, failures
print(f"Graph runtime (threads, frees during replay, kernel attributes, event nodes): {checks} checks passed")
