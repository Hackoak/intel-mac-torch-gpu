"""P2.7 27-C: CUDA graphs built by hand.

A small CUDA extension (load_inline) builds graphs with the runtime's graph
construction API and checks the results on the GPU: memset, kernel and memcpy
nodes in a diamond; dependencies that run nodes in a different order than they
were created; child graphs; cudaStreamBeginCaptureToGraph between hand-built
nodes; executable and graph-level kernel parameter updates; node queries;
cudaGraphClone; cudaGraphDestroyNode; cycle rejection; an unsupported memset
pattern; and 100 replays.
"""

import os

import torch
from torch.utils.cpp_extension import load_inline

SOURCE = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <string>
#include <vector>

__global__ void addk(float *p, float v, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += v; }
__global__ void mulk(float *p, float v, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] *= v; }
__global__ void axpy(const float *x, float *y, float a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] += a * x[i]; }

static std::vector<std::string> fails;
static int checks = 0;
#define EXPECT(c, what) do { checks++; if (!(c)) fails.push_back(what); } while (0)
#define OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { fails.push_back(std::string(#call) + ": " + cudaGetErrorString(e_)); return; } } while (0)

static const int N = 1024;
template <class K, class... A> cudaKernelNodeParams kp(K kernel, void **args) {
  cudaKernelNodeParams p = {};
  p.func = (void *)kernel; p.gridDim = dim3((N + 255) / 256); p.blockDim = dim3(256); p.kernelParams = args;
  return p;
}
static std::vector<float> get(float *d) { std::vector<float> h(N); cudaMemcpy(h.data(), d, N * 4, cudaMemcpyDeviceToHost); return h; }
static bool all(const std::vector<float> &v, float x) { for (float a : v) if (a != x) return false; return true; }

static void run() {
  float *x, *y, *z, *w;
  OK(cudaMalloc(&x, N * 4)); OK(cudaMalloc(&y, N * 4)); OK(cudaMalloc(&z, N * 4)); OK(cudaMalloc(&w, N * 4));
  OK(cudaMemset(y, 0, N * 4)); OK(cudaMemset(w, 0, N * 4));
  int n = N; float one = 1, three = 3, two = 2, five = 5;
  // 1. Diamond: memset x; x += 1; x *= 3; then both y += 2x and z = copy(x).
  cudaGraph_t g; OK(cudaGraphCreate(&g, 0));
  cudaMemsetParams ms = {}; ms.dst = x; ms.value = 0; ms.elementSize = 4; ms.width = N; ms.height = 1;
  cudaGraphNode_t nset, nadd, nmul, naxpy, ncopy;
  OK(cudaGraphAddMemsetNode(&nset, g, nullptr, 0, &ms));
  void *aadd[] = {&x, &one, &n}; cudaKernelNodeParams padd = kp(addk, aadd);
  OK(cudaGraphAddKernelNode(&nadd, g, &nset, 1, &padd));
  void *amul[] = {&x, &three, &n}; cudaKernelNodeParams pmul = kp(mulk, amul);
  OK(cudaGraphAddKernelNode(&nmul, g, &nadd, 1, &pmul));
  void *aaxpy[] = {&x, &y, &two, &n}; cudaKernelNodeParams paxpy = kp(axpy, aaxpy);
  OK(cudaGraphAddKernelNode(&naxpy, g, &nmul, 1, &paxpy));
  OK(cudaGraphAddMemcpyNode1D(&ncopy, g, &nmul, 1, z, x, N * 4, cudaMemcpyDeviceToDevice));
  cudaGraphExec_t ex; OK(cudaGraphInstantiate(&ex, g, 0));
  OK(cudaGraphLaunch(ex, 0)); OK(cudaDeviceSynchronize());
  EXPECT(all(get(x), 3) && all(get(y), 6) && all(get(z), 3), "diamond results");
  for (int r = 0; r < 100; r++) OK(cudaGraphLaunch(ex, 0));
  OK(cudaDeviceSynchronize());
  EXPECT(all(get(x), 3) && all(get(y), 606), "100 replays");
  // Queries.
  size_t cnt = 0; OK(cudaGraphGetNodes(g, nullptr, &cnt)); EXPECT(cnt == 5, "GetNodes count");
  size_t roots = 0; OK(cudaGraphGetRootNodes(g, nullptr, &roots)); EXPECT(roots == 1, "one root");
  size_t deps = 0; OK(cudaGraphNodeGetDependencies(naxpy, nullptr, &deps)); EXPECT(deps == 1, "axpy has one dependency");
  cudaGraphNodeType t; OK(cudaGraphNodeGetType(ncopy, &t)); EXPECT(t == cudaGraphNodeTypeMemcpy, "memcpy node type");
  OK(cudaGraphNodeGetType(nset, &t)); EXPECT(t == cudaGraphNodeTypeMemset, "memset node type");
  // 2. Executable parameter update: x += 5 instead of 1 -> x = (0 + 5) * 3 = 15.
  void *aadd5[] = {&x, &five, &n}; cudaKernelNodeParams padd5 = kp(addk, aadd5);
  OK(cudaGraphExecKernelNodeSetParams(ex, nadd, &padd5));
  OK(cudaGraphLaunch(ex, 0)); OK(cudaDeviceSynchronize());
  EXPECT(all(get(x), 15), "exec kernel params update");
  // 3. Clone keeps the graph-level parameters (x += 1): x = 3.
  cudaGraph_t gc; OK(cudaGraphClone(&gc, g));
  cudaGraphExec_t exc; OK(cudaGraphInstantiate(&exc, gc, 0));
  OK(cudaGraphLaunch(exc, 0)); OK(cudaDeviceSynchronize());
  EXPECT(all(get(x), 3), "clone");
  // 4. Graph-level update then a fresh instantiation.
  OK(cudaGraphKernelNodeSetParams(nadd, &padd5));
  cudaGraphExec_t ex2; OK(cudaGraphInstantiate(&ex2, g, 0));
  OK(cudaGraphLaunch(ex2, 0)); OK(cudaDeviceSynchronize());
  EXPECT(all(get(x), 15), "graph kernel params update");
  // 5. Order from dependencies, not creation: created mul then add, with add -> mul: (0 + 1) * 3 = 3.
  cudaGraph_t g2; OK(cudaGraphCreate(&g2, 0));
  cudaGraphNode_t m2, a2, s2;
  OK(cudaGraphAddKernelNode(&m2, g2, nullptr, 0, &pmul));
  OK(cudaGraphAddKernelNode(&a2, g2, nullptr, 0, &padd));
  OK(cudaGraphAddMemsetNode(&s2, g2, nullptr, 0, &ms));
  OK(cudaGraphAddDependencies(g2, &s2, &a2, 1));
  OK(cudaGraphAddDependencies(g2, &a2, &m2, 1));
  cudaGraphExec_t e2; OK(cudaGraphInstantiate(&e2, g2, 0));
  OK(cudaGraphLaunch(e2, 0)); OK(cudaDeviceSynchronize());
  EXPECT(all(get(x), 3), "dependency order beats creation order");
  // 6. Cycle is rejected; removing the back edge fixes it.
  OK(cudaGraphAddDependencies(g2, &m2, &s2, 1));
  cudaGraphExec_t bad = nullptr;
  EXPECT(cudaGraphInstantiate(&bad, g2, 0) != cudaSuccess, "cycle rejected");
  cudaGetLastError();
  OK(cudaGraphRemoveDependencies(g2, &m2, &s2, 1));
  OK(cudaGraphInstantiate(&bad, g2, 0)); OK(cudaGraphExecDestroy(bad));
  // 7. Child graphs: two copies of (w += 5) -> w = 10.
  cudaGraph_t child; OK(cudaGraphCreate(&child, 0));
  void *aw[] = {&w, &five, &n}; cudaKernelNodeParams pw = kp(addk, aw); cudaGraphNode_t cw;
  OK(cudaGraphAddKernelNode(&cw, child, nullptr, 0, &pw));
  cudaGraph_t parent; OK(cudaGraphCreate(&parent, 0));
  cudaGraphNode_t c1, c2;
  OK(cudaGraphAddChildGraphNode(&c1, parent, nullptr, 0, child));
  OK(cudaGraphAddChildGraphNode(&c2, parent, &c1, 1, child));
  OK(cudaGraphNodeGetType(c1, &t)); EXPECT(t == cudaGraphNodeTypeGraph, "child node type");
  cudaGraphExec_t ep; OK(cudaGraphInstantiate(&ep, parent, 0));
  OK(cudaGraphLaunch(ep, 0)); OK(cudaDeviceSynchronize());
  EXPECT(all(get(w), 10), "child graphs");
  // 8. Capture into a graph between hand-built nodes: memset, capture (x += 1; x *= 3), then y += 2x.
  OK(cudaMemset(y, 0, N * 4));
  cudaGraph_t g3; OK(cudaGraphCreate(&g3, 0));
  cudaGraphNode_t s3;
  OK(cudaGraphAddMemsetNode(&s3, g3, nullptr, 0, &ms));
  cudaStream_t st; OK(cudaStreamCreate(&st));
  OK(cudaStreamBeginCaptureToGraph(st, g3, &s3, nullptr, 1, cudaStreamCaptureModeRelaxed));
  addk<<<(N + 255) / 256, 256, 0, st>>>(x, 1, N);
  mulk<<<(N + 255) / 256, 256, 0, st>>>(x, 3, N);
  cudaGraph_t same = nullptr; OK(cudaStreamEndCapture(st, &same));
  EXPECT(same == g3, "capture-to-graph returns the same graph");
  size_t n3 = 0; OK(cudaGraphGetNodes(g3, nullptr, &n3));
  std::vector<cudaGraphNode_t> nodes3(n3); OK(cudaGraphGetNodes(g3, nodes3.data(), &n3));
  cudaGraphNode_t a3;
  OK(cudaGraphAddKernelNode(&a3, g3, &nodes3.back(), 1, &paxpy));
  cudaGraphExec_t e3; OK(cudaGraphInstantiate(&e3, g3, 0));
  OK(cudaGraphLaunch(e3, st)); OK(cudaStreamSynchronize(st));
  EXPECT(all(get(x), 3) && all(get(y), 6), "capture to graph");
  // 9. A destroyed node no longer runs: drop the axpy -> y stays 6.
  OK(cudaGraphDestroyNode(a3));
  cudaGraphExec_t e4; OK(cudaGraphInstantiate(&e4, g3, 0));
  OK(cudaGraphLaunch(e4, st)); OK(cudaStreamSynchronize(st));
  EXPECT(all(get(y), 6), "destroyed node is not run");
  // 10. A memset pattern a byte fill cannot express is refused.
  cudaMemsetParams odd = ms; odd.value = 0x01020304;
  cudaGraphNode_t no;
  EXPECT(cudaGraphAddMemsetNode(&no, g3, nullptr, 0, &odd) == cudaErrorNotSupported, "unsupported memset pattern");
  cudaGetLastError();
  for (cudaGraphExec_t e : {ex, exc, ex2, e2, ep, e3, e4}) cudaGraphExecDestroy(e);
  for (cudaGraph_t gg : {g, gc, g2, child, parent, g3}) cudaGraphDestroy(gg);
  cudaStreamDestroy(st);
  cudaFree(x); cudaFree(y); cudaFree(z); cudaFree(w);
}

std::vector<std::string> run_graph_tests() {
  fails.clear(); checks = 0; run();
  fails.insert(fails.begin(), std::to_string(checks));
  return fails;
}
"""
CPP = "std::vector<std::string> run_graph_tests();"

ext = load_inline("graph_build_check", CPP, cuda_sources=SOURCE, functions=["run_graph_tests"],
                  build_directory=os.environ.get("EXT_BUILD") or None, verbose=False)
torch.zeros(1, device="cuda")
result = ext.run_graph_tests()
checks, failures = int(result[0]), result[1:]
assert not failures, failures
print(f"Hand-built CUDA graphs: {checks} checks passed")
