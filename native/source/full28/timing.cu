// GPU timestamps for cudaEventElapsedTime. The TinyGPU driver's events are
// timeline values with no time attached, so a timed event (created without
// cudaEventDisableTiming) also launches a one-thread kernel on the recording
// stream that stores %globaltimer (nanoseconds) in an 8-byte device buffer.
// Untimed events, PyTorch's default, cost nothing extra.
#include <cuda_runtime_api.h>
#include <mutex>
#include <unordered_map>

namespace {
__global__ void stamp(unsigned long long *out) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *out = t;
}
struct Stamp {
  unsigned long long *dev = nullptr;
  bool recorded = false;
};
std::mutex lock;
std::unordered_map<cudaEvent_t, Stamp> &stamps() {
  static auto *m = new std::unordered_map<cudaEvent_t, Stamp>;
  return *m;
}
} // namespace

extern "C" void tiny_capture_internal(int);  // graph.c (dnn/capture.inc)
extern "C" cudaError_t tinycudart_timing_created(cudaEvent_t e, unsigned flags) {
  if (flags & cudaEventDisableTiming) return cudaSuccess;
  Stamp s;
  tiny_capture_internal(1);  // not the caller's allocation, even inside a capture
  cudaError_t r = cudaMalloc((void **)&s.dev, sizeof(unsigned long long));
  tiny_capture_internal(0);
  if (r != cudaSuccess) {
    cudaGetLastError(); // leave no sticky error; elapsed time will report it
    return cudaSuccess;
  }
  std::lock_guard<std::mutex> g(lock);
  stamps()[e] = s;
  return cudaSuccess;
}

extern "C" void tinycudart_timing_record(cudaEvent_t e, cudaStream_t s) {
  unsigned long long *dev = nullptr;
  {
    std::lock_guard<std::mutex> g(lock);
    auto it = stamps().find(e);
    if (it == stamps().end()) return;
    it->second.recorded = true;
    dev = it->second.dev;
  }
  stamp<<<1, 1, 0, s>>>(dev);
}

extern "C" void tinycudart_timing_destroy(cudaEvent_t e) {
  unsigned long long *dev = nullptr;
  {
    std::lock_guard<std::mutex> g(lock);
    auto it = stamps().find(e);
    if (it == stamps().end()) return;
    dev = it->second.dev;
    stamps().erase(it);
  }
  cudaFree(dev);
}

extern "C" cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end) {
  if (!ms) return cudaErrorInvalidValue;
  Stamp a, b;
  {
    std::lock_guard<std::mutex> g(lock);
    auto ia = stamps().find(start), ib = stamps().find(end);
    if (ia == stamps().end() || ib == stamps().end()) return cudaErrorInvalidResourceHandle;
    a = ia->second;
    b = ib->second;
  }
  if (!a.recorded || !b.recorded) return cudaErrorInvalidResourceHandle;
  if (cudaError_t r = cudaEventQuery(end); r != cudaSuccess) return r; // NotReady until done
  if (cudaError_t r = cudaEventQuery(start); r != cudaSuccess) return r;
  unsigned long long ta = 0, tb = 0;
  if (cudaMemcpy(&ta, a.dev, sizeof ta, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(&tb, b.dev, sizeof tb, cudaMemcpyDeviceToHost) != cudaSuccess)
    return cudaErrorUnknown;
  *ms = (float)((double)(long long)(tb - ta) / 1e6);
  return cudaSuccess;
}
