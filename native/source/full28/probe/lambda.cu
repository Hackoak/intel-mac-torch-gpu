// Toolchain probe: Clang compiles host (Mach-O) and device (NVPTX) from one
// source, so template/lambda kernel names agree on both sides.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define GPU_LAMBDA __host__ __device__
#define CHECK(x) do { auto e = (x); if (e) { printf("FAIL %s -> %d (%s)\n", #x, int(e), cudaGetErrorString(cudaError_t(e))); exit(1); } } while (0)

struct Offsets { int64_t base; int64_t stride[3]; float scale; };  // >32-bit, by value

template <class F>
__global__ void apply(int64_t n, const float *x, float *y, Offsets o, F f) {
  extern __shared__ float tile[];
  int64_t i = (int64_t(blockIdx.y) * gridDim.x + blockIdx.x) * (blockDim.x * blockDim.y) +
              threadIdx.y * blockDim.x + threadIdx.x;
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  tile[t] = i < n ? x[o.base + i * o.stride[0]] : 0.f;
  __syncthreads();
  if (i < n) y[i] = f(tile[t]) * o.scale;
}

// ATen passes OffsetCalculator/ReduceOp-style structs of up to ~2 KiB by value.
struct Big { uint32_t w[1020]; };  // 4080 bytes
__global__ void big_arg(Big b, uint32_t seed, unsigned *bad) {
  for (int i = threadIdx.x; i < 1020; i += blockDim.x)
    if (b.w[i] != seed * 2654435761u + uint32_t(i)) atomicAdd(bad, 1u);
}

int main() {
  const int64_t n = (1 << 20) + 77;
  std::vector<float> hx(n), hy(n);
  for (int64_t i = 0; i < n; ++i) hx[i] = float((i * 2654435761u) % 20001) / 1000.f - 10.f;
  float *dx, *dy;
  CHECK(cudaMalloc(&dx, n * 4)); CHECK(cudaMalloc(&dy, n * 4));
  CHECK(cudaMemcpy(dx, hx.data(), n * 4, cudaMemcpyHostToDevice));
  Offsets o{0, {1, 0, 0}, 0.5f};
  auto silu = [] GPU_LAMBDA(float v) { return v / (1.f + expf(-v)); };
  dim3 block(32, 8), grid(64, unsigned((n + 64 * 256 - 1) / (64 * 256)));
  apply<<<grid, block, block.x * block.y * sizeof(float)>>>(n, dx, dy, o, silu);
  CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(hy.data(), dy, n * 4, cudaMemcpyDeviceToHost));
  double worst = 0;
  for (int64_t i = 0; i < n; ++i) worst = fmax(worst, fabs(hy[i] - 0.5 * hx[i] / (1 + exp(-double(hx[i])))));
  printf("%s lambda SiLU %lld values grid %ux%u block 32x8 dyn smem 1 KiB, max error %.3g\n",
         worst < 1e-5 ? "PASS" : "FAIL", (long long)n, grid.x, grid.y, worst);

  {
    Big b; const uint32_t seed = 12345;
    for (int i = 0; i < 1020; ++i) b.w[i] = seed * 2654435761u + uint32_t(i);
    unsigned *dbad, hbad = 1; CHECK(cudaMalloc(&dbad, 4)); CHECK(cudaMemset(dbad, 0, 4));
    big_arg<<<1, 128>>>(b, seed, dbad);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(&hbad, dbad, 4, cudaMemcpyDeviceToHost));
    printf("%s %zu-byte by-value kernel argument, %u mismatched words\n", hbad ? "FAIL" : "PASS", sizeof(Big), hbad);
    cudaFree(dbad);
  }
  const int m = 1024;
  std::vector<float> a(m * m), c(m * m), ref(m * m, 0.f);
  for (int64_t i = 0; i < m * m; ++i) a[i] = float((i * 7919) % 2001) / 1000.f - 1.f;
  float *da, *dc;
  CHECK(cudaMalloc(&da, m * m * 4)); CHECK(cudaMalloc(&dc, m * m * 4));
  CHECK(cudaMemcpy(da, a.data(), m * m * 4, cudaMemcpyHostToDevice));
  cublasHandle_t h; CHECK(cublasCreate(&h));
  float one = 1, zero = 0;
  CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, da, m, da, m, &zero, dc, m));
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(c.data(), dc, m * m * 4, cudaMemcpyDeviceToHost));
  for (int j = 0; j < m; ++j) for (int k = 0; k < m; ++k) { float b = a[j * m + k];
    for (int i = 0; i < m; ++i) ref[j * m + i] += a[k * m + i] * b; }
  double merr = 0, mag = 0;
  for (int i = 0; i < m * m; ++i) { merr = fmax(merr, fabs(c[i] - ref[i])); mag = fmax(mag, fabs(ref[i])); }
  printf("%s cublasSgemm 1024x1024, max abs error %.3g (max |ref| %.3g)\n", merr < 1e-3 * mag ? "PASS" : "FAIL", merr, mag);
  CHECK(cublasDestroy(h)); cudaFree(dx); cudaFree(dy); cudaFree(da); cudaFree(dc);
  return 0;
}
