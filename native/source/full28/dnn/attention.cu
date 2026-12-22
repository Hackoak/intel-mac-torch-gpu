// Dense TinyDNN attention. One warp per query row. Online normalization
// keeps probabilities out of global memory. Backward recomputes the scores.
#include <cuda_runtime.h>
#include <cmath>
#include "attention_params.h"
#include <climits>
namespace {
__device__ float total(float value) {
  for (int off = 16; off; off >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, off);
  return value;
}
// Stateless per-score mask. PyTorch reserves one counter per score and
// saves the device seed and offset for backward and graph replay.
__device__ float keep_weight(const TinyAttentionParams &a, uint64_t index) {
  if (!a.dropout)
    return 1;
  if (a.dropout >= 1)
    return 0;
  uint64_t z =
      *a.seed + (uint64_t(*a.offset) + index + 1) * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  float u = ((z ^ (z >> 31)) >> 40) * 0x1p-24f;
  return u < a.dropout ? 0 : 1 / (1 - a.dropout);
}
template <bool backward>
__global__ void attention(int m, int n, int d, float scale, bool causal,
                          const float *q, const float *k, const float *v,
                          float *out, float *stats, const float *grad,
                          float *dq, float *dk, float *dv,
                          TinyAttentionParams opt) {
  int row = blockIdx.x, lane = threadIdx.x, head = row / m;
  float x[8] = {}, acc[8] = {}, g[8] = {};
  float delta = 0;
  for (int i = lane; i < d; i += 32) {
    int ix = row * d + i;
    x[i / 32] = q[ix];
  }
  int w = opt.width;
  if constexpr (backward) {
    for (int i = lane; i < w; i += 32) {
      int ix = row * w + i;
      g[i / 32] = grad[ix];
      delta += out[ix] * grad[ix];
    }
    delta = total(delta);
  }
  auto stride = opt.strides;
  int64_t bias_row = (head / opt.heads) * stride[0] +
                     (head % opt.heads) * stride[1] + (row % m) * stride[2];
  int end = causal ? min(n, row % m + 1) : n;
  float mx = -INFINITY, den = 0;
  for (int j = 0; j < end; j++) {
    int base = (head / opt.ratio * n + j) * d;
    int vb = (head / opt.value_ratio * n + j) * w;
    float dot = 0, dp = 0;
    for (int i = lane; i < d; i += 32) {
      dot += x[i / 32] * k[base + i];
    }
    float score = total(dot) * scale;
    if (opt.bias)
      score += opt.bias[bias_row + j * stride[3]];
    if (score == -INFINITY)
      continue;
    float keep = keep_weight(opt, uint64_t(row) * n + j);
    if constexpr (backward) {
      for (int i = lane; i < w; i += 32)
        dp += g[i / 32] * v[vb + i];
      float p = expf(score - stats[row]);
      float ds = p * (keep * total(dp) - delta) * scale;
      for (int i = lane; i < w; i += 32)
        atomicAdd(dv + vb + i, p * keep * g[i / 32]);
      for (int i = lane; i < d; i += 32) {
        acc[i / 32] += ds * k[base + i];
        atomicAdd(dk + base + i, ds * x[i / 32]);
      }
    } else {
      float next = fmaxf(mx, score), a = expf(mx - next),
            b = expf(score - next);
      den = den * a + b;
      mx = next;
      for (int i = lane; i < w; i += 32)
        acc[i / 32] = acc[i / 32] * a + b * keep * v[vb + i];
    }
  }
  if constexpr (!backward)
    if (!lane)
      stats[row] = mx + logf(den);
  for (int i = lane; i < (backward ? d : w); i += 32) {
    if constexpr (backward)
      dq[row * d + i] = acc[i / 32];
    else
      out[row * w + i] = den == 0 ? 0 : acc[i / 32] / den;
  }
}
} // namespace
extern "C" int tinyAttentionEx(cudaStream_t stream, int heads, int m, int n,
                               int d, float scale, int causal, const float *q,
                               const float *k, const float *v, float *out,
                               float *stats, const float *grad, float *dq,
                               float *dk, float *dv, TinyAttentionParams opt) {
  if (heads <= 0 || m <= 0 || n <= 0 || d <= 0 || d > 256 || opt.width <= 0 ||
      opt.width > 256 || opt.heads <= 0 || heads % opt.heads ||
      opt.ratio <= 0 || opt.heads % opt.ratio || opt.value_ratio <= 0 ||
      opt.heads % opt.value_ratio || !(opt.dropout >= 0 && opt.dropout <= 1) ||
      (opt.dropout && (!opt.seed || !opt.offset)) ||
      heads > INT_MAX / opt.width / (m > n ? m : n) ||
      heads > INT_MAX / d / (m > n ? m : n) || !q || !k || !v || !out ||
      !stats || !std::isfinite(scale))
    return cudaErrorInvalidValue;
  if (grad) {
    if (!dq || !dk || !dv)
      return cudaErrorInvalidValue;
    const size_t bytes = size_t(heads) * n * sizeof(float);
    auto status = cudaMemsetAsync(dk, 0, bytes / opt.ratio * d, stream);
    if (status != cudaSuccess)
      return status;
    status =
        cudaMemsetAsync(dv, 0, bytes / opt.value_ratio * opt.width, stream);
    if (status != cudaSuccess)
      return status;
    attention<true><<<heads * m, 32, 0, stream>>>(
        m, n, d, scale, causal, q, k, v, out, stats, grad, dq, dk, dv, opt);
  } else {
    attention<false><<<heads * m, 32, 0, stream>>>(
        m, n, d, scale, causal, q, k, v, out, stats, nullptr, nullptr, nullptr,
        nullptr, opt);
  }
  return cudaGetLastError();
}

extern "C" int tinyAttention(cudaStream_t stream, int heads, int m, int n,
                             int d, float scale, int causal, const float *q,
                             const float *k, const float *v, float *out,
                             float *stats, const float *grad, float *dq,
                             float *dk, float *dv) {
  TinyAttentionParams opt{};
  opt.width = d;
  opt.heads = heads;
  opt.ratio = opt.value_ratio = 1;
  return tinyAttentionEx(stream, heads, m, n, d, scale, causal, q, k, v, out,
                         stats, grad, dq, dk, dv, opt);
}
