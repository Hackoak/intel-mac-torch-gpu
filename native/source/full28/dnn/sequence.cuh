// GPU reference path for contiguous FP32 sequences. One independent log-space
// forward/backward recursion per sample, with blank class zero.
namespace {
__device__ float plusLog(float a, float b) {
  if (isinf(a) && a < 0)
    return b;
  if (isinf(b) && b < 0)
    return a;
  return fmaxf(a, b) + log1pf(expf(-fabsf(a - b)));
}
__global__ void ctcKernel(CTC p) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= p.batch)
    return;
  int L = p.lengths[n], T = p.inputs[n], C = p.classes, S = 2 * L + 1;
  int off = 0;
  for (int i = 0; i < n; i++)
    off += p.lengths[i];
  auto label = [&](int s) { return s % 2 ? p.labels[off + s / 2] : 0; };
  auto index = [&](int t, int c) { return (t * p.batch + n) * C + c; };
  float *base =
      p.scratch + size_t(n) * (p.steps * (size_t(C) + 2 * p.limit + 1) +
                               2 * (2 * p.limit + 1));
  float *alpha = base + size_t(p.steps) * C;
  float *beta = alpha + size_t(p.steps) * S;
  float *prev = beta + S;
  for (int t = 0; t < T; t++) {
    float high = -INFINITY, sum = 0;
    for (int c = 0; c < C; c++)
      high = fmaxf(high, p.logits[index(t, c)]);
    for (int c = 0; c < C; c++)
      sum += expf(p.logits[index(t, c)] - high);
    for (int c = 0; c < C; c++)
      base[t * C + c] = p.logits[index(t, c)] - high - logf(sum);
    for (int s = 0; s < S; s++) {
      float v = s <= 1 ? 0 : -INFINITY;
      if (t) {
        float *last = alpha + (t - 1) * S;
        v = last[s];
        if (s)
          v = plusLog(v, last[s - 1]);
        if (s >= 2 && label(s) != label(s - 2))
          v = plusLog(v, last[s - 2]);
      }
      alpha[t * S + s] = v + base[t * C + label(s)];
    }
  }
  float logp = T ? alpha[T * S - 1] : (L ? -INFINITY : 0);
  if (T && L)
    logp = plusLog(logp, alpha[T * S - 2]);
  p.costs[n] = -logp;
  if (!p.grad || (!isfinite(logp) && p.skip))
    return;
  for (int t = 0; t < p.steps; t++)
    for (int c = 0; c < C; c++)
      p.grad[index(t, c)] = t < T && isfinite(logp) ? expf(base[t * C + c]) : 0;
  if (!isfinite(logp))
    return;
  for (int s = 0; s < S; s++)
    beta[s] = s >= S - 2 ? 0 : -INFINITY;
  for (int t = T - 1; t >= 0; t--) {
    for (int s = 0; s < S; s++) {
      p.grad[index(t, label(s))] -= expf(alpha[t * S + s] + beta[s] - logp);
      auto term = [&](int j) { return beta[j] + base[t * C + label(j)]; };
      float v = term(s);
      if (s + 1 < S)
        v = plusLog(v, term(s + 1));
      if (s + 2 < S && label(s) != label(s + 2))
        v = plusLog(v, term(s + 2));
      prev[s] = v;
    }
    auto swap = beta;
    beta = prev;
    prev = swap;
  }
}
__global__ void seedState(unsigned long long *state, unsigned long long seed) {
  state[0] = seed;
  state[1] = 0;
}
__global__ void advanceState(unsigned long long *state, int n) {
  state[1] += n;
}
__global__ void dropoutStep(cudnnDropoutStruct d, int n, const float *src,
                            float *dst, unsigned char *mask, bool backward) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if (!backward) {
    bool keep = true;
    if (d.prob > 0) {
      // SplitMix64 with a contiguous, checkpointable counter per stream.
      unsigned long long v =
          d.state[0] + (d.state[1] + i + 1) * 0x9e3779b97f4a7c15ULL;
      v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
      v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
      v ^= v >> 31;
      keep = float(v >> 40) * 0x1p-24f >= d.prob;
    }
    mask[i] = keep;
  }
  dst[i] = mask[i] ? src[i] / (1 - d.prob) : 0;
}
} // namespace
cudnnStatus_t lossKernel(cudnnHandle_t h, CTC p) {
  ctcKernel<<<grid(p.batch), 256, 0, h->stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
cudnnStatus_t seedKernel(cudnnHandle_t h, unsigned long long *state,
                         unsigned long long seed) {
  seedState<<<1, 1, 0, h->stream>>>(state, seed);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
cudnnStatus_t dropoutKernel(cudnnHandle_t h, cudnnDropoutStruct d, int n,
                            const void *src, void *dst, void *mask, bool back) {
  dropoutStep<<<grid(n), 256, 0, h->stream>>>(
      d, n, (const float *)src, (float *)dst, (unsigned char *)mask, back);
  if (cudaGetLastError() != cudaSuccess)
    return CUDNN_STATUS_EXECUTION_FAILED;
  if (!back && d.prob > 0)
    advanceState<<<1, 1, 0, h->stream>>>(d.state, n);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
