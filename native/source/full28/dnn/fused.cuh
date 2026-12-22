// Elementwise pieces of the legacy cudnnFusedOps kernels (NCHW FP32).
namespace {
__global__ void fusedScaleBias(FusedElement p) {
  long long total = (long long)p.n * p.c * p.hw;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       i < total; i += (long long)blockDim.x * gridDim.x) {
    int c = i / p.hw % p.c;
    float v = p.x[i];
    if (p.scale)
      v *= p.scale[c];
    if (p.bias)
      v += p.bias[c];
    p.y[i] = p.relu ? fmaxf(v, 0.f) : v;
  }
}
// One block per channel. Accumulate in double so large batches stay exact.
__global__ void fusedStats(FusedElement p) {
  __shared__ double s1[256], s2[256];
  int c = blockIdx.x;
  double a = 0, b = 0;
  long long per = (long long)p.n * p.hw;
  for (long long i = threadIdx.x; i < per; i += blockDim.x) {
    long long n = i / p.hw, r = i % p.hw;
    double v = p.x[(n * p.c + c) * p.hw + r];
    a += v;
    b += v * v;
  }
  s1[threadIdx.x] = a;
  s2[threadIdx.x] = b;
  __syncthreads();
  for (int step = blockDim.x / 2; step; step /= 2) {
    if (threadIdx.x < step) {
      s1[threadIdx.x] += s1[threadIdx.x + step];
      s2[threadIdx.x] += s2[threadIdx.x + step];
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    p.sum[c] = float(s1[0]);
    p.sqsum[c] = float(s2[0]);
  }
}
__global__ void fusedFinalize(FusedElement p) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= p.c)
    return;
  double mean, var;
  if (p.training) {
    mean = p.sum[c] / p.count;
    var = fmax(p.sqsum[c] / p.count - mean * mean, 0.0);
  } else {
    mean = p.runMean[c];
    var = p.runVar[c];
  }
  double inv = 1 / sqrt(var + p.eps);
  double scale = p.bnScale ? p.bnScale[c] : 1, bias = p.bnBias ? p.bnBias[c] : 0;
  if (p.eqScale)
    p.eqScale[c] = float(scale * inv);
  if (p.eqBias)
    p.eqBias[c] = float(bias - mean * scale * inv);
  if (!p.training)
    return;
  if (p.savedMean)
    p.savedMean[c] = float(mean);
  if (p.savedInv)
    p.savedInv[c] = float(inv);
  double unbiased = p.count > 1 ? var * p.count / (p.count - 1) : var;
  if (p.runMean)
    p.runMean[c] = float((1 - p.factor) * p.runMean[c] + p.factor * mean);
  if (p.runVar)
    p.runVar[c] = float((1 - p.factor) * p.runVar[c] + p.factor * unbiased);
}
} // namespace

cudnnStatus_t fusedLaunch(cudaStream_t s, const FusedElement &p) {
  if (p.mode == 0) {
    long long total = (long long)p.n * p.c * p.hw;
    int blocks = int((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
    fusedScaleBias<<<blocks, 256, 0, s>>>(p);
  } else if (p.mode == 1)
    fusedStats<<<p.c, 256, 0, s>>>(p);
  else
    fusedFinalize<<<(p.c + 127) / 128, 128, 0, s>>>(p);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
