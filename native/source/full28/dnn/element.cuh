// Reference NCHW FP32 kernels. Each thread owns one destination element.
namespace {
__device__ int mapped(Shape x, int n, int c, int h, int w) {
  return (((x.n == 1 ? 0 : n) * x.c + (x.c == 1 ? 0 : c)) * x.h +
          (x.h == 1 ? 0 : h)) *
             x.w +
         (x.w == 1 ? 0 : w);
}
// Sum of squared (x - means) over the LRN window: n channels for
// cross-channel LRN, an n x n spatial window for divisive normalization.
__device__ float neighborhood(ElementArgs &p, int i, Shape x, bool spatial) {
  float total = 0;
  int w = i % x.w, h = i / x.w % x.h, stride = x.h * x.w;
  int channel = i / stride % x.c;
  for (int k = -(p.mode - 1) / 2; k <= p.mode / 2; k++)
    for (int l = spatial ? -(p.mode - 1) / 2 : 0; l <= (spatial ? p.mode / 2 : 0);
         l++) {
      int j;
      if (spatial) {
        if (h + k < 0 || h + k >= x.h || w + l < 0 || w + l >= x.w)
          continue;
        j = i + k * x.w + l;
      } else {
        if (channel + k < 0 || channel + k >= x.c)
          continue;
        j = i + k * stride;
      }
      float v = p.src[j] - (p.means ? p.means[j] : 0);
      total += v * v;
    }
  return p.offset + p.scale * total;
}
__global__ void elementKernel(ElementArgs p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  Shape x = p.x, y = p.y;
  if (i >= y.n * y.c * y.h * y.w)
    return;
  int w = i % y.w, h = i / y.w % y.h, c = i / y.w / y.h % y.c,
      n = i / y.w / y.h / y.c;
  float v = 0;
  using E = Element;
  switch (p.op) {
  case E::Fill:
    v = p.scale;
    break;
  case E::Scale:
    v = p.src[i];
    break;
  case E::Copy:
    v = p.src[mapped(x, n, c, h, w)];
    break;
  case E::Pad: {
    int a = n - p.pad[0], b = c - p.pad[1], r = h - p.pad[2], s = w - p.pad[3];
    if (a >= 0 && a < x.n && b >= 0 && b < x.c && r >= 0 && r < x.h && s >= 0 &&
        s < x.w)
      v = p.src[mapped(x, a, b, r, s)];
    break;
  }
  case E::Columns: {
    auto k = p.window;
    // Convolution mode (p.mode == 1) visits filter taps in mirrored order.
    int tr = c / k.kw % k.kh, ts = c % k.kw;
    if (p.mode == 1) {
      tr = k.kh - 1 - tr;
      ts = k.kw - 1 - ts;
    }
    int r = h * k.sh - k.ph + tr * p.pad[0], s = w * k.sw - k.pw + ts * p.pad[1];
    if (r >= 0 && r < x.h && s >= 0 && s < x.w)
      v = p.src[mapped(x, n, c / k.kw / k.kh, r, s)];
    break;
  }
  case E::Binary: {
    float a = p.src[i] * p.offset,
          b = p.rhs ? p.rhs[mapped(p.b, n, c, h, w)] * p.scale : 0;
    v = p.mode == 0   ? a + b
        : p.mode == 1 ? a * b
        : p.mode == 2 ? fminf(a, b)
        : p.mode == 3 ? fmaxf(a, b)
        : p.mode == 5 ? -a // CUDNN_OP_TENSOR_NOT: documented as negation of A
                      : sqrtf(a);
    if (p.propagate && (isnan(a) || isnan(b)))
      v = a + b;
    break;
  }
  case E::Reduce: {
    int count = 0, flat = -1, best = 0;
    v = p.mode == 1 || p.mode == 8 ? 1
        : p.mode == 2              ? INFINITY
        : p.mode == 3              ? -INFINITY
                                   : 0;
    for (int a = 0; a < x.n / y.n; a++)
      for (int b = 0; b < x.c / y.c; b++)
        for (int r = 0; r < x.h / y.h; r++)
          for (int s = 0; s < x.w / y.w; s++) {
            float z = p.src[mapped(x, n + a, c + b, h + r, w + s)];
            count++;
            flat++; // index relative to, and flattened over, reduced dims
            if (isnan(z)) {
              if (p.propagate)
                v = z;
              continue;
            }
            if (isnan(v))
              continue;
            switch (p.mode) {
            case 1:
              v *= z;
              break;
            case 2:
              if (z < v || flat == 0) {
                v = z;
                best = flat;
              }
              break;
            case 3:
              if (z > v || flat == 0) {
                v = z;
                best = flat;
              }
              break;
            case 8: // MUL_NO_ZEROS
              if (z != 0)
                v *= z;
              break;
            case 4:
              v = fmaxf(fabsf(z), v);
              break;
            case 6:
              v += fabsf(z);
              break;
            case 7:
              v += z * z;
              break;
            default:
              v += z;
            }
          }
    if (p.mode == 5)
      v /= count;
    if (p.mode == 7)
      v = sqrtf(v);
    if (p.indices)
      p.indices[i] = unsigned(best);
    break;
  }
  case E::Activation:
  case E::ActivationGrad: {
    float a = p.src[i];
    bool grad = p.op == E::ActivationGrad;
    float q = 1.f / (1.f + expf(-p.scale * a));
    switch (p.mode) {
    case CUDNN_ACTIVATION_RELU:
      v = grad ? float(a > 0) : fmaxf(a, 0.f);
      break;
    case CUDNN_ACTIVATION_SIGMOID:
      v = grad ? q * (1 - q) : q;
      break;
    case CUDNN_ACTIVATION_TANH:
      v = grad ? 1 - tanhf(a) * tanhf(a) : tanhf(a);
      break;
    case CUDNN_ACTIVATION_SWISH:
      v = grad ? q * (1 + p.scale * a * (1 - q)) : a * q;
      break;
    case CUDNN_ACTIVATION_CLIPPED_RELU:
      v = grad ? float(a > 0 && a <= p.offset) : fminf(p.offset, fmaxf(0.f, a));
      break;
    case CUDNN_ACTIVATION_ELU:
      v = a > 0 ? (grad ? 1 : a) : p.offset * (expf(a) - (grad ? 0 : 1));
      break;
    default:
      v = grad ? 1 : a;
    }
    if (grad)
      v *= p.rhs[i];
    if (p.propagate && isnan(a))
      v = a;
    break;
  }
  case E::Softmax:
  case E::SoftmaxGrad: {
    int stride = p.scale == 1 ? x.h * x.w : 1,
        len = p.scale == 1 ? x.c : x.c * x.h * x.w;
    int start = i - (i / stride % len) * stride;
    float m = -INFINITY, sum = 0;
    bool log = p.mode == CUDNN_SOFTMAX_LOG;
    if (p.op == E::Softmax) {
      for (int k = 0; k < len; k++)
        m = fmaxf(m, p.src[start + k * stride]);
      for (int k = 0; k < len; k++)
        sum += expf(p.src[start + k * stride] - m);
      v = log ? p.src[i] - m - logf(sum) : expf(p.src[i] - m) / sum;
    } else {
      for (int k = 0; k < len; k++) {
        int j = start + k * stride;
        sum += p.rhs[j] * (log ? 1 : p.src[j]);
      }
      v = log ? p.rhs[i] - expf(p.src[i]) * sum : p.src[i] * (p.rhs[i] - sum);
    }
    break;
  }
  case E::Pool:
  case E::PoolGrad: {
    auto k = p.window;
    bool grad = p.op == E::PoolGrad;
    Shape in = grad ? y : x, out = grad ? x : y;
    int r0 = grad ? max(0, (h + k.ph - k.kh + k.sh) / k.sh) : h,
        r1 = grad ? min(out.h - 1, (h + k.ph) / k.sh) : h;
    int s0 = grad ? max(0, (w + k.pw - k.kw + k.sw) / k.sw) : w,
        s1 = grad ? min(out.w - 1, (w + k.pw) / k.sw) : w;
    bool average = k.mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ||
                   k.mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
    for (int r = r0; r <= r1; r++)
      for (int s = s0; s <= s1; s++) {
        float best = -INFINITY, sum = 0;
        int pos = -1, count = 0;
        for (int a = 0; a < k.kh; a++)
          for (int b = 0; b < k.kw; b++) {
            int u = r * k.sh - k.ph + a, t = s * k.sw - k.pw + b;
            if (u < 0 || u >= in.h || t < 0 || t >= in.w)
              continue;
            int j = mapped(in, n, c, u, t);
            count++;
            if (average) {
              if (!grad)
                sum += p.src[j];
            } else if (p.src[j] > best || (pos < 0 && !isnan(p.src[j]))) {
              pos = j;
              best = p.src[j];
            }
          }
        if (average) {
          float div = k.mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING
                          ? float(k.kh * k.kw)
                          : float(count);
          if (!grad)
            v = sum / div;
          else
            v += p.rhs[mapped(out, n, c, r, s)] / div;
        } else if (!grad)
          v = best;
        else if (pos == i)
          v += p.rhs[mapped(out, n, c, r, s)];
      }
    break;
  }
  default: {
    bool grad = p.op == E::LRNGrad || p.op == E::DivGrad;
    bool spatial = p.op == E::Div || p.op == E::DivGrad;
    int stride = x.h * x.w;
    float a = p.src[i] - (p.means ? p.means[i] : 0);
    float base = neighborhood(p, i, x, spatial);
    v = powf(base, -p.power) * (grad ? p.rhs[i] : a);
    if (grad) {
      for (int k = -p.mode / 2; k <= (p.mode - 1) / 2; k++)
        for (int l = spatial ? -p.mode / 2 : 0;
             l <= (spatial ? (p.mode - 1) / 2 : 0); l++) {
          int j;
          if (spatial) {
            if (h + k < 0 || h + k >= x.h || w + l < 0 || w + l >= x.w)
              continue;
            j = i + k * x.w + l;
          } else {
            if (c + k < 0 || c + k >= x.c)
              continue;
            j = i + k * stride;
          }
          v -= 2 * p.power * p.scale * a * p.rhs[j] *
               (p.src[j] - (p.means ? p.means[j] : 0)) *
               powf(neighborhood(p, j, x, spatial), -p.power - 1);
        }
      if (p.dm)
        store(p.dm + i, -v, p.alpha, p.beta);
    }
  }
  }
  store(p.dst + i, v, p.alpha, p.beta);
}
} // namespace
namespace {
struct Pool3 {
  cudnnPoolingStruct k;
  int x[5], y[5];
  const float *src, *dy;
  float *dst;
  float alpha, beta;
  bool grad;
};
// One thread per destination element: outputs forward, inputs backward.
__global__ void pool3dKernel(Pool3 p) {
  const int *in = p.x, *out = p.y;
  long long total = 1LL * (p.grad ? in : out)[0] * (p.grad ? in : out)[1] *
                    (p.grad ? in : out)[2] * (p.grad ? in : out)[3] *
                    (p.grad ? in : out)[4];
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  const int *dims = p.grad ? in : out;
  int w = i % dims[4], h = i / dims[4] % dims[3], d = i / dims[4] / dims[3] % dims[2];
  long long plane = i / ((long long)dims[2] * dims[3] * dims[4]); // n * C + c
  auto k = p.k;
  int kk[] = {k.kd, k.kh, k.kw}, pad[] = {k.pd, k.ph, k.pw}, st[] = {k.sd, k.sh, k.sw};
  int pos[] = {d, h, w}, lo[3], hi[3];
  for (int a = 0; a < 3; a++) {
    if (p.grad) {
      int first = pos[a] + pad[a] - kk[a] + st[a];
      lo[a] = first > 0 ? first / st[a] : 0;
      int last = (pos[a] + pad[a]) / st[a];
      hi[a] = last < out[2 + a] - 1 ? last : out[2 + a] - 1;
    } else
      lo[a] = hi[a] = pos[a];
  }
  bool average = k.mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ||
                 k.mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
  const float *x = p.src + plane * in[2] * in[3] * in[4];
  float v = 0;
  for (int od = lo[0]; od <= hi[0]; od++)
    for (int oh = lo[1]; oh <= hi[1]; oh++)
      for (int ow = lo[2]; ow <= hi[2]; ow++) {
        float best = -INFINITY, sum = 0;
        long long arg = -1;
        int count = 0;
        for (int a = 0; a < k.kd; a++)
          for (int b = 0; b < k.kh; b++)
            for (int c = 0; c < k.kw; c++) {
              int u = od * k.sd - k.pd + a, r = oh * k.sh - k.ph + b,
                  t = ow * k.sw - k.pw + c;
              if (u < 0 || u >= in[2] || r < 0 || r >= in[3] || t < 0 ||
                  t >= in[4])
                continue;
              long long j = ((long long)u * in[3] + r) * in[4] + t;
              count++;
              if (average) {
                if (!p.grad)
                  sum += x[j];
              } else if (x[j] > best || (arg < 0 && !isnan(x[j]))) {
                arg = j;
                best = x[j];
              }
            }
        float div = k.mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING
                        ? float(k.kd * k.kh * k.kw)
                        : float(count);
        long long o = plane * out[2] * out[3] * out[4] +
                      ((long long)od * out[3] + oh) * out[4] + ow;
        if (!p.grad)
          v = average ? sum / div : best;
        else if (average)
          v += p.dy[o] / div;
        else if (arg == ((long long)d * in[3] + h) * in[4] + w)
          v += p.dy[o];
      }
  store(p.dst + i, v, p.alpha, p.beta);
}
} // namespace
cudnnStatus_t pool3dLaunch(cudaStream_t stream, const cudnnPoolingStruct &k,
                           const int *x, const int *y, const float *src,
                           const float *, const float *dy, float *dst,
                           float alpha, float beta, bool grad) {
  Pool3 p{k, {}, {}, src, dy, dst, alpha, beta, grad};
  for (int i = 0; i < 5; i++) {
    p.x[i] = x[i];
    p.y[i] = y[i];
  }
  const int *dims = grad ? x : y;
  long long total = 1LL * dims[0] * dims[1] * dims[2] * dims[3] * dims[4];
  pool3dKernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
cudnnStatus_t elementLaunch(cudaStream_t stream, ElementArgs p) {
  auto y = p.y;
  elementKernel<<<(unsigned(y.n * y.c * y.h * y.w) + 255) / 256, 256, 0,
                  stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
