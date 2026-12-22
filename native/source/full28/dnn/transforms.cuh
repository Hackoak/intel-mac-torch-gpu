// Correlation tiles use stride and dilation one. Data gradients read dy
// as the image and the group-transposed, spatially reversed filter as weights.
struct Tiles {
  Plan p;
  Op op;
  const float *a, *b;
  __device__ Shape input() const { return op == Data ? p.y : p.x; }
  __device__ Shape output() const { return op == Data ? p.x : p.y; }
  __device__ int channels() const { return op == Data ? p.channels : p.w.c; }
  __device__ float image(int n, int k, int c, int h, int w) const {
    auto x = input();
    int group = k / (op == Data ? p.w.c : p.channels);
    int channel = group * channels() + c;
    h -= op == Data ? p.w.h - 1 - p.conv.ph : p.conv.ph;
    w -= op == Data ? p.w.w - 1 - p.conv.pw : p.conv.pw;
    if (h < 0 || w < 0 || h >= x.h || w >= x.w)
      return 0;
    return (op == Data ? b : a)[((n * x.c + channel) * x.h + h) * x.w + w];
  }
  __device__ float weight(int k, int c, int h, int w) const {
    auto f = p.w;
    if (h >= f.h || w >= f.w)
      return 0;
    if (op != Data)
      return b[((k * f.c + c) * f.h + h) * f.w + w];
    int oc = k / f.c * p.channels + c;
    return a[((oc * f.c + k % f.c) * f.h + f.h - 1 - h) * f.w + f.w - 1 - w];
  }
  __device__ float gradient(int n, int k, int h, int w) const {
    return h < p.y.h && w < p.y.w ? b[((n * p.y.c + k) * p.y.h + h) * p.y.w + w]
                                  : 0;
  }
};
__device__ float2 product(float2 a, float2 b) {
  return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// In-place radix-2 DIT in each axis. Each thread owns one butterfly result.
__device__ float2 fft16x16(float2 *buf, float2 x, bool inverse) {
  int i = threadIdx.x;
  for (int axis = 0; axis < 2; axis++) {
    int stride = axis ? 16 : 1, k = (i / stride) & 15;
    int rev = ((k & 1) << 3) | ((k & 2) << 1) | ((k & 4) >> 1) | ((k & 8) >> 3);
    buf[i + (rev - k) * stride] = x;
    __syncthreads();
    for (int halfspan = 1; halfspan < 16; halfspan *= 2) {
      int lo = i - (k & halfspan) * stride;
      float angle = (inverse ? 1.f : -1.f) * 3.14159265359f *
                    (k & (halfspan - 1)) / halfspan;
      float2 u = buf[lo], v = product(buf[lo + halfspan * stride],
                                      make_float2(cosf(angle), sinf(angle)));
      float sign = (k & halfspan) ? -1.f : 1.f;
      x = make_float2(u.x + sign * v.x, u.y + sign * v.y);
      __syncthreads();
      buf[i] = x;
      __syncthreads();
    }
  }
  return x;
}
__global__ void fftConv(Tiles t, float *out, float alpha, float beta) {
  __shared__ float2 buf[256];
  int lane = threadIdx.x, r = lane / 16, s = lane % 16;
  auto y = t.output();
  int th = 17 - t.p.w.h, tw = 17 - t.p.w.w;
  int ny = (y.h - 1) / th + 1, nx = (y.w - 1) / tw + 1;
  bool filter = t.op == Filter;
  int id = blockIdx.x, plane = filter ? id / t.p.w.c : id / (ny * nx);
  int k = plane % y.c;
  float2 sum = make_float2(0, 0);
  int loops = filter ? y.n * ny * nx : t.channels();
  for (int l = 0; l < loops; l++) {
    int n = filter ? l / (ny * nx) : plane / y.c, c = filter ? id % t.p.w.c : l;
    int tile = filter ? l : id;
    int h = tile / nx % ny * th + r, w = tile % nx * tw + s;
    float a = t.image(n, k, c, h, w);
    float b = filter ? (r < th && s < tw ? t.gradient(n, k, h, w) : 0)
                     : t.weight(k, c, r, s);
    float2 u = fft16x16(buf, make_float2(a, 0), false);
    float2 v = fft16x16(buf, make_float2(b, 0), false);
    float2 z = product(u, make_float2(v.x, -v.y));
    sum.x += z.x;
    sum.y += z.y;
  }
  float result = fft16x16(buf, sum, true).x / 256.f;
  if (filter) {
    if (r < t.p.w.h && s < t.p.w.w)
      store(out + (id * t.p.w.h + r) * t.p.w.w + s, result, alpha, beta);
  } else {
    int h = id / nx % ny * th + r, w = id % nx * tw + s;
    if (r < th && s < tw && h < y.h && w < y.w)
      store(out + (plane * y.h + h) * y.w + w, result, alpha, beta);
  }
}

// Winograd F(2x2,3x3). The three transforms are B^T, G and A^T.
// For filter gradients use A*dY*A^T and the adjoint G^T*dU*G.
template <int rows, int cols>
__device__ void transform(const float (&m)[rows][cols],
                          const float (&x)[cols][cols],
                          float (&y)[rows][rows]) {
  float tmp[rows][cols] = {};
  for (int i = 0; i < rows; i++)
    for (int j = 0; j < cols; j++)
      for (int k = 0; k < cols; k++)
        tmp[i][j] += m[i][k] * x[k][j];
  for (int i = 0; i < rows; i++)
    for (int j = 0; j < rows; j++) {
      float v = 0;
      for (int k = 0; k < cols; k++)
        v += tmp[i][k] * m[j][k];
      y[i][j] = v;
    }
}
__global__ void winogradConv(Tiles t, float *out, float alpha, float beta,
                             int count) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= count)
    return;
  const float bt[4][4] = {
      {1, 0, -1, 0}, {0, 1, 1, 0}, {0, -1, 1, 0}, {0, 1, 0, -1}};
  const float g[4][3] = {
      {1, 0, 0}, {.5f, .5f, .5f}, {.5f, -.5f, .5f}, {0, 0, 1}};
  const float at[2][4] = {{1, 1, 1, 0}, {0, 1, -1, -1}};
  auto y = t.output();
  int ny = (y.h - 1) / 2 + 1, nx = (y.w - 1) / 2 + 1;
  bool filter = t.op == Filter;
  int plane = filter ? id / t.p.w.c : id / (ny * nx), k = plane % y.c;
  float sum[4][4] = {};
  for (int l = 0; l < (filter ? y.n * ny * nx : t.channels()); l++) {
    int n = filter ? l / (ny * nx) : plane / y.c, c = filter ? id % t.p.w.c : l;
    int tile = filter ? l : id;
    int h = tile / nx % ny * 2, w = tile % nx * 2;
    float x[4][4], u[4][4], v[4][4];
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        x[i][j] = t.image(n, k, c, h + i, w + j);
    transform(bt, x, u);
    if (filter) {
      const float a[4][2] = {{1, 0}, {1, 1}, {1, -1}, {0, -1}};
      float dy[2][2];
      for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
          dy[i][j] = t.gradient(n, k, h + i, w + j);
      transform(a, dy, v);
    } else {
      float f[3][3];
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
          f[i][j] = t.weight(k, c, i, j);
      transform(g, f, v);
    }
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        sum[i][j] += u[i][j] * v[i][j];
  }
  if (filter) {
    const float gt[3][4] = {
        {1, .5f, .5f, 0}, {0, .5f, -.5f, 0}, {0, .5f, .5f, 1}};
    float dw[3][3];
    transform(gt, sum, dw);
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        store(out + id * 9 + i * 3 + j, dw[i][j], alpha, beta);
  } else {
    float z[2][2];
    transform(at, sum, z);
    int h = id / nx % ny * 2, w = id % nx * 2;
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++)
        if (h + i < y.h && w + j < y.w)
          store(out + (plane * y.h + h + i) * y.w + w + j, z[i][j], alpha,
                beta);
  }
}
