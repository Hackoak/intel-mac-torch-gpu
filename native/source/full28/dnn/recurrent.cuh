// FP32 recurrent engine for one layer and direction at a time. Buffers are
// internal, sequence-major and unpadded (row t * B + b); recurrent.inc gathers
// and scatters the caller's layouts. Gate slots per (step, batch, unit):
//   forward  v0..v3 gate activations, v4 previous cell, v5 cell, v6 clip flag
//   backward v0..v3 input-side and v4..v7 recurrent-side gate gradients.
// Keep the two sets of gate derivatives distinct: the GRU reset gate scales
// the recurrent term of the candidate.
namespace {
__device__ float sigmoidGate(float v) { return 1.f / (1.f + expf(-v)); }
__device__ int stepTime(const Recurrent &p, int s, int L) {
  return p.reverse ? L - 1 - s : s;
}
// Hidden state entering step s: hx at s == 0, else the output of step s - 1.
__device__ const float *previous(const Recurrent &p, int s, int b, int L) {
  if (s == 0)
    return p.hx ? p.hx + (long long)b * p.P : nullptr;
  int t = stepTime(p, s - 1, L);
  return p.y + ((long long)t * p.B + b) * p.yStride + p.off;
}
__device__ float *slot(const Recurrent &p, int s, int b, int j) {
  return p.gates + (((long long)s * p.B + b) * p.H + j) * 8;
}
#define RNN_LOOP(n)                                                            \
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;         \
       i < (n); i += (long long)blockDim.x * gridDim.x)

__global__ void rnnForwardCell(Recurrent p) {
  int s = p.step, H = p.H, P = p.P, G = p.G;
  RNN_LOOP((long long)p.B * H) {
    int j = i % H, b = i / H, L = p.len[b];
    if (s >= L) {
      if (s == 0) { // empty sequence: the final state is the initial state
        if (p.hy && j < P)
          p.hy[b * P + j] = p.hx ? p.hx[b * P + j] : 0;
        if (p.cy)
          p.cy[b * H + j] = p.cx ? p.cx[b * H + j] : 0;
      }
      if (p.training) {
        auto v = slot(p, s, b, j);
        for (int g = 0; g < 8; g++)
          v[g] = 0;
        if (p.Wr)
          p.m[((long long)s * p.B + b) * H + j] = 0;
      }
      if (j < P)
        p.y[((long long)s * p.B + b) * p.yStride + p.off + j] = 0;
      continue;
    }
    int t = stepTime(p, s, L);
    auto prev = previous(p, s, b, L);
    auto x = p.x + ((long long)t * p.B + b) * p.In;
    float v[7] = {};
    for (int g = 0; g < G; g++) {
      int idx = g * H + j;
      float a = p.bx[idx], r = p.bh[idx];
      for (int k = 0; k < p.In; k++)
        a += p.W[(long long)idx * p.In + k] * x[k];
      if (prev)
        for (int k = 0; k < P; k++)
          r += p.U[(long long)idx * P + k] * prev[k];
      if (p.r.mode == CUDNN_GRU && g == 2) {
        v[3] = r;
        v[g] = tanhf(a + v[0] * r);
      } else if (p.r.mode == CUDNN_RNN_RELU)
        v[g] = fmaxf(0, a + r);
      else if (p.r.mode == CUDNN_RNN_TANH || g == 2)
        v[g] = tanhf(a + r);
      else
        v[g] = sigmoidGate(a + r);
    }
    float out = v[0];
    if (p.r.mode == CUDNN_LSTM) {
      float cell = s ? p.cell[b * H + j] : (p.cx ? p.cx[b * H + j] : 0);
      v[4] = cell;
      v[5] = v[1] * cell + v[0] * v[2];
      if (p.r.clip) {
        // Cell clipping: clamp c_t and remember whether it was clamped.
        float c = v[5], cl = fminf(fmaxf(c, p.r.lclip), p.r.rclip);
        if (c != c && p.r.clipNan == CUDNN_PROPAGATE_NAN)
          cl = c;
        v[6] = cl != c;
        v[5] = cl;
      }
      p.cell[b * H + j] = v[5];
      out = v[3] * tanhf(v[5]);
      if (p.cy && s == L - 1)
        p.cy[b * H + j] = v[5];
    } else if (p.r.mode == CUDNN_GRU)
      out = (1 - v[1]) * v[2] + v[1] * (prev ? prev[j] : 0);
    if (p.training) {
      auto w = slot(p, s, b, j);
      for (int g = 0; g < 7; g++)
        w[g] = v[g];
      w[7] = 0;
    }
    if (p.Wr) // projection: h = Wr * (o * tanh(c)) in rnnProject
      p.m[(p.training ? (long long)s * p.B + b : b) * H + j] = out;
    else {
      p.y[((long long)t * p.B + b) * p.yStride + p.off + j] = out;
      if (p.hy && s == L - 1)
        p.hy[b * P + j] = out;
    }
  }
}
__global__ void rnnProject(Recurrent p) {
  int s = p.step, H = p.H, P = p.P;
  RNN_LOOP((long long)p.B * P) {
    int k = i % P, b = i / P, L = p.len[b];
    if (s >= L)
      continue;
    int t = stepTime(p, s, L);
    auto m = p.m + (p.training ? (long long)s * p.B + b : b) * H;
    float h = 0;
    for (int j = 0; j < H; j++)
      h += p.Wr[(long long)k * H + j] * m[j];
    p.y[((long long)t * p.B + b) * p.yStride + p.off + k] = h;
    if (p.hy && s == L - 1)
      p.hy[b * P + k] = h;
  }
}
// Gradient reaching this step's output: dy plus the carried recurrent part.
__global__ void rnnOutputGrad(Recurrent p) {
  int s = p.step, P = p.P;
  RNN_LOOP((long long)p.B * P) {
    int k = i % P, b = i / P, L = p.len[b];
    if (s >= L)
      continue;
    int t = stepTime(p, s, L);
    float g = p.dy[((long long)t * p.B + b) * p.yStride + p.off + k] +
              p.dh[b * P + k];
    if (p.Wr)
      p.dh_total[((long long)s * p.B + b) * P + k] = g;
    else
      p.dm[b * p.H + k] = g;
  }
}
__global__ void rnnProjectGrad(Recurrent p) {
  int s = p.step, H = p.H, P = p.P;
  RNN_LOOP((long long)p.B * H) {
    int j = i % H, b = i / H;
    if (s >= p.len[b])
      continue;
    auto g = p.dh_total + ((long long)s * p.B + b) * P;
    float sum = 0;
    for (int k = 0; k < P; k++)
      sum += p.Wr[(long long)k * H + j] * g[k];
    p.dm[b * H + j] = sum;
  }
}
__global__ void rnnCellGrad(Recurrent p) {
  int s = p.step, H = p.H, G = p.G;
  RNN_LOOP((long long)p.B * H) {
    int j = i % H, b = i / H, L = p.len[b];
    auto v = slot(p, s, b, j);
    if (s >= L) { // padding: no gradient, carries pass through unchanged
      for (int g = 0; g < 8; g++)
        v[g] = 0;
      continue;
    }
    float grad = p.dm[b * H + j], a[4] = {}, carry = 0;
    if (p.r.mode == CUDNN_RNN_RELU)
      a[0] = v[0] > 0 ? grad : 0;
    if (p.r.mode == CUDNN_RNN_TANH)
      a[0] = grad * (1 - v[0] * v[0]);
    if (p.r.mode == CUDNN_LSTM) {
      float z = tanhf(v[5]), d = p.dc[b * H + j] + grad * v[3] * (1 - z * z);
      if (p.r.clip && v[6] != 0)
        d = 0; // A clamped cell passes no gradient.
      p.dc[b * H + j] = d * v[1];
      a[0] = d * v[2] * v[0] * (1 - v[0]);
      a[1] = d * v[4] * v[1] * (1 - v[1]);
      a[2] = d * v[0] * (1 - v[2] * v[2]);
      a[3] = grad * z * v[3] * (1 - v[3]);
    }
    if (p.r.mode == CUDNN_GRU) {
      auto prev = previous(p, s, b, L);
      float before = prev ? prev[j] : 0;
      carry = grad * v[1];
      a[2] = grad * (1 - v[1]) * (1 - v[2] * v[2]);
      a[1] = grad * (before - v[2]) * v[1] * (1 - v[1]);
      a[0] = a[2] * v[3] * v[0] * (1 - v[0]);
    }
    float reset = v[0];
    for (int g = 0; g < 4; g++) {
      v[g] = g < G ? a[g] : 0;
      v[4 + g] = g >= G ? 0 : (p.r.mode == CUDNN_GRU && g == 2) ? a[g] * reset : a[g];
    }
    p.carry[b * H + j] = carry;
  }
}
__global__ void rnnRecurrentGrad(Recurrent p) {
  int s = p.step, H = p.H, P = p.P, G = p.G;
  RNN_LOOP((long long)p.B * P) {
    int k = i % P, b = i / P;
    if (s >= p.len[b])
      continue;
    float sum = p.r.mode == CUDNN_GRU ? p.carry[b * H + k] : 0;
    for (int g = 0; g < G; g++)
      for (int j = 0; j < H; j++)
        sum += p.U[(long long)(g * H + j) * P + k] * slot(p, s, b, j)[4 + g];
    p.dh[b * P + k] = sum;
  }
}
__global__ void rnnInputGrad(Recurrent p, bool accumulate) {
  int H = p.H, G = p.G, In = p.In;
  RNN_LOOP((long long)p.T * p.B * In) {
    int k = i % In, b = i / In % p.B, t = i / In / p.B, L = p.len[b];
    float sum = 0;
    if (t < L) {
      int s = stepTime(p, t, L); // the mapping is its own inverse
      for (int g = 0; g < G; g++)
        for (int j = 0; j < H; j++)
          sum += p.W[(long long)(g * H + j) * In + k] * slot(p, s, b, j)[g];
    }
    p.dx[i] = accumulate ? p.dx[i] + sum : sum;
  }
}
// One thread per weight: W, U, input bias, recurrent bias, then Wr.
__global__ void rnnWeightGrad(Recurrent p) {
  int H = p.H, P = p.P, G = p.G, In = p.In;
  long long nW = (long long)G * H * In, nU = (long long)G * H * P,
            nb = (long long)G * H, nr = p.Wr ? (long long)P * H : 0;
  RNN_LOOP(nW + nU + 2 * nb + nr) {
    long long r = i;
    int kind = r < nW ? 0 : (r -= nW) < nU ? 1 : (r -= nU) < nb ? 2
             : (r -= nb) < nb ? 3 : (r -= nb, 4);
    int width = kind == 0 ? In : kind == 1 ? P : kind == 4 ? H : 1;
    int col = r % width, unit = r / width; // unit = g * H + j, or k for Wr
    float sum = 0;
    for (int s = 0; s < p.T; s++)
      for (int b = 0; b < p.B; b++) {
        int L = p.len[b];
        if (s >= L)
          continue;
        int t = stepTime(p, s, L);
        if (kind == 4) {
          sum += p.dh_total[((long long)s * p.B + b) * P + unit] *
                 p.m[((long long)s * p.B + b) * H + col];
          continue;
        }
        int g = unit / H, j = unit % H;
        float a = slot(p, s, b, j)[(kind == 1 || kind == 3 ? 4 : 0) + g];
        if (kind == 0)
          a *= p.x[((long long)t * p.B + b) * In + col];
        else if (kind == 1) {
          auto prev = previous(p, s, b, L);
          a *= prev ? prev[col] : 0;
        }
        sum += a;
      }
    float *dst = kind == 0 ? p.dW : kind == 1 ? p.dU : kind == 2 ? p.dbx
                 : kind == 3 ? p.dbh : p.dWr;
    long long at = kind == 0 || kind == 1 || kind == 4 ? r : unit;
    dst[at] = p.add ? dst[at] + sum : sum;
  }
}
// User row of (t, b), or -1 where the layout stores nothing. A packed batch
// is sorted by length, so step t starts after sum_b' min(len[b'], t) rows.
__device__ int userRow(int layout, int T, int B, const int *len, int t, int b) {
  if (layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED)
    return t * B + b;
  if (layout == CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED)
    return b * T + t;
  if (t >= len[b])
    return -1;
  int row = b;
  for (int c = 0; c < B; c++)
    row += len[c] < t ? len[c] : t;
  return row;
}
__global__ void rnnGather(int T, int B, int W, int layout, const int *len,
                          const float *src, float *dst) {
  RNN_LOOP((long long)T * B * W) {
    int k = i % W, b = i / W % B, t = i / W / B;
    int row = userRow(layout, T, B, len, t, b);
    dst[i] = t < len[b] && row >= 0 ? src[(long long)row * W + k] : 0;
  }
}
__global__ void rnnFill(int *dst, int n, int value) {
  RNN_LOOP(n) dst[i] = value;
}
__global__ void rnnScatter(int T, int B, int W, int layout, const int *len,
                           const float *src, float *dst, bool fill, float pad) {
  RNN_LOOP((long long)T * B * W) {
    int k = i % W, b = i / W % B, t = i / W / B;
    int row = userRow(layout, T, B, len, t, b);
    if (row < 0)
      continue;
    if (t < len[b])
      dst[(long long)row * W + k] = src[i];
    else if (fill)
      dst[(long long)row * W + k] = pad;
  }
}
unsigned rnnBlocks(long long n) {
  long long b = (n + 255) / 256;
  return unsigned(b < 1 ? 1 : b > 4096 ? 4096 : b);
}
cudnnStatus_t rnnStatus() {
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
} // namespace
cudnnStatus_t recurrentForwardStep(cudaStream_t s, const Recurrent &p) {
  rnnForwardCell<<<rnnBlocks((long long)p.B * p.H), 256, 0, s>>>(p);
  if (p.Wr)
    rnnProject<<<rnnBlocks((long long)p.B * p.P), 256, 0, s>>>(p);
  return rnnStatus();
}
cudnnStatus_t recurrentBackwardStep(cudaStream_t s, const Recurrent &p) {
  rnnOutputGrad<<<rnnBlocks((long long)p.B * p.P), 256, 0, s>>>(p);
  if (p.Wr)
    rnnProjectGrad<<<rnnBlocks((long long)p.B * p.H), 256, 0, s>>>(p);
  rnnCellGrad<<<rnnBlocks((long long)p.B * p.H), 256, 0, s>>>(p);
  rnnRecurrentGrad<<<rnnBlocks((long long)p.B * p.P), 256, 0, s>>>(p);
  return rnnStatus();
}
cudnnStatus_t recurrentInputGrad(cudaStream_t s, const Recurrent &p,
                                 bool accumulate) {
  rnnInputGrad<<<rnnBlocks((long long)p.T * p.B * p.In), 256, 0, s>>>(
      p, accumulate);
  return rnnStatus();
}
cudnnStatus_t recurrentWeightGrad(cudaStream_t s, const Recurrent &p) {
  long long n = (long long)p.G * p.H * (p.In + p.P + 2) +
                (p.Wr ? (long long)p.P * p.H : 0);
  rnnWeightGrad<<<rnnBlocks(n), 256, 0, s>>>(p);
  return rnnStatus();
}
cudnnStatus_t recurrentFinish(cudaStream_t s, const Recurrent &p) {
  // Final carries become dhx and dcx.
  if (p.dhx && cudaMemcpyAsync(p.dhx, p.dh, sizeof(float) * p.B * p.P,
                               cudaMemcpyDeviceToDevice, s) != cudaSuccess)
    return CUDNN_STATUS_EXECUTION_FAILED;
  if (p.dcx && p.r.mode == CUDNN_LSTM &&
      cudaMemcpyAsync(p.dcx, p.dc, sizeof(float) * p.B * p.H,
                      cudaMemcpyDeviceToDevice, s) != cudaSuccess)
    return CUDNN_STATUS_EXECUTION_FAILED;
  return CUDNN_STATUS_SUCCESS;
}
cudnnStatus_t recurrentGather(cudaStream_t s, int T, int B, int W, int layout,
                              const int *len, const float *src, float *dst) {
  rnnGather<<<rnnBlocks((long long)T * B * W), 256, 0, s>>>(T, B, W, layout,
                                                            len, src, dst);
  return rnnStatus();
}
cudnnStatus_t recurrentScatter(cudaStream_t s, int T, int B, int W, int layout,
                               const int *len, const float *src, float *dst,
                               bool fill, float pad) {
  rnnScatter<<<rnnBlocks((long long)T * B * W), 256, 0, s>>>(
      T, B, W, layout, len, src, dst, fill, pad);
  return rnnStatus();
}
cudnnStatus_t recurrentFill(cudaStream_t s, int *dst, int n, int value) {
  rnnFill<<<rnnBlocks(n), 256, 0, s>>>(dst, n, value);
  return rnnStatus();
}
