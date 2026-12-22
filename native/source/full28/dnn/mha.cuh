// Multi-head attention reference kernels (one thread per output). Caller
// tensors and weights are FP32 or FP16 (template T); every internal buffer and
// accumulation is FP32.
// Buffers: qp [NB][H][Tq][pq], kp [NBk][H][Tk][pk], vp [NBk][H][Tk][pv],
// attn/dattn [NB][H][Tq][Tk], head/dhead [NB][H][Tq][pv]. Projected rows for
// steps past a sequence length are zero, so buffer reductions need no masks.
// Raw inputs (queries, keys, values, dout) are only read at valid steps.
namespace {
struct MhaOff {
  long long wq, wk, wv, wo, bq, bk, bv, bo;
  __host__ __device__ explicit MhaOff(const Mha &p) {
    long long H = p.heads;
    wq = 0;
    wk = wq + H * p.pq * p.qSize;
    wv = wk + H * p.pk * p.kSize;
    wo = wv + H * p.pv * p.vSize;
    bq = wo + H * p.po * p.pv;
    bk = bq + H * p.pq;
    bv = bk + H * p.pk;
    bo = bv + H * p.pv;
  }
};
__device__ long long at(const SeqLayout &l, int nb, int t) {
  return t * l.st + (nb / l.B) * l.sn + (nb % l.B) * l.sb;
}
__device__ int keyBatch(const Mha &p, int nb) {
  return p.Bk == 1 ? nb / p.Bq : nb;
}
__device__ float ld(const float *p, long long i) { return p[i]; }
__device__ float ld(const __half *p, long long i) { return __half2float(p[i]); }
__device__ void st(float *p, long long i, float v) { p[i] = v; }
__device__ void st(__half *p, long long i, float v) { p[i] = __float2half(v); }
#define MHA_LOOP(total)                                                        \
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;         \
       i < (total); i += (long long)blockDim.x * gridDim.x)

__global__ void mhaLengths(Mha p) {
  MHA_LOOP(p.N * p.Bq + p.N * p.Bk) {
    int nq = p.N * p.Bq;
    if (i < nq)
      p.slenQ[i] = min(max(p.lenQ[i], 0), p.Tq);
    else
      p.slenK[i - nq] = min(max(p.lenK[i - nq], 0), p.Tk);
  }
}
// out[nb][h][t][j] = b[h][j] + sum_s W[h][j][s] * in(nb, t, s)
template <class T_>
__global__ void mhaProject(const T_ *in, SeqLayout l, int NB, int H, int T,
                           int S, int P, const T_ *W, const T_ *b,
                           const int *len, int t0, int t1, float *out) {
  MHA_LOOP((long long)NB * H * T * P) {
    int j = i % P, t = i / P % T, h = i / P / T % H, nb = i / P / T / H;
    if (t < t0 || t >= t1)
      continue;
    float sum = 0;
    if (t < len[nb]) {
      auto x = in + at(l, nb, t);
      auto w = W + ((long long)h * P + j) * S;
      sum = b ? ld(b, h * P + j) : 0;
      for (int s = 0; s < S; s++)
        sum += ld(w, s) * ld(x, s);
    }
    out[i] = sum;
  }
}
__global__ void mhaScores(Mha p) {
  int H = p.heads;
  MHA_LOOP((long long)p.N * p.Bq * H * p.Tq) {
    int t = i % p.Tq, h = i / p.Tq % H, nb = i / p.Tq / H;
    if (t < p.t0 || t >= p.t1)
      continue;
    int kb = keyBatch(p, nb);
    float *row = p.attn + i * p.Tk;
    int lo = max(p.lo[t], 0), hi = min(p.hi[t], p.slenK[kb]);
    if (t >= p.slenQ[nb])
      lo = hi = 0;
    auto q = p.qp + i * p.pq;
    float best = -INFINITY;
    for (int j = lo; j < hi; j++) {
      auto k = p.kp + (((long long)kb * H + h) * p.Tk + j) * p.pk;
      float s = 0;
      for (int d = 0; d < p.pq; d++)
        s += q[d] * k[d];
      row[j] = s * p.scaler;
      best = fmaxf(best, row[j]);
    }
    float total = 0;
    for (int j = lo; j < hi; j++)
      total += row[j] = expf(row[j] - best);
    for (int j = 0; j < p.Tk; j++)
      row[j] = j >= lo && j < hi ? row[j] / total : 0;
  }
}
__global__ void mhaHeads(Mha p) {
  int H = p.heads;
  MHA_LOOP((long long)p.N * p.Bq * H * p.Tq * p.pv) {
    int d = i % p.pv, t = i / p.pv % p.Tq, h = i / p.pv / p.Tq % H,
        nb = i / p.pv / p.Tq / H;
    if (t < p.t0 || t >= p.t1)
      continue;
    int kb = keyBatch(p, nb);
    auto row = p.attn + i / p.pv * p.Tk;
    auto v = p.vp + ((long long)kb * H + h) * p.Tk * p.pv + d;
    float sum = 0;
    for (int j = 0; j < p.Tk; j++)
      sum += row[j] * v[(long long)j * p.pv];
    p.head[i] = sum;
  }
}
template <class T_> __global__ void mhaOutput(Mha p) {
  MhaOff off(p);
  auto W = (const T_ *)p.W, res = (const T_ *)p.res;
  auto out = (T_ *)p.out;
  int H = p.heads;
  MHA_LOOP((long long)p.N * p.Bq * p.Tq * p.po) {
    int o = i % p.po, t = i / p.po % p.Tq, nb = i / p.po / p.Tq;
    if (t < p.t0 || t >= p.t1 || t >= p.slenQ[nb])
      continue;
    float sum = p.bias ? ld(W, off.bo + o) : 0;
    for (int h = 0; h < H; h++) {
      auto w = W + off.wo + ((long long)h * p.po + o) * p.pv;
      auto x = p.head + (((long long)nb * H + h) * p.Tq + t) * p.pv;
      for (int d = 0; d < p.pv; d++)
        sum += ld(w, d) * x[d];
    }
    if (res)
      sum += ld(res, at(p.q, nb, t) + o);
    st(out, at(p.o, nb, t) + o, sum);
  }
}
// Backward: dhead[nb][h][t][d] = sum_o Wo[h][o][d] * dout(nb, t, o)
template <class T_> __global__ void mhaDHead(Mha p) {
  MhaOff off(p);
  auto W = (const T_ *)p.W, dout = (const T_ *)p.dout;
  int H = p.heads;
  MHA_LOOP((long long)p.N * p.Bq * H * p.Tq * p.pv) {
    int d = i % p.pv, t = i / p.pv % p.Tq, h = i / p.pv / p.Tq % H,
        nb = i / p.pv / p.Tq / H;
    float sum = 0;
    if (t < p.slenQ[nb]) {
      auto g = dout + at(p.o, nb, t);
      for (int o = 0; o < p.po; o++)
        sum += ld(W, off.wo + ((long long)h * p.po + o) * p.pv + d) * ld(g, o);
    }
    p.dhead[i] = sum;
  }
}
__global__ void mhaDScores(Mha p) {
  int H = p.heads;
  MHA_LOOP((long long)p.N * p.Bq * H * p.Tq) {
    int h = i / p.Tq % H, nb = i / p.Tq / H;
    int kb = keyBatch(p, nb);
    auto a = p.attn + i * p.Tk;
    auto g = p.dattn + i * p.Tk;
    auto dh = p.dhead + i * p.pv;
    float rs = 0;
    for (int j = 0; j < p.Tk; j++) {
      float s = 0;
      if (a[j] != 0) {
        auto v = p.vp + (((long long)kb * H + h) * p.Tk + j) * p.pv;
        for (int d = 0; d < p.pv; d++)
          s += dh[d] * v[d];
      }
      g[j] = s;
      rs += a[j] * s;
    }
    for (int j = 0; j < p.Tk; j++)
      g[j] = p.scaler * a[j] * (g[j] - rs);
  }
}
__global__ void mhaDQuery(Mha p) {
  int H = p.heads;
  MHA_LOOP((long long)p.N * p.Bq * H * p.Tq * p.pq) {
    int d = i % p.pq, h = i / p.pq / p.Tq % H, nb = i / p.pq / p.Tq / H;
    int kb = keyBatch(p, nb);
    auto g = p.dattn + i / p.pq * p.Tk;
    auto k = p.kp + ((long long)kb * H + h) * p.Tk * p.pk + d;
    float sum = 0;
    for (int j = 0; j < p.Tk; j++)
      sum += g[j] * k[(long long)j * p.pk];
    p.dqp[i] = sum;
  }
}
// dkp/dvp: accumulate over every query batch row that reads this key row.
__global__ void mhaDKeyValue(Mha p) {
  int H = p.heads, NBk = p.N * p.Bk;
  long long nk = (long long)NBk * H * p.Tk * p.pk;
  MHA_LOOP(nk + (long long)NBk * H * p.Tk * p.pv) {
    bool key = i < nk;
    long long r = key ? i : i - nk;
    int P = key ? p.pk : p.pv;
    int d = r % P, j = r / P % p.Tk, h = r / P / p.Tk % H,
        kb = r / P / p.Tk / H;
    int first = p.Bk == 1 ? kb * p.Bq : kb, count = p.Bk == 1 ? p.Bq : 1;
    float sum = 0;
    for (int nb = first; nb < first + count; nb++)
      for (int t = 0; t < p.Tq; t++) {
        long long row = ((long long)nb * H + h) * p.Tq + t;
        sum += key ? p.dattn[row * p.Tk + j] * p.qp[row * p.pq + d]
                   : p.attn[row * p.Tk + j] * p.dhead[row * p.pv + d];
      }
    (key ? p.dkp : p.dvp)[r] = sum;
  }
}
// dx(nb, t, s) = sum_h sum_j W[h][j][s] * dproj[nb][h][t][j]
template <class T_>
__global__ void mhaDInput(T_ *dx, SeqLayout l, int NB, int H, int T, int S,
                          int P, const T_ *W, const int *len,
                          const float *dproj) {
  MHA_LOOP((long long)NB * T * S) {
    int s = i % S, t = i / S % T, nb = i / S / T;
    float sum = 0;
    if (t < len[nb])
      for (int h = 0; h < H; h++)
        for (int j = 0; j < P; j++)
          sum += ld(W, ((long long)h * P + j) * S + s) *
                 dproj[(((long long)nb * H + h) * T + t) * P + j];
    st(dx, at(l, nb, t) + s, sum);
  }
}
// dW[h][j][s] (+)= sum_{nb, t < len} dproj[nb][h][t][j] * in(nb, t, s), then
// the matching bias gradient when db is set.
template <class T_>
__global__ void mhaDWeight(const T_ *in, SeqLayout l, int NB, int H, int T,
                           int S, int P, const int *len, const float *dproj,
                           T_ *dW, T_ *db, bool add) {
  long long nw = (long long)H * P * S;
  MHA_LOOP(nw + (db ? (long long)H * P : 0)) {
    bool w = i < nw;
    int s = w ? i % S : 0, j = (w ? i / S : i - nw) % P,
        h = (w ? i / S : i - nw) / P;
    float sum = 0;
    for (int nb = 0; nb < NB; nb++)
      for (int t = 0; t < len[nb]; t++) {
        float g = dproj[(((long long)nb * H + h) * T + t) * P + j];
        sum += w ? g * ld(in, at(l, nb, t) + s) : g;
      }
    T_ *dst = w ? dW + i : db + (i - nw);
    st(dst, 0, add ? ld(dst, 0) + sum : sum);
  }
}
template <class T_> __global__ void mhaDOutWeight(Mha p) {
  MhaOff off(p);
  auto dout = (const T_ *)p.dout;
  auto dW = (T_ *)p.dW;
  int H = p.heads, NB = p.N * p.Bq;
  long long nw = (long long)H * p.po * p.pv;
  MHA_LOOP(nw + (p.bias ? p.po : 0)) {
    bool w = i < nw;
    int d = w ? i % p.pv : 0, o = w ? i / p.pv % p.po : i - nw,
        h = w ? i / p.pv / p.po : 0;
    float sum = 0;
    for (int nb = 0; nb < NB; nb++)
      for (int t = 0; t < p.slenQ[nb]; t++) {
        float g = ld(dout, at(p.o, nb, t) + o);
        sum += w ? g * p.head[(((long long)nb * H + h) * p.Tq + t) * p.pv + d]
                 : g;
      }
    T_ *dst = dW + (w ? off.wo + i : off.bo + o);
    st(dst, 0, p.add ? ld(dst, 0) + sum : sum);
  }
}
int mhaBlocks(long long n) {
  return int((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
}
} // namespace

namespace {
template <class T_> void mhaRun(cudaStream_t s, const Mha &p, MhaPhase phase) {
  MhaOff off(p);
  int H = p.heads, NB = p.N * p.Bq, NBk = p.N * p.Bk;
  auto W = (const T_ *)p.W;
  auto bias = [&](long long o) { return p.bias ? W + o : nullptr; };
  auto Q = (const T_ *)p.Q, K = (const T_ *)p.K, V = (const T_ *)p.V;
#define RUN(kernel, n, ...)                                                    \
  kernel<<<mhaBlocks(n), 256, 0, s>>>(__VA_ARGS__)
  if (phase == MhaForward) {
    RUN(mhaLengths, NB + NBk, p);
    RUN(mhaProject<T_>, (long long)NB * H * p.Tq * p.pq, Q, p.q, NB, H, p.Tq,
        p.qSize, p.pq, W + off.wq, bias(off.bq), p.slenQ, p.t0, p.t1, p.qp);
    RUN(mhaProject<T_>, (long long)NBk * H * p.Tk * p.pk, K, p.k, NBk, H, p.Tk,
        p.kSize, p.pk, W + off.wk, bias(off.bk), p.slenK, 0, p.Tk, p.kp);
    RUN(mhaProject<T_>, (long long)NBk * H * p.Tk * p.pv, V, p.v, NBk, H, p.Tk,
        p.vSize, p.pv, W + off.wv, bias(off.bv), p.slenK, 0, p.Tk, p.vp);
    RUN(mhaScores, (long long)NB * H * p.Tq, p);
    RUN(mhaHeads, (long long)NB * H * p.Tq * p.pv, p);
    RUN(mhaOutput<T_>, (long long)NB * p.Tq * p.po, p);
  } else if (phase == MhaData) {
    RUN(mhaDHead<T_>, (long long)NB * H * p.Tq * p.pv, p);
    RUN(mhaDScores, (long long)NB * H * p.Tq, p);
    RUN(mhaDQuery, (long long)NB * H * p.Tq * p.pq, p);
    RUN(mhaDKeyValue, (long long)NBk * H * p.Tk * (p.pk + p.pv), p);
    RUN(mhaDInput<T_>, (long long)NB * p.Tq * p.qSize, (T_ *)p.dq, p.q, NB, H,
        p.Tq, p.qSize, p.pq, W + off.wq, p.slenQ, p.dqp);
    RUN(mhaDInput<T_>, (long long)NBk * p.Tk * p.kSize, (T_ *)p.dk, p.k, NBk, H,
        p.Tk, p.kSize, p.pk, W + off.wk, p.slenK, p.dkp);
    RUN(mhaDInput<T_>, (long long)NBk * p.Tk * p.vSize, (T_ *)p.dv, p.v, NBk, H,
        p.Tk, p.vSize, p.pv, W + off.wv, p.slenK, p.dvp);
  } else {
    auto dW = (T_ *)p.dW;
    auto db = [&](long long o) { return p.bias ? dW + o : nullptr; };
    RUN(mhaDWeight<T_>, (long long)H * p.pq * (p.qSize + 1), Q, p.q, NB, H,
        p.Tq, p.qSize, p.pq, p.slenQ, p.dqp, dW + off.wq, db(off.bq), p.add);
    RUN(mhaDWeight<T_>, (long long)H * p.pk * (p.kSize + 1), K, p.k, NBk, H,
        p.Tk, p.kSize, p.pk, p.slenK, p.dkp, dW + off.wk, db(off.bk), p.add);
    RUN(mhaDWeight<T_>, (long long)H * p.pv * (p.vSize + 1), V, p.v, NBk, H,
        p.Tk, p.vSize, p.pv, p.slenK, p.dvp, dW + off.wv, db(off.bv), p.add);
    RUN(mhaDOutWeight<T_>, (long long)H * p.po * p.pv + p.po, p);
  }
#undef RUN
}
} // namespace

cudnnStatus_t mhaLaunch(cudaStream_t s, const Mha &p, MhaPhase phase) {
  if (p.half)
    mhaRun<__half>(s, p, phase);
  else
    mhaRun<float>(s, p, phase);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
