// cuFFT for the macOS TinyGPU build: the API PyTorch 2.8 uses
// (aten/src/ATen/native/cuda/CuFFTPlanCache.h, SpectralOps.cpp).
// C2C, R2C and C2R in FP16 (P2.7 27-I; computed in FP32), FP32 and FP64, any
// rank, any size, advanced (embed /
// stride / dist) layouts. Execution gathers into a contiguous complex
// workspace, transforms each dimension (power-of-two lengths: bit reversal +
// radix-2 butterflies; other lengths: direct DFT, O(n^2)), then scatters.
// Unnormalized, like cuFFT: FORWARD uses exp(-2 pi i jk/n).
#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
template <class R> struct cpx { R x, y; };
// Storage types. FP16 data is converted to and from FP32 at gather and scatter;
// every transform step runs in the FP32 workspace.
struct h16 { unsigned short u; };
__device__ inline float h2f(unsigned short h) {
  unsigned s = unsigned(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, bits;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      int ex = 1;
      while (!(m & 0x400u)) { m <<= 1; ex--; }
      bits = s | unsigned(ex + 112) << 23 | (m & 0x3ffu) << 13;
    }
  } else if (e == 31) {
    bits = s | 0x7f800000u | m << 13;
  } else {
    bits = s | (e + 112) << 23 | m << 13;
  }
  return __builtin_bit_cast(float, bits);
}
__device__ inline unsigned short f2h(float f) {
  unsigned x = __builtin_bit_cast(unsigned, f), s = (x >> 16) & 0x8000u, m = x & 0x7fffffu;
  int raw = (x >> 23) & 0xff, e = raw - 127 + 15;
  if (raw == 0xff) return (unsigned short)(s | 0x7c00u | (m ? 0x200u : 0));
  if (e >= 31) return (unsigned short)(s | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return (unsigned short)s;
    m |= 0x800000u;
    int shift = 14 - e;
    unsigned r = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1))) r++;
    return (unsigned short)(s | r);
  }
  unsigned r = unsigned(e) << 10 | m >> 13, rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
  return (unsigned short)(s | r);
}
__device__ inline float load(const float *p) { return *p; }
__device__ inline double load(const double *p) { return *p; }
__device__ inline float load(const h16 *p) { return h2f(p->u); }
__device__ inline void store(float *p, float v) { *p = v; }
__device__ inline void store(double *p, double v) { *p = v; }
__device__ inline void store(h16 *p, float v) { p->u = f2h(v); }
template <class R> __device__ inline cpx<R> cmul(cpx<R> a, cpx<R> b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
__device__ inline void sincospi_(float a, float *s, float *c) { sincospif(a, s, c); }
__device__ inline void sincospi_(double a, double *s, double *c) { sincospi(a, s, c); }
// exp(sign * 2 pi i * num / den), argument reduced exactly in integers.
template <class R> __device__ inline cpx<R> twiddle(long long num, long long den, int sign) {
  num %= den;
  R s, c;
  sincospi_(R(2) * R(num) / R(den), &s, &c);
  return {c, sign * s};
}

constexpr int MAXR = 8;
struct Geometry {  // multi-index <-> offset for one side of the transform
  int rank;
  long long n[MAXR];      // logical sizes of this side (last dim n/2+1 for half spectra)
  long long embed[MAXR];  // storage sizes (embed[0] unused)
  long long stride, dist;
};
__device__ inline long long offset(const Geometry &g, long long batch, const long long *idx) {
  long long o = 0;
  for (int d = 0; d < g.rank; ++d) o = o * (d ? g.embed[d] : 1) + idx[d];
  return batch * g.dist + o * g.stride;
}
// Linear contiguous index (batch, i0..i_{r-1}) over sizes n -> multi-index
__device__ inline long long unravel(long long lin, int rank, const long long *n, long long *idx) {
  for (int d = rank - 1; d >= 0; --d) { idx[d] = lin % n[d]; lin /= n[d]; }
  return lin;  // batch
}

// gather: input (real or complex, any layout) -> contiguous complex W over full sizes N.
// For C2R input (half spectrum) the missing half is rebuilt from Hermitian symmetry.
template <class R, class S, bool RealIn, bool HalfIn>
__global__ void gather(const void *in, Geometry gi, cpx<R> *W, int rank, Geometry full, long long total) {
  for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total;
       t += (long long)gridDim.x * blockDim.x) {
    long long idx[MAXR];
    long long b = unravel(t, rank, full.n, idx);
    cpx<R> v;
    if (RealIn) {
      v = {load((const S *)in + offset(gi, b, idx)), R(0)};
    } else if (HalfIn) {
      long long last = full.n[rank - 1], keep = last / 2 + 1;
      if (idx[rank - 1] < keep) {
        const S *c = (const S *)in + 2 * offset(gi, b, idx);
        v = {load(c), load(c + 1)};
      } else {  // X[k] = conj(X[(N-k) mod N]) over every dimension
        long long j[MAXR];
        for (int d = 0; d < rank; ++d) j[d] = (full.n[d] - idx[d]) % full.n[d];
        const S *c = (const S *)in + 2 * offset(gi, b, j);
        v = {load(c), -load(c + 1)};
      }
    } else {
      const S *c = (const S *)in + 2 * offset(gi, b, idx);
      v = {load(c), load(c + 1)};
    }
    W[t] = v;
  }
}
// scatter: contiguous complex W -> output (complex half/full spectrum or real part)
template <class R, class S, bool RealOut>
__global__ void scatter(const cpx<R> *W, void *out, Geometry go, int rank, Geometry full,
                        long long total_out) {
  for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total_out;
       t += (long long)gridDim.x * blockDim.x) {
    long long idx[MAXR];
    long long b = unravel(t, rank, go.n, idx);  // output logical sizes
    long long lin = b;
    for (int d = 0; d < rank; ++d) lin = lin * full.n[d] + idx[d];
    if (RealOut) {
      store((S *)out + offset(go, b, idx), W[lin].x);
    } else {
      S *c = (S *)out + 2 * offset(go, b, idx);
      store(c, W[lin].x);
      store(c + 1, W[lin].y);
    }
  }
}

// One dimension of a contiguous array: lines of length n, element stride s.
__device__ inline long long line_base(long long l, long long n, long long s) {
  return (l / s) * (n * s) + (l % s);
}
__device__ inline long long bitrev(long long v, int bits) {
  long long r = 0;
  for (int i = 0; i < bits; ++i) { r = (r << 1) | (v & 1); v >>= 1; }
  return r;
}
template <class R>
__global__ void permute(const cpx<R> *src, cpx<R> *dst, long long n, long long s, int bits, long long total) {
  for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total;
       t += (long long)gridDim.x * blockDim.x) {
    long long l = t / n, j = t % n, base = line_base(l, n, s);
    dst[base + bitrev(j, bits) * s] = src[base + j * s];
  }
}
template <class R>
__global__ void butterfly(cpx<R> *x, long long n, long long s, long long h, int sign, long long total_half) {
  for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total_half;
       t += (long long)gridDim.x * blockDim.x) {
    long long l = t / (n / 2), b = t % (n / 2), base = line_base(l, n, s);
    long long group = b / h, pos = b % h, i0 = group * 2 * h + pos, i1 = i0 + h;
    cpx<R> w = twiddle<R>(pos, 2 * h, sign), u = x[base + i0 * s], v = cmul(w, x[base + i1 * s]);
    x[base + i0 * s] = {u.x + v.x, u.y + v.y};
    x[base + i1 * s] = {u.x - v.x, u.y - v.y};
  }
}
template <class R>
__global__ void dft(const cpx<R> *src, cpx<R> *dst, long long n, long long s, int sign, long long total) {
  for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total;
       t += (long long)gridDim.x * blockDim.x) {
    long long l = t / n, k = t % n, base = line_base(l, n, s);
    cpx<R> acc{R(0), R(0)};
    for (long long j = 0; j < n; ++j) {
      cpx<R> p = cmul(src[base + j * s], twiddle<R>(j * k, n, sign));
      acc.x += p.x; acc.y += p.y;
    }
    dst[base + k * s] = acc;
  }
}

struct Plan {
  bool made = false, auto_alloc = true;
  int rank = 0, kind = 0;  // kind: 0 C2C, 1 R2C, 2 C2R
  bool f64 = false, f16 = false;
  long long batch = 1, total = 0;  // total complex elements in the full workspace
  Geometry gin{}, gout{}, full{};
  void *work = nullptr;
  bool own_work = false;
  cudaStream_t stream = nullptr;
};
std::mutex mu;
std::vector<Plan *> &plans() { static auto *v = new std::vector<Plan *>; return *v; }
Plan *get(cufftHandle h) {
  std::lock_guard<std::mutex> g(mu);
  return h >= 0 && h < (int)plans().size() ? plans()[h] : nullptr;
}
int blocks_for(long long n) { long long b = (n + 255) / 256; return (int)(b < 1 ? 1 : b > 65535 ? 65535 : b); }
size_t workspace_bytes(const Plan &p) { return 2 * (size_t)p.total * (p.f64 ? 16 : 8); }

template <class R, class S> cufftResult run(Plan &p, const void *in, void *out, int direction) {
  cpx<R> *W0 = (cpx<R> *)p.work, *W1 = W0 + p.total;
  cudaStream_t s = p.stream;
  const int sign = direction == CUFFT_FORWARD ? -1 : 1;
  if (p.kind == 1) gather<R, S, true, false><<<blocks_for(p.total), 256, 0, s>>>(in, p.gin, W0, p.rank, p.full, p.total);
  else if (p.kind == 2) gather<R, S, false, true><<<blocks_for(p.total), 256, 0, s>>>(in, p.gin, W0, p.rank, p.full, p.total);
  else gather<R, S, false, false><<<blocks_for(p.total), 256, 0, s>>>(in, p.gin, W0, p.rank, p.full, p.total);
  long long stride = 1;
  for (int d = p.rank - 1; d >= 0; --d) {
    long long n = p.full.n[d];
    if (n > 1) {
      if ((n & (n - 1)) == 0) {
        int bits = 0;
        while ((1LL << bits) < n) ++bits;
        permute<R><<<blocks_for(p.total), 256, 0, s>>>(W0, W1, n, stride, bits, p.total);
        for (long long h = 1; h < n; h *= 2)
          butterfly<R><<<blocks_for(p.total / 2), 256, 0, s>>>(W1, n, stride, h, sign, p.total / 2);
      } else {
        dft<R><<<blocks_for(p.total), 256, 0, s>>>(W0, W1, n, stride, sign, p.total);
      }
      cpx<R> *t = W0; W0 = W1; W1 = t;  // result now in W0
    }
    stride *= n;
  }
  long long total_out = p.batch;
  for (int d = 0; d < p.rank; ++d) total_out *= p.gout.n[d];
  if (p.kind == 2) scatter<R, S, true><<<blocks_for(total_out), 256, 0, s>>>(W0, out, p.gout, p.rank, p.full, total_out);
  else scatter<R, S, false><<<blocks_for(total_out), 256, 0, s>>>(W0, out, p.gout, p.rank, p.full, total_out);
  return cudaGetLastError() == cudaSuccess ? CUFFT_SUCCESS : CUFFT_EXEC_FAILED;
}

Geometry side(int rank, const long long *n, const long long *embed, long long stride, long long dist,
              bool half_last) {
  Geometry g{};
  g.rank = rank;
  for (int d = 0; d < rank; ++d) g.n[d] = n[d];
  if (half_last) g.n[rank - 1] = n[rank - 1] / 2 + 1;
  long long prod = 1;
  for (int d = 0; d < rank; ++d) {
    g.embed[d] = embed ? embed[d] : g.n[d];
    prod *= g.n[d];
  }
  g.stride = embed ? stride : 1;
  g.dist = embed ? dist : prod;
  return g;
}
} // namespace

extern "C" {
cufftResult cufftCreate(cufftHandle *h) {
  if (!h) return CUFFT_INVALID_VALUE;
  std::lock_guard<std::mutex> g(mu);
  plans().push_back(new Plan);
  *h = (cufftHandle)(plans().size() - 1);
  return CUFFT_SUCCESS;
}
cufftResult cufftDestroy(cufftHandle h) {
  Plan *p = get(h);
  if (!p) return CUFFT_INVALID_PLAN;
  if (p->own_work) cudaFree(p->work);
  std::lock_guard<std::mutex> g(mu);
  delete plans()[h];
  plans()[h] = nullptr;
  return CUFFT_SUCCESS;
}
cufftResult cufftSetAutoAllocation(cufftHandle h, int a) {
  Plan *p = get(h);
  if (!p) return CUFFT_INVALID_PLAN;
  p->auto_alloc = a != 0;
  return CUFFT_SUCCESS;
}
cufftResult cufftSetStream(cufftHandle h, cudaStream_t s) {
  Plan *p = get(h);
  if (!p) return CUFFT_INVALID_PLAN;
  p->stream = s;
  return CUFFT_SUCCESS;
}
cufftResult cufftSetWorkArea(cufftHandle h, void *w) {
  Plan *p = get(h);
  if (!p) return CUFFT_INVALID_PLAN;
  if (p->own_work) { cudaFree(p->work); p->own_work = false; }
  p->work = w;
  return CUFFT_SUCCESS;
}
cufftResult cufftGetVersion(int *v) {
  if (!v) return CUFFT_INVALID_VALUE;
  *v = CUFFT_VERSION;
  return CUFFT_SUCCESS;
}
cufftResult cufftXtMakePlanMany(cufftHandle h, int rank, long long *n, long long *inembed, long long istride,
                                long long idist, cudaDataType itype, long long *onembed, long long ostride,
                                long long odist, cudaDataType otype, long long batch, size_t *work,
                                cudaDataType etype) {
  Plan *p = get(h);
  if (!p) return CUFFT_INVALID_PLAN;
  if (rank < 1 || rank > MAXR || batch < 1 || !n) return CUFFT_INVALID_VALUE;
  for (int d = 0; d < rank; ++d) if (n[d] < 1) return CUFFT_INVALID_SIZE;
  int kind;
  p->f16 = false;
  if (itype == CUDA_C_16F && otype == CUDA_C_16F && etype == CUDA_C_16F) { kind = 0; p->f64 = false; p->f16 = true; }
  else if (itype == CUDA_R_16F && otype == CUDA_C_16F && etype == CUDA_C_16F) { kind = 1; p->f64 = false; p->f16 = true; }
  else if (itype == CUDA_C_16F && otype == CUDA_R_16F && etype == CUDA_C_16F) { kind = 2; p->f64 = false; p->f16 = true; }
  else if (itype == CUDA_C_32F && otype == CUDA_C_32F && etype == CUDA_C_32F) { kind = 0; p->f64 = false; }
  else if (itype == CUDA_C_64F && otype == CUDA_C_64F && etype == CUDA_C_64F) { kind = 0; p->f64 = true; }
  else if (itype == CUDA_R_32F && otype == CUDA_C_32F && etype == CUDA_C_32F) { kind = 1; p->f64 = false; }
  else if (itype == CUDA_R_64F && otype == CUDA_C_64F && etype == CUDA_C_64F) { kind = 1; p->f64 = true; }
  else if (itype == CUDA_C_32F && otype == CUDA_R_32F && etype == CUDA_C_32F) { kind = 2; p->f64 = false; }
  else if (itype == CUDA_C_64F && otype == CUDA_R_64F && etype == CUDA_C_64F) { kind = 2; p->f64 = true; }
  else return CUFFT_NOT_SUPPORTED;  // bfloat16 (unsupported by cuFFT too) and mixed combinations
  p->kind = kind;
  p->rank = rank;
  p->batch = batch;
  p->full = side(rank, n, nullptr, 1, 0, false);
  p->gin = side(rank, n, inembed, istride, idist, kind == 2);
  p->gout = side(rank, n, onembed, ostride, odist, kind == 1);
  p->total = batch;
  for (int d = 0; d < rank; ++d) p->total *= n[d];
  p->made = true;
  if (work) *work = workspace_bytes(*p);
  return CUFFT_SUCCESS;
}
cufftResult cufftXtExec(cufftHandle h, void *in, void *out, int direction) {
  Plan *p = get(h);
  if (!p || !p->made) return CUFFT_INVALID_PLAN;
  if (p->kind == 1 && direction != CUFFT_FORWARD) direction = CUFFT_FORWARD;
  if (p->kind == 2) direction = CUFFT_INVERSE;
  if (!p->work) {
    if (!p->auto_alloc) return CUFFT_NO_WORKSPACE;
    if (cudaMalloc(&p->work, workspace_bytes(*p)) != cudaSuccess) return CUFFT_ALLOC_FAILED;
    p->own_work = true;
  }
  if (p->f16) return run<float, h16>(*p, in, out, direction);
  return p->f64 ? run<double, double>(*p, in, out, direction) : run<float, float>(*p, in, out, direction);
}
}
