// cuRAND host API for the macOS TinyGPU build (P2.7 27-G).
//
// Generators run on the GPU through NVIDIA's device API headers
// (curand_kernel.h), arranged the way NVIDIA's host API lays out its output,
// established against reference sequences from NVIDIA's libcurand 10.3.9
// (curand_ref/): for a given seed, offset and ordering the outputs are
// bit-identical.
//
//   XORWOW, MRG32k3a  one persistent state per lane; output g comes from lane
//                     g mod S (S = 4096, or 81920 for MRG32k3a BEST/DEFAULT)
//   Philox4_32_10     counter-based; lane k = output block of 4 (subsequence k)
//   MTGP32            192 (64 for LEGACY) blocks of 256 per round; the rest of
//                     a partly used round is kept for the next call
//   Sobol32/64        Gray-code points from the Joe-Kuo D(6) direction numbers
//                     (third_party/joe-kuo), dimension-major output
//
// MT19937 and the scrambled Sobol types run with locally derived parameters
// and do not reproduce NVIDIA's sequences (P2.7 G limits).
#include <curand.h>
#include <curand_kernel.h>
#include <curand_mtgp32_host.h>
#include <curand_mtgp32dc_p_11213.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>
#include "curand_joekuo.h"

namespace {
using S = curandStatus_t;
constexpr S ok = CURAND_STATUS_SUCCESS;
constexpr int kVersion = 10309;
enum Dist { U32, U64, UNIF, UNIFD, NORM, NORMD, LNORM, LNORMD, POIS };
struct Args {
  float mf = 0, sf = 1;
  double md = 0, sd = 1, lambda = 1;
};

// ---- Per-lane output for state-based generators --------------------------------
template <class St> __device__ __forceinline__ void emit(St *s, int dist, Args a, void *out, size_t i) {
  switch (dist) {
  case U32: static_cast<unsigned *>(out)[i] = curand(s); break;
  case UNIF: static_cast<float *>(out)[i] = curand_uniform(s); break;
  case UNIFD: static_cast<double *>(out)[i] = curand_uniform_double(s); break;
  case NORM: static_cast<float *>(out)[i] = curand_normal(s) * a.sf + a.mf; break;
  case NORMD: static_cast<double *>(out)[i] = curand_normal_double(s) * a.sd + a.md; break;
  case LNORM: static_cast<float *>(out)[i] = curand_log_normal(s, a.mf, a.sf); break;
  case LNORMD: static_cast<double *>(out)[i] = curand_log_normal_double(s, a.md, a.sd); break;
  case POIS: static_cast<unsigned *>(out)[i] = curand_poisson(s, a.lambda); break;
  }
}
// Box-Muller pairs: normal and log-normal outputs come two at a time.
__host__ __device__ inline bool paired(int dist) { return dist == NORM || dist == NORMD || dist == LNORM || dist == LNORMD; }
template <class St> __device__ __forceinline__ void emitPair(St *s, int dist, Args a, void *out, size_t i) {
  switch (dist) {
  case NORM: { float2 v = curand_normal2(s); static_cast<float *>(out)[i] = v.x * a.sf + a.mf; static_cast<float *>(out)[i + 1] = v.y * a.sf + a.mf; break; }
  case NORMD: { double2 v = curand_normal2_double(s); static_cast<double *>(out)[i] = v.x * a.sd + a.md; static_cast<double *>(out)[i + 1] = v.y * a.sd + a.md; break; }
  case LNORM: { float2 v = curand_log_normal2(s, a.mf, a.sf); static_cast<float *>(out)[i] = v.x; static_cast<float *>(out)[i + 1] = v.y; break; }
  case LNORMD: { double2 v = curand_log_normal2_double(s, a.md, a.sd); static_cast<double *>(out)[i] = v.x; static_cast<double *>(out)[i + 1] = v.y; break; }
  }
}
// XORWOW / MRG32k3a (NVIDIA's host layout): the generator position counts
// units, one output or one Box-Muller pair for the normal distributions, and
// starts at the offset. Unit q goes to lane q mod lanes, which draws from its
// own state (skipped past its share of the offset at seeding). Lanes resume
// from saved states, so calls continue exactly.
template <class St>
__global__ void kLanes(St *states, unsigned long long lanes, unsigned long long U, unsigned long long units, int dist,
                       Args a, void *out) {
  unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (t >= lanes)
    return;
  St s = states[t];
  bool pair = paired(dist);
  unsigned long long first = U + (t + lanes - U % lanes) % lanes;
  for (unsigned long long q = first; q < U + units; q += lanes) {
    if (pair)
      emitPair(&s, dist, a, out, 2 * (q - U));
    else
      emit(&s, dist, a, out, q - U);
  }
  states[t] = s;
}
template <class St>
__global__ void kSeedLanes(St *states, unsigned long long lanes, unsigned long long seed, unsigned long long offset,
                           int seeded) {
  unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (t >= lanes)
    return;
  unsigned long long skip = offset > t ? (offset - t + lanes - 1) / lanes : 0;
  if (seeded)
    curand_init(seed + t, 0, skip, &states[t]); // XORWOW PSEUDO_SEEDED: one seed per lane
  else
    curand_init(seed, t, skip, &states[t]);
}

// ---- Philox: block k (subsequence k) holds outputs 4k..4k+3 --------------------
__global__ void kPhilox(unsigned long long seed, unsigned long long G, size_t n, int dist, Args a, void *out) {
  unsigned long long k = G / 4 + blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  unsigned long long base = k * 4;
  if (base >= G + n)
    return;
  curandStatePhilox4_32_10_t s;
  curand_init(seed, k, 0, &s);
  unsigned u[4];
  float f[4];
  double d[4];
  switch (dist) {
  case U32: { uint4 v = curand4(&s); u[0] = v.x, u[1] = v.y, u[2] = v.z, u[3] = v.w; break; }
  case UNIF: { float4 v = curand_uniform4(&s); f[0] = v.x, f[1] = v.y, f[2] = v.z, f[3] = v.w; break; }
  case UNIFD: { double2 p = curand_uniform2_double(&s), q = curand_uniform2_double(&s); d[0] = p.x, d[1] = p.y, d[2] = q.x, d[3] = q.y; break; }
  case NORM: { float4 v = curand_normal4(&s); f[0] = v.x, f[1] = v.y, f[2] = v.z, f[3] = v.w; for (int j = 0; j < 4; j++) f[j] = f[j] * a.sf + a.mf; break; }
  case NORMD: { double2 p = curand_normal2_double(&s), q = curand_normal2_double(&s); d[0] = p.x, d[1] = p.y, d[2] = q.x, d[3] = q.y; for (int j = 0; j < 4; j++) d[j] = d[j] * a.sd + a.md; break; }
  case LNORM: { float4 v = curand_log_normal4(&s, a.mf, a.sf); f[0] = v.x, f[1] = v.y, f[2] = v.z, f[3] = v.w; break; }
  case LNORMD: { double2 p = curand_log_normal2_double(&s, a.md, a.sd), q = curand_log_normal2_double(&s, a.md, a.sd); d[0] = p.x, d[1] = p.y, d[2] = q.x, d[3] = q.y; break; }
  case POIS: { uint4 v = curand_poisson4(&s, a.lambda); u[0] = v.x, u[1] = v.y, u[2] = v.z, u[3] = v.w; break; }
  }
  for (int j = 0; j < 4; j++) {
    unsigned long long g = base + j;
    if (g < G || g >= G + n)
      continue;
    size_t i = g - G;
    if (dist == U32 || dist == POIS)
      static_cast<unsigned *>(out)[i] = u[j];
    else if (dist == UNIF || dist == NORM || dist == LNORM)
      static_cast<float *>(out)[i] = f[j];
    else
      static_cast<double *>(out)[i] = d[j];
  }
}

// ---- Single-draw transforms (MTGP32 rounds, Sobol32) ---------------------------
// Args travels by value and these helpers are force-inlined: a by-value kernel
// parameter passed by reference to an out-of-line function compiles to PTX
// cvta.param, which this runtime never completes (build_toolkit.sh checks).
__device__ __forceinline__ void fromDraw(unsigned x, int dist, Args a, void *out, size_t i) {
  switch (dist) {
  case U32: static_cast<unsigned *>(out)[i] = x; break;
  case UNIF: static_cast<float *>(out)[i] = _curand_uniform(x); break;
  case UNIFD: static_cast<double *>(out)[i] = _curand_uniform_double(x); break;
  case NORM: static_cast<float *>(out)[i] = _curand_normal_icdf(x) * a.sf + a.mf; break;
  case NORMD: static_cast<double *>(out)[i] = _curand_normal_icdf_double(x) * a.sd + a.md; break;
  case LNORM: static_cast<float *>(out)[i] = expf(a.mf + a.sf * _curand_normal_icdf(x)); break;
  case LNORMD: static_cast<double *>(out)[i] = exp(a.md + a.sd * _curand_normal_icdf_double(x)); break;
  case POIS: static_cast<unsigned *>(out)[i] = _curand_poisson(x, a.lambda); break;
  }
}
__device__ __forceinline__ void fromDraw64(unsigned long long x, int dist, Args a, void *out, size_t i) {
  switch (dist) {
  case U64: static_cast<unsigned long long *>(out)[i] = x; break;
  case UNIF: static_cast<float *>(out)[i] = _curand_uniform(x); break;
  case UNIFD: static_cast<double *>(out)[i] = _curand_uniform_double(x); break;
  case NORM: static_cast<float *>(out)[i] = _curand_normal_icdf(x) * a.sf + a.mf; break;
  case NORMD: static_cast<double *>(out)[i] = _curand_normal_icdf_double(x) * a.sd + a.md; break;
  case LNORM: static_cast<float *>(out)[i] = expf(a.mf + a.sf * _curand_normal_icdf(x)); break;
  case LNORMD: static_cast<double *>(out)[i] = exp(a.md + a.sd * _curand_normal_icdf_double(x)); break;
  case POIS: static_cast<unsigned *>(out)[i] = _curand_poisson(x, a.lambda); break;
  }
}
// MTGP32: `rounds` rounds of blocks x 256 raw draws into raw[] (round-major).
__global__ void kMtgp(curandStateMtgp32 *st, int rounds, unsigned *raw) {
  for (int r = 0; r < rounds; r++)
    raw[((size_t)r * gridDim.x + blockIdx.x) * 256 + threadIdx.x] = curand(&st[blockIdx.x]);
}
__global__ void kTransform(const unsigned *raw, size_t n, int dist, Args a, void *out) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n)
    fromDraw(raw[i], dist, a, out, i);
}
// Binomial(n, p) from one uniform double per output: exact inversion of the
// CDF (pmf recurrence from 0) while the variance is moderate, else the
// continuity-corrected normal approximation (P2.7 G limits).
__global__ void kBinomial(double *u, size_t count, unsigned n, double p, unsigned *out) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  double v = u[i], q = 1 - p, var = n * p * q;
  if (var > 1e4) {
    double x = floor(n * p + sqrt(var) * normcdfinv(v) + 0.5);
    out[i] = unsigned(x < 0 ? 0 : x > n ? n : x);
    return;
  }
  if (p <= 0 || p >= 1) {
    out[i] = p >= 1 ? n : 0;
    return;
  }
  double pmf = exp(n * log(q)), cdf = pmf, r = p / q;
  unsigned k = 0;
  while (v > cdf && k < n) {
    pmf *= r * double(n - k) / double(k + 1);
    k++;
    cdf += pmf;
  }
  out[i] = k;
}
// Sobol: point index j of dimension d is the XOR of the direction vectors picked
// by the Gray code of j (optionally XOR a scramble constant).
template <class T>
__global__ void kSobol(const T *dir, const T *scr, unsigned dims, unsigned long long G, size_t per, int dist, Args a,
                       void *out) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= per * dims)
    return;
  unsigned d = unsigned(i / per);
  unsigned long long j = G + i % per, gray = j ^ (j >> 1);
  T x = scr ? scr[d] : T(0);
  const T *v = dir + (size_t)d * (sizeof(T) * 8);
  for (int k = 0; gray; k++, gray >>= 1)
    if (gray & 1)
      x ^= v[k];
  if constexpr (sizeof(T) == 4)
    fromDraw(x, dist, a, out, i);
  else
    fromDraw64(x, dist, a, out, i);
}

// ---- MT19937 (local parameters; see the G limits) -------------------------------
struct Mt { unsigned mt[624]; int i; };
__device__ inline unsigned mtNext(Mt &m) {
  if (m.i >= 624) {
    for (int k = 0; k < 624; k++) {
      unsigned y = (m.mt[k] & 0x80000000u) | (m.mt[(k + 1) % 624] & 0x7fffffffu);
      m.mt[k] = m.mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0);
    }
    m.i = 0;
  }
  unsigned y = m.mt[m.i++];
  y ^= y >> 11;
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  return y ^ (y >> 18);
}
__global__ void kMtSeed(Mt *m, unsigned lanes, unsigned long long seed) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= lanes)
    return;
  // Each lane: init_genrand of a seed mixed with the lane number (splitmix64).
  unsigned long long z = seed + 0x9e3779b97f4a7c15ull * (t + 1);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  unsigned s = unsigned(z ^ (z >> 31));
  m[t].mt[0] = s;
  for (int k = 1; k < 624; k++)
    m[t].mt[k] = 1812433253u * (m[t].mt[k - 1] ^ (m[t].mt[k - 1] >> 30)) + k;
  m[t].i = 624;
}
__global__ void kMtLanes(Mt *m, unsigned lanes, unsigned long long G, size_t n, unsigned *raw) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= lanes)
    return;
  Mt s = m[t];
  unsigned long long first = G + (t + lanes - G % lanes) % lanes;
  for (unsigned long long g = first; g < G + n; g += lanes)
    raw[g - G] = mtNext(s);
  m[t] = s;
}

// ---- Direction vectors and scramble constants (host tables) ---------------------
constexpr int kDims = 20000;
std::once_flag dirOnce;
std::vector<unsigned> dir32, dir32s, scr32;
std::vector<unsigned long long> dir64, dir64s, scr64;
unsigned long long splitmix(unsigned long long &z) {
  z += 0x9e3779b97f4a7c15ull;
  unsigned long long r = z;
  r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9ull;
  r = (r ^ (r >> 27)) * 0x94d049bb133111ebull;
  return r ^ (r >> 31);
}
template <class T> void joeKuo(std::vector<T> &V, int bits) {
  V.assign((size_t)kDims * bits, 0);
  for (int k = 0; k < bits; k++)
    V[k] = T(1) << (bits - 1 - k);
  for (int d = 1; d < kDims; d++) {
    int s = jk_s[d - 1];
    unsigned a = jk_a[d - 1];
    const unsigned *m = jk_m + jk_off[d - 1];
    T *v = &V[(size_t)d * bits];
    for (int k = 0; k < s && k < bits; k++)
      v[k] = T(m[k]) << (bits - 1 - k);
    for (int k = s; k < bits; k++) {
      T x = v[k - s] ^ (v[k - s] >> s);
      for (int j = 1; j < s; j++)
        if ((a >> (s - 1 - j)) & 1)
          x ^= v[k - j];
      v[k] = x;
    }
  }
}
// Scrambled sets: random lower-triangular binary scrambling of each dimension's
// vectors plus a random XOR constant, from a fixed seed. Valid scrambled Sobol
// points, but not NVIDIA's constants (NVIDIA ships those as data).
template <class T> void scramble(const std::vector<T> &V, std::vector<T> &Vs, std::vector<T> &C, int bits,
                                 unsigned long long seed) {
  Vs.assign(V.size(), 0);
  C.assign(kDims, 0);
  unsigned long long z = seed;
  for (int d = 0; d < kDims; d++) {
    std::vector<T> L(bits); // row r of L: lower-triangular with unit diagonal, bit r is the diagonal
    for (int r = 0; r < bits; r++) {
      T row = T(splitmix(z));
      T below = r ? (T(~T(0)) >> (bits - r)) << (bits - r) : 0; // bits above position r (higher-order)
      L[r] = (row & below) | (T(1) << (bits - 1 - r));
    }
    for (int k = 0; k < bits; k++) {
      T v = V[(size_t)d * bits + k], out = 0;
      for (int r = 0; r < bits; r++) {
        T bit = T(__builtin_popcountll((unsigned long long)(L[r] & v)) & 1);
        out |= bit << (bits - 1 - r);
      }
      Vs[(size_t)d * bits + k] = out;
    }
    C[d] = T(splitmix(z));
  }
}
void buildTables() {
  std::call_once(dirOnce, [] {
    joeKuo(dir32, 32);
    joeKuo(dir64, 64);
    scramble(dir32, dir32s, scr32, 32, 0x5eed0032ull);
    scramble(dir64, dir64s, scr64, 64, 0x5eed0064ull);
  });
}

int gridFor(unsigned long long n, int t = 256) { return int((n + t - 1) / t); }
bool pseudo(int t) {
  return t == CURAND_RNG_PSEUDO_XORWOW || t == CURAND_RNG_PSEUDO_MRG32K3A || t == CURAND_RNG_PSEUDO_MTGP32 ||
         t == CURAND_RNG_PSEUDO_MT19937 || t == CURAND_RNG_PSEUDO_PHILOX4_32_10;
}
bool quasi(int t) {
  return t == CURAND_RNG_QUASI_SOBOL32 || t == CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 ||
         t == CURAND_RNG_QUASI_SOBOL64 || t == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64;
}
bool sobol64(int t) { return t == CURAND_RNG_QUASI_SOBOL64 || t == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64; }
// Orderings each host generator accepts (as NVIDIA's libcurand 10.3.9 does).
bool orderingOk(int t, int o) {
  switch (t) {
  case CURAND_RNG_PSEUDO_XORWOW:
    return o == CURAND_ORDERING_PSEUDO_BEST || o == CURAND_ORDERING_PSEUDO_DEFAULT ||
           o == CURAND_ORDERING_PSEUDO_SEEDED || o == CURAND_ORDERING_PSEUDO_LEGACY;
  case CURAND_RNG_PSEUDO_MRG32K3A:
  case CURAND_RNG_PSEUDO_MTGP32:
  case CURAND_RNG_PSEUDO_PHILOX4_32_10:
    return o == CURAND_ORDERING_PSEUDO_BEST || o == CURAND_ORDERING_PSEUDO_DEFAULT ||
           o == CURAND_ORDERING_PSEUDO_LEGACY;
  case CURAND_RNG_PSEUDO_MT19937:
    return o == CURAND_ORDERING_PSEUDO_DEFAULT || o == CURAND_ORDERING_PSEUDO_LEGACY;
  default:
    return o == CURAND_ORDERING_QUASI_DEFAULT;
  }
}
} // namespace

struct curandGenerator_st {
  int type = 0, ordering = 0;
  bool host = false, ready = false;
  unsigned long long seed = 0, offset = 0, G = 0;
  unsigned dims = 1;
  cudaStream_t stream = nullptr;
  void *states = nullptr; // lane states (XORWOW, MRG32k3a, MT19937) or MTGP32 block states
  unsigned long long lanes = 0;
  mtgp32_kernel_params *kp = nullptr;
  unsigned *round = nullptr; // MTGP32: raw draws of the latest round
  unsigned long long roundIndex = ~0ull;
  void *dir = nullptr, *scr = nullptr; // Sobol tables on the device
  ~curandGenerator_st() {
    cudaFree(states);
    cudaFree(kp);
    cudaFree(round);
    cudaFree(dir);
    cudaFree(scr);
  }
};

namespace {
void reset(curandGenerator_t g) {
  g->ready = false;
  g->G = g->offset;
  g->roundIndex = ~0ull;
}
unsigned long long laneCount(curandGenerator_t g) {
  switch (g->type) {
  case CURAND_RNG_PSEUDO_XORWOW: return 4096;
  case CURAND_RNG_PSEUDO_MRG32K3A: return g->ordering == CURAND_ORDERING_PSEUDO_LEGACY ? 4096 : 81920;
  case CURAND_RNG_PSEUDO_MTGP32: return g->ordering == CURAND_ORDERING_PSEUDO_LEGACY ? 64 : 192;
  case CURAND_RNG_PSEUDO_MT19937: return 8192;
  default: return 0;
  }
}
S prepare(curandGenerator_t g) {
  if (g->ready)
    return ok;
  cudaFree(g->states);
  g->states = nullptr;
  g->lanes = laneCount(g);
  cudaStream_t st = g->stream;
  switch (g->type) {
  case CURAND_RNG_PSEUDO_XORWOW:
    if (cudaMalloc(&g->states, g->lanes * sizeof(curandStateXORWOW_t)) != cudaSuccess)
      return CURAND_STATUS_ALLOCATION_FAILED;
    kSeedLanes<<<gridFor(g->lanes), 256, 0, st>>>((curandStateXORWOW_t *)g->states, g->lanes, g->seed, g->offset,
                                                  g->ordering == CURAND_ORDERING_PSEUDO_SEEDED);
    break;
  case CURAND_RNG_PSEUDO_MRG32K3A:
    if (cudaMalloc(&g->states, g->lanes * sizeof(curandStateMRG32k3a_t)) != cudaSuccess)
      return CURAND_STATUS_ALLOCATION_FAILED;
    kSeedLanes<<<gridFor(g->lanes), 256, 0, st>>>((curandStateMRG32k3a_t *)g->states, g->lanes, g->seed, g->offset, 0);
    break;
  case CURAND_RNG_PSEUDO_MTGP32:
    if (cudaMalloc(&g->states, g->lanes * sizeof(curandStateMtgp32)) != cudaSuccess ||
        (!g->kp && cudaMalloc(&g->kp, sizeof(mtgp32_kernel_params)) != cudaSuccess) ||
        (!g->round && cudaMalloc(&g->round, 192 * 256 * sizeof(unsigned)) != cudaSuccess))
      return CURAND_STATUS_ALLOCATION_FAILED;
    if (curandMakeMTGP32Constants(mtgp32dc_params_fast_11213, g->kp) != ok ||
        curandMakeMTGP32KernelState((curandStateMtgp32 *)g->states, mtgp32dc_params_fast_11213, g->kp,
                                    int(g->lanes), g->seed) != ok)
      return CURAND_STATUS_INITIALIZATION_FAILED;
    break;
  case CURAND_RNG_PSEUDO_MT19937:
    if (cudaMalloc(&g->states, g->lanes * sizeof(Mt)) != cudaSuccess)
      return CURAND_STATUS_ALLOCATION_FAILED;
    kMtSeed<<<gridFor(g->lanes), 256, 0, st>>>((Mt *)g->states, unsigned(g->lanes), g->seed);
    break;
  default:
    if (quasi(g->type) && !g->dir) {
      buildTables();
      bool s64 = sobol64(g->type), scr = g->type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 ||
                                       g->type == CURAND_RNG_QUASI_SCRAMBLED_SOBOL64;
      size_t vbytes = s64 ? kDims * 64 * 8 : kDims * 32 * 4, cbytes = s64 ? kDims * 8 : kDims * 4;
      const void *v = s64 ? (scr ? (const void *)dir64s.data() : dir64.data()) : (scr ? (const void *)dir32s.data() : dir32.data());
      if (cudaMalloc(&g->dir, vbytes) != cudaSuccess)
        return CURAND_STATUS_ALLOCATION_FAILED;
      cudaMemcpy(g->dir, v, vbytes, cudaMemcpyHostToDevice);
      if (scr) {
        if (cudaMalloc(&g->scr, cbytes) != cudaSuccess)
          return CURAND_STATUS_ALLOCATION_FAILED;
        cudaMemcpy(g->scr, s64 ? (const void *)scr64.data() : (const void *)scr32.data(), cbytes, cudaMemcpyHostToDevice);
      }
    }
    break;
  }
  if (cudaGetLastError() != cudaSuccess)
    return CURAND_STATUS_LAUNCH_FAILURE;
  g->ready = true;
  return ok;
}

size_t elemSize(int dist) { return dist == UNIFD || dist == NORMD || dist == LNORMD || dist == U64 ? 8 : 4; }

S generate(curandGenerator_t g, void *out, size_t n, int dist, Args a) {
  if (!g)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (!n)
    return ok;
  if (!out)
    return CURAND_STATUS_OUT_OF_RANGE;
  bool q = quasi(g->type);
  if (dist == U64 && !sobol64(g->type))
    return CURAND_STATUS_TYPE_ERROR;
  if (dist == U32 && sobol64(g->type))
    return CURAND_STATUS_TYPE_ERROR;
  if (q && n % g->dims)
    return CURAND_STATUS_LENGTH_NOT_MULTIPLE;
  if (!q && (dist == NORM || dist == NORMD || dist == LNORM || dist == LNORMD) && n % 2)
    return CURAND_STATUS_LENGTH_NOT_MULTIPLE;
  S s = prepare(g);
  if (s != ok)
    return s;
  void *dst = out;
  if (g->host && cudaMalloc(&dst, n * elemSize(dist)) != cudaSuccess)
    return CURAND_STATUS_ALLOCATION_FAILED;
  cudaStream_t st = g->host ? nullptr : g->stream;
  switch (g->type) {
  case CURAND_RNG_PSEUDO_XORWOW:
  case CURAND_RNG_PSEUDO_MRG32K3A: {
    unsigned long long units = paired(dist) ? n / 2 : n; // G counts units here
    if (g->type == CURAND_RNG_PSEUDO_XORWOW)
      kLanes<<<gridFor(g->lanes), 256, 0, st>>>((curandStateXORWOW_t *)g->states, g->lanes, g->G, units, dist, a, dst);
    else
      kLanes<<<gridFor(g->lanes), 256, 0, st>>>((curandStateMRG32k3a_t *)g->states, g->lanes, g->G, units, dist, a, dst);
    g->G += units;
    break;
  }
  case CURAND_RNG_PSEUDO_PHILOX4_32_10: {
    unsigned long long blocks = (g->G + n + 3) / 4 - g->G / 4;
    kPhilox<<<gridFor(blocks), 256, 0, st>>>(g->seed, g->G, n, dist, a, dst);
    g->G += n;
    break;
  }
  case CURAND_RNG_PSEUDO_MTGP32: {
    // Rounds of lanes x 256 raw draws; keep the latest round for a partial reuse.
    unsigned long long per = g->lanes * 256, done = 0;
    unsigned *raw = nullptr;
    if (cudaMalloc(&raw, n * sizeof(unsigned)) != cudaSuccess)
      return CURAND_STATUS_ALLOCATION_FAILED;
    while (done < n) {
      unsigned long long r = g->G / per, within = g->G % per;
      if (r != g->roundIndex) {
        if (within == 0 && n - done >= per) { // whole rounds straight into raw
          int rounds = int((n - done) / per);
          kMtgp<<<int(g->lanes), 256, 0, st>>>((curandStateMtgp32 *)g->states, rounds, raw + done);
          cudaMemcpyAsync(g->round, raw + done + (size_t)(rounds - 1) * per, per * sizeof(unsigned),
                          cudaMemcpyDeviceToDevice, st);
          g->roundIndex = r + rounds - 1;
          done += (unsigned long long)rounds * per;
          g->G += (unsigned long long)rounds * per;
          continue;
        }
        kMtgp<<<int(g->lanes), 256, 0, st>>>((curandStateMtgp32 *)g->states, 1, g->round);
        g->roundIndex = r;
      }
      unsigned long long take = per - within < n - done ? per - within : n - done;
      cudaMemcpyAsync(raw + done, g->round + within, take * sizeof(unsigned), cudaMemcpyDeviceToDevice, st);
      done += take;
      g->G += take;
    }
    kTransform<<<gridFor(n), 256, 0, st>>>(raw, n, dist, a, dst);
    cudaStreamSynchronize(st);
    cudaFree(raw);
    break;
  }
  case CURAND_RNG_PSEUDO_MT19937: {
    unsigned *raw = nullptr;
    if (cudaMalloc(&raw, n * sizeof(unsigned)) != cudaSuccess)
      return CURAND_STATUS_ALLOCATION_FAILED;
    kMtLanes<<<gridFor(g->lanes), 256, 0, st>>>((Mt *)g->states, unsigned(g->lanes), g->G, n, raw);
    kTransform<<<gridFor(n), 256, 0, st>>>(raw, n, dist, a, dst);
    g->G += n;
    cudaStreamSynchronize(st);
    cudaFree(raw);
    break;
  }
  default: { // Sobol
    size_t per = n / g->dims;
    if (sobol64(g->type))
      kSobol<unsigned long long><<<gridFor(n), 256, 0, st>>>((const unsigned long long *)g->dir,
                                                              (const unsigned long long *)g->scr, g->dims, g->G, per,
                                                              dist, a, dst);
    else
      kSobol<unsigned><<<gridFor(n), 256, 0, st>>>((const unsigned *)g->dir, (const unsigned *)g->scr, g->dims,
                                                   g->G, per, dist, a, dst);
    g->G += per;
    break;
  }
  }
  if (cudaGetLastError() != cudaSuccess)
    return CURAND_STATUS_LAUNCH_FAILURE;
  if (g->host) {
    cudaError_t e = cudaMemcpy(out, dst, n * elemSize(dist), cudaMemcpyDeviceToHost);
    cudaFree(dst);
    if (e != cudaSuccess)
      return CURAND_STATUS_LAUNCH_FAILURE;
  }
  return ok;
}

S create(curandGenerator_t *gen, curandRngType_t type, bool host) {
  if (!gen)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (!pseudo(type) && !quasi(type))
    return CURAND_STATUS_TYPE_ERROR;
  auto *g = new (std::nothrow) curandGenerator_st;
  if (!g)
    return CURAND_STATUS_ALLOCATION_FAILED;
  g->type = type;
  g->host = host;
  g->ordering = quasi(type) ? CURAND_ORDERING_QUASI_DEFAULT : CURAND_ORDERING_PSEUDO_DEFAULT;
  g->seed = pseudo(type) ? 0ull : 0ull;
  *gen = g;
  return ok;
}
} // namespace

extern "C" {
curandStatus_t curandCreateGenerator(curandGenerator_t *generator, curandRngType_t rng_type) {
  return create(generator, rng_type, false);
}
curandStatus_t curandCreateGeneratorHost(curandGenerator_t *generator, curandRngType_t rng_type) {
  return create(generator, rng_type, true);
}
curandStatus_t curandDestroyGenerator(curandGenerator_t generator) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  delete generator;
  return ok;
}
curandStatus_t curandGetVersion(int *version) {
  if (!version)
    return CURAND_STATUS_OUT_OF_RANGE;
  *version = kVersion;
  return ok;
}
curandStatus_t curandGetProperty(libraryPropertyType type, int *value) {
  if (!value)
    return CURAND_STATUS_OUT_OF_RANGE;
  switch (type) {
  case MAJOR_VERSION: *value = kVersion / 1000; return ok;
  case MINOR_VERSION: *value = kVersion / 100 % 10; return ok;
  case PATCH_LEVEL: *value = kVersion % 100; return ok;
  default: return CURAND_STATUS_OUT_OF_RANGE;
  }
}
curandStatus_t curandSetStream(curandGenerator_t generator, cudaStream_t stream) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  generator->stream = stream;
  return ok;
}
curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t generator, unsigned long long seed) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (!pseudo(generator->type))
    return CURAND_STATUS_TYPE_ERROR;
  generator->seed = seed;
  reset(generator);
  return ok;
}
curandStatus_t curandSetGeneratorOffset(curandGenerator_t generator, unsigned long long offset) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (generator->type == CURAND_RNG_PSEUDO_MTGP32 || generator->type == CURAND_RNG_PSEUDO_MT19937)
    return CURAND_STATUS_TYPE_ERROR;
  generator->offset = offset;
  reset(generator);
  return ok;
}
curandStatus_t curandSetGeneratorOrdering(curandGenerator_t generator, curandOrdering_t order) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (!orderingOk(generator->type, order))
    return CURAND_STATUS_OUT_OF_RANGE;
  generator->ordering = order;
  reset(generator);
  return ok;
}
curandStatus_t curandSetQuasiRandomGeneratorDimensions(curandGenerator_t generator, unsigned int num_dimensions) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (!quasi(generator->type))
    return CURAND_STATUS_TYPE_ERROR;
  if (num_dimensions < 1 || num_dimensions > kDims)
    return CURAND_STATUS_OUT_OF_RANGE;
  generator->dims = num_dimensions;
  reset(generator);
  return ok;
}
curandStatus_t curandGenerateSeeds(curandGenerator_t generator) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  return prepare(generator);
}
curandStatus_t curandGenerate(curandGenerator_t generator, unsigned int *outputPtr, size_t num) {
  return generate(generator, outputPtr, num, U32, {});
}
curandStatus_t curandGenerateLongLong(curandGenerator_t generator, unsigned long long *outputPtr, size_t num) {
  return generate(generator, outputPtr, num, U64, {});
}
curandStatus_t curandGenerateUniform(curandGenerator_t generator, float *outputPtr, size_t num) {
  return generate(generator, outputPtr, num, UNIF, {});
}
curandStatus_t curandGenerateUniformDouble(curandGenerator_t generator, double *outputPtr, size_t num) {
  return generate(generator, outputPtr, num, UNIFD, {});
}
curandStatus_t curandGenerateNormal(curandGenerator_t generator, float *outputPtr, size_t n, float mean,
                                    float stddev) {
  Args a;
  a.mf = mean, a.sf = stddev;
  return generate(generator, outputPtr, n, NORM, a);
}
curandStatus_t curandGenerateNormalDouble(curandGenerator_t generator, double *outputPtr, size_t n, double mean,
                                          double stddev) {
  Args a;
  a.md = mean, a.sd = stddev;
  return generate(generator, outputPtr, n, NORMD, a);
}
curandStatus_t curandGenerateLogNormal(curandGenerator_t generator, float *outputPtr, size_t n, float mean,
                                       float stddev) {
  Args a;
  a.mf = mean, a.sf = stddev;
  return generate(generator, outputPtr, n, LNORM, a);
}
curandStatus_t curandGenerateLogNormalDouble(curandGenerator_t generator, double *outputPtr, size_t n, double mean,
                                             double stddev) {
  Args a;
  a.md = mean, a.sd = stddev;
  return generate(generator, outputPtr, n, LNORMD, a);
}
curandStatus_t curandGeneratePoisson(curandGenerator_t generator, unsigned int *outputPtr, size_t n, double lambda) {
  if (lambda <= 0)
    return CURAND_STATUS_OUT_OF_RANGE;
  Args a;
  a.lambda = lambda;
  return generate(generator, outputPtr, n, POIS, a);
}
curandStatus_t curandGeneratePoissonMethod(curandGenerator_t generator, unsigned int *outputPtr, size_t n,
                                           double lambda, curandMethod_t method) {
  (void)method;
  return curandGeneratePoisson(generator, outputPtr, n, lambda);
}
curandStatus_t curandGetDirectionVectors32(curandDirectionVectors32_t *vectors[],
                                          curandDirectionVectorSet_t set) {
  if (!vectors)
    return CURAND_STATUS_OUT_OF_RANGE;
  buildTables();
  if (set == CURAND_DIRECTION_VECTORS_32_JOEKUO6)
    *vectors = reinterpret_cast<curandDirectionVectors32_t *>(dir32.data());
  else if (set == CURAND_SCRAMBLED_DIRECTION_VECTORS_32_JOEKUO6)
    *vectors = reinterpret_cast<curandDirectionVectors32_t *>(dir32s.data());
  else
    return CURAND_STATUS_OUT_OF_RANGE;
  return ok;
}
curandStatus_t curandGetDirectionVectors64(curandDirectionVectors64_t *vectors[],
                                          curandDirectionVectorSet_t set) {
  if (!vectors)
    return CURAND_STATUS_OUT_OF_RANGE;
  buildTables();
  if (set == CURAND_DIRECTION_VECTORS_64_JOEKUO6)
    *vectors = reinterpret_cast<curandDirectionVectors64_t *>(dir64.data());
  else if (set == CURAND_SCRAMBLED_DIRECTION_VECTORS_64_JOEKUO6)
    *vectors = reinterpret_cast<curandDirectionVectors64_t *>(dir64s.data());
  else
    return CURAND_STATUS_OUT_OF_RANGE;
  return ok;
}
curandStatus_t curandGetScrambleConstants32(unsigned int **constants) {
  if (!constants)
    return CURAND_STATUS_OUT_OF_RANGE;
  buildTables();
  *constants = scr32.data();
  return ok;
}
curandStatus_t curandGenerateBinomial(curandGenerator_t generator, unsigned int *outputPtr, size_t num,
                                      unsigned int n, double p) {
  if (!generator)
    return CURAND_STATUS_NOT_INITIALIZED;
  if (p < 0 || p > 1)
    return CURAND_STATUS_OUT_OF_RANGE;
  if (!num)
    return ok;
  if (!outputPtr)
    return CURAND_STATUS_OUT_OF_RANGE;
  bool host = generator->host;
  double *u = nullptr;
  unsigned *dst = outputPtr;
  if (cudaMalloc(&u, num * sizeof(double)) != cudaSuccess ||
      (host && cudaMalloc(&dst, num * sizeof(unsigned)) != cudaSuccess))
    return CURAND_STATUS_ALLOCATION_FAILED;
  generator->host = false; // draw the uniforms into device memory
  S s = generate(generator, u, num, UNIFD, {});
  generator->host = host;
  if (s == ok) {
    kBinomial<<<gridFor(num), 256, 0, host ? nullptr : generator->stream>>>(u, num, n, p, dst);
    if (cudaGetLastError() != cudaSuccess)
      s = CURAND_STATUS_LAUNCH_FAILURE;
    if (host && s == ok && cudaMemcpy(outputPtr, dst, num * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess)
      s = CURAND_STATUS_LAUNCH_FAILURE;
  }
  cudaStreamSynchronize(host ? nullptr : generator->stream);
  cudaFree(u);
  if (host)
    cudaFree(dst);
  return s;
}
curandStatus_t curandGenerateBinomialMethod(curandGenerator_t generator, unsigned int *outputPtr, size_t num,
                                            unsigned int n, double p, curandMethod_t method) {
  (void)method;
  return curandGenerateBinomial(generator, outputPtr, num, n, p);
}
// Poisson distribution for the device API (curand_discrete): a Marsaglia-Tsang-
// Wang square histogram over mean +- 10 sd (method CURAND_M2), or the normal
// approximation above lambda 4000, as device curand_poisson switches there.
// The structures live in device memory; the host_* fields remember them for
// curandDestroyDistribution.
curandStatus_t curandCreatePoissonDistribution(double lambda, curandDiscreteDistribution_t *discrete_distribution) {
  if (!discrete_distribution || !(lambda > 0))
    return CURAND_STATUS_OUT_OF_RANGE;
  curandDiscreteDistribution_st h{};
  h.mean = lambda;
  h.stddev = std::sqrt(lambda);
  h.method = CURAND_DISCRETE_GAUSS;
  curandDiscreteDistribution_t d = nullptr;
  if (lambda <= 4000) {
    h.method = CURAND_M2;
    double sd = std::sqrt(lambda);
    long lo = std::max(0L, long(std::floor(lambda - 10 * sd - 10))), hi = long(std::ceil(lambda + 10 * sd + 10));
    unsigned len = unsigned(hi - lo + 1);
    std::vector<double> q(len), V(len);
    std::vector<unsigned> K(len);
    double total = 0;
    for (unsigned i = 0; i < len; i++) {
      double k = double(lo + i);
      q[i] = std::exp(k * std::log(lambda) - lambda - std::lgamma(k + 1));
      total += q[i];
    }
    double a = 1.0 / len;
    for (unsigned i = 0; i < len; i++) {
      q[i] /= total;
      K[i] = i;
      V[i] = (i + 1) * a;
    }
    for (unsigned step = 0; step + 1 < len; step++) { // Robin Hood: the poorest cell borrows from the richest
      unsigned j = 0, k = 0;
      for (unsigned i = 1; i < len; i++) {
        if (q[i] < q[j]) j = i;
        if (q[i] > q[k]) k = i;
      }
      if (q[j] >= a)
        break;
      K[j] = k;
      V[j] = j * a + q[j];
      q[k] -= a - q[j];
      q[j] = a;
    }
    curandHistogramM2_st hist{};
    curandDistributionM2Shift_st m2{};
    curandHistogramM2_t dHist = nullptr;
    curandDistributionM2Shift_t dM2 = nullptr;
    if (cudaMalloc(&hist.V, len * sizeof(double)) != cudaSuccess || cudaMalloc(&hist.K, len * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&dHist, sizeof hist) != cudaSuccess || cudaMalloc(&dM2, sizeof m2) != cudaSuccess)
      return CURAND_STATUS_ALLOCATION_FAILED;
    cudaMemcpy(hist.V, V.data(), len * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(hist.K, K.data(), len * sizeof(unsigned), cudaMemcpyHostToDevice);
    hist.host_V = hist.V;
    hist.host_K = hist.K;
    cudaMemcpy(dHist, &hist, sizeof hist, cudaMemcpyHostToDevice);
    m2.histogram = dHist;
    m2.host_histogram = dHist;
    m2.shift = unsigned(lo);
    m2.length = len;
    cudaMemcpy(dM2, &m2, sizeof m2, cudaMemcpyHostToDevice);
    h.M2 = dM2;
    h.host_M2 = dM2;
  }
  if (cudaMalloc(&d, sizeof h) != cudaSuccess)
    return CURAND_STATUS_ALLOCATION_FAILED;
  h.self_host_ptr = d;
  if (cudaMemcpy(d, &h, sizeof h, cudaMemcpyHostToDevice) != cudaSuccess)
    return CURAND_STATUS_LAUNCH_FAILURE;
  *discrete_distribution = d;
  return ok;
}
curandStatus_t curandDestroyDistribution(curandDiscreteDistribution_t discrete_distribution) {
  if (!discrete_distribution)
    return CURAND_STATUS_OUT_OF_RANGE;
  curandDiscreteDistribution_st h{};
  if (cudaMemcpy(&h, discrete_distribution, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess)
    return CURAND_STATUS_LAUNCH_FAILURE;
  if (h.host_M2) {
    curandDistributionM2Shift_st m2{};
    curandHistogramM2_st hist{};
    cudaMemcpy(&m2, h.host_M2, sizeof m2, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hist, m2.host_histogram, sizeof hist, cudaMemcpyDeviceToHost);
    cudaFree(hist.host_V);
    cudaFree(hist.host_K);
    cudaFree(m2.host_histogram);
    cudaFree(h.host_M2);
  }
  cudaFree(discrete_distribution);
  return ok;
}
curandStatus_t curandGetScrambleConstants64(unsigned long long **constants) {
  if (!constants)
    return CURAND_STATUS_OUT_OF_RANGE;
  buildTables();
  *constants = scr64.data();
  return ok;
}
} // extern "C"
