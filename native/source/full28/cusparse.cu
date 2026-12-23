// cuSPARSE for the macOS TinyGPU build (P2.7 27-F): every cuSPARSE function
// PyTorch 2.8 imports (aten/src/ATen/cuda/CUDASparse*.cpp,
// native/sparse/cuda/SparseBlasImpl.cpp, SparseCUDABlas.cpp,
// SparseCUDATensorMath.cu). The rest of the header stays stubbed (gen_stubs.py).
//
// Generic API: CSR and COO descriptors (32- or 64-bit indices, base 0 or 1),
// dense matrices in row or column order with strided batches, dense vectors;
// SpMM, SpMV, SDDMM, SpGEMM, SpSV and SpSM in half, bfloat16 (float compute),
// float, double, complex float and complex double. Legacy API: csrgeam2,
// coo2csr, csrsort, coosortByRow, identity permutation, and BSR mm, mv, sv2
// and sm2 with zero-pivot reporting.
//
// Every sparse operand is first rewritten into one row-oriented form ("Canon":
// row offsets, the column of each entry, and the entry's index in the values
// array) inside the caller's workspace. Transposed operands get there through a
// stable LSD radix sort by column. Kernels are short and wide: no single long
// kernel and no inter-block spinning, both of which stall this GPU.
#include <cusparse.h>
#include <climits>
#include <cstdint>
#include <new>
#include <type_traits>

namespace sp {
constexpr unsigned FULL = 0xffffffffu;

// ---- Scalars ---------------------------------------------------------------
struct h16 { uint16_t u; };
struct b16 { uint16_t u; };

__host__ __device__ inline float h2f(uint16_t h) {
  uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, bits;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      int ex = 1;
      while (!(m & 0x400u)) {
        m <<= 1;
        ex--;
      }
      bits = s | uint32_t(ex + 112) << 23 | (m & 0x3ffu) << 13;
    }
  } else if (e == 31) {
    bits = s | 0x7f800000u | m << 13;
  } else {
    bits = s | (e + 112) << 23 | m << 13;
  }
  return __builtin_bit_cast(float, bits);
}
__host__ __device__ inline uint16_t f2h(float f) {
  uint32_t x = __builtin_bit_cast(uint32_t, f), s = (x >> 16) & 0x8000u, m = x & 0x7fffffu;
  int raw = (x >> 23) & 0xff, e = raw - 127 + 15;
  if (raw == 0xff)
    return uint16_t(s | 0x7c00u | (m ? 0x200u : 0));
  if (e >= 31)
    return uint16_t(s | 0x7c00u);
  if (e <= 0) {
    if (e < -10)
      return uint16_t(s);
    m |= 0x800000u;
    int shift = 14 - e;
    uint32_t r = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1)))
      r++;
    return uint16_t(s | r);
  }
  uint32_t r = uint32_t(e) << 10 | m >> 13, rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1)))
    r++;
  return uint16_t(s | r);
}
__host__ __device__ inline float b2f(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }
__host__ __device__ inline uint16_t f2b(float f) {
  uint32_t x = __builtin_bit_cast(uint32_t, f);
  if ((x & 0x7fffffffu) > 0x7f800000u)
    return uint16_t((x >> 16) | 0x40);
  return uint16_t((x + 0x7fffu + ((x >> 16) & 1)) >> 16);
}

// Value type V is stored; arithmetic runs in Tr<V>::A (float for 16-bit types).
template <class V> struct Tr {
  using A = V;
  __device__ static A ld(V v) { return v; }
  __device__ static V st(A a) { return a; }
};
template <> struct Tr<h16> {
  using A = float;
  __device__ static float ld(h16 v) { return h2f(v.u); }
  __device__ static h16 st(float a) { return h16{f2h(a)}; }
};
template <> struct Tr<b16> {
  using A = float;
  __device__ static float ld(b16 v) { return b2f(v.u); }
  __device__ static b16 st(float a) { return b16{f2b(a)}; }
};

__device__ inline float add(float a, float b) { return a + b; }
__device__ inline double add(double a, double b) { return a + b; }
__device__ inline cuComplex add(cuComplex a, cuComplex b) { return cuCaddf(a, b); }
__device__ inline cuDoubleComplex add(cuDoubleComplex a, cuDoubleComplex b) { return cuCadd(a, b); }
__device__ inline float sub(float a, float b) { return a - b; }
__device__ inline double sub(double a, double b) { return a - b; }
__device__ inline cuComplex sub(cuComplex a, cuComplex b) { return cuCsubf(a, b); }
__device__ inline cuDoubleComplex sub(cuDoubleComplex a, cuDoubleComplex b) { return cuCsub(a, b); }
__device__ inline float mul(float a, float b) { return a * b; }
__device__ inline double mul(double a, double b) { return a * b; }
__device__ inline cuComplex mul(cuComplex a, cuComplex b) { return cuCmulf(a, b); }
__device__ inline cuDoubleComplex mul(cuDoubleComplex a, cuDoubleComplex b) { return cuCmul(a, b); }
__device__ inline float dv(float a, float b) { return a / b; }
__device__ inline double dv(double a, double b) { return a / b; }
__device__ inline cuComplex dv(cuComplex a, cuComplex b) { return cuCdivf(a, b); }
__device__ inline cuDoubleComplex dv(cuDoubleComplex a, cuDoubleComplex b) { return cuCdiv(a, b); }
__device__ inline float cj(float a) { return a; }
__device__ inline double cj(double a) { return a; }
__device__ inline cuComplex cj(cuComplex a) { return cuConjf(a); }
__device__ inline cuDoubleComplex cj(cuDoubleComplex a) { return cuConj(a); }
__device__ inline bool isZero(float a) { return a == 0; }
__device__ inline bool isZero(double a) { return a == 0; }
__device__ inline bool isZero(cuComplex a) { return a.x == 0 && a.y == 0; }
__device__ inline bool isZero(cuDoubleComplex a) { return a.x == 0 && a.y == 0; }
__device__ inline float shd(float v, int o) { return __shfl_down_sync(FULL, v, o); }
__device__ inline double shd(double v, int o) { return __shfl_down_sync(FULL, v, o); }
__device__ inline cuComplex shd(cuComplex v, int o) {
  return make_cuComplex(__shfl_down_sync(FULL, v.x, o), __shfl_down_sync(FULL, v.y, o));
}
__device__ inline cuDoubleComplex shd(cuDoubleComplex v, int o) {
  return make_cuDoubleComplex(__shfl_down_sync(FULL, v.x, o), __shfl_down_sync(FULL, v.y, o));
}
// Sum across a full warp; the total lands in lane 0.
template <class A> __device__ A warpSum(A v) {
  for (int o = 16; o; o >>= 1)
    v = add(v, shd(v, o));
  return v;
}

// alpha/beta: by value (host pointer mode) or read on the device.
template <class A> struct Sc {
  A v{};
  const A *p = nullptr;
};
// The device-pointer read is volatile on purpose: with a plain load, Clang folds
// `p ? *p : v` into one load through a select of addresses, and the address of
// the by-value kernel parameter `v` becomes a generic param-space pointer
// (cvta.param). Kernels that do that never complete on this GPU's runtime.
__device__ inline float vload(const float *p) { return *reinterpret_cast<const volatile float *>(p); }
__device__ inline double vload(const double *p) { return *reinterpret_cast<const volatile double *>(p); }
__device__ inline cuComplex vload(const cuComplex *p) {
  const volatile float *q = reinterpret_cast<const volatile float *>(p);
  return make_cuComplex(q[0], q[1]);
}
__device__ inline cuDoubleComplex vload(const cuDoubleComplex *p) {
  const volatile double *q = reinterpret_cast<const volatile double *>(p);
  return make_cuDoubleComplex(q[0], q[1]);
}
template <class A> __device__ inline A val(const Sc<A> &s) {
  if (s.p)
    return vload(s.p);
  return s.v;
}

// ---- Indices ---------------------------------------------------------------
__device__ inline int64_t ix(const void *p, int t, int64_t i) {
  if (t == CUSPARSE_INDEX_64I)
    return static_cast<const int64_t *>(p)[i];
  if (t == CUSPARSE_INDEX_32I)
    return static_cast<const int32_t *>(p)[i];
  return static_cast<const uint16_t *>(p)[i];
}
__device__ inline void ixSet(void *p, int t, int64_t i, int64_t v) {
  if (t == CUSPARSE_INDEX_64I)
    static_cast<int64_t *>(p)[i] = v;
  else if (t == CUSPARSE_INDEX_32I)
    static_cast<int32_t *>(p)[i] = int32_t(v);
  else
    static_cast<uint16_t *>(p)[i] = uint16_t(v);
}
// First position in a sorted array whose value is >= v (lower) or > v (upper).
__device__ inline int64_t lowerIx(const void *p, int t, int64_t n, int64_t v) {
  int64_t lo = 0, hi = n;
  while (lo < hi) {
    int64_t mid = (lo + hi) >> 1;
    if (ix(p, t, mid) < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}
__device__ inline int64_t upper64(const int64_t *p, int64_t n, int64_t v) {
  int64_t lo = 0, hi = n;
  while (lo < hi) {
    int64_t mid = (lo + hi) >> 1;
    if (p[mid] <= v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}
__device__ inline int64_t lowerU(const uint64_t *p, int64_t n, uint64_t v) {
  int64_t lo = 0, hi = n;
  while (lo < hi) {
    int64_t mid = (lo + hi) >> 1;
    if (p[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}
inline unsigned gridFor(int64_t n, int t) { return unsigned((n + t - 1) / t); }
inline int bitsFor(uint64_t count) { // bits to hold values 0..count-1
  int b = 1;
  while (b < 64 && (uint64_t(1) << b) < count)
    b++;
  return b;
}

// ---- Dense views -----------------------------------------------------------
// Element (i, j) of op(D); D is stored in row or column order with stride ld.
struct Dn {
  char *p = nullptr;
  int64_t ld = 0;
  int order = CUSPARSE_ORDER_COL, op = 0;
};
template <class V> __device__ inline V &el(const Dn &d, int64_t i, int64_t j) {
  if (d.op) {
    int64_t t = i;
    i = j;
    j = t;
  }
  int64_t o = d.order == CUSPARSE_ORDER_COL ? i + j * d.ld : i * d.ld + j;
  return reinterpret_cast<V *>(d.p)[o];
}
template <class V> __device__ inline typename Tr<V>::A get(const Dn &d, int64_t i, int64_t j) {
  auto a = Tr<V>::ld(el<V>(d, i, j));
  return d.op == 2 ? cj(a) : a;
}

// ---- Workspace carving -----------------------------------------------------
// Same sequence of take() calls sizes (base == nullptr) and fills a buffer.
struct Carve {
  char *base = nullptr;
  size_t off = 0;
  template <class T> T *take(int64_t n) {
    off = (off + 255) & ~size_t(255);
    T *r = base ? reinterpret_cast<T *>(base + off) : nullptr;
    off += size_t(n > 0 ? n : 0) * sizeof(T);
    return r;
  }
  size_t size() const { return off + 256; }
};

// ---- Exclusive scan (int64, in place) ---------------------------------------
constexpr int scanTile = 1024;
__device__ int64_t blockExclusive(int64_t v, int64_t *total) {
  __shared__ int64_t warps[32];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int64_t x = v;
  for (int o = 1; o < 32; o <<= 1) {
    int64_t y = __shfl_up_sync(FULL, x, o);
    if (lane >= o)
      x += y;
  }
  if (lane == 31)
    warps[w] = x;
  __syncthreads();
  if (w == 0) {
    int64_t s = lane < nw ? warps[lane] : 0;
    for (int o = 1; o < 32; o <<= 1) {
      int64_t y = __shfl_up_sync(FULL, s, o);
      if (lane >= o)
        s += y;
    }
    warps[lane] = s;
  }
  __syncthreads();
  int64_t r = x - v + (w ? warps[w - 1] : 0);
  *total = warps[nw - 1];
  __syncthreads();
  return r;
}
__global__ void kScanTile(int64_t *a, int64_t n, int64_t *sums) {
  int64_t e = int64_t(blockIdx.x) * scanTile + threadIdx.x, total;
  int64_t v = e < n ? a[e] : 0;
  int64_t r = blockExclusive(v, &total);
  if (e < n)
    a[e] = r;
  if (threadIdx.x == 0)
    sums[blockIdx.x] = total;
}
__global__ void kScanSums(int64_t *sums, int64_t tiles) {
  int64_t carry = 0, total;
  for (int64_t b = 0; b < tiles; b += scanTile) {
    int64_t e = b + threadIdx.x, v = e < tiles ? sums[e] : 0;
    int64_t r = blockExclusive(v, &total);
    if (e < tiles)
      sums[e] = r + carry;
    carry += total;
  }
}
__global__ void kScanAdd(int64_t *a, int64_t n, const int64_t *sums) {
  int64_t e = int64_t(blockIdx.x) * scanTile + threadIdx.x;
  if (e < n)
    a[e] += sums[blockIdx.x];
}
int64_t *scanCarve(Carve &w, int64_t n) { return w.take<int64_t>((n + scanTile - 1) / scanTile); }
void scanRun(int64_t *a, int64_t n, int64_t *sums, cudaStream_t s) {
  if (n <= 0)
    return;
  int64_t tiles = (n + scanTile - 1) / scanTile;
  kScanTile<<<unsigned(tiles), scanTile, 0, s>>>(a, n, sums);
  kScanSums<<<1, scanTile, 0, s>>>(sums, tiles);
  kScanAdd<<<unsigned(tiles), scanTile, 0, s>>>(a, n, sums);
}

// ---- Stable LSD radix sort of (uint64 key, int64 value) pairs ---------------
// Eight bits per pass; each pass is a tile histogram, a scan and a stable scatter.
constexpr int sortTile = 1024, sortThreads = 256;
__global__ void kHist(const uint64_t *k, int64_t n, int shift, int64_t tiles, int64_t *hist) {
  __shared__ int cnt[256];
  cnt[threadIdx.x] = 0;
  __syncthreads();
  for (int r = 0; r < sortTile / sortThreads; r++) {
    int64_t e = int64_t(blockIdx.x) * sortTile + r * sortThreads + threadIdx.x;
    if (e < n)
      atomicAdd(&cnt[(k[e] >> shift) & 255], 1);
  }
  __syncthreads();
  hist[int64_t(threadIdx.x) * tiles + blockIdx.x] = cnt[threadIdx.x];
}
__global__ void kScatter(const uint64_t *k, const int64_t *v, uint64_t *k2, int64_t *v2, int64_t n,
                         int shift, int64_t tiles, const int64_t *hist) {
  __shared__ int64_t base[256];
  __shared__ int wc[sortThreads / 32][256];
  int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  base[tid] = hist[int64_t(tid) * tiles + blockIdx.x];
  for (int r = 0; r < sortTile / sortThreads; r++) {
    for (int i = 0; i < sortThreads / 32; i++)
      wc[i][tid] = 0;
    __syncthreads();
    int64_t e = int64_t(blockIdx.x) * sortTile + r * sortThreads + tid;
    bool in = e < n;
    int d = in ? int((k[e] >> shift) & 255) : 256;
    int rank = 0, tot = 0, first = 32;
    for (int j = 0; j < 32; j++) {
      int dj = __shfl_sync(FULL, d, j);
      if (dj == d) {
        if (j < lane)
          rank++;
        tot++;
        if (first == 32)
          first = j;
      }
    }
    if (in && lane == first)
      wc[w][d] = tot;
    __syncthreads();
    if (in) {
      int64_t pos = base[d] + rank;
      for (int i = 0; i < w; i++)
        pos += wc[i][d];
      k2[pos] = k[e];
      v2[pos] = v[e];
    }
    __syncthreads();
    int addc = 0;
    for (int i = 0; i < sortThreads / 32; i++)
      addc += wc[i][tid];
    base[tid] += addc;
    __syncthreads();
  }
}
struct Sorter {
  uint64_t *k2 = nullptr;
  int64_t *v2 = nullptr, *hist = nullptr, *sums = nullptr, tiles = 0;
};
Sorter sortCarve(Carve &w, int64_t n) {
  Sorter s;
  s.tiles = (n + sortTile - 1) / sortTile;
  s.k2 = w.take<uint64_t>(n);
  s.v2 = w.take<int64_t>(n);
  s.hist = w.take<int64_t>(256 * s.tiles);
  s.sums = scanCarve(w, 256 * s.tiles);
  return s;
}
// Sorts by the low `bits` key bits; k and v point at the sorted arrays after.
void sortRun(Sorter &s, uint64_t *&k, int64_t *&v, int64_t n, int bits, cudaStream_t st) {
  if (n <= 1)
    return;
  for (int shift = 0; shift < bits; shift += 8) {
    kHist<<<unsigned(s.tiles), sortThreads, 0, st>>>(k, n, shift, s.tiles, s.hist);
    scanRun(s.hist, 256 * s.tiles, s.sums, st);
    kScatter<<<unsigned(s.tiles), sortThreads, 0, st>>>(k, v, s.k2, s.v2, n, shift, s.tiles, s.hist);
    uint64_t *tk = k;
    k = s.k2;
    s.k2 = tk;
    int64_t *tv = v;
    v = s.v2;
    s.v2 = tv;
  }
}

// ---- Canonical row form ----------------------------------------------------
// R rows, C columns, N entries; entry e of row r (ptr[r] <= e < ptr[r+1]) sits
// in column col[e] and its value is values[src[e]].
struct Canon {
  int64_t R = 0, C = 0, N = 0;
  int64_t *ptr = nullptr, *col = nullptr, *src = nullptr;
};
// A sparse operand as stored. kind 0 = CSR, 1 = COO (row-sorted), 2 = BSR
// (rows/cols/nnz in blocks, block dimension bd, dir 0 = row-major blocks).
struct SpSrc {
  int kind = 0;
  int64_t rows = 0, cols = 0, nnz = 0;
  const void *off = nullptr, *idx = nullptr;
  int offT = CUSPARSE_INDEX_32I, idxT = CUSPARSE_INDEX_32I, base = 0, bd = 1, dir = 0;
};

__global__ void kPtrCsr(const void *off, int t, int base, int64_t R, int64_t *ptr) {
  int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r <= R)
    ptr[r] = ix(off, t, r) - base;
}
__global__ void kPtrCoo(const void *rows, int t, int base, int64_t N, int64_t R, int64_t *ptr) {
  int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r <= R)
    ptr[r] = lowerIx(rows, t, N, r + base);
}
__global__ void kColN(const void *idx, int t, int base, int64_t N, int64_t *col, int64_t *src) {
  int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < N) {
    col[e] = ix(idx, t, e) - base;
    src[e] = e;
  }
}
__global__ void kPtrBsr(const int *rp, int base, int64_t mb, int bd, int64_t *ptr) {
  int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, R = mb * bd;
  if (r > R)
    return;
  if (r == R) {
    ptr[r] = int64_t(rp[mb] - base) * bd * bd;
    return;
  }
  int64_t br = r / bd, i = r % bd, s = rp[br] - base, len = rp[br + 1] - rp[br];
  ptr[r] = s * bd * bd + i * len * bd;
}
__global__ void kColBsr(const int *rp, const int *ci, int base, int64_t mb, int64_t nnzb, int bd, int dir,
                        const int64_t *ptr, int64_t *col, int64_t *src) {
  int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, bb = int64_t(bd) * bd;
  if (t >= nnzb * bb)
    return;
  int64_t p = t / bb, w = t % bb, i = w / bd, j = w % bd;
  int64_t lo = 0, hi = mb; // block row br: rp[br] - base <= p < rp[br + 1] - base
  while (lo < hi) {
    int64_t mid = (lo + hi + 1) >> 1;
    if (rp[mid] - base <= p)
      lo = mid;
    else
      hi = mid - 1;
  }
  int64_t br = lo, pos = ptr[br * bd + i] + (p - (rp[br] - base)) * bd + j;
  col[pos] = int64_t(ci[p] - base) * bd + j;
  src[pos] = p * bb + (dir == CUSPARSE_DIRECTION_ROW ? i * bd + j : j * bd + i);
}
__global__ void kPrepT(const int64_t *ptr, int64_t R, const int64_t *col, int64_t N, int64_t *rowOf,
                       uint64_t *keys, int64_t *vals) {
  int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < N) {
    rowOf[e] = upper64(ptr, R + 1, e) - 1;
    keys[e] = uint64_t(col[e]);
    vals[e] = e;
  }
}
__global__ void kFillT(const int64_t *perm, const int64_t *rowOf, const int64_t *src, int64_t N,
                       int64_t *colT, int64_t *srcT) {
  int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q < N) {
    int64_t e = perm[q];
    colT[q] = rowOf[e];
    srcT[q] = src[e];
  }
}
__global__ void kPtrSorted(const uint64_t *keys, int64_t N, int64_t C, int64_t *ptr) {
  int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c <= C)
    ptr[c] = lowerU(keys, N, uint64_t(c));
}

// Lay out (and, when w.base is set, build) op(source) in canonical form.
void canon(Carve &w, const SpSrc &s, int op, Canon &out, cudaStream_t st) {
  bool build = w.base != nullptr;
  int bd = s.kind == 2 ? s.bd : 1;
  Canon n;
  n.R = s.rows * bd;
  n.C = s.cols * bd;
  n.N = s.nnz * bd * bd;
  n.ptr = w.take<int64_t>(n.R + 1);
  n.col = w.take<int64_t>(n.N);
  n.src = w.take<int64_t>(n.N);
  if (build) {
    if (s.kind == 0) {
      kPtrCsr<<<gridFor(n.R + 1, 256), 256, 0, st>>>(s.off, s.offT, s.base, n.R, n.ptr);
    } else if (s.kind == 1) {
      kPtrCoo<<<gridFor(n.R + 1, 256), 256, 0, st>>>(s.off, s.offT, s.base, n.N, n.R, n.ptr);
    } else {
      kPtrBsr<<<gridFor(n.R + 1, 256), 256, 0, st>>>(static_cast<const int *>(s.off), s.base, s.rows, bd, n.ptr);
    }
    if (n.N) {
      if (s.kind == 2)
        kColBsr<<<gridFor(n.N, 256), 256, 0, st>>>(static_cast<const int *>(s.off), static_cast<const int *>(s.idx),
                                                    s.base, s.rows, s.nnz, bd, s.dir, n.ptr, n.col, n.src);
      else
        kColN<<<gridFor(n.N, 256), 256, 0, st>>>(s.idx, s.idxT, s.base, n.N, n.col, n.src);
    }
  }
  if (op == 0) {
    out = n;
    return;
  }
  int64_t *rowOf = w.take<int64_t>(n.N), *vals = w.take<int64_t>(n.N);
  uint64_t *keys = w.take<uint64_t>(n.N);
  Sorter so = sortCarve(w, n.N);
  Canon t;
  t.R = n.C;
  t.C = n.R;
  t.N = n.N;
  t.ptr = w.take<int64_t>(t.R + 1);
  t.col = w.take<int64_t>(t.N);
  t.src = w.take<int64_t>(t.N);
  if (build) {
    if (n.N) {
      kPrepT<<<gridFor(n.N, 256), 256, 0, st>>>(n.ptr, n.R, n.col, n.N, rowOf, keys, vals);
      sortRun(so, keys, vals, n.N, bitsFor(uint64_t(n.C) + 1), st);
      kFillT<<<gridFor(n.N, 256), 256, 0, st>>>(vals, rowOf, n.src, n.N, t.col, t.src);
    }
    kPtrSorted<<<gridFor(t.R + 1, 256), 256, 0, st>>>(keys, n.N, t.R, t.ptr);
  }
  out = t;
}

// ---- Kernels: products and solves -----------------------------------------
// C(r, j) = alpha * sum_e A(r, col e) * op(B)(col e, j) + beta * C(r, j).
template <class V>
__global__ void kSpMM(Canon a, const V *av, bool conjA, Dn B, Dn C, int64_t n, Sc<typename Tr<V>::A> al,
                      Sc<typename Tr<V>::A> be) {
  using A = typename Tr<V>::A;
  int64_t r = blockIdx.x;
  A alpha = val(al), beta = val(be);
  for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
    A acc{};
    for (int64_t e = a.ptr[r]; e < a.ptr[r + 1]; e++) {
      A x = Tr<V>::ld(av[a.src[e]]);
      acc = add(acc, mul(conjA ? cj(x) : x, get<V>(B, a.col[e], j)));
    }
    A out = mul(alpha, acc);
    V &dst = el<V>(C, r, j);
    if (!isZero(beta))
      out = add(out, mul(beta, Tr<V>::ld(dst)));
    dst = Tr<V>::st(out);
  }
}
// One warp per row: y(r) = alpha * A(r, :) x + beta * y(r).
template <class V>
__global__ void kSpMV(Canon a, const V *av, bool conjA, const V *x, V *y, Sc<typename Tr<V>::A> al,
                      Sc<typename Tr<V>::A> be) {
  using A = typename Tr<V>::A;
  int64_t r = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (r >= a.R)
    return;
  A acc{};
  for (int64_t e = a.ptr[r] + lane; e < a.ptr[r + 1]; e += 32) {
    A v = Tr<V>::ld(av[a.src[e]]);
    acc = add(acc, mul(conjA ? cj(v) : v, Tr<V>::ld(x[a.col[e]])));
  }
  acc = warpSum(acc);
  if (lane == 0) {
    A out = mul(val(al), acc), beta = val(be);
    if (!isZero(beta))
      out = add(out, mul(beta, Tr<V>::ld(y[r])));
    y[r] = Tr<V>::st(out);
  }
}
// C(r, c) = alpha * (op(A) op(B))(r, c) + beta * C(r, c) on C's pattern.
template <class V>
__global__ void kSDDMM(Canon c, V *cv, Dn A_, Dn B_, int64_t k, Sc<typename Tr<V>::A> al,
                       Sc<typename Tr<V>::A> be) {
  using A = typename Tr<V>::A;
  int64_t r = blockIdx.x;
  A alpha = val(al), beta = val(be);
  for (int64_t e = c.ptr[r] + threadIdx.x; e < c.ptr[r + 1]; e += blockDim.x) {
    int64_t col = c.col[e];
    A acc{};
    for (int64_t t = 0; t < k; t++)
      acc = add(acc, mul(get<V>(A_, r, t), get<V>(B_, t, col)));
    A out = mul(alpha, acc);
    V &dst = cv[c.src[e]];
    if (!isZero(beta))
      out = add(out, mul(beta, Tr<V>::ld(dst)));
    dst = Tr<V>::st(out);
  }
}
// Triangular solve op(A) X = alpha op(B), one warp per right-hand side, rows
// in dependency order. Entries outside the selected triangle are ignored.
// A zero diagonal (non-unit) records its block row in *zp (if given).
template <class V>
__global__ void kTrsm(Canon a, const V *av, bool conjA, bool lower, bool unit, Sc<typename Tr<V>::A> al, Dn B,
                      Dn X, unsigned *zp, int bd) {
  using A = typename Tr<V>::A;
  int64_t j = blockIdx.x, n = a.R;
  int lane = threadIdx.x;
  A alpha = val(al);
  for (int64_t t = 0; t < n; t++) {
    int64_t r = lower ? t : n - 1 - t;
    A s{}, d{};
    for (int64_t e = a.ptr[r] + lane; e < a.ptr[r + 1]; e += 32) {
      int64_t c = a.col[e];
      A v = Tr<V>::ld(av[a.src[e]]);
      if (conjA)
        v = cj(v);
      if (lower ? c < r : c > r)
        s = add(s, mul(v, get<V>(X, c, j)));
      else if (c == r)
        d = add(d, v);
    }
    s = warpSum(s);
    d = warpSum(d);
    if (lane == 0) {
      A x = sub(mul(alpha, get<V>(B, r, j)), s);
      if (!unit) {
        if (isZero(d) && zp)
          atomicMin(zp, unsigned(r / bd));
        x = dv(x, d);
      }
      el<V>(X, r, j) = Tr<V>::st(x);
    }
    __syncwarp();
  }
}
__global__ void kDiagCheck(Canon a, unsigned *zp, int bd) {
  int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= a.R)
    return;
  for (int64_t e = a.ptr[r]; e < a.ptr[r + 1]; e++)
    if (a.col[e] == r)
      return;
  atomicMin(zp, unsigned(r / bd));
}

// ---- SpGEMM kernels ----------------------------------------------------------
__global__ void kRowOf(const int64_t *ptr, int64_t R, int64_t N, int64_t *rowOf) {
  int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < N)
    rowOf[e] = upper64(ptr, R + 1, e) - 1;
}
__global__ void kCountProd(Canon a, Canon b, int64_t *cnt) {
  int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < a.N) {
    int64_t k = a.col[e];
    cnt[e] = b.ptr[k + 1] - b.ptr[k];
  }
}
// Product t comes from A entry p (off[p] <= t < off[p + 1]) and B entry q.
__device__ inline void prodAt(const Canon &a, const Canon &b, const int64_t *off, int64_t t, int64_t &p,
                              int64_t &q) {
  p = upper64(off, a.N + 1, t) - 1;
  q = b.ptr[a.col[p]] + (t - off[p]);
}
// Terms 0..PAB-1 are products of A and B; terms PAB.. are C's own entries
// (beta * C), so the result pattern is the union of both.
__global__ void kExpand(Canon a, Canon b, Canon c, const int64_t *off, const int64_t *rowOfA, const int64_t *rowOfC,
                        int64_t PAB, int64_t P, int64_t Cc, uint64_t *key, int64_t *vals) {
  int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= P)
    return;
  if (t < PAB) {
    int64_t p, q;
    prodAt(a, b, off, t, p, q);
    key[t] = uint64_t(rowOfA[p]) * uint64_t(Cc) + uint64_t(b.col[q]);
  } else {
    int64_t e = t - PAB;
    key[t] = uint64_t(rowOfC[e]) * uint64_t(Cc) + uint64_t(c.col[e]);
  }
  vals[t] = t;
}
__global__ void kHeads(const uint64_t *key, int64_t P, int64_t *h) {
  int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q < P)
    h[q] = q == 0 || key[q] != key[q - 1];
}
template <class V>
__global__ void kReduce(Canon a, Canon b, Canon c, const int64_t *off, const V *av, const V *bv, const V *cv,
                        const uint64_t *key, const int64_t *vals, const int64_t *pos, int64_t PAB, int64_t P,
                        Sc<typename Tr<V>::A> al, Sc<typename Tr<V>::A> be, uint64_t *ukey, V *uval) {
  using A = typename Tr<V>::A;
  int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= P || (q && key[q] == key[q - 1]))
    return;
  A ab{}, own{};
  for (int64_t u = q; u < P && key[u] == key[q]; u++) {
    int64_t t = vals[u];
    if (t < PAB) {
      int64_t p, qb;
      prodAt(a, b, off, t, p, qb);
      ab = add(ab, mul(Tr<V>::ld(av[a.src[p]]), Tr<V>::ld(bv[b.src[qb]])));
    } else {
      own = add(own, Tr<V>::ld(cv[c.src[t - PAB]]));
    }
  }
  ukey[pos[q]] = key[q];
  A out = mul(val(al), ab);
  if (c.N)
    out = add(out, mul(val(be), own));
  uval[pos[q]] = Tr<V>::st(out);
}
__global__ void kGemmPtr(const uint64_t *ukey, int64_t nnz, int64_t R, int64_t Cc, void *off, int t, int base) {
  int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r <= R)
    ixSet(off, t, r, lowerU(ukey, nnz, uint64_t(r) * uint64_t(Cc)) + base);
}
template <class V>
__global__ void kGemmCopy(const uint64_t *ukey, const V *uval, int64_t nnz, int64_t Cc, void *idx, int t, int base,
                          V *cv) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < nnz) {
    ixSet(idx, t, i, int64_t(ukey[i] % uint64_t(Cc)) + base);
    cv[i] = uval[i];
  }
}

// ---- Legacy CSR kernels (32-bit indices) --------------------------------------
__global__ void kGeamCount(int m, const int *ra, const int *ca, int ba, const int *rb, const int *cb, int bb,
                           int64_t *cnt) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= m)
    return;
  int i = ra[r] - ba, ie = ra[r + 1] - ba, j = rb[r] - bb, je = rb[r + 1] - bb;
  int64_t c = 0;
  while (i < ie && j < je) {
    int x = ca[i] - ba, y = cb[j] - bb;
    i += x <= y;
    j += y <= x;
    c++;
  }
  cnt[r] = c + (ie - i) + (je - j);
}
__global__ void kGeamPtr(int m, const int64_t *cnt, int *rc, int bc) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r <= m)
    rc[r] = int(cnt[r]) + bc;
}
__global__ void kStoreInt(const int64_t *src, int *dst) { *dst = int(*src); }
template <class T>
__global__ void kGeamFill(int m, Sc<T> al, const T *va, const int *ra, const int *ca, int ba, Sc<T> be,
                          const T *vb, const int *rb, const int *cb, int bb, T *vc, const int *rc, int *cc, int bc) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= m)
    return;
  T alpha = val(al), beta = val(be);
  int i = ra[r] - ba, ie = ra[r + 1] - ba, j = rb[r] - bb, je = rb[r + 1] - bb, o = rc[r] - bc;
  while (i < ie || j < je) {
    int x = i < ie ? ca[i] - ba : INT_MAX, y = j < je ? cb[j] - bb : INT_MAX;
    T v{};
    if (x <= y)
      v = add(v, mul(alpha, va[i++]));
    if (y <= x)
      v = add(v, mul(beta, vb[j++]));
    cc[o] = (x < y ? x : y) + bc;
    vc[o++] = v;
  }
}
__global__ void kCoo2Csr(const int *rows, int nnz, int m, int *rp, int base) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r <= m)
    rp[r] = int(lowerIx(rows, CUSPARSE_INDEX_32I, nnz, r + base)) + base;
}
__global__ void kIdentity(int n, int *p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    p[i] = i;
}
// Keys for csrsort: (row, column) of each entry; old permutation saved.
__global__ void kCsrKeys(int m, int n, int nnz, const int *rp, const int *ci, int base, const int *P, int *oldP,
                         uint64_t *keys, int64_t *vals) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= nnz)
    return;
  int lo = 0, hi = m; // row r: rp[r] - base <= e < rp[r + 1] - base
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (rp[mid] - base <= e)
      lo = mid;
    else
      hi = mid - 1;
  }
  keys[e] = uint64_t(lo) * uint64_t(n) + uint64_t(ci[e] - base);
  vals[e] = e;
  oldP[e] = P ? P[e] : e;
}
__global__ void kCsrSortOut(int nnz, int n, int base, const uint64_t *keys, const int64_t *vals, const int *oldP,
                            int *ci, int *P) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q < nnz) {
    ci[q] = int(keys[q] % uint64_t(n)) + base;
    if (P)
      P[q] = oldP[vals[q]];
  }
}
__global__ void kCooKeys(int n, int nnz, const int *rows, const int *cols, const int *P, int *oldP,
                         uint64_t *keys, int64_t *vals) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nnz) {
    keys[e] = uint64_t(uint32_t(rows[e])) * (uint64_t(n) + 1) + uint64_t(uint32_t(cols[e]));
    vals[e] = e;
    oldP[e] = P ? P[e] : e;
  }
}
__global__ void kCooSortOut(int nnz, int n, const uint64_t *keys, const int64_t *vals, const int *oldP, int *rows,
                            int *cols, int *P) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q < nnz) {
    rows[q] = int(keys[q] / (uint64_t(n) + 1));
    cols[q] = int(keys[q] % (uint64_t(n) + 1));
    if (P)
      P[q] = oldP[vals[q]];
  }
}

// ---- BSR products (transA = N) ---------------------------------------------
template <class T>
__device__ inline T bsrAt(const T *v, int64_t p, int bd, int dir, int i, int j) {
  return v[p * bd * bd + (dir == CUSPARSE_DIRECTION_ROW ? i * bd + j : j * bd + i)];
}
template <class T>
__global__ void kBsrMv(int mb, int bd, int dir, Sc<T> al, const T *v, const int *rp, const int *ci, int base,
                       const T *x, Sc<T> be, T *y) {
  int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= int64_t(mb) * bd)
    return;
  int br = int(r / bd), i = int(r % bd);
  T acc{};
  for (int64_t p = rp[br] - base; p < rp[br + 1] - base; p++) {
    int64_t bc = ci[p] - base;
    for (int j = 0; j < bd; j++)
      acc = add(acc, mul(bsrAt(v, p, bd, dir, i, j), x[bc * bd + j]));
  }
  T out = mul(val(al), acc), beta = val(be);
  if (!isZero(beta))
    out = add(out, mul(beta, y[r]));
  y[r] = out;
}
template <class T>
__global__ void kBsrMm(int bd, int dir, Sc<T> al, const T *v, const int *rp, const int *ci, int base, Dn B,
                       int64_t n, Sc<T> be, T *C, int64_t ldc) {
  int64_t r = blockIdx.x;
  int br = int(r / bd), i = int(r % bd);
  T alpha = val(al), beta = val(be);
  for (int64_t c = threadIdx.x; c < n; c += blockDim.x) {
    T acc{};
    for (int64_t p = rp[br] - base; p < rp[br + 1] - base; p++) {
      int64_t bc = ci[p] - base;
      for (int j = 0; j < bd; j++)
        acc = add(acc, mul(bsrAt(v, p, bd, dir, i, j), get<T>(B, bc * bd + j, c)));
    }
    T out = mul(alpha, acc);
    T &dst = C[r + c * ldc];
    if (!isZero(beta))
      out = add(out, mul(beta, dst));
    dst = out;
  }
}
} // namespace sp

// ---- Opaque descriptor types ----------------------------------------------------
struct cusparseContext {
  cudaStream_t stream{};
  int mode = CUSPARSE_POINTER_MODE_HOST;
};
struct cusparseMatDescr {
  int type = CUSPARSE_MATRIX_TYPE_GENERAL, fill = CUSPARSE_FILL_MODE_LOWER, diag = CUSPARSE_DIAG_TYPE_NON_UNIT,
      base = CUSPARSE_INDEX_BASE_ZERO;
};
struct cusparseSpMatDescr {
  int format = 0;
  int64_t rows = 0, cols = 0, nnz = 0;
  void *off = nullptr, *idx = nullptr, *val = nullptr; // COO: off = row indices
  int offT = CUSPARSE_INDEX_32I, idxT = CUSPARSE_INDEX_32I, base = 0;
  cudaDataType vt{};
  int batch = 1;
  int64_t offStride = 0, valStride = 0;
  int fill = CUSPARSE_FILL_MODE_LOWER, diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
};
struct cusparseDnMatDescr {
  int64_t rows = 0, cols = 0, ld = 0;
  void *val = nullptr;
  cudaDataType vt{};
  int order = CUSPARSE_ORDER_COL, batch = 1;
  int64_t stride = 0;
};
struct cusparseDnVecDescr {
  int64_t size = 0;
  void *val = nullptr;
  cudaDataType vt{};
};
struct cusparseSpSVDescr {
  sp::Canon c{};
  bool ready = false, lower = true, unit = false;
  int op = 0;
};
struct cusparseSpSMDescr {
  sp::Canon c{};
  bool ready = false, lower = true, unit = false;
  int op = 0;
};
struct cusparseSpGEMMDescr {
  sp::Canon a{}, b{}, c{}; // c: C's entries before the product (used when beta != 0)
  int64_t *off = nullptr, PAB = -1, P = -1, nnzC = -1, R = 0, Cc = 0;
  uint64_t *ukey = nullptr;
  void *uval = nullptr;
};
struct bsrsv2Info {
  sp::Canon c{};
  unsigned *zp = nullptr;
  bool ready = false, lower = true, unit = false;
  int op = 0, bd = 1;
};
struct bsrsm2Info {
  sp::Canon c{};
  unsigned *zp = nullptr;
  bool ready = false, lower = true, unit = false;
  int op = 0, bd = 1;
};

namespace {
using S = cusparseStatus_t;
using namespace sp;
constexpr S ok = CUSPARSE_STATUS_SUCCESS, invalid = CUSPARSE_STATUS_INVALID_VALUE,
            unsupported = CUSPARSE_STATUS_NOT_SUPPORTED, failed = CUSPARSE_STATUS_EXECUTION_FAILED,
            notInit = CUSPARSE_STATUS_NOT_INITIALIZED;
S launched() { return cudaGetLastError() == cudaSuccess ? ok : failed; }

size_t elemSize(cudaDataType t) {
  switch (t) {
  case CUDA_R_16F:
  case CUDA_R_16BF:
    return 2;
  case CUDA_R_32F:
    return 4;
  case CUDA_R_64F:
  case CUDA_C_32F:
    return 8;
  case CUDA_C_64F:
    return 16;
  default:
    return 0;
  }
}
size_t idxSize(int t) { return t == CUSPARSE_INDEX_64I ? 8 : t == CUSPARSE_INDEX_32I ? 4 : 2; }
bool idxOk(int t) { return t == CUSPARSE_INDEX_16U || t == CUSPARSE_INDEX_32I || t == CUSPARSE_INDEX_64I; }
// 16-bit values compute in float (or report their own type); others match.
bool computeOk(cudaDataType vt, cudaDataType ct) {
  if (vt == CUDA_R_16F || vt == CUDA_R_16BF)
    return ct == CUDA_R_32F || ct == vt;
  return elemSize(vt) && ct == vt;
}
bool opOk(int op) { return op >= 0 && op <= 2; }

template <class F> S byType(cudaDataType vt, F &&f) {
  switch (vt) {
  case CUDA_R_16F:
    return f(h16{});
  case CUDA_R_16BF:
    return f(b16{});
  case CUDA_R_32F:
    return f(float{});
  case CUDA_R_64F:
    return f(double{});
  case CUDA_C_32F:
    return f(cuComplex{});
  case CUDA_C_64F:
    return f(cuDoubleComplex{});
  default:
    return unsupported;
  }
}
// alpha/beta for compute type ct, held as the arithmetic type A.
template <class A> bool scalar(const void *p, cudaDataType ct, int mode, Sc<A> &s) {
  if (!p)
    return false;
  if (mode == CUSPARSE_POINTER_MODE_DEVICE) {
    if (ct == CUDA_R_16F || ct == CUDA_R_16BF)
      return false;
    s.p = static_cast<const A *>(p);
    return true;
  }
  if constexpr (std::is_same_v<A, float>) {
    if (ct == CUDA_R_16F) {
      s.v = h2f(*static_cast<const uint16_t *>(p));
      return true;
    }
    if (ct == CUDA_R_16BF) {
      s.v = b2f(*static_cast<const uint16_t *>(p));
      return true;
    }
  }
  s.v = *static_cast<const A *>(p);
  return true;
}
// Whether beta may be nonzero (device pointers are not read on the host).
bool mayBeNonzero(const void *p, cudaDataType ct, int mode) {
  if (!p)
    return false;
  if (mode == CUSPARSE_POINTER_MODE_DEVICE)
    return true;
  switch (ct) {
  case CUDA_R_16F:
  case CUDA_R_16BF:
    return (*static_cast<const uint16_t *>(p) & 0x7fff) != 0;
  case CUDA_R_32F:
    return *static_cast<const float *>(p) != 0;
  case CUDA_R_64F:
    return *static_cast<const double *>(p) != 0;
  case CUDA_C_32F:
    return static_cast<const float *>(p)[0] != 0 || static_cast<const float *>(p)[1] != 0;
  case CUDA_C_64F:
    return static_cast<const double *>(p)[0] != 0 || static_cast<const double *>(p)[1] != 0;
  default:
    return true;
  }
}
template <class T> Sc<T> legacy(const T *p, int mode) {
  Sc<T> s;
  if (mode == CUSPARSE_POINTER_MODE_DEVICE)
    s.p = p;
  else
    s.v = *p;
  return s;
}

SpSrc srcOf(const cusparseSpMatDescr *A, int b) {
  SpSrc s;
  s.kind = A->format == CUSPARSE_FORMAT_COO ? 1 : 0;
  s.rows = A->rows;
  s.cols = A->cols;
  s.nnz = A->nnz;
  int64_t bo = A->batch > 1 ? b * A->offStride : 0, bv = A->batch > 1 ? b * A->valStride : 0;
  s.off = static_cast<const char *>(A->off) + bo * int64_t(idxSize(A->offT));
  s.idx = static_cast<const char *>(A->idx) + bv * int64_t(idxSize(A->idxT));
  s.offT = A->offT;
  s.idxT = A->idxT;
  s.base = A->base;
  return s;
}
template <class V> const V *valuesOf(const cusparseSpMatDescr *A, int b) {
  int64_t bv = A->batch > 1 ? b * A->valStride : 0;
  return reinterpret_cast<const V *>(A->val) + bv;
}
bool restructures(const cusparseSpMatDescr *A) { return A->batch > 1 && (A->offStride || A->valStride); }
Dn dnOf(const cusparseDnMatDescr *D, int op, int b) {
  Dn d;
  d.p = static_cast<char *>(D->val) + (D->batch > 1 ? b * D->stride * int64_t(elemSize(D->vt)) : 0);
  d.ld = D->ld;
  d.order = D->order;
  d.op = op;
  return d;
}
Dn dnVec(const cusparseDnVecDescr *v) {
  Dn d;
  d.p = static_cast<char *>(v->val);
  d.ld = v->size;
  return d;
}
bool sparseOk(const cusparseSpMatDescr *A) {
  return A && (A->format == CUSPARSE_FORMAT_CSR || A->format == CUSPARSE_FORMAT_COO);
}
int64_t opRows(const cusparseSpMatDescr *A, int op) { return op ? A->cols : A->rows; }
int64_t opCols(const cusparseSpMatDescr *A, int op) { return op ? A->rows : A->cols; }
int64_t dnRows(const cusparseDnMatDescr *D, int op) { return op ? D->cols : D->rows; }
int64_t dnCols(const cusparseDnMatDescr *D, int op) { return op ? D->rows : D->cols; }
unsigned rowThreads(int64_t n) { return n >= 256 ? 256 : unsigned((n + 31) / 32 * 32); }

// ---- Generic operations -------------------------------------------------------
S spmm(cusparseHandle_t h, int oa, int ob, const void *alpha, const cusparseSpMatDescr *A,
       const cusparseDnMatDescr *B, const void *beta, cusparseDnMatDescr *C, cudaDataType ct, void *buf,
       size_t *size) {
  if (!h || !sparseOk(A) || !B || !C || !opOk(oa) || !opOk(ob))
    return invalid;
  if (A->vt != B->vt || A->vt != C->vt || !computeOk(A->vt, ct))
    return unsupported;
  int64_t m = C->rows, n = C->cols, k = opCols(A, oa);
  if (opRows(A, oa) != m || dnRows(B, ob) != k || dnCols(B, ob) != n)
    return invalid;
  Carve sz;
  Canon c;
  canon(sz, srcOf(A, 0), oa, c, nullptr);
  if (size) {
    *size = sz.size();
    return ok;
  }
  if (!buf)
    return invalid;
  return byType(A->vt, [&](auto tag) -> S {
    using V = decltype(tag);
    using AT = typename Tr<V>::A;
    Sc<AT> al, be;
    if (!scalar(alpha, ct, h->mode, al) || !scalar(beta, ct, h->mode, be))
      return invalid;
    for (int b = 0; b < C->batch; b++) {
      if (b == 0 || restructures(A)) {
        Carve wb{static_cast<char *>(buf)};
        canon(wb, srcOf(A, b), oa, c, h->stream);
      }
      if (m && n)
        kSpMM<V><<<unsigned(m), rowThreads(n), 0, h->stream>>>(c, valuesOf<V>(A, b), oa == 2, dnOf(B, ob, b),
                                                               dnOf(C, 0, b), n, al, be);
    }
    return launched();
  });
}

S spmv(cusparseHandle_t h, int oa, const void *alpha, const cusparseSpMatDescr *A, const cusparseDnVecDescr *X,
       const void *beta, cusparseDnVecDescr *Y, cudaDataType ct, void *buf, size_t *size) {
  if (!h || !sparseOk(A) || !X || !Y || !opOk(oa))
    return invalid;
  if (A->vt != X->vt || A->vt != Y->vt || !computeOk(A->vt, ct))
    return unsupported;
  if (opRows(A, oa) != Y->size || opCols(A, oa) != X->size)
    return invalid;
  Carve sz;
  Canon c;
  canon(sz, srcOf(A, 0), oa, c, nullptr);
  if (size) {
    *size = sz.size();
    return ok;
  }
  if (!buf)
    return invalid;
  return byType(A->vt, [&](auto tag) -> S {
    using V = decltype(tag);
    using AT = typename Tr<V>::A;
    Sc<AT> al, be;
    if (!scalar(alpha, ct, h->mode, al) || !scalar(beta, ct, h->mode, be))
      return invalid;
    Carve w{static_cast<char *>(buf)};
    canon(w, srcOf(A, 0), oa, c, h->stream);
    if (c.R)
      kSpMV<V><<<gridFor(c.R, 8), 256, 0, h->stream>>>(c, valuesOf<V>(A, 0), oa == 2,
                                                         static_cast<const V *>(X->val), static_cast<V *>(Y->val),
                                                         al, be);
    return launched();
  });
}

S sddmm(cusparseHandle_t h, int oa, int ob, const void *alpha, const cusparseDnMatDescr *A,
        const cusparseDnMatDescr *B, const void *beta, cusparseSpMatDescr *C, cudaDataType ct, void *buf,
        size_t *size, bool run) {
  if (!h || !A || !B || !sparseOk(C) || !opOk(oa) || !opOk(ob))
    return invalid;
  if (A->vt != B->vt || A->vt != C->vt || !computeOk(A->vt, ct))
    return unsupported;
  int64_t m = C->rows, n = C->cols, k = dnCols(A, oa);
  if (dnRows(A, oa) != m || dnRows(B, ob) != k || dnCols(B, ob) != n)
    return invalid;
  Carve sz;
  Canon c;
  canon(sz, srcOf(C, 0), 0, c, nullptr);
  if (size) {
    *size = sz.size();
    return ok;
  }
  if (!run)
    return ok;
  if (!buf)
    return invalid;
  return byType(C->vt, [&](auto tag) -> S {
    using V = decltype(tag);
    using AT = typename Tr<V>::A;
    Sc<AT> al, be;
    if (!scalar(alpha, ct, h->mode, al) || !scalar(beta, ct, h->mode, be))
      return invalid;
    for (int b = 0; b < C->batch; b++) {
      if (b == 0 || restructures(C)) {
        Carve wb{static_cast<char *>(buf)};
        canon(wb, srcOf(C, b), 0, c, h->stream);
      }
      if (m)
        kSDDMM<V><<<unsigned(m), 128, 0, h->stream>>>(c, const_cast<V *>(valuesOf<V>(C, b)), dnOf(A, oa, b),
                                                      dnOf(B, ob, b), k, al, be);
    }
    return launched();
  });
}

// Triangular solves: lower/upper of op(A) flips with transposition.
template <class D>
S trsvPlan(cusparseHandle_t h, int oa, const cusparseSpMatDescr *A, cudaDataType ct, D *d, void *buf,
           size_t *size) {
  if (!h || !sparseOk(A) || !opOk(oa) || !d)
    return invalid;
  if (A->rows != A->cols)
    return invalid;
  if (!computeOk(A->vt, ct))
    return unsupported;
  Carve w{static_cast<char *>(buf)};
  Canon c;
  canon(w, srcOf(A, 0), oa, c, buf ? h->stream : nullptr);
  if (size) {
    *size = w.size();
    return ok;
  }
  if (!buf)
    return invalid;
  d->c = c;
  d->op = oa;
  d->lower = (A->fill == CUSPARSE_FILL_MODE_LOWER) != (oa != 0);
  d->unit = A->diag == CUSPARSE_DIAG_TYPE_UNIT;
  d->ready = true;
  return launched();
}
template <class D>
S trsmRun(cusparseHandle_t h, const void *alpha, const cusparseSpMatDescr *A, cudaDataType ct, D *d, Dn B, Dn X,
          int64_t nrhs) {
  if (!d || !d->ready)
    return notInit;
  return byType(A->vt, [&](auto tag) -> S {
    using V = decltype(tag);
    using AT = typename Tr<V>::A;
    Sc<AT> al;
    if (!scalar(alpha, ct, h->mode, al))
      return invalid;
    if (nrhs && d->c.R)
      kTrsm<V><<<unsigned(nrhs), 32, 0, h->stream>>>(d->c, valuesOf<V>(A, 0), d->op == 2, d->lower, d->unit, al,
                                                     B, X, nullptr, 1);
    return launched();
  });
}

// SpGEMM: C = alpha op(A) op(B) + beta C for CSR operands (op = N); the result
// pattern is the union of the product's and C's (ATen copies the addmm input
// into C first). Terms are expanded, sorted by (row, column) and summed; nnz(C)
// is read back on the host.
S spgemmWork(cusparseHandle_t h, int oa, int ob, const void *beta, const cusparseSpMatDescr *A,
             const cusparseSpMatDescr *B, const cusparseSpMatDescr *C, cudaDataType ct, cusparseSpGEMMDescr *d,
             size_t *size, void *buf) {
  if (!h || !sparseOk(A) || !sparseOk(B) || !sparseOk(C) || !d || !size)
    return invalid;
  if (oa || ob)
    return unsupported;
  if (A->vt != B->vt || A->vt != C->vt || !computeOk(A->vt, ct))
    return unsupported;
  if (A->cols != B->rows || C->rows != A->rows || C->cols != B->cols)
    return invalid;
  Carve w{static_cast<char *>(buf)};
  canon(w, srcOf(A, 0), 0, d->a, buf ? h->stream : nullptr);
  canon(w, srcOf(B, 0), 0, d->b, buf ? h->stream : nullptr);
  d->c = Canon{};
  if (mayBeNonzero(beta, ct, h->mode) && C->nnz && C->format == CUSPARSE_FORMAT_CSR)
    canon(w, srcOf(C, 0), 0, d->c, buf ? h->stream : nullptr);
  d->off = w.take<int64_t>(d->a.N + 1);
  int64_t *sums = scanCarve(w, d->a.N + 1);
  if (!buf) {
    *size = w.size();
    return ok;
  }
  cudaMemsetAsync(d->off, 0, (d->a.N + 1) * sizeof(int64_t), h->stream);
  if (d->a.N)
    kCountProd<<<gridFor(d->a.N, 256), 256, 0, h->stream>>>(d->a, d->b, d->off);
  scanRun(d->off, d->a.N + 1, sums, h->stream);
  if (cudaMemcpyAsync(&d->PAB, d->off + d->a.N, sizeof(int64_t), cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
      cudaStreamSynchronize(h->stream) != cudaSuccess)
    return failed;
  d->P = d->PAB + d->c.N;
  return launched();
}
S spgemmCompute(cusparseHandle_t h, const void *alpha, const void *beta, const cusparseSpMatDescr *A,
                const cusparseSpMatDescr *B, cusparseSpMatDescr *C, cudaDataType ct, cusparseSpGEMMDescr *d,
                size_t *size, void *buf) {
  if (!h || !A || !B || !C || !d || !size)
    return invalid;
  if (d->P < 0)
    return notInit;
  int64_t P = d->P;
  Carve w{static_cast<char *>(buf)};
  uint64_t *key = w.take<uint64_t>(P);
  int64_t *vals = w.take<int64_t>(P);
  Sorter so = sortCarve(w, P);
  int64_t *pos = w.take<int64_t>(P + 1), *sums = scanCarve(w, P + 1);
  int64_t *rowOfA = w.take<int64_t>(d->a.N), *rowOfC = w.take<int64_t>(d->c.N);
  uint64_t *ukey = w.take<uint64_t>(P);
  char *uval = w.take<char>(P * int64_t(elemSize(C->vt)));
  if (!buf) {
    *size = w.size();
    return ok;
  }
  d->R = C->rows;
  d->Cc = C->cols;
  return byType(C->vt, [&](auto tag) -> S {
    using V = decltype(tag);
    using AT = typename Tr<V>::A;
    Sc<AT> al, be;
    if (!scalar(alpha, ct, h->mode, al) || (d->c.N && !scalar(beta, ct, h->mode, be)))
      return invalid;
    d->nnzC = 0;
    if (P) {
      if (d->a.N)
        kRowOf<<<gridFor(d->a.N, 256), 256, 0, h->stream>>>(d->a.ptr, d->a.R, d->a.N, rowOfA);
      if (d->c.N)
        kRowOf<<<gridFor(d->c.N, 256), 256, 0, h->stream>>>(d->c.ptr, d->c.R, d->c.N, rowOfC);
      kExpand<<<gridFor(P, 256), 256, 0, h->stream>>>(d->a, d->b, d->c, d->off, rowOfA, rowOfC, d->PAB, P, d->Cc,
                                                      key, vals);
      uint64_t *k = key;
      int64_t *v = vals;
      sortRun(so, k, v, P, bitsFor(uint64_t(d->R) * uint64_t(d->Cc)), h->stream);
      cudaMemsetAsync(pos + P, 0, sizeof(int64_t), h->stream);
      kHeads<<<gridFor(P, 256), 256, 0, h->stream>>>(k, P, pos);
      scanRun(pos, P + 1, sums, h->stream);
      kReduce<V><<<gridFor(P, 256), 256, 0, h->stream>>>(d->a, d->b, d->c, d->off, valuesOf<V>(A, 0), valuesOf<V>(B, 0),
                                                          valuesOf<V>(C, 0), k, v, pos, d->PAB, P, al, be, ukey,
                                                          reinterpret_cast<V *>(uval));
      if (cudaMemcpyAsync(&d->nnzC, pos + P, sizeof(int64_t), cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
          cudaStreamSynchronize(h->stream) != cudaSuccess)
        return failed;
    }
    d->ukey = ukey;
    d->uval = uval;
    C->nnz = d->nnzC;
    return launched();
  });
}
S spgemmCopy(cusparseHandle_t h, cusparseSpMatDescr *C, cusparseSpGEMMDescr *d) {
  if (!h || !sparseOk(C) || !d)
    return invalid;
  if (d->nnzC < 0 || C->format != CUSPARSE_FORMAT_CSR)
    return notInit;
  kGemmPtr<<<gridFor(d->R + 1, 256), 256, 0, h->stream>>>(d->ukey, d->nnzC, d->R, d->Cc, C->off, C->offT, C->base);
  return byType(C->vt, [&](auto tag) -> S {
    using V = decltype(tag);
    if (d->nnzC)
      kGemmCopy<V><<<gridFor(d->nnzC, 256), 256, 0, h->stream>>>(d->ukey, static_cast<const V *>(d->uval), d->nnzC,
                                                                  d->Cc, C->idx, C->idxT, C->base,
                                                                  static_cast<V *>(C->val));
    C->nnz = d->nnzC;
    return launched();
  });
}

// ---- Legacy BSR -----------------------------------------------------------------
SpSrc bsrSrc(int dir, int mb, int nnzb, const cusparseMatDescr *descr, const int *rp, const int *ci, int bd) {
  SpSrc s;
  s.kind = 2;
  s.rows = s.cols = mb;
  s.nnz = nnzb;
  s.off = rp;
  s.idx = ci;
  s.base = descr->base;
  s.bd = bd;
  s.dir = dir;
  return s;
}
bool bsrArgs(cusparseHandle_t h, int dir, int op, int mb, int nnzb, const cusparseMatDescr *descr, int bd) {
  return h && descr && (dir == CUSPARSE_DIRECTION_ROW || dir == CUSPARSE_DIRECTION_COLUMN) && opOk(op) && mb >= 0 &&
         nnzb >= 0 && bd > 0;
}
template <class I>
S bsrBufferSize(cusparseHandle_t h, int dir, int op, int mb, int nnzb, const cusparseMatDescr *descr, const int *rp,
                const int *ci, int bd, I *info, size_t *size) {
  if (!bsrArgs(h, dir, op, mb, nnzb, descr, bd) || !info || !size)
    return invalid;
  Carve w;
  w.take<unsigned>(1);
  Canon c;
  canon(w, bsrSrc(dir, mb, nnzb, descr, rp, ci, bd), op, c, nullptr);
  *size = w.size();
  return ok;
}
template <class I>
S bsrAnalysis(cusparseHandle_t h, int dir, int op, int mb, int nnzb, const cusparseMatDescr *descr, const int *rp,
              const int *ci, int bd, I *info, void *buf) {
  if (!bsrArgs(h, dir, op, mb, nnzb, descr, bd) || !info || !buf)
    return invalid;
  Carve w{static_cast<char *>(buf)};
  info->zp = w.take<unsigned>(1);
  cudaMemsetAsync(info->zp, 0xff, sizeof(unsigned), h->stream);
  canon(w, bsrSrc(dir, mb, nnzb, descr, rp, ci, bd), op, info->c, h->stream);
  info->op = op;
  info->bd = bd;
  info->lower = (descr->fill == CUSPARSE_FILL_MODE_LOWER) != (op != 0);
  info->unit = descr->diag == CUSPARSE_DIAG_TYPE_UNIT;
  if (!info->unit && info->c.R)
    kDiagCheck<<<gridFor(info->c.R, 256), 256, 0, h->stream>>>(info->c, info->zp, bd);
  info->ready = true;
  return launched();
}
template <class T, class I>
S bsrSolve(cusparseHandle_t h, const T *alpha, const T *val, I *info, Dn B, Dn X, int64_t nrhs) {
  if (!h || !info || !alpha)
    return invalid;
  if (!info->ready)
    return notInit;
  if (nrhs && info->c.R)
    kTrsm<T><<<unsigned(nrhs), 32, 0, h->stream>>>(info->c, val, info->op == 2, info->lower, info->unit,
                                                   legacy(alpha, h->mode), B, X, info->zp, info->bd);
  return launched();
}
template <class I> S zeroPivot(cusparseHandle_t h, I *info, int *position) {
  if (!h || !info || !position)
    return invalid;
  unsigned z = 0xffffffffu;
  if (info->ready) {
    if (cudaMemcpyAsync(&z, info->zp, sizeof z, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
        cudaStreamSynchronize(h->stream) != cudaSuccess)
      return failed;
  }
  int p = z == 0xffffffffu ? -1 : int(z);
  if (h->mode == CUSPARSE_POINTER_MODE_DEVICE)
    cudaMemcpy(position, &p, sizeof p, cudaMemcpyHostToDevice);
  else
    *position = p;
  return p < 0 ? ok : CUSPARSE_STATUS_ZERO_PIVOT;
}
template <class T>
S bsrmv(cusparseHandle_t h, int dir, int op, int mb, int nb, int nnzb, const T *alpha, const cusparseMatDescr *descr,
        const T *val, const int *rp, const int *ci, int bd, const T *x, const T *beta, T *y) {
  if (!bsrArgs(h, dir, op, mb, nnzb, descr, bd) || nb < 0 || !alpha || !beta)
    return invalid;
  if (op != CUSPARSE_OPERATION_NON_TRANSPOSE || descr->type != CUSPARSE_MATRIX_TYPE_GENERAL)
    return unsupported;
  if (int64_t(mb) * bd)
    kBsrMv<T><<<gridFor(int64_t(mb) * bd, 256), 256, 0, h->stream>>>(mb, bd, dir, legacy(alpha, h->mode), val, rp, ci,
                                                                      descr->base, x, legacy(beta, h->mode), y);
  return launched();
}
template <class T>
S bsrmm(cusparseHandle_t h, int dir, int opA, int opB, int mb, int n, int kb, int nnzb, const T *alpha,
        const cusparseMatDescr *descr, const T *val, const int *rp, const int *ci, int bd, const T *B, int ldb,
        const T *beta, T *C, int ldc) {
  if (!bsrArgs(h, dir, opA, mb, nnzb, descr, bd) || !opOk(opB) || n < 0 || kb < 0 || !alpha || !beta)
    return invalid;
  if (opA != CUSPARSE_OPERATION_NON_TRANSPOSE || opB == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE ||
      descr->type != CUSPARSE_MATRIX_TYPE_GENERAL)
    return unsupported;
  Dn db;
  db.p = reinterpret_cast<char *>(const_cast<T *>(B));
  db.ld = ldb;
  db.op = opB;
  if (int64_t(mb) * bd && n)
    kBsrMm<T><<<unsigned(int64_t(mb) * bd), rowThreads(n), 0, h->stream>>>(
        bd, dir, legacy(alpha, h->mode), val, rp, ci, descr->base, db, n, legacy(beta, h->mode), C, ldc);
  return launched();
}

// ---- Legacy CSR helpers -----------------------------------------------------------
size_t geamSize(int m) {
  Carve w;
  w.take<int64_t>(int64_t(m) + 1);
  scanCarve(w, int64_t(m) + 1);
  return w.size();
}
template <class T>
S csrgeam2(cusparseHandle_t h, int m, int n, const T *alpha, const cusparseMatDescr *dA, const T *va, const int *ra,
           const int *ca, const T *beta, const cusparseMatDescr *dB, const T *vb, const int *rb, const int *cb,
           const cusparseMatDescr *dC, T *vc, int *rc, int *cc) {
  if (!h || m < 0 || n < 0 || !alpha || !beta || !dA || !dB || !dC)
    return invalid;
  if (m)
    kGeamFill<T><<<gridFor(m, 256), 256, 0, h->stream>>>(m, legacy(alpha, h->mode), va, ra, ca, dA->base,
                                                         legacy(beta, h->mode), vb, rb, cb, dB->base, vc, rc, cc,
                                                         dC->base);
  return launched();
}
size_t sortSize(int nnz) {
  Carve w;
  w.take<uint64_t>(nnz);
  w.take<int64_t>(nnz);
  w.take<int>(nnz);
  sortCarve(w, nnz);
  return w.size();
}
} // namespace

// ==== Exported API =====================================================================
extern "C" {
const char *cusparseGetErrorString(cusparseStatus_t status) {
  switch (status) {
  case CUSPARSE_STATUS_SUCCESS:
    return "success";
  case CUSPARSE_STATUS_NOT_INITIALIZED:
    return "initialization error";
  case CUSPARSE_STATUS_ALLOC_FAILED:
    return "out of memory";
  case CUSPARSE_STATUS_INVALID_VALUE:
    return "invalid value";
  case CUSPARSE_STATUS_ARCH_MISMATCH:
    return "architecture mismatch";
  case CUSPARSE_STATUS_EXECUTION_FAILED:
    return "execution failed";
  case CUSPARSE_STATUS_INTERNAL_ERROR:
    return "internal operation failed";
  case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED:
    return "matrix type not supported";
  case CUSPARSE_STATUS_ZERO_PIVOT:
    return "zero pivot";
  case CUSPARSE_STATUS_NOT_SUPPORTED:
    return "operation not supported by the macOS TinyGPU cuSPARSE";
  case CUSPARSE_STATUS_INSUFFICIENT_RESOURCES:
    return "insufficient resources";
  default:
    return "unknown error";
  }
}

cusparseStatus_t cusparseCreate(cusparseHandle_t *handle) {
  if (!handle)
    return invalid;
  *handle = new (std::nothrow) cusparseContext;
  return *handle ? ok : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseDestroy(cusparseHandle_t handle) {
  delete handle;
  return ok;
}
cusparseStatus_t cusparseSetStream(cusparseHandle_t handle, cudaStream_t streamId) {
  if (!handle)
    return notInit;
  handle->stream = streamId;
  return ok;
}
cusparseStatus_t cusparseSetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t mode) {
  if (!handle)
    return notInit;
  if (mode != CUSPARSE_POINTER_MODE_HOST && mode != CUSPARSE_POINTER_MODE_DEVICE)
    return invalid;
  handle->mode = mode;
  return ok;
}

cusparseStatus_t cusparseCreateMatDescr(cusparseMatDescr_t *descrA) {
  if (!descrA)
    return invalid;
  *descrA = new (std::nothrow) cusparseMatDescr;
  return *descrA ? ok : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseDestroyMatDescr(cusparseMatDescr_t descrA) {
  delete descrA;
  return ok;
}
cusparseStatus_t cusparseSetMatType(cusparseMatDescr_t descrA, cusparseMatrixType_t type) {
  if (!descrA || type < CUSPARSE_MATRIX_TYPE_GENERAL || type > CUSPARSE_MATRIX_TYPE_TRIANGULAR)
    return invalid;
  descrA->type = type;
  return ok;
}
cusparseStatus_t cusparseSetMatFillMode(cusparseMatDescr_t descrA, cusparseFillMode_t fillMode) {
  if (!descrA || (fillMode != CUSPARSE_FILL_MODE_LOWER && fillMode != CUSPARSE_FILL_MODE_UPPER))
    return invalid;
  descrA->fill = fillMode;
  return ok;
}
cusparseStatus_t cusparseSetMatDiagType(cusparseMatDescr_t descrA, cusparseDiagType_t diagType) {
  if (!descrA || (diagType != CUSPARSE_DIAG_TYPE_NON_UNIT && diagType != CUSPARSE_DIAG_TYPE_UNIT))
    return invalid;
  descrA->diag = diagType;
  return ok;
}
cusparseStatus_t cusparseSetMatIndexBase(cusparseMatDescr_t descrA, cusparseIndexBase_t base) {
  if (!descrA || (base != CUSPARSE_INDEX_BASE_ZERO && base != CUSPARSE_INDEX_BASE_ONE))
    return invalid;
  descrA->base = base;
  return ok;
}

// ---- Generic descriptors --------------------------------------------------------------
cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
                                   void *csrRowOffsets, void *csrColInd, void *csrValues,
                                   cusparseIndexType_t csrRowOffsetsType, cusparseIndexType_t csrColIndType,
                                   cusparseIndexBase_t idxBase, cudaDataType valueType) {
  if (!spMatDescr || rows < 0 || cols < 0 || nnz < 0 || !idxOk(csrRowOffsetsType) || !idxOk(csrColIndType) ||
      (idxBase != CUSPARSE_INDEX_BASE_ZERO && idxBase != CUSPARSE_INDEX_BASE_ONE))
    return invalid;
  if (!elemSize(valueType))
    return unsupported;
  auto *d = new (std::nothrow) cusparseSpMatDescr;
  if (!d)
    return CUSPARSE_STATUS_ALLOC_FAILED;
  d->format = CUSPARSE_FORMAT_CSR;
  d->rows = rows;
  d->cols = cols;
  d->nnz = nnz;
  d->off = csrRowOffsets;
  d->idx = csrColInd;
  d->val = csrValues;
  d->offT = csrRowOffsetsType;
  d->idxT = csrColIndType;
  d->base = idxBase;
  d->vt = valueType;
  *spMatDescr = d;
  return ok;
}
cusparseStatus_t cusparseCreateCoo(cusparseSpMatDescr_t *spMatDescr, int64_t rows, int64_t cols, int64_t nnz,
                                   void *cooRowInd, void *cooColInd, void *cooValues, cusparseIndexType_t cooIdxType,
                                   cusparseIndexBase_t idxBase, cudaDataType valueType) {
  cusparseStatus_t s = cusparseCreateCsr(spMatDescr, rows, cols, nnz, cooRowInd, cooColInd, cooValues, cooIdxType,
                                         cooIdxType, idxBase, valueType);
  if (s == ok)
    (*spMatDescr)->format = CUSPARSE_FORMAT_COO;
  return s;
}
cusparseStatus_t cusparseDestroySpMat(cusparseConstSpMatDescr_t spMatDescr) {
  delete const_cast<cusparseSpMatDescr *>(spMatDescr);
  return ok;
}
cusparseStatus_t cusparseSpMatGetSize(cusparseConstSpMatDescr_t spMatDescr, int64_t *rows, int64_t *cols,
                                      int64_t *nnz) {
  if (!spMatDescr || !rows || !cols || !nnz)
    return invalid;
  *rows = spMatDescr->rows;
  *cols = spMatDescr->cols;
  *nnz = spMatDescr->nnz;
  return ok;
}
cusparseStatus_t cusparseCsrSetStridedBatch(cusparseSpMatDescr_t spMatDescr, int batchCount,
                                            int64_t offsetsBatchStride, int64_t columnsValuesBatchStride) {
  if (!spMatDescr || batchCount < 1 || offsetsBatchStride < 0 || columnsValuesBatchStride < 0)
    return invalid;
  spMatDescr->batch = batchCount;
  spMatDescr->offStride = offsetsBatchStride;
  spMatDescr->valStride = columnsValuesBatchStride;
  return ok;
}
cusparseStatus_t cusparseCsrSetPointers(cusparseSpMatDescr_t spMatDescr, void *csrRowOffsets, void *csrColInd,
                                        void *csrValues) {
  if (!spMatDescr)
    return invalid;
  spMatDescr->off = csrRowOffsets;
  spMatDescr->idx = csrColInd;
  spMatDescr->val = csrValues;
  return ok;
}
cusparseStatus_t cusparseSpMatSetAttribute(cusparseSpMatDescr_t spMatDescr, cusparseSpMatAttribute_t attribute,
                                           void *data, size_t dataSize) {
  if (!spMatDescr || !data || dataSize < sizeof(int))
    return invalid;
  int v = *static_cast<int *>(data);
  if (attribute == CUSPARSE_SPMAT_FILL_MODE && (v == CUSPARSE_FILL_MODE_LOWER || v == CUSPARSE_FILL_MODE_UPPER))
    spMatDescr->fill = v;
  else if (attribute == CUSPARSE_SPMAT_DIAG_TYPE && (v == CUSPARSE_DIAG_TYPE_NON_UNIT || v == CUSPARSE_DIAG_TYPE_UNIT))
    spMatDescr->diag = v;
  else
    return invalid;
  return ok;
}
cusparseStatus_t cusparseCreateDnMat(cusparseDnMatDescr_t *dnMatDescr, int64_t rows, int64_t cols, int64_t ld,
                                     void *values, cudaDataType valueType, cusparseOrder_t order) {
  if (!dnMatDescr || rows < 0 || cols < 0 || (order != CUSPARSE_ORDER_COL && order != CUSPARSE_ORDER_ROW))
    return invalid;
  int64_t minLd = order == CUSPARSE_ORDER_COL ? rows : cols;
  if (ld < (minLd > 1 ? minLd : 1))
    return invalid;
  if (!elemSize(valueType))
    return unsupported;
  auto *d = new (std::nothrow) cusparseDnMatDescr;
  if (!d)
    return CUSPARSE_STATUS_ALLOC_FAILED;
  d->rows = rows;
  d->cols = cols;
  d->ld = ld;
  d->val = values;
  d->vt = valueType;
  d->order = order;
  *dnMatDescr = d;
  return ok;
}
cusparseStatus_t cusparseDestroyDnMat(cusparseConstDnMatDescr_t dnMatDescr) {
  delete const_cast<cusparseDnMatDescr *>(dnMatDescr);
  return ok;
}
cusparseStatus_t cusparseDnMatSetStridedBatch(cusparseDnMatDescr_t dnMatDescr, int batchCount, int64_t batchStride) {
  if (!dnMatDescr || batchCount < 1 || batchStride < 0)
    return invalid;
  dnMatDescr->batch = batchCount;
  dnMatDescr->stride = batchStride;
  return ok;
}
cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t *dnVecDescr, int64_t size, void *values,
                                     cudaDataType valueType) {
  if (!dnVecDescr || size < 0)
    return invalid;
  if (!elemSize(valueType))
    return unsupported;
  auto *d = new (std::nothrow) cusparseDnVecDescr;
  if (!d)
    return CUSPARSE_STATUS_ALLOC_FAILED;
  d->size = size;
  d->val = values;
  d->vt = valueType;
  *dnVecDescr = d;
  return ok;
}
cusparseStatus_t cusparseDestroyDnVec(cusparseConstDnVecDescr_t dnVecDescr) {
  delete const_cast<cusparseDnVecDescr *>(dnVecDescr);
  return ok;
}

// ---- SpMM, SpMV, SDDMM ----------------------------------------------------------------
cusparseStatus_t cusparseSpMM_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                         const void *alpha, cusparseConstSpMatDescr_t matA,
                                         cusparseConstDnMatDescr_t matB, const void *beta, cusparseDnMatDescr_t matC,
                                         cudaDataType computeType, cusparseSpMMAlg_t alg, size_t *bufferSize) {
  (void)alg;
  if (!bufferSize)
    return invalid;
  return spmm(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, nullptr, bufferSize);
}
cusparseStatus_t cusparseSpMM(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                              const void *alpha, cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB,
                              const void *beta, cusparseDnMatDescr_t matC, cudaDataType computeType,
                              cusparseSpMMAlg_t alg, void *externalBuffer) {
  (void)alg;
  return spmm(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, externalBuffer, nullptr);
}
cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, const void *alpha,
                                         cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX,
                                         const void *beta, cusparseDnVecDescr_t vecY, cudaDataType computeType,
                                         cusparseSpMVAlg_t alg, size_t *bufferSize) {
  (void)alg;
  if (!bufferSize)
    return invalid;
  return spmv(handle, opA, alpha, matA, vecX, beta, vecY, computeType, nullptr, bufferSize);
}
cusparseStatus_t cusparseSpMV(cusparseHandle_t handle, cusparseOperation_t opA, const void *alpha,
                              cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX, const void *beta,
                              cusparseDnVecDescr_t vecY, cudaDataType computeType, cusparseSpMVAlg_t alg,
                              void *externalBuffer) {
  (void)alg;
  return spmv(handle, opA, alpha, matA, vecX, beta, vecY, computeType, externalBuffer, nullptr);
}
cusparseStatus_t cusparseSDDMM_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                          const void *alpha, cusparseConstDnMatDescr_t matA,
                                          cusparseConstDnMatDescr_t matB, const void *beta, cusparseSpMatDescr_t matC,
                                          cudaDataType computeType, cusparseSDDMMAlg_t alg, size_t *bufferSize) {
  (void)alg;
  if (!bufferSize)
    return invalid;
  return sddmm(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, nullptr, bufferSize, false);
}
cusparseStatus_t cusparseSDDMM_preprocess(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                          const void *alpha, cusparseConstDnMatDescr_t matA,
                                          cusparseConstDnMatDescr_t matB, const void *beta, cusparseSpMatDescr_t matC,
                                          cudaDataType computeType, cusparseSDDMMAlg_t alg, void *externalBuffer) {
  (void)alg;
  return sddmm(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, externalBuffer, nullptr, false);
}
cusparseStatus_t cusparseSDDMM(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                               const void *alpha, cusparseConstDnMatDescr_t matA, cusparseConstDnMatDescr_t matB,
                               const void *beta, cusparseSpMatDescr_t matC, cudaDataType computeType,
                               cusparseSDDMMAlg_t alg, void *externalBuffer) {
  (void)alg;
  return sddmm(handle, opA, opB, alpha, matA, matB, beta, matC, computeType, externalBuffer, nullptr, true);
}

// ---- SpSV, SpSM -------------------------------------------------------------------
cusparseStatus_t cusparseSpSV_createDescr(cusparseSpSVDescr_t *descr) {
  if (!descr)
    return invalid;
  *descr = new (std::nothrow) cusparseSpSVDescr;
  return *descr ? ok : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseSpSV_destroyDescr(cusparseSpSVDescr_t descr) {
  delete descr;
  return ok;
}
cusparseStatus_t cusparseSpSV_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, const void *alpha,
                                         cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX,
                                         cusparseDnVecDescr_t vecY, cudaDataType computeType, cusparseSpSVAlg_t alg,
                                         cusparseSpSVDescr_t spsvDescr, size_t *bufferSize) {
  (void)alpha, (void)alg;
  if (!vecX || !vecY || !bufferSize)
    return invalid;
  return trsvPlan(handle, opA, matA, computeType, spsvDescr, nullptr, bufferSize);
}
cusparseStatus_t cusparseSpSV_analysis(cusparseHandle_t handle, cusparseOperation_t opA, const void *alpha,
                                       cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX,
                                       cusparseDnVecDescr_t vecY, cudaDataType computeType, cusparseSpSVAlg_t alg,
                                       cusparseSpSVDescr_t spsvDescr, void *externalBuffer) {
  (void)alpha, (void)alg;
  if (!vecX || !vecY)
    return invalid;
  return trsvPlan(handle, opA, matA, computeType, spsvDescr, externalBuffer, nullptr);
}
cusparseStatus_t cusparseSpSV_solve(cusparseHandle_t handle, cusparseOperation_t opA, const void *alpha,
                                    cusparseConstSpMatDescr_t matA, cusparseConstDnVecDescr_t vecX,
                                    cusparseDnVecDescr_t vecY, cudaDataType computeType, cusparseSpSVAlg_t alg,
                                    cusparseSpSVDescr_t spsvDescr) {
  (void)opA, (void)alg;
  if (!handle || !sparseOk(matA) || !vecX || !vecY)
    return invalid;
  if (matA->vt != vecX->vt || matA->vt != vecY->vt)
    return unsupported;
  if (vecX->size != matA->rows || vecY->size != matA->rows)
    return invalid;
  return trsmRun(handle, alpha, matA, computeType, spsvDescr, dnVec(vecX), dnVec(vecY), 1);
}
cusparseStatus_t cusparseSpSM_createDescr(cusparseSpSMDescr_t *descr) {
  if (!descr)
    return invalid;
  *descr = new (std::nothrow) cusparseSpSMDescr;
  return *descr ? ok : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseSpSM_destroyDescr(cusparseSpSMDescr_t descr) {
  delete descr;
  return ok;
}
cusparseStatus_t cusparseSpSM_bufferSize(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                         const void *alpha, cusparseConstSpMatDescr_t matA,
                                         cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
                                         cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr,
                                         size_t *bufferSize) {
  (void)alpha, (void)alg, (void)opB;
  if (!matB || !matC || !bufferSize)
    return invalid;
  return trsvPlan(handle, opA, matA, computeType, spsmDescr, nullptr, bufferSize);
}
cusparseStatus_t cusparseSpSM_analysis(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                       const void *alpha, cusparseConstSpMatDescr_t matA,
                                       cusparseConstDnMatDescr_t matB, cusparseDnMatDescr_t matC,
                                       cudaDataType computeType, cusparseSpSMAlg_t alg, cusparseSpSMDescr_t spsmDescr,
                                       void *externalBuffer) {
  (void)alpha, (void)alg, (void)opB;
  if (!matB || !matC)
    return invalid;
  return trsvPlan(handle, opA, matA, computeType, spsmDescr, externalBuffer, nullptr);
}
cusparseStatus_t cusparseSpSM_solve(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                    const void *alpha, cusparseConstSpMatDescr_t matA, cusparseConstDnMatDescr_t matB,
                                    cusparseDnMatDescr_t matC, cudaDataType computeType, cusparseSpSMAlg_t alg,
                                    cusparseSpSMDescr_t spsmDescr) {
  (void)opA, (void)alg;
  if (!handle || !sparseOk(matA) || !matB || !matC || !opOk(opB))
    return invalid;
  if (matA->vt != matB->vt || matA->vt != matC->vt)
    return unsupported;
  int64_t n = matA->rows, nrhs = matC->cols;
  if (dnRows(matB, opB) != n || dnCols(matB, opB) != nrhs || matC->rows != n)
    return invalid;
  return trsmRun(handle, alpha, matA, computeType, spsmDescr, dnOf(matB, opB, 0), dnOf(matC, 0, 0), nrhs);
}

// ---- SpGEMM ----------------------------------------------------------------------------
cusparseStatus_t cusparseSpGEMM_createDescr(cusparseSpGEMMDescr_t *descr) {
  if (!descr)
    return invalid;
  *descr = new (std::nothrow) cusparseSpGEMMDescr;
  return *descr ? ok : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseSpGEMM_destroyDescr(cusparseSpGEMMDescr_t descr) {
  delete descr;
  return ok;
}
cusparseStatus_t cusparseSpGEMM_workEstimation(cusparseHandle_t handle, cusparseOperation_t opA,
                                               cusparseOperation_t opB, const void *alpha,
                                               cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB,
                                               const void *beta, cusparseSpMatDescr_t matC, cudaDataType computeType,
                                               cusparseSpGEMMAlg_t alg, cusparseSpGEMMDescr_t spgemmDescr,
                                               size_t *bufferSize1, void *externalBuffer1) {
  (void)alpha, (void)alg;
  return spgemmWork(handle, opA, opB, beta, matA, matB, matC, computeType, spgemmDescr, bufferSize1,
                    externalBuffer1);
}
cusparseStatus_t cusparseSpGEMM_compute(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                        const void *alpha, cusparseConstSpMatDescr_t matA,
                                        cusparseConstSpMatDescr_t matB, const void *beta, cusparseSpMatDescr_t matC,
                                        cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                        cusparseSpGEMMDescr_t spgemmDescr, size_t *bufferSize2,
                                        void *externalBuffer2) {
  (void)opA, (void)opB, (void)alg;
  return spgemmCompute(handle, alpha, beta, matA, matB, matC, computeType, spgemmDescr, bufferSize2,
                       externalBuffer2);
}
cusparseStatus_t cusparseSpGEMM_copy(cusparseHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                     const void *alpha, cusparseConstSpMatDescr_t matA, cusparseConstSpMatDescr_t matB,
                                     const void *beta, cusparseSpMatDescr_t matC, cudaDataType computeType,
                                     cusparseSpGEMMAlg_t alg, cusparseSpGEMMDescr_t spgemmDescr) {
  (void)opA, (void)opB, (void)alpha, (void)matA, (void)matB, (void)beta, (void)computeType, (void)alg;
  return spgemmCopy(handle, matC, spgemmDescr);
}

// ---- Legacy conversions ------------------------------------------------------------------
cusparseStatus_t cusparseXcoo2csr(cusparseHandle_t handle, const int *cooRowInd, int nnz, int m, int *csrSortedRowPtr,
                                  cusparseIndexBase_t idxBase) {
  if (!handle || nnz < 0 || m < 0 || !csrSortedRowPtr)
    return invalid;
  kCoo2Csr<<<gridFor(int64_t(m) + 1, 256), 256, 0, handle->stream>>>(cooRowInd, nnz, m, csrSortedRowPtr, idxBase);
  return launched();
}
cusparseStatus_t cusparseCreateIdentityPermutation(cusparseHandle_t handle, int n, int *p) {
  if (!handle || n < 0)
    return invalid;
  if (n)
    kIdentity<<<gridFor(n, 256), 256, 0, handle->stream>>>(n, p);
  return launched();
}
cusparseStatus_t cusparseXcsrsort_bufferSizeExt(cusparseHandle_t handle, int m, int n, int nnz, const int *csrRowPtrA,
                                                const int *csrColIndA, size_t *pBufferSizeInBytes) {
  (void)csrRowPtrA, (void)csrColIndA;
  if (!handle || m < 0 || n < 0 || nnz < 0 || !pBufferSizeInBytes)
    return invalid;
  *pBufferSizeInBytes = sortSize(nnz);
  return ok;
}
cusparseStatus_t cusparseXcsrsort(cusparseHandle_t handle, int m, int n, int nnz, const cusparseMatDescr_t descrA,
                                  const int *csrRowPtrA, int *csrColIndA, int *P, void *pBuffer) {
  if (!handle || m < 0 || n < 0 || nnz < 0 || !descrA || (nnz && !pBuffer))
    return invalid;
  if (!nnz)
    return ok;
  Carve w{static_cast<char *>(pBuffer)};
  uint64_t *keys = w.take<uint64_t>(nnz);
  int64_t *vals = w.take<int64_t>(nnz);
  int *oldP = w.take<int>(nnz);
  Sorter so = sortCarve(w, nnz);
  kCsrKeys<<<gridFor(nnz, 256), 256, 0, handle->stream>>>(m, n, nnz, csrRowPtrA, csrColIndA, descrA->base, P, oldP,
                                                           keys, vals);
  sortRun(so, keys, vals, nnz, bitsFor(uint64_t(m) * uint64_t(n)), handle->stream);
  kCsrSortOut<<<gridFor(nnz, 256), 256, 0, handle->stream>>>(nnz, n, descrA->base, keys, vals, oldP, csrColIndA, P);
  return launched();
}
cusparseStatus_t cusparseXcoosort_bufferSizeExt(cusparseHandle_t handle, int m, int n, int nnz, const int *cooRowsA,
                                                const int *cooColsA, size_t *pBufferSizeInBytes) {
  (void)cooRowsA, (void)cooColsA;
  if (!handle || m < 0 || n < 0 || nnz < 0 || !pBufferSizeInBytes)
    return invalid;
  *pBufferSizeInBytes = sortSize(nnz);
  return ok;
}
cusparseStatus_t cusparseXcoosortByRow(cusparseHandle_t handle, int m, int n, int nnz, int *cooRowsA, int *cooColsA,
                                       int *P, void *pBuffer) {
  if (!handle || m < 0 || n < 0 || nnz < 0 || (nnz && !pBuffer))
    return invalid;
  if (!nnz)
    return ok;
  Carve w{static_cast<char *>(pBuffer)};
  uint64_t *keys = w.take<uint64_t>(nnz);
  int64_t *vals = w.take<int64_t>(nnz);
  int *oldP = w.take<int>(nnz);
  Sorter so = sortCarve(w, nnz);
  kCooKeys<<<gridFor(nnz, 256), 256, 0, handle->stream>>>(n, nnz, cooRowsA, cooColsA, P, oldP, keys, vals);
  sortRun(so, keys, vals, nnz, bitsFor((uint64_t(m) + 1) * (uint64_t(n) + 1)), handle->stream);
  kCooSortOut<<<gridFor(nnz, 256), 256, 0, handle->stream>>>(nnz, n, keys, vals, oldP, cooRowsA, cooColsA, P);
  return launched();
}

// ---- csrgeam2 ------------------------------------------------------------------------------
cusparseStatus_t cusparseXcsrgeam2Nnz(cusparseHandle_t handle, int m, int n, const cusparseMatDescr_t descrA, int nnzA,
                                      const int *csrSortedRowPtrA, const int *csrSortedColIndA,
                                      const cusparseMatDescr_t descrB, int nnzB, const int *csrSortedRowPtrB,
                                      const int *csrSortedColIndB, const cusparseMatDescr_t descrC,
                                      int *csrSortedRowPtrC, int *nnzTotalDevHostPtr, void *workspace) {
  (void)nnzA, (void)nnzB;
  if (!handle || m < 0 || n < 0 || !descrA || !descrB || !descrC || !csrSortedRowPtrC || !nnzTotalDevHostPtr ||
      !workspace)
    return invalid;
  Carve w{static_cast<char *>(workspace)};
  int64_t *cnt = w.take<int64_t>(int64_t(m) + 1), *sums = scanCarve(w, int64_t(m) + 1);
  cudaStream_t st = handle->stream;
  cudaMemsetAsync(cnt, 0, (size_t(m) + 1) * sizeof(int64_t), st);
  if (m)
    kGeamCount<<<gridFor(m, 256), 256, 0, st>>>(m, csrSortedRowPtrA, csrSortedColIndA, descrA->base, csrSortedRowPtrB,
                                                csrSortedColIndB, descrB->base, cnt);
  scanRun(cnt, int64_t(m) + 1, sums, st);
  kGeamPtr<<<gridFor(int64_t(m) + 1, 256), 256, 0, st>>>(m, cnt, csrSortedRowPtrC, descrC->base);
  if (handle->mode == CUSPARSE_POINTER_MODE_DEVICE) {
    kStoreInt<<<1, 1, 0, st>>>(cnt + m, nnzTotalDevHostPtr);
    return launched();
  }
  int64_t total = 0;
  if (cudaMemcpyAsync(&total, cnt + m, sizeof total, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess)
    return failed;
  *nnzTotalDevHostPtr = int(total);
  return launched();
}

#define GEAM(P, T)                                                                                                     \
  cusparseStatus_t cusparse##P##csrgeam2_bufferSizeExt(                                                                \
      cusparseHandle_t handle, int m, int n, const T *alpha, const cusparseMatDescr_t descrA, int nnzA,                \
      const T *csrSortedValA, const int *csrSortedRowPtrA, const int *csrSortedColIndA, const T *beta,                 \
      const cusparseMatDescr_t descrB, int nnzB, const T *csrSortedValB, const int *csrSortedRowPtrB,                  \
      const int *csrSortedColIndB, const cusparseMatDescr_t descrC, const T *csrSortedValC,                            \
      const int *csrSortedRowPtrC, const int *csrSortedColIndC, size_t *pBufferSizeInBytes) {                          \
    (void)alpha, (void)descrA, (void)nnzA, (void)csrSortedValA, (void)csrSortedRowPtrA, (void)csrSortedColIndA,        \
        (void)beta, (void)descrB, (void)nnzB, (void)csrSortedValB, (void)csrSortedRowPtrB, (void)csrSortedColIndB,     \
        (void)descrC, (void)csrSortedValC, (void)csrSortedRowPtrC, (void)csrSortedColIndC;                             \
    if (!handle || m < 0 || n < 0 || !pBufferSizeInBytes)                                                              \
      return invalid;                                                                                                  \
    *pBufferSizeInBytes = geamSize(m);                                                                                 \
    return ok;                                                                                                         \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##csrgeam2(                                                                              \
      cusparseHandle_t handle, int m, int n, const T *alpha, const cusparseMatDescr_t descrA, int nnzA,                \
      const T *csrSortedValA, const int *csrSortedRowPtrA, const int *csrSortedColIndA, const T *beta,                 \
      const cusparseMatDescr_t descrB, int nnzB, const T *csrSortedValB, const int *csrSortedRowPtrB,                  \
      const int *csrSortedColIndB, const cusparseMatDescr_t descrC, T *csrSortedValC, int *csrSortedRowPtrC,           \
      int *csrSortedColIndC, void *pBuffer) {                                                                          \
    (void)nnzA, (void)nnzB, (void)pBuffer;                                                                             \
    return csrgeam2<T>(handle, m, n, alpha, descrA, csrSortedValA, csrSortedRowPtrA, csrSortedColIndA, beta, descrB,   \
                       csrSortedValB, csrSortedRowPtrB, csrSortedColIndB, descrC, csrSortedValC, csrSortedRowPtrC,     \
                       csrSortedColIndC);                                                                              \
  }
GEAM(S, float)
GEAM(D, double)
GEAM(C, cuComplex)
GEAM(Z, cuDoubleComplex)
#undef GEAM

// ---- BSR ------------------------------------------------------------------------------------
cusparseStatus_t cusparseCreateBsrsv2Info(bsrsv2Info_t *info) {
  if (!info)
    return invalid;
  *info = new (std::nothrow) bsrsv2Info;
  return *info ? ok : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseDestroyBsrsv2Info(bsrsv2Info_t info) {
  delete info;
  return ok;
}
cusparseStatus_t cusparseCreateBsrsm2Info(bsrsm2Info_t *info) {
  if (!info)
    return invalid;
  *info = new (std::nothrow) bsrsm2Info;
  return *info ? ok : CUSPARSE_STATUS_ALLOC_FAILED;
}
cusparseStatus_t cusparseDestroyBsrsm2Info(bsrsm2Info_t info) {
  delete info;
  return ok;
}
cusparseStatus_t cusparseXbsrsv2_zeroPivot(cusparseHandle_t handle, bsrsv2Info_t info, int *position) {
  return zeroPivot(handle, info, position);
}
cusparseStatus_t cusparseXbsrsm2_zeroPivot(cusparseHandle_t handle, bsrsm2Info_t info, int *position) {
  return zeroPivot(handle, info, position);
}

#define BSR(P, T)                                                                                                      \
  cusparseStatus_t cusparse##P##bsrmv(cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA,   \
                                      int mb, int nb, int nnzb, const T *alpha, const cusparseMatDescr_t descrA,        \
                                      const T *bsrSortedValA, const int *bsrSortedRowPtrA,                             \
                                      const int *bsrSortedColIndA, int blockDim, const T *x, const T *beta, T *y) {     \
    return bsrmv<T>(handle, dirA, transA, mb, nb, nnzb, alpha, descrA, bsrSortedValA, bsrSortedRowPtrA,                \
                    bsrSortedColIndA, blockDim, x, beta, y);                                                           \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##bsrmm(cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA,   \
                                      cusparseOperation_t transB, int mb, int n, int kb, int nnzb, const T *alpha,      \
                                      const cusparseMatDescr_t descrA, const T *bsrSortedValA,                         \
                                      const int *bsrSortedRowPtrA, const int *bsrSortedColIndA, const int blockSize,   \
                                      const T *B, const int ldb, const T *beta, T *C, int ldc) {                       \
    return bsrmm<T>(handle, dirA, transA, transB, mb, n, kb, nnzb, alpha, descrA, bsrSortedValA, bsrSortedRowPtrA,     \
                    bsrSortedColIndA, blockSize, B, ldb, beta, C, ldc);                                                \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##bsrsv2_bufferSize(                                                                     \
      cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, int mb, int nnzb,                 \
      const cusparseMatDescr_t descrA, T *bsrSortedValA, const int *bsrSortedRowPtrA, const int *bsrSortedColIndA,     \
      int blockDim, bsrsv2Info_t info, int *pBufferSizeInBytes) {                                                      \
    (void)bsrSortedValA;                                                                                               \
    size_t size = 0;                                                                                                   \
    if (!pBufferSizeInBytes)                                                                                           \
      return invalid;                                                                                                  \
    cusparseStatus_t s = bsrBufferSize(handle, dirA, transA, mb, nnzb, descrA, bsrSortedRowPtrA, bsrSortedColIndA,     \
                                       blockDim, info, &size);                                                         \
    if (s == ok && size > size_t(INT_MAX))                                                                             \
      return CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;                                                                   \
    *pBufferSizeInBytes = int(size);                                                                                   \
    return s;                                                                                                          \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##bsrsv2_analysis(                                                                       \
      cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, int mb, int nnzb,                 \
      const cusparseMatDescr_t descrA, const T *bsrSortedValA, const int *bsrSortedRowPtrA,                            \
      const int *bsrSortedColIndA, int blockDim, bsrsv2Info_t info, cusparseSolvePolicy_t policy, void *pBuffer) {     \
    (void)bsrSortedValA, (void)policy;                                                                                 \
    return bsrAnalysis(handle, dirA, transA, mb, nnzb, descrA, bsrSortedRowPtrA, bsrSortedColIndA, blockDim, info,     \
                       pBuffer);                                                                                       \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##bsrsv2_solve(                                                                          \
      cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, int mb, int nnzb, const T *alpha, \
      const cusparseMatDescr_t descrA, const T *bsrSortedValA, const int *bsrSortedRowPtrA,                            \
      const int *bsrSortedColIndA, int blockDim, bsrsv2Info_t info, const T *f, T *x, cusparseSolvePolicy_t policy,    \
      void *pBuffer) {                                                                                                 \
    (void)dirA, (void)transA, (void)nnzb, (void)descrA, (void)bsrSortedRowPtrA, (void)bsrSortedColIndA,                \
        (void)policy, (void)pBuffer;                                                                                   \
    Dn b, xx;                                                                                                          \
    b.p = reinterpret_cast<char *>(const_cast<T *>(f));                                                                \
    xx.p = reinterpret_cast<char *>(x);                                                                                \
    b.ld = xx.ld = int64_t(mb) * blockDim;                                                                             \
    return bsrSolve<T>(handle, alpha, bsrSortedValA, info, b, xx, 1);                                                  \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##bsrsm2_bufferSize(                                                                     \
      cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transXY,      \
      int mb, int n, int nnzb, const cusparseMatDescr_t descrA, T *bsrSortedVal, const int *bsrSortedRowPtr,           \
      const int *bsrSortedColInd, int blockSize, bsrsm2Info_t info, int *pBufferSizeInBytes) {                         \
    (void)transXY, (void)n, (void)bsrSortedVal;                                                                        \
    size_t size = 0;                                                                                                   \
    if (!pBufferSizeInBytes)                                                                                           \
      return invalid;                                                                                                  \
    cusparseStatus_t s = bsrBufferSize(handle, dirA, transA, mb, nnzb, descrA, bsrSortedRowPtr, bsrSortedColInd,       \
                                       blockSize, info, &size);                                                        \
    if (s == ok && size > size_t(INT_MAX))                                                                             \
      return CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;                                                                   \
    *pBufferSizeInBytes = int(size);                                                                                   \
    return s;                                                                                                          \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##bsrsm2_analysis(                                                                       \
      cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transXY,      \
      int mb, int n, int nnzb, const cusparseMatDescr_t descrA, const T *bsrSortedVal, const int *bsrSortedRowPtr,     \
      const int *bsrSortedColInd, int blockSize, bsrsm2Info_t info, cusparseSolvePolicy_t policy, void *pBuffer) {     \
    (void)transXY, (void)n, (void)bsrSortedVal, (void)policy;                                                          \
    return bsrAnalysis(handle, dirA, transA, mb, nnzb, descrA, bsrSortedRowPtr, bsrSortedColInd, blockSize, info,      \
                       pBuffer);                                                                                       \
  }                                                                                                                    \
  cusparseStatus_t cusparse##P##bsrsm2_solve(                                                                          \
      cusparseHandle_t handle, cusparseDirection_t dirA, cusparseOperation_t transA, cusparseOperation_t transXY,      \
      int mb, int n, int nnzb, const T *alpha, const cusparseMatDescr_t descrA, const T *bsrSortedVal,                 \
      const int *bsrSortedRowPtr, const int *bsrSortedColInd, int blockSize, bsrsm2Info_t info, const T *B, int ldb,   \
      T *X, int ldx, cusparseSolvePolicy_t policy, void *pBuffer) {                                                    \
    (void)dirA, (void)transA, (void)nnzb, (void)descrA, (void)bsrSortedRowPtr, (void)bsrSortedColInd, (void)policy,    \
        (void)pBuffer, (void)blockSize, (void)mb;                                                                      \
    if (!opOk(transXY) || transXY == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE)                                           \
      return transXY == CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE ? unsupported : invalid;                                \
    Dn b, xx;                                                                                                          \
    b.p = reinterpret_cast<char *>(const_cast<T *>(B));                                                                \
    xx.p = reinterpret_cast<char *>(X);                                                                                \
    b.ld = ldb;                                                                                                        \
    xx.ld = ldx;                                                                                                       \
    b.op = xx.op = transXY;                                                                                            \
    return bsrSolve<T>(handle, alpha, bsrSortedVal, info, b, xx, n);                                                   \
  }
BSR(S, float)
BSR(D, double)
BSR(C, cuComplex)
BSR(Z, cuDoubleComplex)
#undef BSR
} // extern "C"
