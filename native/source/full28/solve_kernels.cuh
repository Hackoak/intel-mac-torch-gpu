// Dense LAPACK-style kernels shared by the local cuSOLVER (cusolver.cu) and
// cuBLAS solver entry points (blas_solve.cu). Column-major storage,
// element (i, j) at A[i + j * lda]. One thread block per matrix; threads split
// rows, columns or right-hand sides. Reference implementations: correct first.
#pragma once
#include <cuComplex.h>
#include <cuda_runtime.h>

namespace la {
// Scalar helpers for float, double, cuComplex and cuDoubleComplex.
__device__ inline float mul(float a, float b) { return a * b; }
__device__ inline double mul(double a, double b) { return a * b; }
__device__ inline cuComplex mul(cuComplex a, cuComplex b) { return cuCmulf(a, b); }
__device__ inline cuDoubleComplex mul(cuDoubleComplex a, cuDoubleComplex b) { return cuCmul(a, b); }
__device__ inline float sub(float a, float b) { return a - b; }
__device__ inline double sub(double a, double b) { return a - b; }
__device__ inline cuComplex sub(cuComplex a, cuComplex b) { return cuCsubf(a, b); }
__device__ inline cuDoubleComplex sub(cuDoubleComplex a, cuDoubleComplex b) { return cuCsub(a, b); }
__device__ inline float dv(float a, float b) { return a / b; }
__device__ inline double dv(double a, double b) { return a / b; }
__device__ inline cuComplex dv(cuComplex a, cuComplex b) { return cuCdivf(a, b); }
__device__ inline cuDoubleComplex dv(cuDoubleComplex a, cuDoubleComplex b) { return cuCdiv(a, b); }
__device__ inline float cj(float a) { return a; }
__device__ inline double cj(double a) { return a; }
__device__ inline cuComplex cj(cuComplex a) { return cuConjf(a); }
__device__ inline cuDoubleComplex cj(cuDoubleComplex a) { return cuConj(a); }
__device__ inline double mag(float a) { return fabs((double)a); }
__device__ inline double mag(double a) { return fabs(a); }
__device__ inline double mag(cuComplex a) { return fabs((double)a.x) + fabs((double)a.y); }
__device__ inline double mag(cuDoubleComplex a) { return fabs(a.x) + fabs(a.y); }
__device__ inline double realOf(float a) { return a; }
__device__ inline double realOf(double a) { return a; }
__device__ inline double realOf(cuComplex a) { return a.x; }
__device__ inline double realOf(cuDoubleComplex a) { return a.x; }
template <class T> __host__ __device__ inline T fromReal(double r);
template <> __host__ __device__ inline float fromReal<float>(double r) { return float(r); }
template <> __host__ __device__ inline double fromReal<double>(double r) { return r; }
template <> __host__ __device__ inline cuComplex fromReal<cuComplex>(double r) { return make_cuComplex(float(r), 0); }
template <> __host__ __device__ inline cuDoubleComplex fromReal<cuDoubleComplex>(double r) { return make_cuDoubleComplex(r, 0); }
__device__ inline bool zero(float a) { return a == 0; }
__device__ inline bool zero(double a) { return a == 0; }
__device__ inline bool zero(cuComplex a) { return a.x == 0 && a.y == 0; }
__device__ inline bool zero(cuDoubleComplex a) { return a.x == 0 && a.y == 0; }
// op(A)(i, j) for cublasOperation_t: 0 = N, 1 = T, 2 = C.
template <class T>
__device__ inline T opAt(const T *A, int lda, int op, int i, int j) {
  if (op == 0)
    return A[i + (long long)j * lda];
  T v = A[j + (long long)i * lda];
  return op == 2 ? cj(v) : v;
}

// LU with partial pivoting (getrf). ipiv may be null: no pivoting.
// info = first k (1-based) whose pivot is exactly zero, else 0.
template <class T>
__device__ void getrf(int m, int n, T *A, int lda, int *ipiv, int *info) {
  __shared__ double best[256];
  __shared__ int where[256];
  __shared__ int bad;
  int tid = threadIdx.x, nt = blockDim.x, kmax = m < n ? m : n;
  if (!tid)
    bad = 0;
  __syncthreads();
  for (int k = 0; k < kmax; k++) {
    if (ipiv) {
      double b = -1;
      int w = k;
      for (int i = k + tid; i < m; i += nt) {
        double v = mag(A[i + (long long)k * lda]);
        if (v > b) {
          b = v;
          w = i;
        }
      }
      best[tid] = b;
      where[tid] = w;
      __syncthreads();
      for (int s = nt / 2; s; s >>= 1) {
        if (tid < s && (best[tid + s] > best[tid] ||
                        (best[tid + s] == best[tid] && where[tid + s] < where[tid]))) {
          best[tid] = best[tid + s];
          where[tid] = where[tid + s];
        }
        __syncthreads();
      }
      int p = where[0];
      if (!tid)
        ipiv[k] = p + 1;
      if (p != k)
        for (int j = tid; j < n; j += nt) {
          T t = A[k + (long long)j * lda];
          A[k + (long long)j * lda] = A[p + (long long)j * lda];
          A[p + (long long)j * lda] = t;
        }
      __syncthreads();
    }
    T piv = A[k + (long long)k * lda];
    if (zero(piv)) {
      if (!tid && !bad)
        bad = k + 1;
      __syncthreads();
      continue;
    }
    for (int i = k + 1 + tid; i < m; i += nt)
      A[i + (long long)k * lda] = dv(A[i + (long long)k * lda], piv);
    __syncthreads();
    int rows = m - k - 1, cols = n - k - 1;
    for (long long e = tid; e < (long long)rows * cols; e += nt) {
      int i = k + 1 + int(e % rows), j = k + 1 + int(e / rows);
      A[i + (long long)j * lda] =
          sub(A[i + (long long)j * lda], mul(A[i + (long long)k * lda], A[k + (long long)j * lda]));
    }
    __syncthreads();
  }
  if (!tid && info)
    *info = bad;
}

// Solve op(A) X = B with the getrf factors. One thread per right-hand side.
template <class T>
__device__ void getrs(int op, int n, int nrhs, const T *A, int lda, const int *ipiv,
                      T *B, int ldb) {
  for (int c = threadIdx.x; c < nrhs; c += blockDim.x) {
    T *b = B + (long long)c * ldb;
    if (op == 0) {
      if (ipiv)
        for (int k = 0; k < n; k++) {
          int p = ipiv[k] - 1;
          if (p != k) {
            T t = b[k];
            b[k] = b[p];
            b[p] = t;
          }
        }
      for (int i = 0; i < n; i++) // L y = b, unit diagonal
        for (int k = 0; k < i; k++)
          b[i] = sub(b[i], mul(A[i + (long long)k * lda], b[k]));
      for (int i = n - 1; i >= 0; i--) { // U x = y
        for (int k = i + 1; k < n; k++)
          b[i] = sub(b[i], mul(A[i + (long long)k * lda], b[k]));
        b[i] = dv(b[i], A[i + (long long)i * lda]);
      }
    } else {
      // op(U) is lower: forward; op(L) is unit upper: backward.
      for (int i = 0; i < n; i++) {
        for (int k = 0; k < i; k++)
          b[i] = sub(b[i], mul(opAt(A, lda, op, i, k), b[k]));
        b[i] = dv(b[i], opAt(A, lda, op, i, i));
      }
      for (int i = n - 1; i >= 0; i--)
        for (int k = i + 1; k < n; k++)
          b[i] = sub(b[i], mul(opAt(A, lda, op, i, k), b[k]));
      if (ipiv)
        for (int k = n - 1; k >= 0; k--) {
          int p = ipiv[k] - 1;
          if (p != k) {
            T t = b[k];
            b[k] = b[p];
            b[p] = t;
          }
        }
    }
  }
}

// Cholesky factor accessor: L(i, j) for i >= j. Lower storage keeps L;
// upper storage keeps U = L^H, so L(i, j) = conj(U(j, i)).
template <class T> struct Tri {
  T *A;
  int lda;
  bool upper;
  __device__ T get(int i, int j) const {
    return upper ? cj(A[j + (long long)i * lda]) : A[i + (long long)j * lda];
  }
  __device__ void set(int i, int j, T v) const {
    if (upper)
      A[j + (long long)i * lda] = cj(v);
    else
      A[i + (long long)j * lda] = v;
  }
};
// info = order (1-based) of the first leading minor that is not positive definite.
template <class T> __device__ void potrf(bool upper, int n, T *A, int lda, int *info) {
  __shared__ int bad;
  __shared__ double diag;
  Tri<T> L{A, lda, upper};
  int tid = threadIdx.x, nt = blockDim.x;
  if (!tid)
    bad = 0;
  __syncthreads();
  for (int j = 0; j < n; j++) {
    if (!tid) {
      double d = realOf(L.get(j, j));
      for (int k = 0; k < j; k++) {
        T x = L.get(j, k);
        d -= realOf(mul(x, cj(x)));
      }
      diag = d;
      if (!(d > 0))
        bad = j + 1;
      else
        L.set(j, j, fromReal<T>(sqrt(d)));
    }
    __syncthreads();
    if (bad)
      break;
    T piv = fromReal<T>(sqrt(diag));
    for (int i = j + 1 + tid; i < n; i += nt) {
      T s = L.get(i, j);
      for (int k = 0; k < j; k++)
        s = sub(s, mul(L.get(i, k), cj(L.get(j, k))));
      L.set(i, j, dv(s, piv));
    }
    __syncthreads();
  }
  if (!tid && info)
    *info = bad;
}
// Solve A X = B with A = L L^H from potrf. One thread per right-hand side.
template <class T>
__device__ void potrs(bool upper, int n, int nrhs, const T *A, int lda, T *B, int ldb) {
  Tri<T> L{const_cast<T *>(A), lda, upper};
  for (int c = threadIdx.x; c < nrhs; c += blockDim.x) {
    T *b = B + (long long)c * ldb;
    for (int i = 0; i < n; i++) {
      for (int k = 0; k < i; k++)
        b[i] = sub(b[i], mul(L.get(i, k), b[k]));
      b[i] = dv(b[i], L.get(i, i));
    }
    for (int i = n - 1; i >= 0; i--) {
      for (int k = i + 1; k < n; k++)
        b[i] = sub(b[i], mul(cj(L.get(k, i)), b[k]));
      b[i] = dv(b[i], cj(L.get(i, i)));
    }
  }
}

// TRSM: op(A) X = alpha B (left) or X op(A) = alpha B (right); B is m x n.
// side 0 = left, 1 = right; uplo 0 = lower, 1 = upper; diag 1 = unit.
template <class T>
__device__ void trsm(int side, int uplo, int op, int diag, int m, int n, T alpha,
                     const T *A, int lda, T *B, int ldb) {
  bool left = side == 0;
  // Triangle of op(A): transposing swaps lower and upper.
  bool lower = (uplo == 0) != (op != 0);
  int order = left ? m : n, count = left ? n : m;
  for (int c = threadIdx.x; c < count; c += blockDim.x) {
    // Left: column c of B solves op(A) x = alpha b.
    // Right: row c of B solves x op(A) = alpha b, i.e. op(A)^T x^T = alpha b^T,
    // whose matrix element (i, k) is op(A)(k, i) and whose triangle flips.
    auto at = [&](int i) -> T & {
      return left ? B[i + (long long)c * ldb] : B[c + (long long)i * ldb];
    };
    auto M = [&](int i, int k) {
      return left ? opAt(A, lda, op, i, k) : opAt(A, lda, op, k, i);
    };
    bool fwd = left ? lower : !lower;
    for (int i = 0; i < order; i++)
      at(i) = mul(alpha, at(i));
    for (int s = 0; s < order; s++) {
      int i = fwd ? s : order - 1 - s;
      T v = at(i);
      if (fwd)
        for (int k = 0; k < i; k++)
          v = sub(v, mul(M(i, k), at(k)));
      else
        for (int k = i + 1; k < order; k++)
          v = sub(v, mul(M(i, k), at(k)));
      at(i) = diag == 1 ? v : dv(v, M(i, i));
    }
  }
}

// ---- Slices 2-4: QR, Hermitian eigensolver, SVD, symmetric LDL^T ----------
template <class T> struct RealOf { using type = T; };
template <> struct RealOf<cuComplex> { using type = float; };
template <> struct RealOf<cuDoubleComplex> { using type = double; };
__device__ inline float add(float a, float b) { return a + b; }
__device__ inline double add(double a, double b) { return a + b; }
__device__ inline cuComplex add(cuComplex a, cuComplex b) { return cuCaddf(a, b); }
__device__ inline cuDoubleComplex add(cuDoubleComplex a, cuDoubleComplex b) { return cuCadd(a, b); }
__device__ inline float scale(float a, double r) { return float(a * r); }
__device__ inline double scale(double a, double r) { return a * r; }
__device__ inline cuComplex scale(cuComplex a, double r) { return make_cuComplex(float(a.x * r), float(a.y * r)); }
__device__ inline cuDoubleComplex scale(cuDoubleComplex a, double r) { return make_cuDoubleComplex(a.x * r, a.y * r); }
__device__ inline double modulus(float a) { return fabs((double)a); }
__device__ inline double modulus(double a) { return fabs(a); }
__device__ inline double modulus(cuComplex a) { return hypot((double)a.x, (double)a.y); }
__device__ inline double modulus(cuDoubleComplex a) { return hypot(a.x, a.y); }
__device__ inline double imagOf(float) { return 0; }
__device__ inline double imagOf(double) { return 0; }
__device__ inline double imagOf(cuComplex a) { return a.y; }
__device__ inline double imagOf(cuDoubleComplex a) { return a.y; }
template <class T> __device__ inline T make(double re, double im);
template <> __device__ inline float make<float>(double re, double) { return float(re); }
template <> __device__ inline double make<double>(double re, double) { return re; }
template <> __device__ inline cuComplex make<cuComplex>(double re, double im) { return make_cuComplex(float(re), float(im)); }
template <> __device__ inline cuDoubleComplex make<cuDoubleComplex>(double re, double im) { return make_cuDoubleComplex(re, im); }
template <class T> __device__ inline T unitPhase(T a) { // a / |a|, or 1 for zero
  double r = modulus(a);
  return r == 0 ? fromReal<T>(1) : scale(a, 1 / r);
}
// Block-wide sum of one double per thread (blockDim.x <= 256, power of two).
__device__ inline double blockSum(double v) {
  __shared__ double part[256];
  __syncthreads();
  part[threadIdx.x] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s; s >>= 1) {
    if (threadIdx.x < s)
      part[threadIdx.x] += part[threadIdx.x + s];
    __syncthreads();
  }
  double r = part[0];
  __syncthreads();
  return r;
}
// Block-wide maximum of one double per thread (blockDim.x <= 256, power of two).
__device__ inline double blockMax(double v) {
  __shared__ double part[256];
  __syncthreads();
  part[threadIdx.x] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s; s >>= 1) {
    if (threadIdx.x < s)
      part[threadIdx.x] = fmax(part[threadIdx.x], part[threadIdx.x + s]);
    __syncthreads();
  }
  double r = part[0];
  __syncthreads();
  return r;
}
__device__ inline float scale2(float v, int e) { return ldexpf(v, e); }
__device__ inline double scale2(double v, int e) { return ldexp(v, e); }
__device__ inline cuComplex scale2(cuComplex v, int e) { return make_cuComplex(ldexpf(v.x, e), ldexpf(v.y, e)); }
__device__ inline cuDoubleComplex scale2(cuDoubleComplex v, int e) {
  return make_cuDoubleComplex(ldexp(v.x, e), ldexp(v.y, e));
}
// Scaled norm of a Householder column, block-wide. Picks one power of two
// 2^e from the largest entry of x[0..len) (alpha included) and returns
// ||x[1:len)|| * 2^e, computed from the exactly scaled entries. Rank-deficient
// inputs drive trailing columns into the subnormal range; doing the norm, beta
// and v all in the same scaled units keeps the reflector orthogonal (LAPACK
// dznrm2 plus larfg's safmin rescaling).
template <class T> __device__ double colNormScaled(const T *x, int len, int &e) {
  double big = 0;
  for (int i = threadIdx.x; i < len; i += blockDim.x)
    big = fmax(big, mag(x[i]));
  big = blockMax(big);
  e = big > 0 && isfinite(big) ? -ilogb(big) : 0;
  double part = 0;
  for (int i = 1 + threadIdx.x; i < len; i += blockDim.x) {
    T v = scale2(x[i], e);
    double re = realOf(v), im = imagOf(v);
    part += re * re + im * im;
  }
  return sqrt(blockSum(part));
}
// x / d for Householder vectors, where |x| <= |d| and d may be subnormal.
// cuCdiv computes 1 / (|re d| + |im d|) first, which overflows to Inf for a
// subnormal d; scaling both by the same power of two first is exact.
__device__ inline float dvScaled(float x, float d) { return x / d; }
__device__ inline double dvScaled(double x, double d) { return x / d; }
__device__ inline cuComplex dvScaled(cuComplex x, cuComplex d) {
  int e = ilogbf(fmaxf(fabsf(d.x), fabsf(d.y)));
  return cuCdivf(make_cuComplex(ldexpf(x.x, -e), ldexpf(x.y, -e)), make_cuComplex(ldexpf(d.x, -e), ldexpf(d.y, -e)));
}
__device__ inline cuDoubleComplex dvScaled(cuDoubleComplex x, cuDoubleComplex d) {
  int e = ilogb(fmax(fabs(d.x), fabs(d.y)));
  return cuCdiv(make_cuDoubleComplex(ldexp(x.x, -e), ldexp(x.y, -e)),
                make_cuDoubleComplex(ldexp(d.x, -e), ldexp(d.y, -e)));
}
// sqrt(a^2 + b^2 + c^2) without underflow or overflow (LAPACK dlapy3).
__device__ inline double norm3(double a, double b, double c) {
  double big = fmax(fmax(fabs(a), fabs(b)), fabs(c));
  if (big == 0 || !isfinite(big))
    return big;
  a /= big, b /= big, c /= big;
  return big * sqrt(a * a + b * b + c * c);
}
// Head of a Householder reflector (LAPACK larfg), run by one thread, in the
// scaled units of colNormScaled: alpha = x[0] * 2^e, xnorm = ||x[1:]|| * 2^e.
// Writes tau; sh[0] = 1 if a reflector is needed, sh[1] = beta (the new R
// diagonal, unscaled), sh[2] = e, and x[0] = alpha * 2^e - beta * 2^e, the
// divisor for v = x * 2^e / x[0].
template <class T> __device__ void reflectorHead(T *x, double xnorm, int e, T *tauk, double *sh) {
  T alpha = scale2(x[0], e);
  double ar = realOf(alpha), ai = imagOf(alpha);
  if (xnorm == 0 && ai == 0) {
    *tauk = fromReal<T>(0);
    sh[0] = 0;
    return;
  }
  double beta = -copysign(norm3(ar, ai, xnorm), ar);
  *tauk = make<T>((beta - ar) / beta, -ai / beta);
  sh[0] = 1;
  sh[1] = ldexp(beta, -e);
  sh[2] = e;
  x[0] = sub(alpha, fromReal<T>(beta));
}

// Householder QR (LAPACK geqr2): R in the upper triangle, reflectors
// v = [1, A(k+1:m, k)] below it, H(k) = I - tau(k) v v^H.
template <class T> __device__ void geqrf(int m, int n, T *A, int lda, T *tau) {
  __shared__ double sh[3];
  int tid = threadIdx.x, nt = blockDim.x, kmax = m < n ? m : n;
  for (int k = 0; k < kmax; k++) {
    T *x = A + k + (long long)k * lda;
    int e;
    double xnorm = colNormScaled(x, m - k, e);
    if (!tid)
      reflectorHead(x, xnorm, e, tau + k, sh);
    __syncthreads();
    if (sh[0] != 0) {
      T denom = x[0];
      for (int i = 1 + tid; i < m - k; i += nt)
        x[i] = dvScaled(scale2(x[i], e), denom);
      __syncthreads();
      if (!tid)
        x[0] = fromReal<T>(sh[1]);
      __syncthreads();
      // Apply H(k)^H = I - conj(tau) v v^H to A(k:m, k+1:n).
      T t = cj(tau[k]);
      for (int j = k + 1 + tid; j < n; j += nt) {
        T *c = A + k + (long long)j * lda;
        T w = c[0];
        for (int i = 1; i < m - k; i++)
          w = add(w, mul(cj(x[i]), c[i]));
        w = mul(t, w);
        c[0] = sub(c[0], w);
        for (int i = 1; i < m - k; i++)
          c[i] = sub(c[i], mul(x[i], w));
      }
    }
    __syncthreads();
  }
}
// Apply H = I - t v v^H, v = [0..0, 1 (at row r0), A(r0+1:len, col)] to the
// columns (left) or rows (right) of C. One thread per column or row.
template <class T>
__device__ void reflect(bool left, int len, int r0, const T *v, T t, T *C, int ldc, int count) {
  for (int c = threadIdx.x; c < count; c += blockDim.x) {
    auto at = [&](int i) -> T & {
      return left ? C[i + (long long)c * ldc] : C[c + (long long)i * ldc];
    };
    if (left) { // C <- C - t v (v^H C)
      T w = at(r0);
      for (int i = r0 + 1; i < len; i++)
        w = add(w, mul(cj(v[i]), at(i)));
      w = mul(t, w);
      at(r0) = sub(at(r0), w);
      for (int i = r0 + 1; i < len; i++)
        at(i) = sub(at(i), mul(v[i], w));
    } else { // C <- C - t (C v) v^H
      T w = at(r0);
      for (int i = r0 + 1; i < len; i++)
        w = add(w, mul(at(i), v[i]));
      w = mul(t, w);
      at(r0) = sub(at(r0), w);
      for (int i = r0 + 1; i < len; i++)
        at(i) = sub(at(i), mul(w, cj(v[i])));
    }
  }
}
// Form the first n columns of Q = H(0) ... H(k-1) in place (LAPACK org2r/ung2r).
template <class T> __device__ void orgqr(int m, int n, int k, T *A, int lda, const T *tau) {
  int tid = threadIdx.x, nt = blockDim.x;
  for (long long e = tid; e < (long long)m * (n - k); e += nt) {
    int i = int(e % m), j = k + int(e / m);
    A[i + (long long)j * lda] = fromReal<T>(i == j ? 1 : 0);
  }
  __syncthreads();
  for (int i = k - 1; i >= 0; i--) {
    T *v = A + (long long)i * lda; // column i holds the reflector below row i
    if (i < n - 1) {
      if (!tid)
        v[i] = fromReal<T>(1);
      __syncthreads();
      // Apply H(i) to A(i:m, i+1:n) from the left.
      for (int c = i + 1 + tid; c < n; c += nt) {
        T *col = A + (long long)c * lda;
        T w = col[i];
        for (int r = i + 1; r < m; r++)
          w = add(w, mul(cj(v[r]), col[r]));
        w = mul(tau[i], w);
        col[i] = sub(col[i], w);
        for (int r = i + 1; r < m; r++)
          col[r] = sub(col[r], mul(v[r], w));
      }
      __syncthreads();
    }
    T mt = sub(fromReal<T>(0), tau[i]);
    for (int r = i + 1 + tid; r < m; r += nt)
      v[r] = mul(mt, v[r]);
    for (int r = tid; r < i; r += nt)
      v[r] = fromReal<T>(0);
    __syncthreads();
    if (!tid)
      v[i] = sub(fromReal<T>(1), tau[i]);
    __syncthreads();
  }
}
// C <- op(Q) C (left) or C op(Q) (right), Q = H(0) ... H(k-1) (LAPACK orm2r).
template <class T>
__device__ void ormqr(bool left, int op, int m, int n, int k, const T *A, int lda, const T *tau,
                      T *C, int ldc) {
  bool forward = left == (op != 0); // order in which reflectors are applied
  int len = left ? m : n, count = left ? n : m;
  for (int s = 0; s < k; s++) {
    int i = forward ? s : k - 1 - s;
    T t = op != 0 ? cj(tau[i]) : tau[i];
    reflect(left, len, i, A + (long long)i * lda, t, C, ldc, count);
    __syncthreads();
  }
}

// ---- Parallel (round-robin) Jacobi for the eigensolver and SVD ----------
// Each step pairs up all indices disjointly (circle method on np = n rounded
// up to even; an index >= n is a bye), so one short launch handles n/2 pairs
// and a sweep is np - 1 steps. The host loops sweeps until no pair rotates;
// keeping each launch short matters because a long kernel stalls this GPU's
// compute queue.
__device__ inline int roundRobin(int j, int step, int np) {
  return j == 0 ? 0 : 1 + (j - 1 + step) % (np - 1);
}
__device__ inline void stepPair(int i, int step, int np, int *p, int *q) {
  int a = roundRobin(i, step, np), b = roundRobin(np - 1 - i, step, np);
  *p = a < b ? a : b;
  *q = a < b ? b : a;
}
// Real Jacobi rotation (c, s) that diagonalizes [[app, r], [r, aqq]], r >= 0.
__device__ inline void jacobiCS(double app, double aqq, double r, double *c, double *s) {
  double zeta = (aqq - app) / (2 * r);
  double t = (zeta >= 0 ? 1 : -1) / (fabs(zeta) + sqrt(1 + zeta * zeta));
  *c = 1 / sqrt(1 + t * t);
  *s = *c * t;
}
// Column pair update x_p <- c x_p - s e x_q, x_q <- s x_p + c e x_q with
// e = e^{-i phi} the phase that makes the off-diagonal entry real.
template <class T>
__device__ inline void rotatePair(T *xp, T *xq, double c, double s, T e) {
  T a = *xp, b = mul(e, *xq);
  *xp = sub(scale(a, c), scale(b, s));
  *xq = add(scale(a, s), scale(b, c));
}
// Sort columns of G (rows x n) and V (vrows x n) by key, descending or
// ascending. key holds n values; thread 0 selects, all threads swap.
template <class T, class K>
__device__ void sortColumns(int n, K *key, bool descending, T *G, int rows, int ldg, T *V,
                            int vrows, int ldv) {
  __shared__ int pick;
  int tid = threadIdx.x, nt = blockDim.x;
  for (int i = 0; i < n; i++) {
    if (!tid) {
      int b = i;
      for (int j = i + 1; j < n; j++)
        if (descending ? key[j] > key[b] : key[j] < key[b])
          b = j;
      pick = b;
      K t = key[i];
      key[i] = key[b];
      key[b] = t;
    }
    __syncthreads();
    int b = pick;
    if (b != i) {
      if (G)
        for (int k = tid; k < rows; k += nt) {
          T t = G[k + (long long)i * ldg];
          G[k + (long long)i * ldg] = G[k + (long long)b * ldg];
          G[k + (long long)b * ldg] = t;
        }
      if (V)
        for (int k = tid; k < vrows; k += nt) {
          T t = V[k + (long long)i * ldv];
          V[k + (long long)i * ldv] = V[k + (long long)b * ldv];
          V[k + (long long)b * ldv] = t;
        }
    }
    __syncthreads();
  }
}
// Make columns [have, total) of Q (rows x total, ldq) orthonormal and
// orthogonal to the first `have` columns, from standard basis vectors.
template <class T> __device__ void completeBasis(int rows, int have, int total, T *Q, int ldq) {
  __shared__ int next;
  int tid = threadIdx.x, nt = blockDim.x;
  if (!tid)
    next = 0;
  __syncthreads();
  for (int c = have; c < total; c++) {
    T *col = Q + (long long)c * ldq;
    for (;;) {
      int e = next;
      for (int k = tid; k < rows; k += nt)
        col[k] = fromReal<T>(k == e ? 1 : 0);
      __syncthreads();
      for (int pass = 0; pass < 2; pass++)
        for (int j = 0; j < c; j++) {
          T *qj = Q + (long long)j * ldq;
          double pr = 0, pi = 0;
          for (int k = tid; k < rows; k += nt) {
            T t = mul(cj(qj[k]), col[k]);
            pr += realOf(t);
            pi += imagOf(t);
          }
          pr = blockSum(pr);
          pi = blockSum(pi);
          T proj = make<T>(pr, pi);
          for (int k = tid; k < rows; k += nt)
            col[k] = sub(col[k], mul(qj[k], proj));
          __syncthreads();
        }
      double nn = 0;
      for (int k = tid; k < rows; k += nt) {
        double r = modulus(col[k]);
        nn += r * r;
      }
      nn = sqrt(blockSum(nn));
      if (!tid)
        next = e + 1;
      __syncthreads();
      if (nn > 0.5) {
        for (int k = tid; k < rows; k += nt)
          col[k] = scale(col[k], 1 / nn);
        __syncthreads();
        break;
      }
    }
  }
}

// Symmetric (not Hermitian) Bunch-Kaufman LDL^T, LAPACK sytf2. ipiv in LAPACK
// form (1-based; negative entries mark 2 x 2 blocks). work: 2 n elements.
template <class T>
__device__ void sytrf(bool upper, int n, T *A, int lda, int *ipiv, T *work, int *info) {
  __shared__ int sk, skp, sstep, bad;
  int tid = threadIdx.x, nt = blockDim.x;
  const double alpha = (1 + sqrt(17.0)) / 8;
  auto a = [&](int i, int j) -> T & { return A[i + (long long)j * lda]; };
  if (!tid) {
    bad = 0;
    sk = upper ? n - 1 : 0;
  }
  __syncthreads();
  while (upper ? sk >= 0 : sk < n) {
    int k = sk;
    if (!tid) {
      int kstep = 1, kp = k, imax = k;
      double absakk = mag(a(k, k)), colmax = 0;
      if (upper) {
        for (int i = 0; i < k; i++)
          if (mag(a(i, k)) > colmax) {
            colmax = mag(a(i, k));
            imax = i;
          }
      } else {
        for (int i = k + 1; i < n; i++)
          if (mag(a(i, k)) > colmax) {
            colmax = mag(a(i, k));
            imax = i;
          }
      }
      if ((absakk > colmax ? absakk : colmax) == 0) {
        if (!bad)
          bad = k + 1;
        kp = k;
      } else if (absakk >= alpha * colmax) {
        kp = k;
      } else {
        double rowmax = 0;
        if (upper) {
          for (int j = imax + 1; j <= k; j++)
            rowmax = fmax(rowmax, mag(a(imax, j)));
          for (int j = 0; j < imax; j++)
            rowmax = fmax(rowmax, mag(a(j, imax)));
        } else {
          for (int j = k; j < imax; j++)
            rowmax = fmax(rowmax, mag(a(imax, j)));
          for (int j = imax + 1; j < n; j++)
            rowmax = fmax(rowmax, mag(a(j, imax)));
        }
        if (absakk >= alpha * colmax * (colmax / rowmax))
          kp = k;
        else if (mag(a(imax, imax)) >= alpha * rowmax)
          kp = imax;
        else {
          kp = imax;
          kstep = 2;
        }
      }
      // Interchange rows and columns kk and kp of the trailing submatrix.
      int kk = upper ? k - kstep + 1 : k + kstep - 1;
      if (kp != kk) {
        T t;
        if (upper) {
          for (int i = 0; i < kp; i++) {
            t = a(i, kk); a(i, kk) = a(i, kp); a(i, kp) = t;
          }
          for (int j = kp + 1; j < kk; j++) {
            t = a(j, kk); a(j, kk) = a(kp, j); a(kp, j) = t;
          }
          t = a(kk, kk); a(kk, kk) = a(kp, kp); a(kp, kp) = t;
          if (kstep == 2) {
            t = a(k - 1, k); a(k - 1, k) = a(kp, k); a(kp, k) = t;
          }
        } else {
          for (int i = kp + 1; i < n; i++) {
            t = a(i, kk); a(i, kk) = a(i, kp); a(i, kp) = t;
          }
          for (int j = kk + 1; j < kp; j++) {
            t = a(j, kk); a(j, kk) = a(kp, j); a(kp, j) = t;
          }
          t = a(kk, kk); a(kk, kk) = a(kp, kp); a(kp, kp) = t;
          if (kstep == 2) {
            t = a(k + 1, k); a(k + 1, k) = a(kp, k); a(kp, k) = t;
          }
        }
      }
      if (kstep == 1)
        ipiv[k] = kp + 1;
      else {
        ipiv[k] = -(kp + 1);
        ipiv[upper ? k - 1 : k + 1] = -(kp + 1);
      }
      skp = kp;
      sstep = kstep;
    }
    __syncthreads();
    int kstep = sstep;
    if (kstep == 1) {
      // Rank-1 update of the trailing triangle, then scale the column.
      bool has = upper ? k > 0 : k < n - 1;
      if (has && !zero(a(k, k))) {
        T r1 = dv(fromReal<T>(1), a(k, k));
        int lo = upper ? 0 : k + 1, hi = upper ? k : n; // trailing index range
        int len = hi - lo;
        for (long long e = tid; e < (long long)len * len; e += nt) {
          int i = lo + int(e % len), j = lo + int(e / len);
          if (upper ? i <= j : i >= j)
            a(i, j) = sub(a(i, j), mul(mul(r1, a(i, k)), a(j, k)));
        }
        __syncthreads();
        for (int i = lo + tid; i < hi; i += nt)
          a(i, k) = mul(r1, a(i, k));
      }
    } else {
      bool has = upper ? k > 1 : k < n - 2;
      if (has) {
        int k1 = upper ? k - 1 : k + 1; // partner column
        T d21 = a(upper ? k - 1 : k + 1, upper ? k : k);
        T d11 = dv(a(k1, k1), d21), d22 = dv(a(k, k), d21);
        T t = dv(fromReal<T>(1), sub(mul(d11, d22), fromReal<T>(1)));
        T dd = dv(t, d21);
        int lo = upper ? 0 : k + 2, hi = upper ? k - 1 : n;
        // Multipliers for every trailing row first, then the update.
        for (int j = lo + tid; j < hi; j += nt) {
          T wk = mul(dd, sub(mul(d11, a(j, k)), a(j, k1)));
          T wk1 = mul(dd, sub(mul(d22, a(j, k1)), a(j, k)));
          work[j] = wk;
          work[n + j] = wk1;
        }
        __syncthreads();
        int len = hi - lo;
        for (long long e = tid; e < (long long)len * len; e += nt) {
          int i = lo + int(e % len), j = lo + int(e / len);
          if (upper ? i <= j : i >= j)
            a(i, j) = sub(a(i, j), add(mul(a(i, k), work[j]), mul(a(i, k1), work[n + j])));
        }
        __syncthreads();
        for (int j = lo + tid; j < hi; j += nt) {
          a(j, k) = work[j];
          a(j, k1) = work[n + j];
        }
      }
    }
    __syncthreads();
    if (!tid)
      sk = upper ? k - kstep : k + kstep;
    __syncthreads();
  }
  if (!tid && info)
    *info = bad;
}
// Solve A X = B with the sytrf factors (LAPACK sytrs). One thread per column.
template <class T, class I>
__device__ void sytrs(bool upper, int n, int nrhs, const T *A, int lda, const I *ipiv, T *B,
                      int ldb) {
  auto a = [&](int i, int j) { return A[i + (long long)j * lda]; };
  for (int c = threadIdx.x; c < nrhs; c += blockDim.x) {
    T *b = B + (long long)c * ldb;
    auto swap = [&](int i, int j) {
      T t = b[i]; b[i] = b[j]; b[j] = t;
    };
    if (!upper) {
      int k = 0;
      while (k < n) {
        if (ipiv[k] > 0) {
          int kp = int(ipiv[k]) - 1;
          if (kp != k) swap(k, kp);
          for (int i = k + 1; i < n; i++) b[i] = sub(b[i], mul(a(i, k), b[k]));
          b[k] = dv(b[k], a(k, k));
          k += 1;
        } else {
          int kp = int(-ipiv[k]) - 1;
          if (kp != k + 1) swap(k + 1, kp);
          for (int i = k + 2; i < n; i++)
            b[i] = sub(b[i], add(mul(a(i, k), b[k]), mul(a(i, k + 1), b[k + 1])));
          T akm1k = a(k + 1, k), akm1 = dv(a(k, k), akm1k), ak = dv(a(k + 1, k + 1), akm1k);
          T denom = sub(mul(akm1, ak), fromReal<T>(1));
          T bkm1 = dv(b[k], akm1k), bk = dv(b[k + 1], akm1k);
          b[k] = dv(sub(mul(ak, bkm1), bk), denom);
          b[k + 1] = dv(sub(mul(akm1, bk), bkm1), denom);
          k += 2;
        }
      }
      k = n - 1;
      while (k >= 0) {
        if (ipiv[k] > 0) {
          for (int i = k + 1; i < n; i++) b[k] = sub(b[k], mul(a(i, k), b[i]));
          int kp = int(ipiv[k]) - 1;
          if (kp != k) swap(k, kp);
          k -= 1;
        } else {
          for (int i = k + 1; i < n; i++) {
            b[k] = sub(b[k], mul(a(i, k), b[i]));
            b[k - 1] = sub(b[k - 1], mul(a(i, k - 1), b[i]));
          }
          int kp = int(-ipiv[k]) - 1;
          if (kp != k) swap(k, kp);
          k -= 2;
        }
      }
    } else {
      int k = n - 1;
      while (k >= 0) {
        if (ipiv[k] > 0) {
          int kp = int(ipiv[k]) - 1;
          if (kp != k) swap(k, kp);
          for (int i = 0; i < k; i++) b[i] = sub(b[i], mul(a(i, k), b[k]));
          b[k] = dv(b[k], a(k, k));
          k -= 1;
        } else {
          int kp = int(-ipiv[k]) - 1;
          if (kp != k - 1) swap(k - 1, kp);
          for (int i = 0; i < k - 1; i++)
            b[i] = sub(b[i], add(mul(a(i, k), b[k]), mul(a(i, k - 1), b[k - 1])));
          T akm1k = a(k - 1, k), akm1 = dv(a(k - 1, k - 1), akm1k), ak = dv(a(k, k), akm1k);
          T denom = sub(mul(akm1, ak), fromReal<T>(1));
          T bkm1 = dv(b[k - 1], akm1k), bk = dv(b[k], akm1k);
          b[k - 1] = dv(sub(mul(ak, bkm1), bk), denom);
          b[k] = dv(sub(mul(akm1, bk), bkm1), denom);
          k -= 2;
        }
      }
      k = 0;
      while (k < n) {
        if (ipiv[k] > 0) {
          for (int i = 0; i < k; i++) b[k] = sub(b[k], mul(a(i, k), b[i]));
          int kp = int(ipiv[k]) - 1;
          if (kp != k) swap(k, kp);
          k += 1;
        } else {
          for (int i = 0; i < k; i++) {
            b[k] = sub(b[k], mul(a(i, k), b[i]));
            b[k + 1] = sub(b[k + 1], mul(a(i, k + 1), b[i]));
          }
          int kp = int(-ipiv[k]) - 1;
          if (kp != k) swap(k, kp);
          k += 2;
        }
      }
    }
  }
}

// ---- Multi-launch LU and triangular solves ---------------------------------
// One long kernel stalls this GPU's compute queue, so the O(n^3) work of
// getrf, getrs and trsm runs as many short, wide launches. Matrices come
// either from a pointer array (batched cuBLAS) or base + stride.
template <class T> struct Mats {
  T *base;
  long long stride;
  T *const *array;
  __device__ T *at(long long b) const { return array ? array[b] : base + b * stride; }
};
constexpr int panel = 32;
inline unsigned tiles(long long n) {
  long long b = (n + 255) / 256;
  return unsigned(b < 1 ? 1 : b > 65535 ? 65535 : b);
}

// getrf step k: pivot search, row swap, scaling (one block per matrix).
template <class T>
__global__ void luPivot(int m, int n, int k, Mats<T> A, int lda, int *ipiv, long long ipivStride,
                        int *info) {
  __shared__ double best[256];
  __shared__ int where[256];
  long long b = blockIdx.x;
  T *a = A.at(b);
  int tid = threadIdx.x, nt = blockDim.x;
  int p = k;
  if (ipiv) {
    double bv = -1;
    int w = k;
    for (int i = k + tid; i < m; i += nt) {
      double v = mag(a[i + (long long)k * lda]);
      if (v > bv) {
        bv = v;
        w = i;
      }
    }
    best[tid] = bv;
    where[tid] = w;
    __syncthreads();
    for (int s = nt / 2; s; s >>= 1) {
      if (tid < s && (best[tid + s] > best[tid] ||
                      (best[tid + s] == best[tid] && where[tid + s] < where[tid]))) {
        best[tid] = best[tid + s];
        where[tid] = where[tid + s];
      }
      __syncthreads();
    }
    p = where[0];
    if (!tid)
      ipiv[b * ipivStride + k] = p + 1;
    if (p != k)
      for (int j = tid; j < n; j += nt) {
        T t = a[k + (long long)j * lda];
        a[k + (long long)j * lda] = a[p + (long long)j * lda];
        a[p + (long long)j * lda] = t;
      }
    __syncthreads();
  }
  T piv = a[k + (long long)k * lda];
  if (zero(piv)) {
    if (!tid && info && !info[b])
      info[b] = k + 1;
    return;
  }
  for (int i = k + 1 + tid; i < m; i += nt)
    a[i + (long long)k * lda] = dv(a[i + (long long)k * lda], piv);
}
// getrf step k: rank-1 update of the trailing matrix (wide grid).
template <class T> __global__ void luUpdate(int m, int n, int k, Mats<T> A, int lda) {
  long long b = blockIdx.y;
  T *a = A.at(b);
  int rows = m - k - 1, cols = n - k - 1;
  for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < (long long)rows * cols;
       e += (long long)blockDim.x * gridDim.x) {
    int i = k + 1 + int(e % rows), j = k + 1 + int(e / rows);
    a[i + (long long)j * lda] =
        sub(a[i + (long long)j * lda], mul(a[i + (long long)k * lda], a[k + (long long)j * lda]));
  }
}
template <class T>
cudaError_t getrfRun(cudaStream_t s, int m, int n, Mats<T> A, int lda, int *ipiv,
                     long long ipivStride, int *info, int batch) {
  if (info && cudaMemsetAsync(info, 0, sizeof(int) * batch, s) != cudaSuccess)
    return cudaErrorLaunchFailure;
  int kmax = m < n ? m : n;
  for (int k = 0; k < kmax; k++) {
    luPivot<T><<<batch, 256, 0, s>>>(m, n, k, A, lda, ipiv, ipivStride, info);
    long long work = (long long)(m - k - 1) * (n - k - 1);
    if (work > 0)
      luUpdate<T><<<dim3(tiles(work), batch), 256, 0, s>>>(m, n, k, A, lda);
  }
  return cudaGetLastError();
}

// Triangular solve op(A) X = alpha B (left) or X op(A) = alpha B (right).
// The solve runs over an index of length `order` in panels of 32: solve the
// panel's diagonal block, then update every later index in parallel.
struct TriGeom {
  int side, uplo, op, diag, m, n, lda, ldb;
  __host__ __device__ bool left() const { return side == 0; }
  __host__ __device__ int order() const { return left() ? m : n; }
  __host__ __device__ int count() const { return left() ? n : m; }
  __host__ __device__ bool forward() const {
    bool lower = (uplo == 0) != (op != 0);
    return left() ? lower : !lower;
  }
};
template <class T>
__device__ inline T &triAt(const TriGeom &g, T *B, int i, int c) {
  return g.left() ? B[i + (long long)c * g.ldb] : B[c + (long long)i * g.ldb];
}
template <class T>
__device__ inline T triM(const TriGeom &g, const T *A, int i, int k) {
  return g.left() ? opAt(A, g.lda, g.op, i, k) : opAt(A, g.lda, g.op, k, i);
}
template <class T>
__global__ void triScale(TriGeom g, T alpha, Mats<T> B) {
  long long b = blockIdx.y;
  T *x = B.at(b);
  long long total = (long long)g.m * g.n;
  for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < total;
       e += (long long)blockDim.x * gridDim.x) {
    T &v = x[e % g.m + (e / g.m) * g.ldb];
    v = mul(alpha, v);
  }
}
// Positions lo..hi-1 of the solve order (already ordered by direction).
template <class T>
__global__ void triDiag(TriGeom g, Mats<T> A, Mats<T> B, int lo, int hi) {
  long long b = blockIdx.y;
  const T *a = A.at(b);
  T *x = B.at(b);
  bool fwd = g.forward();
  int order = g.order();
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < g.count(); c += blockDim.x * gridDim.x)
    for (int s = lo; s < hi; s++) {
      int i = fwd ? s : order - 1 - s;
      T v = triAt(g, x, i, c);
      for (int t = lo; t < s; t++) {
        int k = fwd ? t : order - 1 - t;
        v = sub(v, mul(triM(g, a, i, k), triAt(g, x, k, c)));
      }
      triAt(g, x, i, c) = g.diag == 1 ? v : dv(v, triM(g, a, i, i));
    }
}
template <class T>
__global__ void triUpdate(TriGeom g, Mats<T> A, Mats<T> B, int lo, int hi) {
  long long b = blockIdx.y;
  const T *a = A.at(b);
  T *x = B.at(b);
  bool fwd = g.forward();
  int order = g.order(), rest = order - hi;
  long long total = (long long)rest * g.count();
  for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < total;
       e += (long long)blockDim.x * gridDim.x) {
    int s = hi + int(e % rest), c = int(e / rest);
    int i = fwd ? s : order - 1 - s;
    T v = triAt(g, x, i, c);
    for (int t = lo; t < hi; t++) {
      int k = fwd ? t : order - 1 - t;
      v = sub(v, mul(triM(g, a, i, k), triAt(g, x, k, c)));
    }
    triAt(g, x, i, c) = v;
  }
}
template <class T>
cudaError_t trsmRun(cudaStream_t s, TriGeom g, T alpha, bool scaleB, Mats<T> A, Mats<T> B,
                    int batch) {
  if (!g.m || !g.n || !batch)
    return cudaSuccess;
  if (scaleB)
    triScale<T><<<dim3(tiles((long long)g.m * g.n), batch), 256, 0, s>>>(g, alpha, B);
  int order = g.order();
  for (int lo = 0; lo < order; lo += panel) {
    int hi = lo + panel < order ? lo + panel : order;
    triDiag<T><<<dim3(tiles(g.count()), batch), 256, 0, s>>>(g, A, B, lo, hi);
    long long rest = (long long)(order - hi) * g.count();
    if (rest > 0)
      triUpdate<T><<<dim3(tiles(rest), batch), 256, 0, s>>>(g, A, B, lo, hi);
  }
  return cudaGetLastError();
}
// Row interchanges of getrs: forward (k ascending) or reverse.
template <class T>
__global__ void rowSwaps(int n, int nrhs, Mats<T> B, int ldb, const int *ipiv, long long ipivStride,
                         bool reverse) {
  long long b = blockIdx.y;
  T *x = B.at(b);
  const int *piv = ipiv + b * ipivStride;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < nrhs; c += blockDim.x * gridDim.x)
    for (int s = 0; s < n; s++) {
      int k = reverse ? n - 1 - s : s, p = piv[k] - 1;
      if (p != k) {
        T t = x[k + (long long)c * ldb];
        x[k + (long long)c * ldb] = x[p + (long long)c * ldb];
        x[p + (long long)c * ldb] = t;
      }
    }
}
// Solve op(A) X = B with getrf factors (P A = L U).
template <class T>
cudaError_t getrsRun(cudaStream_t s, int op, int n, int nrhs, Mats<T> A, int lda, const int *ipiv,
                     long long ipivStride, Mats<T> B, int ldb, int batch) {
  if (!n || !nrhs || !batch)
    return cudaSuccess;
  TriGeom lower{0, 0, op, 1, n, nrhs, lda, ldb}, upper{0, 1, op, 0, n, nrhs, lda, ldb};
  T one = fromReal<T>(1);
  if (op == 0) {
    if (ipiv)
      rowSwaps<T><<<dim3(tiles(nrhs), batch), 256, 0, s>>>(n, nrhs, B, ldb, ipiv, ipivStride, false);
    trsmRun<T>(s, lower, one, false, A, B, batch);
    return trsmRun<T>(s, upper, one, false, A, B, batch);
  }
  trsmRun<T>(s, upper, one, false, A, B, batch);
  trsmRun<T>(s, lower, one, false, A, B, batch);
  if (ipiv)
    rowSwaps<T><<<dim3(tiles(nrhs), batch), 256, 0, s>>>(n, nrhs, B, ldb, ipiv, ipivStride, true);
  return cudaGetLastError();
}

// ---- Multi-launch QR (geqrf, orgqr, ormqr) and Cholesky (potrf, potrs) ----
// geqrf step k: build reflector k in column k (one block per matrix).
template <class T> __global__ void qrReflect(int m, int k, Mats<T> A, int lda, Mats<T> Tau) {
  __shared__ double sh[3];
  long long b = blockIdx.x;
  T *x = A.at(b) + k + (long long)k * lda, *tau = Tau.at(b);
  int tid = threadIdx.x, nt = blockDim.x;
  int e;
  double xnorm = colNormScaled(x, m - k, e);
  if (!tid)
    reflectorHead(x, xnorm, e, tau + k, sh);
  __syncthreads();
  if (sh[0] == 0)
    return;
  T denom = x[0];
  for (int i = 1 + tid; i < m - k; i += nt)
    x[i] = dvScaled(scale2(x[i], e), denom);
  __syncthreads();
  if (!tid)
    x[0] = fromReal<T>(sh[1]);
}
// Apply H = I - t v v^H (t = tau, or conj(tau)) to columns of C, one block per
// column. v = [1, A(r0+1:len, col)]; rows r0..len-1 of each column change.
template <class T>
__global__ void qrApplyCols(int len, int r0, Mats<T> V, int ldv, int vcol, Mats<T> Tau, int tidx,
                            bool conjTau, Mats<T> C, int ldc, int c0) {
  long long b = blockIdx.y;
  const T *v = V.at(b) + (long long)vcol * ldv;
  T t = Tau.at(b)[tidx];
  if (conjTau)
    t = cj(t);
  if (zero(t))
    return;
  T *c = C.at(b) + (long long)(c0 + blockIdx.x) * ldc;
  double wr = 0, wi = 0;
  for (int i = r0 + 1 + threadIdx.x; i < len; i += blockDim.x) {
    T q = mul(cj(v[i]), c[i]);
    wr += realOf(q);
    wi += imagOf(q);
  }
  wr = blockSum(wr);
  wi = blockSum(wi);
  T w = mul(t, add(c[r0], make<T>(wr, wi)));
  if (!threadIdx.x)
    c[r0] = sub(c[r0], w);
  for (int i = r0 + 1 + threadIdx.x; i < len; i += blockDim.x)
    c[i] = sub(c[i], mul(v[i], w));
}
// Right application to rows of C: C <- C - t (C v) v^H, one block per row.
template <class T>
__global__ void qrApplyRows(int len, int r0, Mats<T> V, int ldv, int vcol, Mats<T> Tau, int tidx,
                            bool conjTau, Mats<T> C, int ldc) {
  long long b = blockIdx.y;
  const T *v = V.at(b) + (long long)vcol * ldv;
  T t = Tau.at(b)[tidx];
  if (conjTau)
    t = cj(t);
  if (zero(t))
    return;
  T *c = C.at(b) + blockIdx.x; // row blockIdx.x, elements at stride ldc
  double wr = 0, wi = 0;
  for (int i = r0 + 1 + threadIdx.x; i < len; i += blockDim.x) {
    T q = mul(c[(long long)i * ldc], v[i]);
    wr += realOf(q);
    wi += imagOf(q);
  }
  wr = blockSum(wr);
  wi = blockSum(wi);
  T w = mul(t, add(c[(long long)r0 * ldc], make<T>(wr, wi)));
  if (!threadIdx.x)
    c[(long long)r0 * ldc] = sub(c[(long long)r0 * ldc], w);
  for (int i = r0 + 1 + threadIdx.x; i < len; i += blockDim.x)
    c[(long long)i * ldc] = sub(c[(long long)i * ldc], mul(w, cj(v[i])));
}
template <class T>
cudaError_t geqrfRun(cudaStream_t s, int m, int n, Mats<T> A, int lda, Mats<T> Tau, int batch) {
  int kmax = m < n ? m : n;
  for (int k = 0; k < kmax; k++) {
    qrReflect<T><<<batch, 256, 0, s>>>(m, k, A, lda, Tau);
    if (k + 1 < n) // H(k)^H on the trailing columns
      qrApplyCols<T><<<dim3(n - k - 1, batch), 256, 0, s>>>(m, k, A, lda, k, Tau, k, true, A, lda,
                                                            k + 1);
  }
  return cudaGetLastError();
}
template <class T> __global__ void orgqrInit(int m, int n, int k, Mats<T> A, int lda) {
  long long b = blockIdx.y;
  T *a = A.at(b);
  long long total = (long long)m * (n - k);
  for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < total;
       e += (long long)blockDim.x * gridDim.x) {
    int i = int(e % m), j = k + int(e / m);
    a[i + (long long)j * lda] = fromReal<T>(i == j ? 1 : 0);
  }
}
template <class T> __global__ void orgqrColumn(int m, int i, Mats<T> A, int lda, Mats<T> Tau) {
  long long b = blockIdx.x;
  T *v = A.at(b) + (long long)i * lda;
  T tau = Tau.at(b)[i], mt = sub(fromReal<T>(0), tau);
  for (int r = i + 1 + threadIdx.x; r < m; r += blockDim.x)
    v[r] = mul(mt, v[r]);
  for (int r = threadIdx.x; r < i; r += blockDim.x)
    v[r] = fromReal<T>(0);
  if (!threadIdx.x)
    v[i] = sub(fromReal<T>(1), tau);
}
// First n columns of Q = H(0) ... H(k-1), in place (LAPACK org2r / ung2r).
template <class T>
cudaError_t orgqrRun(cudaStream_t s, int m, int n, int k, Mats<T> A, int lda, Mats<T> Tau, int batch) {
  if (n > k)
    orgqrInit<T><<<dim3(tiles((long long)m * (n - k)), batch), 256, 0, s>>>(m, n, k, A, lda);
  for (int i = k - 1; i >= 0; i--) {
    if (i < n - 1) // H(i) on columns i+1..n-1 (v(i) = 1 is implicit)
      qrApplyCols<T><<<dim3(n - i - 1, batch), 256, 0, s>>>(m, i, A, lda, i, Tau, i, false, A, lda,
                                                            i + 1);
    orgqrColumn<T><<<batch, 256, 0, s>>>(m, i, A, lda, Tau);
  }
  return cudaGetLastError();
}
// C <- op(Q) C (left) or C op(Q) (right), Q = H(0) ... H(k-1) (LAPACK orm2r).
template <class T>
cudaError_t ormqrRun(cudaStream_t s, bool left, int op, int m, int n, int k, Mats<T> A, int lda,
                     Mats<T> Tau, Mats<T> C, int ldc, int batch) {
  bool forward = left == (op != 0);
  for (int t = 0; t < k; t++) {
    int i = forward ? t : k - 1 - t;
    if (left && n)
      qrApplyCols<T><<<dim3(n, batch), 256, 0, s>>>(m, i, A, lda, i, Tau, i, op != 0, C, ldc, 0);
    else if (!left && m)
      qrApplyRows<T><<<dim3(m, batch), 256, 0, s>>>(n, i, A, lda, i, Tau, i, op != 0, C, ldc);
  }
  return cudaGetLastError();
}

// Right-looking Cholesky. Step j: diagonal and column (one block), then the
// trailing lower triangle (wide). info stops later steps for that matrix.
template <class T>
__global__ void cholColumn(bool upper, int n, int j, Mats<T> A, int lda, int *info) {
  __shared__ double root;
  long long b = blockIdx.x;
  if (info[b])
    return;
  Tri<T> L{A.at(b), lda, upper};
  if (!threadIdx.x) {
    double d = realOf(L.get(j, j));
    root = d > 0 ? sqrt(d) : -1;
    if (!(d > 0))
      info[b] = j + 1;
    else
      L.set(j, j, fromReal<T>(root));
  }
  __syncthreads();
  if (root < 0)
    return;
  for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x)
    L.set(i, j, scale(L.get(i, j), 1 / root));
}
template <class T>
__global__ void cholUpdate(bool upper, int n, int j, Mats<T> A, int lda, const int *info) {
  long long b = blockIdx.y;
  if (info[b])
    return;
  Tri<T> L{A.at(b), lda, upper};
  int r = n - j - 1;
  long long total = (long long)r * r;
  for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < total;
       e += (long long)blockDim.x * gridDim.x) {
    int i = j + 1 + int(e % r), k = j + 1 + int(e / r);
    if (i < k)
      continue;
    L.set(i, k, sub(L.get(i, k), mul(L.get(i, j), cj(L.get(k, j)))));
  }
}
template <class T>
cudaError_t potrfRun(cudaStream_t s, bool upper, int n, Mats<T> A, int lda, int *info, int batch) {
  if (cudaMemsetAsync(info, 0, sizeof(int) * batch, s) != cudaSuccess)
    return cudaErrorLaunchFailure;
  for (int j = 0; j < n; j++) {
    cholColumn<T><<<batch, 256, 0, s>>>(upper, n, j, A, lda, info);
    long long r = (long long)(n - j - 1) * (n - j - 1);
    if (r > 0)
      cholUpdate<T><<<dim3(tiles(r), batch), 256, 0, s>>>(upper, n, j, A, lda, info);
  }
  return cudaGetLastError();
}
// A X = B with A = L L^H (lower) or U^H U (upper): two blocked triangular solves.
template <class T>
cudaError_t potrsRun(cudaStream_t s, bool upper, int n, int nrhs, Mats<T> A, int lda, Mats<T> B,
                     int ldb, int batch) {
  T one = fromReal<T>(1);
  TriGeom first{0, upper ? 1 : 0, upper ? 2 : 0, 0, n, nrhs, lda, ldb};
  TriGeom second{0, upper ? 1 : 0, upper ? 0 : 2, 0, n, nrhs, lda, ldb};
  trsmRun<T>(s, first, one, false, A, B, batch);
  return trsmRun<T>(s, second, one, false, A, B, batch);
}
} // namespace la
