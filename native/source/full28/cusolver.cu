// cuSOLVER Dn for the macOS TinyGPU build: the dense routines PyTorch 2.8
// calls (aten/src/ATen/native/cuda/linalg/CUDASolver.cpp, BatchLinearAlgebraLib).
// P2.7 27-E in S, D, C and Z: handles; LU (getrf/getrs); Cholesky (potrf/potrs,
// batched and 64-bit forms); QR (geqrf, orgqr/ungqr, ormqr/unmqr, Xgeqrf);
// Hermitian eigensolvers (syevd/heevd, syevj/heevj and batched, Xsyevd,
// XsyevBatched); SVD (gesvd, gesvdj, gesvdjBatched, gesvdaStridedBatched);
// symmetric LDL^T (sytrf, Xsytrs). Reference kernels, one block per matrix.
// The rest of the header stays stubbed (gen_stubs.py).
#include <cusolverDn.h>
#include <cstdint>
#include <new>
#include "solve_kernels.cuh"

struct cusolverDnContext {
  cudaStream_t stream{};
};
struct cusolverDnParams {
  int unused = 0;
};
struct syevjInfo {
  double tol = 0; // 0: machine-precision default
  int sweeps = 100;
};
struct gesvdjInfo {
  double tol = 0;
  int sweeps = 100, sort = 1;
};

namespace {
using S = cusolverStatus_t;
constexpr S ok = CUSOLVER_STATUS_SUCCESS, invalid = CUSOLVER_STATUS_INVALID_VALUE,
            failed = CUSOLVER_STATUS_EXECUTION_FAILED, unsupported = CUSOLVER_STATUS_NOT_SUPPORTED;
constexpr int threads = 256; // getrf's pivot reduction needs a power of two
S launched() { return cudaGetLastError() == cudaSuccess ? ok : failed; }

bool fill(cublasFillMode_t u) { return u == CUBLAS_FILL_MODE_LOWER || u == CUBLAS_FILL_MODE_UPPER; }
int opCode(cublasOperation_t t) { return t == CUBLAS_OP_N ? 0 : t == CUBLAS_OP_T ? 1 : t == CUBLAS_OP_C ? 2 : -1; }

template <class T>
S getrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, int *ipiv, int *info) {
  if (!h || m < 0 || n < 0 || lda < (m > 1 ? m : 1) || (m && n && !A))
    return invalid;
  if (m && n)
    la::getrfRun<T>(h->stream, m, n, la::Mats<T>{A, 0, nullptr}, lda, ipiv, 0, info, 1);
  else if (info)
    cudaMemsetAsync(info, 0, sizeof(int), h->stream);
  return launched();
}
template <class T>
S getrs(cusolverDnHandle_t h, cublasOperation_t t, int n, int nrhs, const T *A, int lda,
        const int *ipiv, T *B, int ldb, int *info) {
  int op = opCode(t);
  if (!h || op < 0 || n < 0 || nrhs < 0 || lda < (n > 1 ? n : 1) || ldb < (n > 1 ? n : 1))
    return invalid;
  la::getrsRun<T>(h->stream, op, n, nrhs, la::Mats<T>{const_cast<T *>(A), 0, nullptr}, lda, ipiv, 0,
                  la::Mats<T>{B, 0, nullptr}, ldb, 1);
  if (info)
    cudaMemsetAsync(info, 0, sizeof(int), h->stream);
  return launched();
}
template <class T>
S potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, T *A, int lda, int *info) {
  if (!h || !fill(u) || n < 0 || lda < (n > 1 ? n : 1))
    return invalid;
  if (!info)
    return invalid;
  la::potrfRun<T>(h->stream, u == CUBLAS_FILL_MODE_UPPER, n, la::Mats<T>{A, 0, nullptr}, lda, info, 1);
  return launched();
}
template <class T>
S potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs, const T *A, int lda, T *B,
        int ldb, int *info) {
  if (!h || !fill(u) || n < 0 || nrhs < 0 || lda < (n > 1 ? n : 1) || ldb < (n > 1 ? n : 1))
    return invalid;
  la::potrsRun<T>(h->stream, u == CUBLAS_FILL_MODE_UPPER, n, nrhs,
                  la::Mats<T>{const_cast<T *>(A), 0, nullptr}, lda, la::Mats<T>{B, 0, nullptr}, ldb, 1);
  if (info)
    cudaMemsetAsync(info, 0, sizeof(int), h->stream);
  return launched();
}
template <class T>
S potrfBatched(cusolverDnHandle_t h, cublasFillMode_t u, int n, T **A, int lda, int *info,
               int batch) {
  if (!h || !fill(u) || n < 0 || lda < (n > 1 ? n : 1) || batch < 0)
    return invalid;
  if (batch && !info)
    return invalid;
  if (batch)
    la::potrfRun<T>(h->stream, u == CUBLAS_FILL_MODE_UPPER, n, la::Mats<T>{nullptr, 0, A}, lda, info,
                    batch);
  return launched();
}
template <class T>
S potrsBatched(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs, T **A, int lda, T **B,
               int ldb, int *info, int batch) {
  if (!h || !fill(u) || n < 0 || nrhs < 0 || lda < (n > 1 ? n : 1) ||
      ldb < (n > 1 ? n : 1) || batch < 0)
    return invalid;
  if (batch)
    la::potrsRun<T>(h->stream, u == CUBLAS_FILL_MODE_UPPER, n, nrhs, la::Mats<T>{nullptr, 0, A}, lda,
                    la::Mats<T>{nullptr, 0, B}, ldb, batch);
  if (info)
    cudaMemsetAsync(info, 0, sizeof(int), h->stream);
  return launched();
}
bool narrow(int64_t v) { return v >= 0 && v <= INT32_MAX; }
template <class T> double eps() { return sizeof(typename la::RealOf<T>::type) == 4 ? 1.2e-7 : 2.3e-16; }
template <class T> double tolOf(double requested, int n) {
  return requested > 0 ? requested : eps<T>() * (n > 4 ? n : 4);
}
int ld1(int n) { return n > 1 ? n : 1; }

// ---- QR ----
template <class T> S geqrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, T *tau, int *info) {
  if (!h || m < 0 || n < 0 || lda < ld1(m))
    return invalid;
  if (m && n)
    la::geqrfRun<T>(h->stream, m, n, la::Mats<T>{A, 0, nullptr}, lda, la::Mats<T>{tau, 0, nullptr}, 1);
  if (info)
    cudaMemsetAsync(info, 0, sizeof(int), h->stream);
  return launched();
}
template <class T>
S orgqr(cusolverDnHandle_t h, int m, int n, int k, T *A, int lda, const T *tau, int *info) {
  if (!h || m < 0 || n < 0 || n > m || k < 0 || k > n || lda < ld1(m))
    return invalid;
  if (m && n)
    la::orgqrRun<T>(h->stream, m, n, k, la::Mats<T>{A, 0, nullptr}, lda,
                    la::Mats<T>{const_cast<T *>(tau), 0, nullptr}, 1);
  if (info)
    cudaMemsetAsync(info, 0, sizeof(int), h->stream);
  return launched();
}
template <class T>
S ormqr(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t t, int m, int n, int k,
        const T *A, int lda, const T *tau, T *C, int ldc, int *info) {
  bool left = side == CUBLAS_SIDE_LEFT;
  int op = opCode(t), nq = left ? m : n;
  if (!h || (side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) || op < 0 || m < 0 ||
      n < 0 || k < 0 || k > nq || lda < ld1(nq) || ldc < ld1(m))
    return invalid;
  if (m && n)
    la::ormqrRun<T>(h->stream, left, op, m, n, k, la::Mats<T>{const_cast<T *>(A), 0, nullptr}, lda,
                    la::Mats<T>{const_cast<T *>(tau), 0, nullptr}, la::Mats<T>{C, 0, nullptr}, ldc, 1);
  if (info)
    cudaMemsetAsync(info, 0, sizeof(int), h->stream);
  return launched();
}

// ---- Hermitian eigensolver and SVD: host-driven parallel Jacobi ----
// Workspace: element 0 is a device flag ("some pair rotated this sweep"), then
// one region per matrix. Every launch is short; the host checks the flag after
// each sweep (this synchronizes the stream, so these calls are not capturable).
__host__ __device__ inline int evenUp(int n) { return n + (n & 1); }
long long heevPer(int n) { return 2LL * n * n + 3LL * (evenUp(n) / 2) + 1; }
long long heevWork(int n) { return heevPer(n) + 1; }
template <class T> __host__ __device__ long long svdPer(int m, int n) {
  long long M = m > n ? m : n, N = m < n ? m : n;
  return M * N + N * N + N + 1; // G, W, singular values, then ||A||_F^2
}
template <class T> long long svdWork(int m, int n) { return svdPer<T>(m, n) + 1; }
bool sweepRotated(cudaStream_t s, void *work) {
  int flag = 0;
  cudaMemcpyAsync(&flag, work, sizeof(int), cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);
  return flag != 0;
}

template <class T>
__global__ void heevPrep(bool upper, int n, const T *A, int lda, long long sA, T *work, long long per) {
  long long b = blockIdx.x;
  const T *a = A + b * sA;
  T *M = work + 1 + b * per, *V = M + (long long)n * n;
  double fro = 0;
  for (long long e = threadIdx.x; e < (long long)n * n; e += blockDim.x) {
    int i = int(e % n), j = int(e / n);
    bool stored = upper ? i <= j : i >= j;
    T v = stored ? a[i + (long long)j * lda] : la::cj(a[j + (long long)i * lda]);
    if (i == j)
      v = la::fromReal<T>(la::realOf(v));
    M[e] = v;
    V[e] = la::fromReal<T>(i == j ? 1 : 0);
    double r = la::modulus(v);
    fro += r * r;
  }
  fro = la::blockSum(fro);
  if (!threadIdx.x)
    V[(long long)n * n + 3LL * (evenUp(n) / 2)] = la::fromReal<T>(sqrt(fro));
}
template <class T>
__global__ void heevParams(int n, int step, T *work, long long per, double tol) {
  int i = blockIdx.x, np = evenUp(n), p, q;
  long long b = blockIdx.y;
  T *M = work + 1 + b * per, *prm = M + 2LL * n * n + 3LL * i;
  double fro = la::realOf(M[2LL * n * n + 3LL * (np / 2)]);
  la::stepPair(i, step, np, &p, &q);
  double c = 1, sn = 0;
  T e = la::fromReal<T>(1);
  if (q < n) {
    T apq = M[p + (long long)q * n];
    double r = la::modulus(apq);
    double app = la::realOf(M[p + (long long)p * n]), aqq = la::realOf(M[q + (long long)q * n]);
    // Relative threshold (classical Jacobi): accurate for every eigenvalue
    // scale. The absolute floor only stops rotations of round-off noise.
    if (r > tol * sqrt(fabs(app) * fabs(aqq)) && r > 1e-6 * tol * tol * fro) {
      la::jacobiCS(app, aqq, r, &c, &sn);
      e = la::cj(la::unitPhase(apq));
      *reinterpret_cast<int *>(work) = 1;
    }
  }
  prm[0] = la::fromReal<T>(c);
  prm[1] = la::fromReal<T>(sn);
  prm[2] = e;
}
template <class T>
__global__ void heevCols(bool vectors, int n, int step, T *work, long long per) {
  int i = blockIdx.x, np = evenUp(n), p, q;
  long long b = blockIdx.y;
  T *M = work + 1 + b * per, *V = M + (long long)n * n, *prm = M + 2LL * n * n + 3LL * i;
  double c = la::realOf(prm[0]), sn = la::realOf(prm[1]);
  la::stepPair(i, step, np, &p, &q);
  if (q >= n || sn == 0)
    return;
  for (int k = threadIdx.x; k < n; k += blockDim.x) {
    la::rotatePair(&M[k + (long long)p * n], &M[k + (long long)q * n], c, sn, prm[2]);
    if (vectors)
      la::rotatePair(&V[k + (long long)p * n], &V[k + (long long)q * n], c, sn, prm[2]);
  }
}
template <class T> __global__ void heevRows(int n, int step, T *work, long long per) {
  int i = blockIdx.x, np = evenUp(n), p, q;
  long long b = blockIdx.y;
  T *M = work + 1 + b * per, *prm = M + 2LL * n * n + 3LL * i;
  double c = la::realOf(prm[0]), sn = la::realOf(prm[1]);
  la::stepPair(i, step, np, &p, &q);
  if (q >= n || sn == 0)
    return;
  T e = la::cj(prm[2]);
  for (int k = threadIdx.x; k < n; k += blockDim.x)
    la::rotatePair(&M[p + (long long)k * n], &M[q + (long long)k * n], c, sn, e);
  __syncthreads();
  if (!threadIdx.x) {
    M[p + (long long)q * n] = M[q + (long long)p * n] = la::fromReal<T>(0);
    M[p + (long long)p * n] = la::fromReal<T>(la::realOf(M[p + (long long)p * n]));
    M[q + (long long)q * n] = la::fromReal<T>(la::realOf(M[q + (long long)q * n]));
  }
}
template <class T>
__global__ void heevFinish(bool vectors, int n, T *A, int lda, long long sA,
                           typename la::RealOf<T>::type *W, T *work, long long per, int *info,
                           bool converged) {
  using R = typename la::RealOf<T>::type;
  long long b = blockIdx.x;
  T *M = work + 1 + b * per, *V = M + (long long)n * n;
  R *key = reinterpret_cast<R *>(M + 2LL * n * n); // reuses the parameter slots
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    key[i] = R(la::realOf(M[i + (long long)i * n]));
  __syncthreads();
  la::sortColumns<T, R>(n, key, false, (T *)nullptr, 0, 1, vectors ? V : nullptr, n, n);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    W[b * n + i] = key[i];
  if (vectors)
    for (long long e = threadIdx.x; e < (long long)n * n; e += blockDim.x)
      A[b * sA + e % n + (e / n) * lda] = V[e];
  if (info && !threadIdx.x)
    info[b] = converged ? 0 : n + 1;
}
template <class T>
S heev(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u, int n, T *A, int lda,
       typename la::RealOf<T>::type *W, T *work, long long lwork, int *info, double tol, int sweeps,
       int batch) {
  if (!h || (jobz != CUSOLVER_EIG_MODE_NOVECTOR && jobz != CUSOLVER_EIG_MODE_VECTOR) || !fill(u) ||
      n < 0 || lda < ld1(n) || batch < 0 || (n && batch && (!work || lwork < 1 + heevPer(n) * batch)))
    return invalid;
  cudaStream_t s = h->stream;
  if (!n || !batch) {
    if (info && batch)
      cudaMemsetAsync(info, 0, sizeof(int) * batch, s);
    return launched();
  }
  bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;
  long long per = heevPer(n), sA = (long long)lda * n;
  double t = tolOf<T>(tol, n);
  int half = evenUp(n) / 2;
  dim3 grid(half, batch);
  heevPrep<T><<<batch, threads, 0, s>>>(u == CUBLAS_FILL_MODE_UPPER, n, A, lda, sA, work, per);
  bool converged = n < 2;
  for (int sweep = 0; sweep < sweeps && !converged; sweep++) {
    cudaMemsetAsync(work, 0, sizeof(int), s);
    for (int step = 0; step < evenUp(n) - 1; step++) {
      heevParams<T><<<grid, 1, 0, s>>>(n, step, work, per, t);
      heevCols<T><<<grid, threads, 0, s>>>(vec, n, step, work, per);
      heevRows<T><<<grid, threads, 0, s>>>(n, step, work, per);
    }
    if (cudaGetLastError() != cudaSuccess)
      return failed;
    converged = !sweepRotated(s, work);
  }
  heevFinish<T><<<batch, threads, 0, s>>>(vec, n, A, lda, sA, W, work, per, info, converged);
  return launched();
}

// One-sided (Hestenes) Jacobi SVD. Each matrix becomes tall: G = A, or A^H
// when m < n. Columns of G converge to U S, and W (N x N) to V.
template <class T>
__global__ void svdPrep(int m, int n, const T *A, int lda, long long sA, T *work, long long per) {
  long long b = blockIdx.x;
  bool tr = m < n;
  int M = tr ? n : m, N = tr ? m : n;
  const T *a = A + b * sA;
  T *G = work + 1 + b * per, *W = G + (long long)M * N;
  double fro2 = 0;
  for (long long e = threadIdx.x; e < (long long)M * N; e += blockDim.x) {
    int i = int(e % M), j = int(e / M);
    G[e] = tr ? la::cj(a[j + (long long)i * lda]) : a[i + (long long)j * lda];
    double r = la::modulus(G[e]);
    fro2 += r * r;
  }
  for (long long e = threadIdx.x; e < (long long)N * N; e += blockDim.x)
    W[e] = la::fromReal<T>(e % N == e / N ? 1 : 0);
  fro2 = la::blockSum(fro2);
  if (!threadIdx.x)
    W[(long long)N * N + N] = la::fromReal<T>(fro2);
}
template <class T>
__global__ void svdStep(int M, int N, int step, T *work, long long per, double tol) {
  __shared__ double cs[2];
  __shared__ T ph;
  int i = blockIdx.x, p, q;
  long long b = blockIdx.y;
  la::stepPair(i, step, evenUp(N), &p, &q);
  if (q >= N)
    return; // uniform across the block
  T *G = work + 1 + b * per, *W = G + (long long)M * N;
  T *gp = G + (long long)p * M, *gq = G + (long long)q * M;
  double a = 0, bb = 0, gr = 0, gi = 0;
  for (int k = threadIdx.x; k < M; k += blockDim.x) {
    double rp = la::modulus(gp[k]), rq = la::modulus(gq[k]);
    a += rp * rp;
    bb += rq * rq;
    T t = la::mul(la::cj(gp[k]), gq[k]);
    gr += la::realOf(t);
    gi += la::imagOf(t);
  }
  a = la::blockSum(a);
  bb = la::blockSum(bb);
  gr = la::blockSum(gr);
  gi = la::blockSum(gi);
  if (!threadIdx.x) {
    T g = la::make<T>(gr, gi);
    double r = la::modulus(g);
    double fro2 = la::realOf(W[(long long)N * N + N]);
    cs[1] = 0;
    // Relative test, with an absolute floor so pairs of round-off-level
    // columns (rank-deficient inputs) stop rotating.
    if (r > tol * sqrt(a * bb) && r > tol * tol * fro2) {
      la::jacobiCS(a, bb, r, &cs[0], &cs[1]);
      ph = la::cj(la::unitPhase(g));
      *reinterpret_cast<int *>(work) = 1;
    }
  }
  __syncthreads();
  if (cs[1] == 0)
    return;
  for (int k = threadIdx.x; k < M; k += blockDim.x)
    la::rotatePair(&gp[k], &gq[k], cs[0], cs[1], ph);
  for (int k = threadIdx.x; k < N; k += blockDim.x)
    la::rotatePair(&W[k + (long long)p * N], &W[k + (long long)q * N], cs[0], cs[1], ph);
}
// Prepare and iterate; returns whether every matrix converged.
template <class T>
bool svdIterate(cudaStream_t s, int m, int n, const T *A, int lda, long long sA, T *work, int batch,
                double tol, int sweeps) {
  int M = m > n ? m : n, N = m < n ? m : n;
  long long per = svdPer<T>(m, n);
  svdPrep<T><<<batch, threads, 0, s>>>(m, n, A, lda, sA, work, per);
  if (N < 2)
    return true;
  dim3 grid(evenUp(N) / 2, batch);
  for (int sweep = 0; sweep < sweeps; sweep++) {
    cudaMemsetAsync(work, 0, sizeof(int), s);
    for (int step = 0; step < evenUp(N) - 1; step++)
      svdStep<T><<<grid, threads, 0, s>>>(M, N, step, work, per, tol);
    if (!sweepRotated(s, work))
      return true;
  }
  return false;
}
// Singular values (descending) from column norms; sorts G and W to match.
template <class T>
__device__ typename la::RealOf<T>::type *svdSortBlock(int m, int n, T *work, long long per) {
  using R = typename la::RealOf<T>::type;
  long long b = blockIdx.x;
  int M = m > n ? m : n, N = m < n ? m : n;
  T *G = work + 1 + b * per, *W = G + (long long)M * N;
  R *sv = reinterpret_cast<R *>(W + (long long)N * N);
  for (int j = threadIdx.x; j < N; j += blockDim.x) {
    double nn = 0;
    for (int k = 0; k < M; k++) {
      double q = la::modulus(G[k + (long long)j * M]);
      nn += q * q;
    }
    sv[j] = R(sqrt(nn));
  }
  __syncthreads();
  la::sortColumns<T, R>(N, sv, true, G, M, M, W, N, N);
  return sv;
}
// Left singular vectors U = G / S into L (rows x Lcols). Columns past the
// nonzero singular values come from a Householder QR of the known columns:
// Q e_j for j >= good is orthonormal and orthogonal to them. G and tau are
// scratch (G is no longer needed; tau needs `good` elements).
template <class T>
__device__ void svdLeft(int M, int N, T *G, const typename la::RealOf<T>::type *sv, T *L, int ldL,
                        int Lcols, T *tau) {
  __shared__ int sgood;
  for (long long e = threadIdx.x; e < (long long)M * N && e / M < Lcols; e += blockDim.x) {
    int i = int(e % M), j = int(e / M);
    double s = sv[j];
    L[i + (long long)j * ldL] = s > 0 ? la::scale(G[e], 1 / s) : la::fromReal<T>(0);
  }
  if (!threadIdx.x) {
    int good = N < Lcols ? N : Lcols;
    for (int j = 0; j < good; j++)
      if (!(sv[j] > 0)) {
        good = j;
        break;
      }
    sgood = good;
  }
  __syncthreads();
  int good = sgood;
  if (good >= Lcols)
    return;
  for (long long e = threadIdx.x; e < (long long)M * good; e += blockDim.x)
    G[e] = L[e % M + (e / M) * ldL];
  __syncthreads();
  la::geqrf(M, good, G, M, tau);
  __syncthreads();
  for (int j = good + threadIdx.x; j < Lcols; j += blockDim.x) {
    T *x = L + (long long)j * ldL;
    for (int r = 0; r < M; r++)
      x[r] = la::fromReal<T>(r == j ? 1 : 0);
    for (int i = good - 1; i >= 0; i--) { // Q e_j = H_0 ... H_{good-1} e_j
      const T *v = G + (long long)i * M;
      T w = x[i];
      for (int r = i + 1; r < M; r++)
        w = la::add(w, la::mul(la::cj(v[r]), x[r]));
      w = la::mul(tau[i], w);
      x[i] = la::sub(x[i], w);
      for (int r = i + 1; r < M; r++)
        x[r] = la::sub(x[r], la::mul(v[r], w));
    }
  }
  __syncthreads();
}
// gesvdj / gesvdjBatched: U is m x ucols, V is n x vcols (not transposed).
template <class T>
__global__ void svdFinish(int m, int n, typename la::RealOf<T>::type *S, long long sS, T *U, int ldu,
                          long long sU, int ucols, T *V, int ldv, long long sV, int vcols, T *work,
                          long long per, int *info, bool converged) {
  long long b = blockIdx.x;
  bool tr = m < n;
  int M = tr ? n : m, N = tr ? m : n;
  auto sv = svdSortBlock<T>(m, n, work, per);
  T *G = work + 1 + b * per, *W = G + (long long)M * N;
  for (int i = threadIdx.x; i < N; i += blockDim.x)
    S[b * sS + i] = sv[i];
  // A = G W^H with G = U S. Wide inputs were transposed: U and V swap roles.
  T *L = tr ? (V ? V + b * sV : nullptr) : (U ? U + b * sU : nullptr);
  T *Rt = tr ? (U ? U + b * sU : nullptr) : (V ? V + b * sV : nullptr);
  int ldL = tr ? ldv : ldu, ldR = tr ? ldu : ldv, Lcols = tr ? vcols : ucols;
  if (Rt)
    for (long long e = threadIdx.x; e < (long long)N * N; e += blockDim.x)
      Rt[e % N + (e / N) * ldR] = W[e];
  __syncthreads();
  if (L) // W is free now: it holds the completion's tau
    svdLeft(M, N, G, sv, L, ldL, Lcols, W);
  if (info && !threadIdx.x)
    info[b] = converged ? 0 : N + 1;
}
// gesvd (m >= n): U m x ucols, VT = V^H as vtrows x n.
template <class T>
__global__ void gesvdFinish(int m, int n, typename la::RealOf<T>::type *S, T *U, int ldu, int ucols,
                            T *VT, int ldvt, int vtrows, T *work, long long per, int *info,
                            bool converged) {
  auto sv = svdSortBlock<T>(m, n, work, per);
  T *G = work + 1, *W = G + (long long)m * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    S[i] = sv[i];
  if (VT)
    for (long long e = threadIdx.x; e < (long long)vtrows * n; e += blockDim.x) {
      int i = int(e % vtrows), j = int(e / vtrows);
      VT[i + (long long)j * ldvt] = la::cj(W[j + (long long)i * n]);
    }
  __syncthreads();
  if (U)
    svdLeft(m, n, G, sv, U, ldu, ucols, W);
  if (info && !threadIdx.x)
    *info = converged ? 0 : n + 1;
}
// gesvdaStridedBatched (m >= n): the leading `rank` singular triplets.
template <class T>
__global__ void gesvdaFinish(int rank, int m, int n, typename la::RealOf<T>::type *S, long long sS,
                             T *U, int ldu, long long sU, T *V, int ldv, long long sV, bool vectors,
                             T *work, long long per, int *info, bool converged) {
  long long b = blockIdx.x;
  auto sv = svdSortBlock<T>(m, n, work, per);
  T *G = work + 1 + b * per, *W = G + (long long)m * n;
  for (int i = threadIdx.x; i < rank; i += blockDim.x)
    S[b * sS + i] = sv[i];
  if (vectors) {
    for (long long e = threadIdx.x; e < (long long)m * rank; e += blockDim.x) {
      int i = int(e % m), j = int(e / m);
      double s = sv[j];
      U[b * sU + i + (long long)j * ldu] = s > 0 ? la::scale(G[e], 1 / s) : la::fromReal<T>(0);
    }
    for (long long e = threadIdx.x; e < (long long)n * rank; e += blockDim.x)
      V[b * sV + e % n + (e / n) * ldv] = W[e];
  }
  if (info && !threadIdx.x)
    info[b] = converged ? 0 : n + 1;
}
template <class T>
S svdGeneral(cudaStream_t s, int m, int n, const T *A, int lda, long long sA,
             typename la::RealOf<T>::type *Sv, long long sS, T *U, int ldu, long long sU, int ucols,
             T *V, int ldv, long long sV, int vcols, T *work, int *info, double tol, int sweeps,
             int batch) {
  if (!batch)
    return launched();
  bool ok_ = svdIterate<T>(s, m, n, A, lda, sA, work, batch, tol, sweeps);
  svdFinish<T><<<batch, threads, 0, s>>>(m, n, Sv, sS, U, ldu, sU, ucols, V, ldv, sV, vcols, work,
                                         svdPer<T>(m, n), info, ok_);
  return launched();
}

// ---- Symmetric LDL^T ----
// Multi-launch Bunch-Kaufman (LAPACK sytf2). The step size (1 x 1 or 2 x 2
// pivot) is decided on the device, so the position, step and flags live in
// the workspace and the host launches n bounded iterations; finished
// iterations are no-ops. Workspace (T elements): 2n multipliers, 8 for the
// int state (k, kstep, -, done, info, skip), then r1 = 1 / a(k, k).
long long sytrfWork(int n) { return 2LL * n + 10; }
template <class T> struct SyState {
  int *st;
  T *r1, *mult;
  __device__ SyState(T *work, int n)
      : st(reinterpret_cast<int *>(work + 2LL * n)), r1(work + 2LL * n + 8), mult(work) {}
};
template <class T> __global__ void sytrfInit(bool upper, int n, T *work, int *info) {
  SyState<T> S(work, n);
  S.st[0] = upper ? n - 1 : 0;
  S.st[1] = 1;
  S.st[3] = n == 0;
  S.st[4] = 0;
  S.st[5] = 1;
  if (n == 0 && info)
    *info = 0;
}
template <class T>
__global__ void sytrfPivot(bool upper, int n, T *A, int lda, int *ipiv, T *work) {
  SyState<T> S(work, n);
  if (S.st[3])
    return;
  __shared__ T dd, d11, d22;
  __shared__ int lo_, hi_, go;
  auto a = [&](int i, int j) -> T & { return A[i + (long long)j * lda]; };
  int k = S.st[0];
  const double alpha = (1 + sqrt(17.0)) / 8;
  if (!threadIdx.x) {
    int kstep = 1, kp = k, imax = k;
    double absakk = la::mag(a(k, k)), colmax = 0;
    if (upper) {
      for (int i = 0; i < k; i++)
        if (la::mag(a(i, k)) > colmax) { colmax = la::mag(a(i, k)); imax = i; }
    } else {
      for (int i = k + 1; i < n; i++)
        if (la::mag(a(i, k)) > colmax) { colmax = la::mag(a(i, k)); imax = i; }
    }
    bool zeroCol = (absakk > colmax ? absakk : colmax) == 0;
    if (zeroCol) {
      if (!S.st[4])
        S.st[4] = k + 1;
      kp = k;
    } else if (absakk >= alpha * colmax) {
      kp = k;
    } else {
      double rowmax = 0;
      if (upper) {
        for (int j = imax + 1; j <= k; j++) rowmax = fmax(rowmax, la::mag(a(imax, j)));
        for (int j = 0; j < imax; j++) rowmax = fmax(rowmax, la::mag(a(j, imax)));
      } else {
        for (int j = k; j < imax; j++) rowmax = fmax(rowmax, la::mag(a(imax, j)));
        for (int j = imax + 1; j < n; j++) rowmax = fmax(rowmax, la::mag(a(j, imax)));
      }
      if (absakk >= alpha * colmax * (colmax / rowmax))
        kp = k;
      else if (la::mag(a(imax, imax)) >= alpha * rowmax)
        kp = imax;
      else {
        kp = imax;
        kstep = 2;
      }
    }
    int kk = upper ? k - kstep + 1 : k + kstep - 1;
    if (kp != kk) {
      T t;
      if (upper) {
        for (int i = 0; i < kp; i++) { t = a(i, kk); a(i, kk) = a(i, kp); a(i, kp) = t; }
        for (int j = kp + 1; j < kk; j++) { t = a(j, kk); a(j, kk) = a(kp, j); a(kp, j) = t; }
        t = a(kk, kk); a(kk, kk) = a(kp, kp); a(kp, kp) = t;
        if (kstep == 2) { t = a(k - 1, k); a(k - 1, k) = a(kp, k); a(kp, k) = t; }
      } else {
        for (int i = kp + 1; i < n; i++) { t = a(i, kk); a(i, kk) = a(i, kp); a(i, kp) = t; }
        for (int j = kk + 1; j < kp; j++) { t = a(j, kk); a(j, kk) = a(kp, j); a(kp, j) = t; }
        t = a(kk, kk); a(kk, kk) = a(kp, kp); a(kp, kp) = t;
        if (kstep == 2) { t = a(k + 1, k); a(k + 1, k) = a(kp, k); a(kp, k) = t; }
      }
    }
    if (kstep == 1)
      ipiv[k] = kp + 1;
    else {
      ipiv[k] = -(kp + 1);
      ipiv[upper ? k - 1 : k + 1] = -(kp + 1);
    }
    S.st[1] = kstep;
    go = 0;
    if (kstep == 1) {
      bool has = upper ? k > 0 : k < n - 1;
      if (has && !zeroCol && !la::zero(a(k, k))) {
        *S.r1 = la::dv(la::fromReal<T>(1), a(k, k));
        go = 1;
      }
    } else {
      bool has = upper ? k > 1 : k < n - 2;
      if (has) {
        int k1 = upper ? k - 1 : k + 1;
        T d21 = a(upper ? k - 1 : k + 1, k);
        d11 = la::dv(a(k1, k1), d21);
        d22 = la::dv(a(k, k), d21);
        T t = la::dv(la::fromReal<T>(1), la::sub(la::mul(d11, d22), la::fromReal<T>(1)));
        dd = la::dv(t, d21);
        lo_ = upper ? 0 : k + 2;
        hi_ = upper ? k - 1 : n;
        go = 1;
      }
    }
    S.st[5] = !go;
  }
  __syncthreads();
  if (S.st[1] == 2 && go) { // multipliers for every trailing row
    int k1 = upper ? k - 1 : k + 1;
    for (int j = lo_ + threadIdx.x; j < hi_; j += blockDim.x) {
      S.mult[j] = la::mul(dd, la::sub(la::mul(d11, a(j, k)), a(j, k1)));
      S.mult[n + j] = la::mul(dd, la::sub(la::mul(d22, a(j, k1)), a(j, k)));
    }
  }
}
template <class T> __global__ void sytrfUpdate(bool upper, int n, T *A, int lda, T *work) {
  SyState<T> S(work, n);
  if (S.st[3] || S.st[5])
    return;
  int k = S.st[0], kstep = S.st[1];
  auto a = [&](int i, int j) -> T & { return A[i + (long long)j * lda]; };
  int lo, hi, k1 = upper ? k - 1 : k + 1;
  if (kstep == 1) {
    lo = upper ? 0 : k + 1;
    hi = upper ? k : n;
  } else {
    lo = upper ? 0 : k + 2;
    hi = upper ? k - 1 : n;
  }
  int len = hi - lo;
  T r1 = *S.r1;
  for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < (long long)len * len;
       e += (long long)blockDim.x * gridDim.x) {
    int i = lo + int(e % len), j = lo + int(e / len);
    if (upper ? i > j : i < j)
      continue;
    if (kstep == 1)
      a(i, j) = la::sub(a(i, j), la::mul(la::mul(r1, a(i, k)), a(j, k)));
    else
      a(i, j) = la::sub(a(i, j), la::add(la::mul(a(i, k), S.mult[j]), la::mul(a(i, k1), S.mult[n + j])));
  }
}
template <class T>
__global__ void sytrfFinish(bool upper, int n, T *A, int lda, T *work, int *info) {
  SyState<T> S(work, n);
  if (S.st[3])
    return;
  int k = S.st[0], kstep = S.st[1];
  auto a = [&](int i, int j) -> T & { return A[i + (long long)j * lda]; };
  if (!S.st[5]) {
    if (kstep == 1) {
      int lo = upper ? 0 : k + 1, hi = upper ? k : n;
      T r1 = *S.r1;
      for (int i = lo + threadIdx.x; i < hi; i += blockDim.x)
        a(i, k) = la::mul(r1, a(i, k));
    } else {
      int k1 = upper ? k - 1 : k + 1, lo = upper ? 0 : k + 2, hi = upper ? k - 1 : n;
      for (int j = lo + threadIdx.x; j < hi; j += blockDim.x) {
        a(j, k) = S.mult[j];
        a(j, k1) = S.mult[n + j];
      }
    }
  }
  __syncthreads();
  if (!threadIdx.x) {
    int next = upper ? k - kstep : k + kstep;
    S.st[0] = next;
    if (upper ? next < 0 : next >= n) {
      S.st[3] = 1;
      if (info)
        *info = S.st[4];
    }
  }
}
template <class T>
S sytrfRun(cudaStream_t s, bool upper, int n, T *A, int lda, int *ipiv, T *work, int *info) {
  sytrfInit<T><<<1, 1, 0, s>>>(upper, n, work, info);
  for (int it = 0; it < n; it++) { // each step advances at least one column
    sytrfPivot<T><<<1, threads, 0, s>>>(upper, n, A, lda, ipiv, work);
    long long bound = (long long)(n - it) * (n - it);
    sytrfUpdate<T><<<la::tiles(bound), threads, 0, s>>>(upper, n, A, lda, work);
    sytrfFinish<T><<<1, threads, 0, s>>>(upper, n, A, lda, work, info);
  }
  return launched();
}
template <class T>
__global__ void sytrsKernel(bool upper, int n, int nrhs, const T *A, int lda, const int64_t *ipiv,
                            T *B, int ldb, int *info) {
  la::sytrs(upper, n, nrhs, A, lda, ipiv, B, ldb);
  if (info && !threadIdx.x)
    *info = 0;
}
} // namespace

extern "C" {
S cusolverDnCreate(cusolverDnHandle_t *h) {
  if (!h)
    return invalid;
  *h = new (std::nothrow) cusolverDnContext{};
  return *h ? ok : CUSOLVER_STATUS_ALLOC_FAILED;
}
S cusolverDnDestroy(cusolverDnHandle_t h) {
  if (!h)
    return CUSOLVER_STATUS_NOT_INITIALIZED;
  delete h;
  return ok;
}
S cusolverDnSetStream(cusolverDnHandle_t h, cudaStream_t s) {
  if (!h)
    return CUSOLVER_STATUS_NOT_INITIALIZED;
  h->stream = s;
  return ok;
}
S cusolverDnGetStream(cusolverDnHandle_t h, cudaStream_t *s) {
  if (!h || !s)
    return !h ? CUSOLVER_STATUS_NOT_INITIALIZED : invalid;
  *s = h->stream;
  return ok;
}
S cusolverDnCreateParams(cusolverDnParams_t *p) {
  if (!p)
    return invalid;
  *p = new (std::nothrow) cusolverDnParams{};
  return *p ? ok : CUSOLVER_STATUS_ALLOC_FAILED;
}
S cusolverDnDestroyParams(cusolverDnParams_t p) {
  delete p;
  return ok;
}

#define LU_API(P, T)                                                                       \
  S cusolverDn##P##getrf_bufferSize(cusolverDnHandle_t h, int m, int n, T *, int lda,      \
                                    int *lwork) {                                           \
    if (!h || m < 0 || n < 0 || lda < (m > 1 ? m : 1) || !lwork)                           \
      return invalid;                                                                       \
    *lwork = 1; /* the reference kernel factors in place */                                \
    return ok;                                                                              \
  }                                                                                         \
  S cusolverDn##P##getrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, T *, int *ipiv, \
                         int *info) {                                                       \
    return getrf<T>(h, m, n, A, lda, ipiv, info);                                           \
  }                                                                                         \
  S cusolverDn##P##getrs(cusolverDnHandle_t h, cublasOperation_t t, int n, int nrhs,        \
                         const T *A, int lda, const int *ipiv, T *B, int ldb, int *info) {  \
    return getrs<T>(h, t, n, nrhs, A, lda, ipiv, B, ldb, info);                             \
  }                                                                                         \
  S cusolverDn##P##potrf_bufferSize(cusolverDnHandle_t h, cublasFillMode_t u, int n, T *,  \
                                    int lda, int *lwork) {                                  \
    if (!h || !fill(u) || n < 0 || lda < (n > 1 ? n : 1) || !lwork)                        \
      return invalid;                                                                       \
    *lwork = 1;                                                                             \
    return ok;                                                                              \
  }                                                                                         \
  S cusolverDn##P##potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, T *A, int lda,    \
                         T *, int, int *info) {                                             \
    return potrf<T>(h, u, n, A, lda, info);                                                 \
  }                                                                                         \
  S cusolverDn##P##potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs,         \
                         const T *A, int lda, T *B, int ldb, int *info) {                   \
    return potrs<T>(h, u, n, nrhs, A, lda, B, ldb, info);                                   \
  }                                                                                         \
  S cusolverDn##P##potrfBatched(cusolverDnHandle_t h, cublasFillMode_t u, int n, T *A[],    \
                                int lda, int *info, int batch) {                            \
    return potrfBatched<T>(h, u, n, A, lda, info, batch);                                   \
  }                                                                                         \
  S cusolverDn##P##potrsBatched(cusolverDnHandle_t h, cublasFillMode_t u, int n, int nrhs,  \
                                T *A[], int lda, T *B[], int ldb, int *info, int batch) {   \
    return potrsBatched<T>(h, u, n, nrhs, A, lda, B, ldb, info, batch);                     \
  }
LU_API(S, float)
LU_API(D, double)
LU_API(C, cuComplex)
LU_API(Z, cuDoubleComplex)

// 64-bit generic Cholesky. The data and compute types must match.
S cusolverDnXpotrf_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t, cublasFillMode_t u,
                              int64_t n, cudaDataType a, const void *, int64_t lda,
                              cudaDataType c, size_t *dev, size_t *host) {
  if (!h || !fill(u) || !narrow(n) || !narrow(lda) || lda < (n > 1 ? n : 1) || !dev || !host)
    return invalid;
  if (a != c || (a != CUDA_R_32F && a != CUDA_R_64F && a != CUDA_C_32F && a != CUDA_C_64F))
    return unsupported;
  *dev = *host = 0;
  return ok;
}
S cusolverDnXpotrf(cusolverDnHandle_t h, cusolverDnParams_t, cublasFillMode_t u, int64_t n,
                   cudaDataType a, void *A, int64_t lda, cudaDataType c, void *, size_t, void *,
                   size_t, int *info) {
  if (!narrow(n) || !narrow(lda))
    return invalid;
  if (a != c)
    return unsupported;
  switch (a) {
  case CUDA_R_32F: return potrf<float>(h, u, int(n), (float *)A, int(lda), info);
  case CUDA_R_64F: return potrf<double>(h, u, int(n), (double *)A, int(lda), info);
  case CUDA_C_32F: return potrf<cuComplex>(h, u, int(n), (cuComplex *)A, int(lda), info);
  case CUDA_C_64F: return potrf<cuDoubleComplex>(h, u, int(n), (cuDoubleComplex *)A, int(lda), info);
  default: return unsupported;
  }
}
S cusolverDnXpotrs(cusolverDnHandle_t h, cusolverDnParams_t, cublasFillMode_t u, int64_t n,
                   int64_t nrhs, cudaDataType a, const void *A, int64_t lda, cudaDataType b,
                   void *B, int64_t ldb, int *info) {
  if (!narrow(n) || !narrow(nrhs) || !narrow(lda) || !narrow(ldb))
    return invalid;
  if (a != b)
    return unsupported;
  int N = int(n), R = int(nrhs), la_ = int(lda), lb = int(ldb);
  switch (a) {
  case CUDA_R_32F: return potrs<float>(h, u, N, R, (const float *)A, la_, (float *)B, lb, info);
  case CUDA_R_64F: return potrs<double>(h, u, N, R, (const double *)A, la_, (double *)B, lb, info);
  case CUDA_C_32F: return potrs<cuComplex>(h, u, N, R, (const cuComplex *)A, la_, (cuComplex *)B, lb, info);
  case CUDA_C_64F: return potrs<cuDoubleComplex>(h, u, N, R, (const cuDoubleComplex *)A, la_, (cuDoubleComplex *)B, lb, info);
  default: return unsupported;
  }
}

// ---- Slices 2-4 public API ----
S cusolverDnCreateSyevjInfo(syevjInfo_t *i) {
  if (!i) return invalid;
  *i = new (std::nothrow) syevjInfo{};
  return *i ? ok : CUSOLVER_STATUS_ALLOC_FAILED;
}
S cusolverDnDestroySyevjInfo(syevjInfo_t i) { delete i; return ok; }
S cusolverDnCreateGesvdjInfo(gesvdjInfo_t *i) {
  if (!i) return invalid;
  *i = new (std::nothrow) gesvdjInfo{};
  return *i ? ok : CUSOLVER_STATUS_ALLOC_FAILED;
}
S cusolverDnDestroyGesvdjInfo(gesvdjInfo_t i) { delete i; return ok; }
S cusolverDnXgesvdjSetMaxSweeps(gesvdjInfo_t i, int v) {
  if (!i || v < 0) return invalid;
  i->sweeps = v ? v : 100;
  return ok;
}
S cusolverDnXgesvdjSetSortEig(gesvdjInfo_t i, int v) {
  if (!i) return invalid;
  i->sort = v; // results are always sorted descending
  return ok;
}
S cusolverDnXgesvdjSetTolerance(gesvdjInfo_t i, double v) {
  if (!i || v < 0) return invalid;
  i->tol = v;
  return ok;
}

#define SET1(x) do { if (!(x)) return invalid; *(x) = 1; return ok; } while (0)
#define SOLVER_API(P, T, R, ORG, ORM, EV)                                                          \
  S cusolverDn##P##geqrf_bufferSize(cusolverDnHandle_t h, int m, int n, T *, int lda, int *lw) {   \
    if (!h || m < 0 || n < 0 || lda < ld1(m)) return invalid;                                      \
    SET1(lw);                                                                                      \
  }                                                                                                \
  S cusolverDn##P##geqrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, T *tau, T *, int,      \
                         int *info) {                                                              \
    return geqrf<T>(h, m, n, A, lda, tau, info);                                                   \
  }                                                                                                \
  S cusolverDn##P##ORG##_bufferSize(cusolverDnHandle_t h, int m, int n, int k, const T *, int lda, \
                                    const T *, int *lw) {                                          \
    if (!h || m < 0 || n < 0 || k < 0 || lda < ld1(m)) return invalid;                            \
    SET1(lw);                                                                                      \
  }                                                                                                \
  S cusolverDn##P##ORG(cusolverDnHandle_t h, int m, int n, int k, T *A, int lda, const T *tau, T *, \
                       int, int *info) {                                                           \
    return orgqr<T>(h, m, n, k, A, lda, tau, info);                                                \
  }                                                                                                \
  S cusolverDn##P##ORM##_bufferSize(cusolverDnHandle_t h, cublasSideMode_t, cublasOperation_t,     \
                                    int m, int n, int k, const T *, int, const T *, const T *,     \
                                    int, int *lw) {                                                \
    if (!h || m < 0 || n < 0 || k < 0) return invalid;                                             \
    SET1(lw);                                                                                      \
  }                                                                                                \
  S cusolverDn##P##ORM(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t t, int m,    \
                       int n, int k, const T *A, int lda, const T *tau, T *C, int ldc, T *, int,   \
                       int *info) {                                                                \
    return ormqr<T>(h, side, t, m, n, k, A, lda, tau, C, ldc, info);                               \
  }                                                                                                \
  S cusolverDn##P##EV##d_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t, cublasFillMode_t,      \
                                    int n, const T *, int lda, const R *, int *lw) {               \
    if (!h || n < 0 || lda < ld1(n) || !lw) return invalid;                                        \
    *lw = int(heevWork(n));                                                                        \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##EV##d(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u, int n,   \
                         T *A, int lda, R *W, T *work, int lwork, int *info) {                     \
    return heev<T>(h, jobz, u, n, A, lda, W, work, lwork, info, 0, 100, 1);                        \
  }                                                                                                \
  S cusolverDn##P##EV##j_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t, cublasFillMode_t,      \
                                    int n, const T *, int lda, const R *, int *lw, syevjInfo_t) {  \
    if (!h || n < 0 || lda < ld1(n) || !lw) return invalid;                                        \
    *lw = int(heevWork(n));                                                                        \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##EV##j(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u, int n,   \
                         T *A, int lda, R *W, T *work, int lwork, int *info, syevjInfo_t prm) {    \
    return heev<T>(h, jobz, u, n, A, lda, W, work, lwork, info, prm ? prm->tol : 0,                \
                   prm ? prm->sweeps : 100, 1);                                                    \
  }                                                                                                \
  S cusolverDn##P##EV##jBatched_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t,                 \
                                           cublasFillMode_t, int n, const T *, int lda, const R *, \
                                           int *lw, syevjInfo_t, int batch) {                      \
    if (!h || n < 0 || lda < ld1(n) || !lw || batch < 0) return invalid;                           \
    long long need = 1 + heevPer(n) * (batch ? batch : 1);                                                          \
    if (need > INT32_MAX) return invalid;                                                          \
    *lw = need > 1 ? int(need) : 1;                                                                \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##EV##jBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u,  \
                                int n, T *A, int lda, R *W, T *work, int lwork, int *info,         \
                                syevjInfo_t prm, int batch) {                                      \
    return heev<T>(h, jobz, u, n, A, lda, W, work, lwork, info, prm ? prm->tol : 0,                \
                   prm ? prm->sweeps : 100, batch);                                                \
  }                                                                                                \
  S cusolverDn##P##gesvd_bufferSize(cusolverDnHandle_t h, int m, int n, int *lw) {                 \
    if (!h || m < 0 || n < 0 || !lw) return invalid;                                               \
    *lw = int(svdWork<T>(m, n));                                                                   \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##gesvd(cusolverDnHandle_t h, signed char ju, signed char jvt, int m, int n,      \
                         T *A, int lda, R *Sv, T *U, int ldu, T *VT, int ldvt, T *work, int lwork, \
                         R *, int *info) {                                                         \
    bool uA = ju == 'A' || ju == 'a', uS = ju == 'S' || ju == 's', uN = ju == 'N' || ju == 'n';    \
    bool vA = jvt == 'A' || jvt == 'a', vS = jvt == 'S' || jvt == 's', vN = jvt == 'N' || jvt == 'n'; \
    if (!h || m < n || n < 0 || lda < ld1(m) || !(uA || uS || uN) || !(vA || vS || vN) ||          \
        (!uN && ldu < ld1(m)) || (!vN && ldvt < ld1(n)) || !work || lwork < svdWork<T>(m, n))      \
      return (ju == 'O' || ju == 'o' || jvt == 'O' || jvt == 'o') ? unsupported : invalid;         \
    {                                                                                              \
      bool conv = svdIterate<T>(h->stream, m, n, A, lda, 0, work, 1, tolOf<T>(0, n), 100);         \
      gesvdFinish<T><<<1, threads, 0, h->stream>>>(m, n, Sv, uN ? nullptr : U, ldu, uA ? m : n,    \
                                                   vN ? nullptr : VT, ldvt, n, work,               \
                                                   svdPer<T>(m, n), info, conv);                   \
    }                                                                                              \
    return launched();                                                                             \
  }                                                                                                \
  S cusolverDn##P##gesvdj_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t, int, int m, int n,   \
                                     const T *, int, const R *, const T *, int, const T *, int,    \
                                     int *lw, gesvdjInfo_t) {                                      \
    if (!h || m < 0 || n < 0 || !lw) return invalid;                                               \
    *lw = int(svdWork<T>(m, n));                                                                   \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##gesvdj(cusolverDnHandle_t h, cusolverEigMode_t jobz, int econ, int m, int n,    \
                          T *A, int lda, R *Sv, T *U, int ldu, T *V, int ldv, T *work, int lwork,   \
                          int *info, gesvdjInfo_t prm) {                                           \
    bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;                                                   \
    int k = m < n ? m : n;                                                                         \
    if (!h || m < 0 || n < 0 || lda < ld1(m) || !work || lwork < svdWork<T>(m, n) ||               \
        (vec && (ldu < ld1(m) || ldv < ld1(n))))                                                   \
      return invalid;                                                                              \
    return svdGeneral<T>(h->stream, m, n, A, lda, 0, Sv, 0, vec ? U : nullptr, ldu, 0,            \
                         econ ? k : m, vec ? V : nullptr, ldv, 0, econ ? k : n, work, info,        \
                         tolOf<T>(prm ? prm->tol : 0, k), prm ? prm->sweeps : 100, 1);             \
    return launched();                                                                             \
  }                                                                                                \
  S cusolverDn##P##gesvdjBatched_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t, int m, int n, \
                                            const T *, int, const R *, const T *, int, const T *,  \
                                            int, int *lw, gesvdjInfo_t, int batch) {               \
    if (!h || m < 0 || n < 0 || !lw || batch < 0) return invalid;                                  \
    long long need = 1 + svdPer<T>(m, n) * (batch ? batch : 1);                                       \
    if (need > INT32_MAX) return invalid;                                                          \
    *lw = int(need);                                                                               \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##gesvdjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m, int n, T *A, \
                                 int lda, R *Sv, T *U, int ldu, T *V, int ldv, T *work, int lwork, \
                                 int *info, gesvdjInfo_t prm, int batch) {                         \
    bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;                                                   \
    int k = m < n ? m : n;                                                                         \
    if (!h || m < 0 || n < 0 || lda < ld1(m) || batch < 0 || !work ||                              \
        lwork < 1 + svdPer<T>(m, n) * batch || (vec && (ldu < ld1(m) || ldv < ld1(n))))               \
      return invalid;                                                                              \
    return svdGeneral<T>(h->stream, m, n, A, lda, (long long)lda * n, Sv, k, vec ? U : nullptr,    \
                         ldu, (long long)ldu * m, m, vec ? V : nullptr, ldv, (long long)ldv * n, n, \
                         work, info, tolOf<T>(prm ? prm->tol : 0, k), prm ? prm->sweeps : 100,     \
                         batch);                                                                   \
    return launched();                                                                             \
  }                                                                                                \
  S cusolverDn##P##gesvdaStridedBatched_bufferSize(                                                \
      cusolverDnHandle_t h, cusolverEigMode_t, int rank, int m, int n, const T *, int, long long,  \
      const R *, long long, const T *, int, long long, const T *, int, long long, int *lw,         \
      int batch) {                                                                                 \
    if (!h || m < n || n < 0 || rank < 1 || rank > n || !lw || batch < 0) return invalid;          \
    long long need = 1 + svdPer<T>(m, n) * (batch ? batch : 1);                                       \
    if (need > INT32_MAX) return invalid;                                                          \
    *lw = int(need);                                                                               \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##gesvdaStridedBatched(                                                           \
      cusolverDnHandle_t h, cusolverEigMode_t jobz, int rank, int m, int n, const T *A, int lda,   \
      long long sA, R *Sv, long long sS, T *U, int ldu, long long sU, T *V, int ldv, long long sV, \
      T *work, int lwork, int *info, double *resid, int batch) {                                   \
    bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;                                                   \
    if (!h || m < n || n < 0 || rank < 1 || rank > n || lda < ld1(m) || batch < 0 || !work ||      \
        lwork < 1 + svdPer<T>(m, n) * batch || (vec && (ldu < ld1(m) || ldv < ld1(n))))               \
      return invalid;                                                                              \
    if (batch) {                                                                                   \
      bool conv = svdIterate<T>(h->stream, m, n, A, lda, sA, work, batch, tolOf<T>(0, n), 100);    \
      gesvdaFinish<T><<<batch, threads, 0, h->stream>>>(rank, m, n, Sv, sS, U, ldu, sU, V, ldv,    \
                                                        sV, vec, work, svdPer<T>(m, n), info, conv); \
    }                                                                                              \
    /* The residual norm is not computed; report 0 (see P2.7 27-E). */                            \
    if (resid)                                                                                     \
      for (int b = 0; b < batch; b++)                                                              \
        resid[b] = 0;                                                                              \
    return launched();                                                                             \
  }                                                                                                \
  S cusolverDn##P##sytrf_bufferSize(cusolverDnHandle_t h, int n, T *, int lda, int *lw) {          \
    if (!h || n < 0 || lda < ld1(n) || !lw) return invalid;                                        \
    *lw = int(sytrfWork(n));                                                                       \
    return ok;                                                                                     \
  }                                                                                                \
  S cusolverDn##P##sytrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, T *A, int lda,           \
                         int *ipiv, T *work, int lwork, int *info) {                               \
    if (!h || !fill(u) || n < 0 || lda < ld1(n) || !work || lwork < sytrfWork(n) || (n && !ipiv)) \
      return invalid;                                                                              \
    return sytrfRun<T>(h->stream, u == CUBLAS_FILL_MODE_UPPER, n, A, lda, ipiv, work, info);       \
  }
SOLVER_API(S, float, float, orgqr, ormqr, syev)
SOLVER_API(D, double, double, orgqr, ormqr, syev)
SOLVER_API(C, cuComplex, float, ungqr, unmqr, heev)
SOLVER_API(Z, cuDoubleComplex, double, ungqr, unmqr, heev)

// 64-bit generic forms. Data and compute types must agree.
namespace {
bool solverType(cudaDataType t) {
  return t == CUDA_R_32F || t == CUDA_R_64F || t == CUDA_C_32F || t == CUDA_C_64F;
}
cudaDataType realType(cudaDataType t) {
  return t == CUDA_C_32F ? CUDA_R_32F : t == CUDA_C_64F ? CUDA_R_64F : t;
}
size_t typeBytes(cudaDataType t) {
  return t == CUDA_R_32F ? 4 : t == CUDA_R_64F || t == CUDA_C_32F ? 8 : 16;
}
} // namespace
S cusolverDnXgeqrf_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t, int64_t m, int64_t n,
                              cudaDataType a, const void *, int64_t lda, cudaDataType tau,
                              const void *, cudaDataType c, size_t *dev, size_t *host) {
  if (!h || !narrow(m) || !narrow(n) || !narrow(lda) || !dev || !host) return invalid;
  if (a != tau || a != c || !solverType(a)) return unsupported;
  *dev = *host = 0;
  return ok;
}
S cusolverDnXgeqrf(cusolverDnHandle_t h, cusolverDnParams_t, int64_t m, int64_t n, cudaDataType a,
                   void *A, int64_t lda, cudaDataType tt, void *tau, cudaDataType c, void *, size_t,
                   void *, size_t, int *info) {
  if (!narrow(m) || !narrow(n) || !narrow(lda)) return invalid;
  if (a != tt || a != c) return unsupported;
  int M = int(m), N = int(n), L = int(lda);
  switch (a) {
  case CUDA_R_32F: return geqrf<float>(h, M, N, (float *)A, L, (float *)tau, info);
  case CUDA_R_64F: return geqrf<double>(h, M, N, (double *)A, L, (double *)tau, info);
  case CUDA_C_32F: return geqrf<cuComplex>(h, M, N, (cuComplex *)A, L, (cuComplex *)tau, info);
  case CUDA_C_64F: return geqrf<cuDoubleComplex>(h, M, N, (cuDoubleComplex *)A, L, (cuDoubleComplex *)tau, info);
  default: return unsupported;
  }
}
static S xsyev(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t u, int64_t n,
               cudaDataType a, void *A, int64_t lda, cudaDataType w, void *W, cudaDataType c,
               void *buf, size_t bytes, int *info, int64_t batch) {
  if (!narrow(n) || !narrow(lda) || batch < 0 || batch > INT32_MAX) return invalid;
  if (a != c || w != realType(a) || !solverType(a)) return unsupported;
  int N = int(n), L = int(lda), B = int(batch);
  size_t elems = bytes / typeBytes(a);
  int lw = elems > size_t(INT32_MAX) ? INT32_MAX : int(elems);
  switch (a) {
  case CUDA_R_32F: return heev<float>(h, jobz, u, N, (float *)A, L, (float *)W, (float *)buf, lw, info, 0, 100, B);
  case CUDA_R_64F: return heev<double>(h, jobz, u, N, (double *)A, L, (double *)W, (double *)buf, lw, info, 0, 100, B);
  case CUDA_C_32F: return heev<cuComplex>(h, jobz, u, N, (cuComplex *)A, L, (float *)W, (cuComplex *)buf, lw, info, 0, 100, B);
  case CUDA_C_64F: return heev<cuDoubleComplex>(h, jobz, u, N, (cuDoubleComplex *)A, L, (double *)W, (cuDoubleComplex *)buf, lw, info, 0, 100, B);
  default: return unsupported;
  }
}
S cusolverDnXsyevd_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t, cusolverEigMode_t,
                              cublasFillMode_t, int64_t n, cudaDataType a, const void *, int64_t lda,
                              cudaDataType w, const void *, cudaDataType c, size_t *dev, size_t *host) {
  if (!h || !narrow(n) || !narrow(lda) || !dev || !host) return invalid;
  if (a != c || w != realType(a) || !solverType(a)) return unsupported;
  *dev = size_t(heevWork(int(n))) * typeBytes(a);
  *host = 0;
  return ok;
}
S cusolverDnXsyevd(cusolverDnHandle_t h, cusolverDnParams_t, cusolverEigMode_t jobz,
                   cublasFillMode_t u, int64_t n, cudaDataType a, void *A, int64_t lda,
                   cudaDataType w, void *W, cudaDataType c, void *buf, size_t bytes, void *, size_t,
                   int *info) {
  return xsyev(h, jobz, u, n, a, A, lda, w, W, c, buf, bytes, info, 1);
}
S cusolverDnXsyevBatched_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t, cusolverEigMode_t,
                                    cublasFillMode_t, int64_t n, cudaDataType a, const void *,
                                    int64_t lda, cudaDataType w, const void *, cudaDataType c,
                                    size_t *dev, size_t *host, int64_t batch) {
  if (!h || !narrow(n) || !narrow(lda) || !dev || !host || batch < 0) return invalid;
  if (a != c || w != realType(a) || !solverType(a)) return unsupported;
  *dev = size_t(1 + heevPer(int(n)) * (batch ? batch : 1)) * typeBytes(a);
  *host = 0;
  return ok;
}
S cusolverDnXsyevBatched(cusolverDnHandle_t h, cusolverDnParams_t, cusolverEigMode_t jobz,
                         cublasFillMode_t u, int64_t n, cudaDataType a, void *A, int64_t lda,
                         cudaDataType w, void *W, cudaDataType c, void *buf, size_t bytes, void *,
                         size_t, int *info, int64_t batch) {
  return xsyev(h, jobz, u, n, a, A, lda, w, W, c, buf, bytes, info, batch);
}
S cusolverDnXsytrs_bufferSize(cusolverDnHandle_t h, cublasFillMode_t u, int64_t n, int64_t nrhs,
                              cudaDataType a, const void *, int64_t lda, const int64_t *,
                              cudaDataType b, void *, int64_t ldb, size_t *dev, size_t *host) {
  if (!h || !fill(u) || !narrow(n) || !narrow(nrhs) || !narrow(lda) || !narrow(ldb) || !dev || !host)
    return invalid;
  if (a != b || !solverType(a)) return unsupported;
  *dev = *host = 0;
  return ok;
}
S cusolverDnXsytrs(cusolverDnHandle_t h, cublasFillMode_t u, int64_t n, int64_t nrhs,
                   cudaDataType a, const void *A, int64_t lda, const int64_t *ipiv, cudaDataType b,
                   void *B, int64_t ldb, void *, size_t, void *, size_t, int *info) {
  if (!h || !fill(u) || !narrow(n) || !narrow(nrhs) || !narrow(lda) || !narrow(ldb) ||
      lda < ld1(int(n)) || ldb < ld1(int(n)))
    return invalid;
  if (a != b || !solverType(a)) return unsupported;
  bool up = u == CUBLAS_FILL_MODE_UPPER;
  int N = int(n), R = int(nrhs), la_ = int(lda), lb = int(ldb);
  switch (a) {
  case CUDA_R_32F: sytrsKernel<float><<<1, threads, 0, h->stream>>>(up, N, R, (const float *)A, la_, ipiv, (float *)B, lb, info); break;
  case CUDA_R_64F: sytrsKernel<double><<<1, threads, 0, h->stream>>>(up, N, R, (const double *)A, la_, ipiv, (double *)B, lb, info); break;
  case CUDA_C_32F: sytrsKernel<cuComplex><<<1, threads, 0, h->stream>>>(up, N, R, (const cuComplex *)A, la_, ipiv, (cuComplex *)B, lb, info); break;
  default: sytrsKernel<cuDoubleComplex><<<1, threads, 0, h->stream>>>(up, N, R, (const cuDoubleComplex *)A, la_, ipiv, (cuDoubleComplex *)B, lb, info); break;
  }
  return launched();
}
}
