// cuBLAS triangular solves and batched LU for the macOS TinyGPU build
// (P2.7 slice 1, 27-E): trsm_v2, trsmBatched, getrfBatched and getrsBatched in
// S, D, C and Z as tinyblas_* (the cuBLAS header declares the public names
// __host__ __device__ under CUDA; blas_solve_api.c exports them). Shares its kernels with the local cuSOLVER (solve_kernels.cuh).
// The vendored tinycublas cublasStrsmBatched (one ggml case) is removed by
// patches/shim/tinycublas-trsm-batched.patch so this general version links.
#include <cublas_v2.h>
#include "solve_kernels.cuh"

namespace {
using S = cublasStatus_t;
constexpr int threads = 256;
cudaStream_t streamOf(cublasHandle_t h) {
  cudaStream_t s = nullptr;
  cublasGetStream_v2(h, &s);
  return s;
}
S launched() {
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
// alpha is a host value unless the handle is in device pointer mode.
template <class T> bool scalar(cublasHandle_t h, const T *p, T *out) {
  cublasPointerMode_t m = CUBLAS_POINTER_MODE_HOST;
  cublasGetPointerMode_v2(h, &m);
  if (m == CUBLAS_POINTER_MODE_DEVICE)
    return cudaMemcpyAsync(out, p, sizeof(T), cudaMemcpyDeviceToHost, streamOf(h)) == cudaSuccess &&
           cudaStreamSynchronize(streamOf(h)) == cudaSuccess;
  *out = *p;
  return true;
}
int opCode(cublasOperation_t t) { return t == CUBLAS_OP_N ? 0 : t == CUBLAS_OP_T ? 1 : t == CUBLAS_OP_C ? 2 : -1; }

template <class T>
S trsmCheck(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t t,
            cublasDiagType_t diag, int m, int n, int lda, int ldb) {
  int k = side == CUBLAS_SIDE_LEFT ? m : n;
  if (!h)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
      (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) || opCode(t) < 0 ||
      (diag != CUBLAS_DIAG_UNIT && diag != CUBLAS_DIAG_NON_UNIT) || m < 0 || n < 0 ||
      lda < (k > 1 ? k : 1) || ldb < (m > 1 ? m : 1))
    return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;
}
template <class T>
S trsm(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t t,
       cublasDiagType_t diag, int m, int n, const T *alpha, const T *A, int lda, T *B, int ldb) {
  S st = trsmCheck<T>(h, side, uplo, t, diag, m, n, lda, ldb);
  T a;
  if (st != CUBLAS_STATUS_SUCCESS || !m || !n)
    return st;
  if (!alpha || !scalar(h, alpha, &a))
    return CUBLAS_STATUS_INVALID_VALUE;
  la::TriGeom g{side == CUBLAS_SIDE_RIGHT, uplo == CUBLAS_FILL_MODE_UPPER, opCode(t),
                diag == CUBLAS_DIAG_UNIT, m, n, lda, ldb};
  la::trsmRun<T>(streamOf(h), g, a, true, la::Mats<T>{const_cast<T *>(A), 0, nullptr},
                 la::Mats<T>{B, 0, nullptr}, 1);
  return launched();
}
template <class T>
S trsmBatched(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t t,
              cublasDiagType_t diag, int m, int n, const T *alpha, const T *const A[], int lda,
              T *const B[], int ldb, int batch) {
  S st = trsmCheck<T>(h, side, uplo, t, diag, m, n, lda, ldb);
  T a;
  if (st != CUBLAS_STATUS_SUCCESS)
    return st;
  if (batch < 0)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (!m || !n || !batch)
    return CUBLAS_STATUS_SUCCESS;
  if (!alpha || !scalar(h, alpha, &a))
    return CUBLAS_STATUS_INVALID_VALUE;
  la::TriGeom g{side == CUBLAS_SIDE_RIGHT, uplo == CUBLAS_FILL_MODE_UPPER, opCode(t),
                diag == CUBLAS_DIAG_UNIT, m, n, lda, ldb};
  la::trsmRun<T>(streamOf(h), g, a, true,
                 la::Mats<T>{nullptr, 0, const_cast<T *const *>(A)}, la::Mats<T>{nullptr, 0, B},
                 batch);
  return launched();
}
template <class T>
S getrfBatched(cublasHandle_t h, int n, T *const A[], int lda, int *P, int *info, int batch) {
  if (!h)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < (n > 1 ? n : 1) || batch < 0 || !info)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (batch)
    la::getrfRun<T>(streamOf(h), n, n, la::Mats<T>{nullptr, 0, A}, lda, P, n, info, batch);
  return launched();
}
// info is a host pointer that reports parameter errors only.
template <class T>
S getrsBatched(cublasHandle_t h, cublasOperation_t t, int n, int nrhs, const T *const A[], int lda,
               const int *P, T *const B[], int ldb, int *info, int batch) {
  if (!h)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  int bad = opCode(t) < 0 ? -2 : n < 0 ? -3 : nrhs < 0 ? -4 : lda < (n > 1 ? n : 1) ? -6
            : ldb < (n > 1 ? n : 1) ? -9 : batch < 0 ? -11 : 0;
  if (info)
    *info = bad;
  if (bad)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (batch && n && nrhs)
    la::getrsRun<T>(streamOf(h), opCode(t), n, nrhs,
                    la::Mats<T>{nullptr, 0, const_cast<T *const *>(A)}, lda, P, n,
                    la::Mats<T>{nullptr, 0, B}, ldb, batch);
  return launched();
}
// Rank check for gels: devInfo = first zero diagonal of R (1-based), else 0.
template <class T> __global__ void gelsRank(int n, T *const *A, int lda, int *devInfo) {
  if (threadIdx.x)
    return;
  const T *a = A[blockIdx.x];
  int bad = 0;
  for (int i = 0; i < n; i++)
    if (la::zero(a[i + (long long)i * lda])) {
      bad = i + 1;
      break;
    }
  if (devInfo)
    devInfo[blockIdx.x] = bad;
}
template <class T>
S geqrfBatched(cublasHandle_t h, int m, int n, T *const A[], int lda, T *const tau[], int *info,
               int batch) {
  if (!h)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  int bad = m < 0 ? -1 : n < 0 ? -2 : lda < (m > 1 ? m : 1) ? -4 : batch < 0 ? -7 : 0;
  if (info)
    *info = bad;
  if (bad)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (batch && m && n)
    la::geqrfRun<T>(streamOf(h), m, n, la::Mats<T>{nullptr, 0, A}, lda, la::Mats<T>{nullptr, 0, tau},
                    batch);
  return launched();
}
template <class T>
S gelsBatched(cublasHandle_t h, cublasOperation_t t, int m, int n, int nrhs, T *const A[], int lda,
              T *const C[], int ldc, int *info, int *devInfo, int batch) {
  if (!h)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  int bad = opCode(t) < 0 ? -1 : m < 0 ? -2 : n < 0 ? -3 : nrhs < 0 ? -4
            : lda < (m > 1 ? m : 1) ? -6 : ldc < (m > 1 ? m : 1) ? -8 : batch < 0 ? -11 : 0;
  if (info)
    *info = bad;
  if (bad)
    return CUBLAS_STATUS_INVALID_VALUE;
  // Like cuBLAS: only the non-transposed, overdetermined (m >= n) case.
  if (t != CUBLAS_OP_N || m < n)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  cudaStream_t s = streamOf(h);
  if (!batch)
    return CUBLAS_STATUS_SUCCESS;
  if (!n) {
    if (devInfo)
      cudaMemsetAsync(devInfo, 0, sizeof(int) * batch, s);
    return launched();
  }
  // min ||A x - C||: QR, C <- Q^H C, then R x = C(0:n). Multi-launch (one long
  // kernel stalls this GPU). tau needs n elements per matrix; cuBLAS passes no
  // workspace, so it is allocated here and released after the stream drains.
  T *tau = nullptr;
  if (cudaMalloc(&tau, sizeof(T) * size_t(n) * batch) != cudaSuccess)
    return CUBLAS_STATUS_ALLOC_FAILED;
  la::Mats<T> As{nullptr, 0, A}, Cs{nullptr, 0, C}, Taus{tau, n, nullptr};
  la::geqrfRun<T>(s, m, n, As, lda, Taus, batch);
  la::ormqrRun<T>(s, true, 2, m, nrhs, n, As, lda, Taus, Cs, ldc, batch);
  gelsRank<T><<<batch, 32, 0, s>>>(n, A, lda, devInfo);
  la::TriGeom g{0, 1, 0, 0, n, nrhs, lda, ldc};
  la::trsmRun<T>(s, g, la::fromReal<T>(1), false, As, Cs, batch);
  cudaError_t e = cudaGetLastError();
  cudaStreamSynchronize(s);
  cudaFree(tau);
  return e == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
  return launched();
}
} // namespace

extern "C" {
#define SOLVE_API(P, T)                                                                          \
  S tinyblas_##P##trsm_v2(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,           \
                       cublasOperation_t t, cublasDiagType_t diag, int m, int n, const T *alpha, \
                       const T *A, int lda, T *B, int ldb) {                                     \
    return trsm<T>(h, side, uplo, t, diag, m, n, alpha, A, lda, B, ldb);                         \
  }                                                                                              \
  S tinyblas_##P##trsmBatched(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,       \
                           cublasOperation_t t, cublasDiagType_t diag, int m, int n,             \
                           const T *alpha, const T *const A[], int lda, T *const B[], int ldb,   \
                           int batch) {                                                          \
    return trsmBatched<T>(h, side, uplo, t, diag, m, n, alpha, A, lda, B, ldb, batch);           \
  }                                                                                              \
  S tinyblas_##P##getrfBatched(cublasHandle_t h, int n, T *const A[], int lda, int *P_, int *info,  \
                            int batch) {                                                         \
    return getrfBatched<T>(h, n, A, lda, P_, info, batch);                                       \
  }                                                                                              \
  S tinyblas_##P##getrsBatched(cublasHandle_t h, cublasOperation_t t, int n, int nrhs,              \
                            const T *const A[], int lda, const int *P_, T *const B[], int ldb,   \
                            int *info, int batch) {                                              \
    return getrsBatched<T>(h, t, n, nrhs, A, lda, P_, B, ldb, info, batch);                      \
}                                                                                              \
  S tinyblas_##P##geqrfBatched(cublasHandle_t h, int m, int n, T *const A[], int lda,           \
                               T *const tau[], int *info, int batch) {                          \
    return geqrfBatched<T>(h, m, n, A, lda, tau, info, batch);                                   \
  }                                                                                              \
  S tinyblas_##P##gelsBatched(cublasHandle_t h, cublasOperation_t t, int m, int n, int nrhs,     \
                              T *const A[], int lda, T *const C[], int ldc, int *info,           \
                              int *devInfo, int batch) {                                         \
    return gelsBatched<T>(h, t, m, n, nrhs, A, lda, C, ldc, info, devInfo, batch);               \
  }
SOLVE_API(S, float)
SOLVE_API(D, double)
SOLVE_API(C, cuComplex)
SOLVE_API(Z, cuDoubleComplex)
}
