// cuBLAS entry points PyTorch's libtorch_cuda references that the pinned
// libtinycublas (intel-mac-cuda 8e730e5) does not provide. Linked into the
// same libcublas.12.dylib.
//
// Real: pointer mode, math-mode query, SGEMV and SDOT (any positive
// increment, computed with the library's own SGEMM), SGEMMEX (forwarded to GemmEx).
// Everything else here (double/complex BLAS, TRSM, batched LU/QR/least
// squares) returns CUBLAS_STATUS_NOT_SUPPORTED, which PyTorch reports as an
// error for that operation.
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stddef.h>

// libtinycublas's handle begins { stream; int math_mode; ... }.
struct tinyblas_prefix { void *stream; int math_mode; };

// Pointer mode per handle. libtinycublas reads alpha/beta from host memory,
// which is what CUBLAS_POINTER_MODE_HOST means; the device mode is honoured
// below only where a result pointer is involved (SDOT).
enum { MAX_HANDLES = 64 };
static struct { cublasHandle_t h; cublasPointerMode_t mode; } modes[MAX_HANDLES];
static pthread_mutex_t modes_lock = PTHREAD_MUTEX_INITIALIZER;

static cublasPointerMode_t pointer_mode(cublasHandle_t h) {
  cublasPointerMode_t m = CUBLAS_POINTER_MODE_HOST;
  pthread_mutex_lock(&modes_lock);
  for (int i = 0; i < MAX_HANDLES; ++i)
    if (modes[i].h == h) { m = modes[i].mode; break; }
  pthread_mutex_unlock(&modes_lock);
  return m;
}

cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t mode) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  pthread_mutex_lock(&modes_lock);
  int slot = -1;
  for (int i = 0; i < MAX_HANDLES; ++i) {
    if (modes[i].h == h) { slot = i; break; }
    if (slot < 0 && !modes[i].h) slot = i;
  }
  if (slot >= 0) { modes[slot].h = h; modes[slot].mode = mode; }
  pthread_mutex_unlock(&modes_lock);
  return slot >= 0 ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
}
cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t *mode) {
  if (!h || !mode) return CUBLAS_STATUS_INVALID_VALUE;
  *mode = pointer_mode(h);
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetMathMode(cublasHandle_t h, cublasMath_t *mode) {
  if (!h || !mode) return CUBLAS_STATUS_INVALID_VALUE;
  *mode = (cublasMath_t)((struct tinyblas_prefix *)h)->math_mode;
  return CUBLAS_STATUS_SUCCESS;
}

// Vectors as 1 x n row matrices whose leading dimension is the increment, so
// strided slices (ATen passes a column's stride as incx) need no copy.
// y^T = alpha * x^T op(A)^T + beta * y^T  as a (1 x rows) GEMM.
cublasStatus_t cublasSgemv_v2(cublasHandle_t h, cublasOperation_t trans, int m, int n,
                              const float *alpha, const float *A, int lda, const float *x,
                              int incx, const float *beta, float *y, int incy) {
  if (incx <= 0 || incy <= 0 || pointer_mode(h) != CUBLAS_POINTER_MODE_HOST)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
  int rows = trans == CUBLAS_OP_N ? m : n, inner = trans == CUBLAS_OP_N ? n : m;
  if (rows == 0) return CUBLAS_STATUS_SUCCESS;
  return cublasSgemm_v2(h, CUBLAS_OP_N, trans == CUBLAS_OP_N ? CUBLAS_OP_T : CUBLAS_OP_N,
                        1, rows, inner, alpha, x, incx, A, lda, beta, y, incy);
}

// result = x . y as a 1x1 GEMM; result may be a device pointer.
cublasStatus_t cublasSdot_v2(cublasHandle_t h, int n, const float *x, int incx,
                             const float *y, int incy, float *result) {
  if (incx <= 0 || incy <= 0) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  const float one = 1.f, zero = 0.f;
  if (pointer_mode(h) == CUBLAS_POINTER_MODE_DEVICE) {
    if (n <= 0) return cudaMemset(result, 0, sizeof(float)) ? CUBLAS_STATUS_EXECUTION_FAILED
                                                             : CUBLAS_STATUS_SUCCESS;
    return cublasSgemm_v2(h, CUBLAS_OP_N, CUBLAS_OP_T, 1, 1, n, &one, x, incx, y, incy,
                          &zero, result, 1);
  }
  if (n <= 0) { *result = 0.f; return CUBLAS_STATUS_SUCCESS; }
  float *tmp = NULL;
  if (cudaMalloc((void **)&tmp, sizeof(float))) return CUBLAS_STATUS_ALLOC_FAILED;
  cublasStatus_t s = cublasSgemm_v2(h, CUBLAS_OP_N, CUBLAS_OP_T, 1, 1, n, &one, x, incx, y,
                                    incy, &zero, tmp, 1);
  if (s == CUBLAS_STATUS_SUCCESS) {
    cudaStream_t st = NULL;
    cublasGetStream_v2(h, &st);
    if (cudaStreamSynchronize(st) ||
        cudaMemcpy(result, tmp, sizeof(float), cudaMemcpyDeviceToHost))
      s = CUBLAS_STATUS_EXECUTION_FAILED;
  }
  cudaFree(tmp);
  return s;
}

cublasStatus_t cublasSgemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                             int m, int n, int k, const float *alpha, const void *A,
                             cudaDataType Atype, int lda, const void *B, cudaDataType Btype,
                             int ldb, const float *beta, void *C, cudaDataType Ctype, int ldc) {
  return cublasGemmEx(h, ta, tb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C,
                      Ctype, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}
