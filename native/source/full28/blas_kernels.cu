// float64 and complex BLAS for the macOS TinyGPU cuBLAS (libtinycublas has
// FP32/FP16/BF16 GEMM only). One shared-memory tiled GEMM template covers
// D/C/Z gemm, strided-batched gemm, gemv and dot; vectors are 1 x n matrices
// whose leading dimension is the increment. Correct rather than fast: GA106
// runs FP64 at 1/64 of its FP32 rate.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace {
struct cf { float x, y; };   // layout of cuComplex
struct cd { double x, y; };  // layout of cuDoubleComplex
__host__ __device__ inline double conjv(double a) { return a; }
__host__ __device__ inline cf conjv(cf a) { return {a.x, -a.y}; }
__host__ __device__ inline cd conjv(cd a) { return {a.x, -a.y}; }
__host__ __device__ inline double mul(double a, double b) { return a * b; }
__host__ __device__ inline cf mul(cf a, cf b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
__host__ __device__ inline cd mul(cd a, cd b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
__host__ __device__ inline double add(double a, double b) { return a + b; }
__host__ __device__ inline cf add(cf a, cf b) { return {a.x + b.x, a.y + b.y}; }
__host__ __device__ inline cd add(cd a, cd b) { return {a.x + b.x, a.y + b.y}; }
template <class T> __host__ __device__ inline T zero() { return T{}; }
template <class T> inline T one();
template <> inline double one() { return 1.0; }
template <> inline cf one() { return {1.f, 0.f}; }
template <> inline cd one() { return {1.0, 0.0}; }
template <class T> __host__ __device__ inline bool is_zero(T a);
template <> __host__ __device__ inline bool is_zero(double a) { return a == 0.0; }
template <> __host__ __device__ inline bool is_zero(cf a) { return a.x == 0.f && a.y == 0.f; }
template <> __host__ __device__ inline bool is_zero(cd a) { return a.x == 0.0 && a.y == 0.0; }

constexpr int TILE = 16;
// op: 0 = N, 1 = T, 2 = C (conjugate transpose), 3 = conjugate, no transpose
template <class T>
__device__ inline T load_op(const T *M, int op, long long ld, long long r, long long c) {
  // element (r, c) of op(M), M column-major
  if (op == 0) return M[r + c * ld];
  if (op == 3) return conjv(M[r + c * ld]);
  T v = M[c + r * ld];
  return op == 2 ? conjv(v) : v;
}
template <class T>
__global__ void gemm_kernel(int opa, int opb, int m, int n, int k, T alpha, const T *A,
                            long long lda, long long sa, const T *B, long long ldb,
                            long long sb, T beta, T *C, long long ldc, long long sc) {
  __shared__ T As[TILE][TILE + 1], Bs[TILE][TILE + 1];
  const long long z = blockIdx.z;
  A += z * sa; B += z * sb; C += z * sc;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const long long row = (long long)blockIdx.y * TILE + ty, col = (long long)blockIdx.x * TILE + tx;
  T acc = zero<T>();
  for (int p0 = 0; p0 < k; p0 += TILE) {
    As[ty][tx] = (row < m && p0 + tx < k) ? load_op(A, opa, lda, row, p0 + tx) : zero<T>();
    Bs[ty][tx] = (p0 + ty < k && col < n) ? load_op(B, opb, ldb, p0 + ty, col) : zero<T>();
    __syncthreads();
#pragma unroll
    for (int p = 0; p < TILE; ++p) acc = add(acc, mul(As[ty][p], Bs[p][tx]));
    __syncthreads();
  }
  if (row < m && col < n) {
    T out = mul(alpha, acc);
    if (!is_zero(beta)) out = add(out, mul(beta, C[row + col * ldc]));  // beta == 0: C not read
    C[row + col * ldc] = out;
  }
}

int opcode(cublasOperation_t o) { return o == CUBLAS_OP_N ? 0 : o == CUBLAS_OP_T ? 1 : 2; }
constexpr int OP_CONJ = 3;

cudaStream_t stream_of(cublasHandle_t h) {
  cudaStream_t s = nullptr;
  cublasGetStream_v2(h, &s);
  return s;
}

template <class T>
cublasStatus_t gemm(cublasHandle_t h, int opa, int opb, int m, int n,
                    int k, T alpha, const T *A, long long lda, long long sa, const T *B,
                    long long ldb, long long sb, T beta, T *C, long long ldc, long long sc,
                    int batch) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || k < 0 || batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0 || batch == 0) return CUBLAS_STATUS_SUCCESS;
  dim3 block(TILE, TILE);
  cudaStream_t s = stream_of(h);
  for (int b0 = 0; b0 < batch; b0 += 65535) {
    int nb = batch - b0 < 65535 ? batch - b0 : 65535;
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE, nb);
    gemm_kernel<T><<<grid, block, 0, s>>>(opa, opb, m, n, k, alpha,
                                          A + b0 * sa, lda, sa, B + b0 * sb, ldb, sb, beta,
                                          C + b0 * sc, ldc, sc);
  }
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

cublasPointerMode_t mode_of(cublasHandle_t h) {
  cublasPointerMode_t m = CUBLAS_POINTER_MODE_HOST;
  cublasGetPointerMode_v2(h, &m);
  return m;
}

// Scalars (alpha/beta) are host values unless the handle is in device mode.
template <class T> bool host_scalar(cublasHandle_t h, const T *p, T *out) {
  if (mode_of(h) == CUBLAS_POINTER_MODE_DEVICE)
    return cudaMemcpy(out, p, sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  *out = *p;
  return true;
}

template <class T>
cublasStatus_t gemm_api(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                        int n, int k, const T *alpha, const T *A, int lda, long long sa,
                        const T *B, int ldb, long long sb, const T *beta, T *C, int ldc,
                        long long sc, int batch) {
  T al, be;
  if (!host_scalar(h, alpha, &al) || !host_scalar(h, beta, &be)) return CUBLAS_STATUS_EXECUTION_FAILED;
  return gemm(h, opcode(ta), opcode(tb), m, n, k, al, A, lda, sa, B, ldb, sb, be, C, ldc, sc, batch);
}

// y = alpha op(A) x + beta y. Strided vectors as 1 x n rows (ld = increment):
//   N/T:  y^T = alpha x^T op(A)^T + beta y^T
//   C:    y^T = alpha x^T conj(A) + beta y^T   (A^H x transposed)
template <class T>
cublasStatus_t gemv_api(cublasHandle_t h, cublasOperation_t trans, int m, int n, const T *alpha,
                        const T *A, int lda, const T *x, int incx, const T *beta, T *y,
                        int incy) {
  if (incx <= 0 || incy <= 0) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
  int rows = trans == CUBLAS_OP_N ? m : n, inner = trans == CUBLAS_OP_N ? n : m;
  T al, be;
  if (!host_scalar(h, alpha, &al) || !host_scalar(h, beta, &be)) return CUBLAS_STATUS_EXECUTION_FAILED;
  int opb = trans == CUBLAS_OP_N ? 1 : trans == CUBLAS_OP_T ? 0 : OP_CONJ;
  return gemm(h, 0, opb, 1, rows, inner, al, x, incx, 0, A, lda, 0, be, y, incy, 0, 1);
}

// result = sum op(x_i) y_i, op = conj for dotc; result host or device pointer.
template <class T>
cublasStatus_t dot_api(cublasHandle_t h, int n, const T *x, int incx, const T *y, int incy,
                       T *result, bool conj) {
  if (incx <= 0 || incy <= 0) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  const bool device = mode_of(h) == CUBLAS_POINTER_MODE_DEVICE;
  T *out = result, *tmp = nullptr;
  if (!device) {
    if (cudaMalloc((void **)&tmp, sizeof(T)) != cudaSuccess) return CUBLAS_STATUS_ALLOC_FAILED;
    out = tmp;
  }
  cublasStatus_t st;
  if (n <= 0)
    st = cudaMemsetAsync(out, 0, sizeof(T), stream_of(h)) == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                                                       : CUBLAS_STATUS_EXECUTION_FAILED;
  else  // (1 x n) x as a row (ld = incx), y as op T of a 1 x n row (ld = incy)
    st = gemm(h, conj ? OP_CONJ : 0, 1, 1, 1, n, one<T>(), x, incx, 0, y, incy, 0, zero<T>(),
              out, 1, 0, 1);
  if (!device) {
    if (st == CUBLAS_STATUS_SUCCESS &&
        (cudaStreamSynchronize(stream_of(h)) != cudaSuccess ||
         cudaMemcpy(result, tmp, sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess))
      st = CUBLAS_STATUS_EXECUTION_FAILED;
    cudaFree(tmp);
  }
  return st;
}

// cublasDotEx for 16F/16BF/32F inputs with FP32 accumulation.
template <class In>
__device__ inline float to_f(In v) { return (float)v; }
template <> __device__ inline float to_f(__half v) { return __half2float(v); }
template <> __device__ inline float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <class In>
__global__ void dotex_kernel(int n, const In *x, int incx, const In *y, int incy, float *out) {
  __shared__ float part[256];
  float acc = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    acc += to_f(x[(long long)i * incx]) * to_f(y[(long long)i * incy]);
  part[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) part[threadIdx.x] += part[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) *out = part[0];
}
template <class Out> __global__ void store_kernel(const float *in, Out *out) { *out = (Out)*in; }
template <> __global__ void store_kernel(const float *in, __half *out) { *out = __float2half(*in); }
template <> __global__ void store_kernel(const float *in, __nv_bfloat16 *out) { *out = __float2bfloat16(*in); }
} // namespace

// ------ implementations, exported as tinyblas_* (see blas_api.c) ------
extern "C" {
cublasStatus_t tinyblas_Dgemm_v2(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                              const double *alpha, const double *A, int lda, const double *B, int ldb,
                              const double *beta, double *C, int ldc) {
  return gemm_api(h, ta, tb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1);
}
cublasStatus_t tinyblas_DgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                         int k, const double *alpha, const double *A, int lda, long long sa,
                                         const double *B, int ldb, long long sb, const double *beta, double *C,
                                         int ldc, long long sc, int batch) {
  return gemm_api(h, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch);
}
cublasStatus_t tinyblas_Cgemm_v2(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                              const cuComplex *alpha, const cuComplex *A, int lda, const cuComplex *B, int ldb,
                              const cuComplex *beta, cuComplex *C, int ldc) {
  return gemm_api(h, ta, tb, m, n, k, (const cf *)alpha, (const cf *)A, lda, 0, (const cf *)B, ldb, 0,
                  (const cf *)beta, (cf *)C, ldc, 0, 1);
}
cublasStatus_t tinyblas_CgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                         int k, const cuComplex *alpha, const cuComplex *A, int lda, long long sa,
                                         const cuComplex *B, int ldb, long long sb, const cuComplex *beta,
                                         cuComplex *C, int ldc, long long sc, int batch) {
  return gemm_api(h, ta, tb, m, n, k, (const cf *)alpha, (const cf *)A, lda, sa, (const cf *)B, ldb, sb,
                  (const cf *)beta, (cf *)C, ldc, sc, batch);
}
cublasStatus_t tinyblas_Zgemm_v2(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                              const cuDoubleComplex *alpha, const cuDoubleComplex *A, int lda,
                              const cuDoubleComplex *B, int ldb, const cuDoubleComplex *beta, cuDoubleComplex *C,
                              int ldc) {
  return gemm_api(h, ta, tb, m, n, k, (const cd *)alpha, (const cd *)A, lda, 0, (const cd *)B, ldb, 0,
                  (const cd *)beta, (cd *)C, ldc, 0, 1);
}
cublasStatus_t tinyblas_ZgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                         int k, const cuDoubleComplex *alpha, const cuDoubleComplex *A, int lda,
                                         long long sa, const cuDoubleComplex *B, int ldb, long long sb,
                                         const cuDoubleComplex *beta, cuDoubleComplex *C, int ldc, long long sc,
                                         int batch) {
  return gemm_api(h, ta, tb, m, n, k, (const cd *)alpha, (const cd *)A, lda, sa, (const cd *)B, ldb, sb,
                  (const cd *)beta, (cd *)C, ldc, sc, batch);
}
cublasStatus_t tinyblas_Dgemv_v2(cublasHandle_t h, cublasOperation_t t, int m, int n, const double *alpha,
                              const double *A, int lda, const double *x, int incx, const double *beta, double *y,
                              int incy) {
  return gemv_api(h, t, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
cublasStatus_t tinyblas_Cgemv_v2(cublasHandle_t h, cublasOperation_t t, int m, int n, const cuComplex *alpha,
                              const cuComplex *A, int lda, const cuComplex *x, int incx, const cuComplex *beta,
                              cuComplex *y, int incy) {
  return gemv_api(h, t, m, n, (const cf *)alpha, (const cf *)A, lda, (const cf *)x, incx, (const cf *)beta,
                  (cf *)y, incy);
}
cublasStatus_t tinyblas_Zgemv_v2(cublasHandle_t h, cublasOperation_t t, int m, int n, const cuDoubleComplex *alpha,
                              const cuDoubleComplex *A, int lda, const cuDoubleComplex *x, int incx,
                              const cuDoubleComplex *beta, cuDoubleComplex *y, int incy) {
  return gemv_api(h, t, m, n, (const cd *)alpha, (const cd *)A, lda, (const cd *)x, incx, (const cd *)beta,
                  (cd *)y, incy);
}
cublasStatus_t tinyblas_Ddot_v2(cublasHandle_t h, int n, const double *x, int incx, const double *y, int incy,
                             double *r) {
  return dot_api(h, n, x, incx, y, incy, r, false);
}
cublasStatus_t tinyblas_Cdotu_v2(cublasHandle_t h, int n, const cuComplex *x, int incx, const cuComplex *y, int incy,
                              cuComplex *r) {
  return dot_api(h, n, (const cf *)x, incx, (const cf *)y, incy, (cf *)r, false);
}
cublasStatus_t tinyblas_Cdotc_v2(cublasHandle_t h, int n, const cuComplex *x, int incx, const cuComplex *y, int incy,
                              cuComplex *r) {
  return dot_api(h, n, (const cf *)x, incx, (const cf *)y, incy, (cf *)r, true);
}
cublasStatus_t tinyblas_Zdotu_v2(cublasHandle_t h, int n, const cuDoubleComplex *x, int incx,
                              const cuDoubleComplex *y, int incy, cuDoubleComplex *r) {
  return dot_api(h, n, (const cd *)x, incx, (const cd *)y, incy, (cd *)r, false);
}
cublasStatus_t tinyblas_Zdotc_v2(cublasHandle_t h, int n, const cuDoubleComplex *x, int incx,
                              const cuDoubleComplex *y, int incy, cuDoubleComplex *r) {
  return dot_api(h, n, (const cd *)x, incx, (const cd *)y, incy, (cd *)r, true);
}
cublasStatus_t tinyblas_DotEx(cublasHandle_t h, int n, const void *x, cudaDataType xt, int incx, const void *y,
                           cudaDataType yt, int incy, void *result, cudaDataType rt, cudaDataType et) {
  if (xt != yt || et != CUDA_R_32F || incx <= 0 || incy <= 0) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!(xt == CUDA_R_16F || xt == CUDA_R_16BF || xt == CUDA_R_32F) || rt != xt) return CUBLAS_STATUS_NOT_SUPPORTED;
  cudaStream_t s = stream_of(h);
  float *acc = nullptr;
  if (cudaMalloc((void **)&acc, sizeof(float)) != cudaSuccess) return CUBLAS_STATUS_ALLOC_FAILED;
  int nn = n > 0 ? n : 0;
  if (xt == CUDA_R_16F) dotex_kernel<<<1, 256, 0, s>>>(nn, (const __half *)x, incx, (const __half *)y, incy, acc);
  else if (xt == CUDA_R_16BF)
    dotex_kernel<<<1, 256, 0, s>>>(nn, (const __nv_bfloat16 *)x, incx, (const __nv_bfloat16 *)y, incy, acc);
  else dotex_kernel<<<1, 256, 0, s>>>(nn, (const float *)x, incx, (const float *)y, incy, acc);
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  bool device = mode_of(h) == CUBLAS_POINTER_MODE_DEVICE;
  size_t rsz = rt == CUDA_R_32F ? 4 : 2;
  void *dst = result, *tmp = nullptr;
  if (!device) { if (cudaMalloc(&tmp, rsz) != cudaSuccess) { cudaFree(acc); return CUBLAS_STATUS_ALLOC_FAILED; } dst = tmp; }
  if (rt == CUDA_R_16F) store_kernel<<<1, 1, 0, s>>>(acc, (__half *)dst);
  else if (rt == CUDA_R_16BF) store_kernel<<<1, 1, 0, s>>>(acc, (__nv_bfloat16 *)dst);
  else store_kernel<<<1, 1, 0, s>>>(acc, (float *)dst);
  if (cudaGetLastError() != cudaSuccess) st = CUBLAS_STATUS_EXECUTION_FAILED;
  if (!device && st == CUBLAS_STATUS_SUCCESS &&
      (cudaStreamSynchronize(s) != cudaSuccess || cudaMemcpy(result, tmp, rsz, cudaMemcpyDeviceToHost) != cudaSuccess))
    st = CUBLAS_STATUS_EXECUTION_FAILED;
  if (device) cudaStreamSynchronize(s);  // acc is freed below
  cudaFree(acc);
  if (tmp) cudaFree(tmp);
  return st;
}
}
