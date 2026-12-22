// cuBLASLt for the macOS TinyGPU cuBLAS: the subset PyTorch 2.8 uses
// (aten/src/ATen/cuda/CUDABlas.cpp gemm_and_bias, *_internal_cublaslt).
// Descriptors store their attributes; cublasLtMatmul runs
// cublasGemmStridedBatchedEx / Dgemm on an internal cuBLAS handle bound to the
// caller's stream, then a small kernel applies the epilogue (bias per output
// row, ReLU, tanh-GELU). FP8 scaling and gradient epilogues: NOT_SUPPORTED.
// The API names are defined in lt_api.c (cublasLt.h declares them
// __host__ __device__ under CUDA); these are the tinyblaslt_* bodies.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
struct Desc {
  cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
  cudaDataType_t scale = CUDA_R_32F;
  int32_t transa = CUBLAS_OP_N, transb = CUBLAS_OP_N;
  uint32_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  const void *bias = nullptr;
  int32_t bias_type = -1;  // -1: same as D
  int64_t bias_batch_stride = 0;
  int32_t pointer_mode = CUBLASLT_POINTER_MODE_HOST;
  bool scaled = false;     // FP8 A/B/D scale pointers set
};
struct Layout {
  cudaDataType_t type = CUDA_R_32F;
  uint64_t rows = 0, cols = 0;
  int64_t ld = 0;
  int32_t batch = 1;
  int64_t stride = 0;
  int32_t order = CUBLASLT_ORDER_COL;
};
struct Pref { uint64_t max_workspace = 0; };

template <class T> bool get(const void *buf, size_t n, T *out) {
  if (!buf || n != sizeof(T)) return false;
  std::memcpy(out, buf, sizeof(T));
  return true;
}
size_t elsize(cudaDataType_t t) {
  switch (t) {
  case CUDA_R_64F: return 8;
  case CUDA_R_32F: return 4;
  case CUDA_R_16F: case CUDA_R_16BF: return 2;
  default: return 0;
  }
}

// ---- epilogue ----
template <class T> __device__ inline float ld(const T *p) { return (float)*p; }
template <> __device__ inline float ld(const __half *p) { return __half2float(*p); }
template <> __device__ inline float ld(const __nv_bfloat16 *p) { return __bfloat162float(*p); }
template <class T> __device__ inline void st(T *p, float v) { *p = (T)v; }
template <> __device__ inline void st(__half *p, float v) { *p = __float2half(v); }
template <> __device__ inline void st(__nv_bfloat16 *p, float v) { *p = __float2bfloat16(v); }

template <class Acc> __device__ inline Acc act(Acc v, int kind) {
  if (kind == 1) return v > Acc(0) ? v : Acc(0);  // ReLU
  if (kind == 2) {                                   // GELU, tanh approximation (cuBLASLt)
    const Acc c = Acc(0.7978845608028654), a = Acc(0.044715);
    return Acc(0.5) * v * (Acc(1) + tanh(c * (v + a * v * v * v)));
  }
  return v;
}
template <class TD, class TB>
__global__ void epilogue_kernel(TD *D, long long ldd, long long sd, uint64_t m, uint64_t n,
                                int batch, const TB *bias, long long sbias, int kind) {
  long long total = (long long)m * n * batch;
  for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    long long i = idx % m, j = (idx / m) % n, b = idx / (m * n);
    TD *p = D + b * sd + i + j * ldd;
    float v = ld(p);
    if (bias) v += ld(bias + b * sbias + i);
    st(p, act(v, kind));
  }
}
template <class TB>
__global__ void epilogue_kernel_f64(double *D, long long ldd, long long sd, uint64_t m,
                                    uint64_t n, int batch, const TB *bias, long long sbias,
                                    int kind) {
  long long total = (long long)m * n * batch;
  for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * blockDim.x) {
    long long i = idx % m, j = (idx / m) % n, b = idx / (m * n);
    double *p = D + b * sd + i + j * ldd;
    double v = *p;
    if (bias) v += (double)bias[b * sbias + i];
    *p = act(v, kind);
  }
}

template <class TD, class TB>
cudaError_t launch_ep(void *D, const Layout &L, const void *bias, long long sbias, int kind,
                      cudaStream_t s) {
  long long total = (long long)L.rows * L.cols * L.batch;
  int blocks = (int)((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
  if (blocks < 1) blocks = 1;
  epilogue_kernel<TD, TB><<<blocks, 256, 0, s>>>((TD *)D, L.ld, L.stride, L.rows, L.cols,
                                                 L.batch, (const TB *)bias, sbias, kind);
  return cudaGetLastError();
}

cublasStatus_t run_epilogue(const Desc &d, void *D, const Layout &L, cudaStream_t s) {
  int kind;
  bool use_bias;
  switch (d.epilogue) {
  case CUBLASLT_EPILOGUE_DEFAULT: return CUBLAS_STATUS_SUCCESS;
  case CUBLASLT_EPILOGUE_BIAS: kind = 0; use_bias = true; break;
  case CUBLASLT_EPILOGUE_RELU: kind = 1; use_bias = false; break;
  case CUBLASLT_EPILOGUE_RELU_BIAS: kind = 1; use_bias = true; break;
  case CUBLASLT_EPILOGUE_GELU: kind = 2; use_bias = false; break;
  case CUBLASLT_EPILOGUE_GELU_BIAS: kind = 2; use_bias = true; break;
  default: return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  if (use_bias && !d.bias) return CUBLAS_STATUS_INVALID_VALUE;
  const void *bias = use_bias ? d.bias : nullptr;
  cudaDataType_t bt = d.bias_type < 0 ? L.type : (cudaDataType_t)d.bias_type;
  cudaError_t e;
  if (L.type == CUDA_R_64F) {
    if (bt != CUDA_R_64F) return CUBLAS_STATUS_NOT_SUPPORTED;
    long long total = (long long)L.rows * L.cols * L.batch;
    int blocks = (int)((total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096);
    epilogue_kernel_f64<double><<<blocks < 1 ? 1 : blocks, 256, 0, s>>>(
        (double *)D, L.ld, L.stride, L.rows, L.cols, L.batch, (const double *)bias,
        d.bias_batch_stride, kind);
    e = cudaGetLastError();
  } else if (L.type == CUDA_R_32F && bt == CUDA_R_32F) e = launch_ep<float, float>(D, L, bias, d.bias_batch_stride, kind, s);
  else if (L.type == CUDA_R_32F && bt == CUDA_R_16F) e = launch_ep<float, __half>(D, L, bias, d.bias_batch_stride, kind, s);
  else if (L.type == CUDA_R_32F && bt == CUDA_R_16BF) e = launch_ep<float, __nv_bfloat16>(D, L, bias, d.bias_batch_stride, kind, s);
  else if (L.type == CUDA_R_16F && bt == CUDA_R_16F) e = launch_ep<__half, __half>(D, L, bias, d.bias_batch_stride, kind, s);
  else if (L.type == CUDA_R_16F && bt == CUDA_R_32F) e = launch_ep<__half, float>(D, L, bias, d.bias_batch_stride, kind, s);
  else if (L.type == CUDA_R_16BF && bt == CUDA_R_16BF) e = launch_ep<__nv_bfloat16, __nv_bfloat16>(D, L, bias, d.bias_batch_stride, kind, s);
  else if (L.type == CUDA_R_16BF && bt == CUDA_R_32F) e = launch_ep<__nv_bfloat16, float>(D, L, bias, d.bias_batch_stride, kind, s);
  else return CUBLAS_STATUS_NOT_SUPPORTED;
  return e == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

bool is_zero_scalar(const void *p, cudaDataType_t t) {
  switch (t) {
  case CUDA_R_64F: return *(const double *)p == 0.0;
  case CUDA_R_32F: return *(const float *)p == 0.f;
  case CUDA_R_16F: return __half2float(*(const __half *)p) == 0.f;
  default: return false;
  }
}
} // namespace

extern "C" {
// A cuBLASLt handle is a cuBLAS handle, as in NVIDIA's libraries: PyTorch
// passes its cuBLAS handle wherever cuBLASLt wants one
// (getCurrentCUDABlasLtHandle aliases getCurrentCUDABlasHandle on CUDA).
cublasStatus_t tinyblaslt_Create(cublasLtHandle_t *out) {
  if (!out) return CUBLAS_STATUS_INVALID_VALUE;
  return cublasCreate_v2((cublasHandle_t *)out);
}
cublasStatus_t tinyblaslt_Destroy(cublasLtHandle_t lh) {
  if (!lh) return CUBLAS_STATUS_NOT_INITIALIZED;
  return cublasDestroy_v2((cublasHandle_t)lh);
}
cublasStatus_t tinyblaslt_MatmulDescCreate(cublasLtMatmulDesc_t *out, cublasComputeType_t c, cudaDataType_t s) {
  if (!out) return CUBLAS_STATUS_INVALID_VALUE;
  auto *d = new (std::nothrow) Desc;
  if (!d) return CUBLAS_STATUS_ALLOC_FAILED;
  d->compute = c; d->scale = s;
  *out = (cublasLtMatmulDesc_t)d;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t tinyblaslt_MatmulDescDestroy(cublasLtMatmulDesc_t d) { delete (Desc *)d; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t tinyblaslt_MatmulDescSetAttribute(cublasLtMatmulDesc_t dd, cublasLtMatmulDescAttributes_t a,
                                                 const void *buf, size_t n) {
  auto *d = (Desc *)dd;
  if (!d) return CUBLAS_STATUS_NOT_INITIALIZED;
  bool ok = true;
  switch (a) {
  case CUBLASLT_MATMUL_DESC_TRANSA: ok = get(buf, n, &d->transa); break;
  case CUBLASLT_MATMUL_DESC_TRANSB: ok = get(buf, n, &d->transb); break;
  case CUBLASLT_MATMUL_DESC_EPILOGUE: ok = get(buf, n, &d->epilogue); break;
  case CUBLASLT_MATMUL_DESC_BIAS_POINTER: ok = get(buf, n, &d->bias); break;
  case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: ok = get(buf, n, &d->bias_type); break;
  case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: ok = get(buf, n, &d->bias_batch_stride); break;
  case CUBLASLT_MATMUL_DESC_POINTER_MODE: ok = get(buf, n, &d->pointer_mode); break;
  case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: ok = get(buf, n, &d->compute); break;
  case CUBLASLT_MATMUL_DESC_SCALE_TYPE: ok = get(buf, n, &d->scale); break;
  case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:
  case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
  case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER: {
    const void *p = nullptr;
    ok = get(buf, n, &p);
    if (p) d->scaled = true;
    break;
  }
  default: break;  // fast accumulation, SM count target, ...: accepted, no effect
  }
  return ok ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}
cublasStatus_t tinyblaslt_MatrixLayoutCreate(cublasLtMatrixLayout_t *out, cudaDataType t, uint64_t rows,
                                             uint64_t cols, int64_t ld) {
  if (!out) return CUBLAS_STATUS_INVALID_VALUE;
  auto *l = new (std::nothrow) Layout;
  if (!l) return CUBLAS_STATUS_ALLOC_FAILED;
  l->type = t; l->rows = rows; l->cols = cols; l->ld = ld;
  *out = (cublasLtMatrixLayout_t)l;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t tinyblaslt_MatrixLayoutDestroy(cublasLtMatrixLayout_t l) { delete (Layout *)l; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t tinyblaslt_MatrixLayoutSetAttribute(cublasLtMatrixLayout_t ll, cublasLtMatrixLayoutAttribute_t a,
                                                   const void *buf, size_t n) {
  auto *l = (Layout *)ll;
  if (!l) return CUBLAS_STATUS_NOT_INITIALIZED;
  bool ok = true;
  switch (a) {
  case CUBLASLT_MATRIX_LAYOUT_TYPE: { uint32_t t; ok = get(buf, n, &t); l->type = (cudaDataType_t)t; break; }
  case CUBLASLT_MATRIX_LAYOUT_ORDER: ok = get(buf, n, &l->order); break;
  case CUBLASLT_MATRIX_LAYOUT_ROWS: ok = get(buf, n, &l->rows); break;
  case CUBLASLT_MATRIX_LAYOUT_COLS: ok = get(buf, n, &l->cols); break;
  case CUBLASLT_MATRIX_LAYOUT_LD: ok = get(buf, n, &l->ld); break;
  case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: ok = get(buf, n, &l->batch); break;
  case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: ok = get(buf, n, &l->stride); break;
  default: break;
  }
  return ok ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}
cublasStatus_t tinyblaslt_MatmulPreferenceCreate(cublasLtMatmulPreference_t *out) {
  if (!out) return CUBLAS_STATUS_INVALID_VALUE;
  auto *p = new (std::nothrow) Pref;
  if (!p) return CUBLAS_STATUS_ALLOC_FAILED;
  *out = (cublasLtMatmulPreference_t)p;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t tinyblaslt_MatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { delete (Pref *)p; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t tinyblaslt_MatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pp,
                                                       cublasLtMatmulPreferenceAttributes_t a, const void *buf,
                                                       size_t n) {
  auto *p = (Pref *)pp;
  if (!p) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (a == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES && !get(buf, n, &p->max_workspace))
    return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;  // alignment, reduction scheme: accepted
}
cublasStatus_t tinyblaslt_MatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
                                                 cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B,
                                                 cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D,
                                                 cublasLtMatmulPreference_t p, int requested,
                                                 cublasLtMatmulHeuristicResult_t results[], int *returned) {
  if (!h || !d || !A || !B || !C || !D || !returned) return CUBLAS_STATUS_INVALID_VALUE;
  *returned = 0;
  const Desc &dd = *(Desc *)d;
  if (dd.scaled) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (requested < 1 || !results) return CUBLAS_STATUS_INVALID_VALUE;
  std::memset(&results[0], 0, sizeof(results[0]));
  results[0].workspaceSize = 0;
  results[0].state = CUBLAS_STATUS_SUCCESS;
  results[0].wavesCount = 1.f;
  *returned = 1;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t tinyblaslt_Matmul(cublasLtHandle_t lh, cublasLtMatmulDesc_t dd, const void *alpha, const void *A,
                                 cublasLtMatrixLayout_t Al, const void *B, cublasLtMatrixLayout_t Bl,
                                 const void *beta, const void *C, cublasLtMatrixLayout_t Cl, void *D,
                                 cublasLtMatrixLayout_t Dl, const cublasLtMatmulAlgo_t *algo, void *ws,
                                 size_t wsz, cudaStream_t stream) {
  cublasHandle_t h = (cublasHandle_t)lh;
  if (!h || !dd || !Al || !Bl || !Cl || !Dl || !alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
  const Desc &d = *(Desc *)dd;
  const Layout &La = *(Layout *)Al, &Lb = *(Layout *)Bl, &Lc = *(Layout *)Cl, &Ld = *(Layout *)Dl;
  if (d.scaled) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (La.order != CUBLASLT_ORDER_COL || Lb.order != CUBLASLT_ORDER_COL ||
      Lc.order != CUBLASLT_ORDER_COL || Ld.order != CUBLASLT_ORDER_COL)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  const cublasOperation_t ta = (cublasOperation_t)d.transa, tb = (cublasOperation_t)d.transb;
  const uint64_t m = Ld.rows, n = Ld.cols, k = ta == CUBLAS_OP_N ? La.cols : La.rows;
  const int batch = Ld.batch > 0 ? Ld.batch : 1;
  if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX) return CUBLAS_STATUS_NOT_SUPPORTED;
  // Host scalars unless the descriptor says device.
  alignas(8) unsigned char al[8], be[8];
  size_t ss = elsize(d.scale);
  if (!ss) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (d.pointer_mode == CUBLASLT_POINTER_MODE_DEVICE) {
    if (cudaMemcpy(al, alpha, ss, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(be, beta, ss, cudaMemcpyDeviceToHost) != cudaSuccess)
      return CUBLAS_STATUS_EXECUTION_FAILED;
  } else if (d.pointer_mode == CUBLASLT_POINTER_MODE_HOST) {
    std::memcpy(al, alpha, ss);
    std::memcpy(be, beta, ss);
  } else {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  // The handle is the caller's: run on the requested stream and math mode,
  // then restore both.
  cudaStream_t prev_stream = nullptr;
  cublasMath_t prev_math = CUBLAS_DEFAULT_MATH;
  cublasGetStream_v2(h, &prev_stream);
  cublasGetMathMode(h, &prev_math);
  cublasSetStream_v2(h, stream);
  cublasSetMathMode(h, d.compute == CUBLAS_COMPUTE_32F_FAST_TF32 ? CUBLAS_TF32_TENSOR_OP_MATH
                                                                 : CUBLAS_DEFAULT_MATH);
  struct Restore {
    cublasHandle_t h; cudaStream_t s; cublasMath_t m;
    ~Restore() { cublasSetStream_v2(h, s); cublasSetMathMode(h, m); }
  } restore{h, prev_stream, prev_math};
  // D = alpha op(A) op(B) + beta C: bring C into D first when they differ.
  if (C != D && !is_zero_scalar(be, d.scale)) {
    size_t es = elsize(Ld.type);
    if (!es || Lc.type != Ld.type) return CUBLAS_STATUS_NOT_SUPPORTED;
    for (int b = 0; b < batch; ++b)
      if (cudaMemcpy2DAsync((char *)D + b * Ld.stride * es, Ld.ld * es,
                            (const char *)C + b * Lc.stride * es, Lc.ld * es, m * es, n,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
        return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  cublasStatus_t s;
  if (La.type == CUDA_R_64F) {
    if (Lb.type != CUDA_R_64F || Ld.type != CUDA_R_64F) return CUBLAS_STATUS_NOT_SUPPORTED;
    s = cublasDgemmStridedBatched(h, ta, tb, (int)m, (int)n, (int)k, (const double *)al,
                                  (const double *)A, (int)La.ld, La.stride, (const double *)B,
                                  (int)Lb.ld, Lb.stride, (const double *)be, (double *)D,
                                  (int)Ld.ld, Ld.stride, batch);
  } else {
    s = cublasGemmStridedBatchedEx(h, ta, tb, (int)m, (int)n, (int)k, al, A, La.type, (int)La.ld,
                                   La.stride, B, Lb.type, (int)Lb.ld, Lb.stride, be, D, Ld.type,
                                   (int)Ld.ld, Ld.stride, batch, d.compute, CUBLAS_GEMM_DEFAULT);
  }
  if (s != CUBLAS_STATUS_SUCCESS) return s;
  return run_epilogue(d, D, Ld, stream);
}
}
