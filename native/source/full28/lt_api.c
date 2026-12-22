// cuBLASLt names for cublaslt.cu (cublasLt.h declares them __host__ __device__
// under CUDA, so the definitions live in this plain C file).
#include <cublasLt.h>

cublasStatus_t tinyblaslt_Create(cublasLtHandle_t *out);
cublasStatus_t cublasLtCreate(cublasLtHandle_t *out) { return tinyblaslt_Create(out); }
cublasStatus_t tinyblaslt_Destroy(cublasLtHandle_t lh);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t lh) { return tinyblaslt_Destroy(lh); }
cublasStatus_t tinyblaslt_MatmulDescCreate(cublasLtMatmulDesc_t *out, cublasComputeType_t c, cudaDataType_t s);
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *out, cublasComputeType_t c, cudaDataType_t s) { return tinyblaslt_MatmulDescCreate(out, c, s); }
cublasStatus_t tinyblaslt_MatmulDescDestroy(cublasLtMatmulDesc_t d);
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) { return tinyblaslt_MatmulDescDestroy(d); }
cublasStatus_t tinyblaslt_MatmulDescSetAttribute(cublasLtMatmulDesc_t dd, cublasLtMatmulDescAttributes_t a, const void *buf, size_t n);
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t dd, cublasLtMatmulDescAttributes_t a, const void *buf, size_t n) { return tinyblaslt_MatmulDescSetAttribute(dd, a, buf, n); }
cublasStatus_t tinyblaslt_MatrixLayoutCreate(cublasLtMatrixLayout_t *out, cudaDataType t, uint64_t rows, uint64_t cols, int64_t ld);
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *out, cudaDataType t, uint64_t rows, uint64_t cols, int64_t ld) { return tinyblaslt_MatrixLayoutCreate(out, t, rows, cols, ld); }
cublasStatus_t tinyblaslt_MatrixLayoutDestroy(cublasLtMatrixLayout_t l);
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) { return tinyblaslt_MatrixLayoutDestroy(l); }
cublasStatus_t tinyblaslt_MatrixLayoutSetAttribute(cublasLtMatrixLayout_t ll, cublasLtMatrixLayoutAttribute_t a, const void *buf, size_t n);
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t ll, cublasLtMatrixLayoutAttribute_t a, const void *buf, size_t n) { return tinyblaslt_MatrixLayoutSetAttribute(ll, a, buf, n); }
cublasStatus_t tinyblaslt_MatmulPreferenceCreate(cublasLtMatmulPreference_t *out);
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *out) { return tinyblaslt_MatmulPreferenceCreate(out); }
cublasStatus_t tinyblaslt_MatmulPreferenceDestroy(cublasLtMatmulPreference_t p);
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { return tinyblaslt_MatmulPreferenceDestroy(p); }
cublasStatus_t tinyblaslt_MatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pp, cublasLtMatmulPreferenceAttributes_t a, const void *buf, size_t n);
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pp, cublasLtMatmulPreferenceAttributes_t a, const void *buf, size_t n) { return tinyblaslt_MatmulPreferenceSetAttribute(pp, a, buf, n); }
cublasStatus_t tinyblaslt_MatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d, cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B, cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D, cublasLtMatmulPreference_t p, int requested, cublasLtMatmulHeuristicResult_t results[], int *returned);
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d, cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B, cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D, cublasLtMatmulPreference_t p, int requested, cublasLtMatmulHeuristicResult_t results[], int *returned) { return tinyblaslt_MatmulAlgoGetHeuristic(h, d, A, B, C, D, p, requested, results, returned); }
cublasStatus_t tinyblaslt_Matmul(cublasLtHandle_t lh, cublasLtMatmulDesc_t dd, const void *alpha, const void *A, cublasLtMatrixLayout_t Al, const void *B, cublasLtMatrixLayout_t Bl, const void *beta, const void *C, cublasLtMatrixLayout_t Cl, void *D, cublasLtMatrixLayout_t Dl, const cublasLtMatmulAlgo_t *algo, void *ws, size_t wsz, cudaStream_t stream);
cublasStatus_t cublasLtMatmul(cublasLtHandle_t lh, cublasLtMatmulDesc_t dd, const void *alpha, const void *A, cublasLtMatrixLayout_t Al, const void *B, cublasLtMatrixLayout_t Bl, const void *beta, const void *C, cublasLtMatrixLayout_t Cl, void *D, cublasLtMatrixLayout_t Dl, const cublasLtMatmulAlgo_t *algo, void *ws, size_t wsz, cudaStream_t stream) { return tinyblaslt_Matmul(lh, dd, alpha, A, Al, B, Bl, beta, C, Cl, D, Dl, algo, ws, wsz, stream); }
