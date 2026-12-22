// Placeholder for cuBLAS entry points libtorch_cuda references that TinyGPU does
// not implement. TRSM, batched LU, batched QR and least squares are now in
// blas_solve.cu, so the list is empty. Kept free of cuBLAS headers so the
// placeholder signatures do not clash: each returns CUBLAS_STATUS_NOT_SUPPORTED
// (15), which PyTorch reports as an error for that operation.
// ---- Not supported on this GPU stand-in ----
#define NS(name) int name(void) { return 15; }
  
  
