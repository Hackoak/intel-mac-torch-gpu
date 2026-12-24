// The CUDA driver API calls PyTorch's NVRTC users make, over tinycudart and tinynv (P2.7 27-H).
//
// libcaffe2_nvrtc (TorchScript's GPU fuser, jiterator, inductor's launcher) loads compiled code with cuModuleLoadData
// and runs it with cuLaunchKernel. Modules are tinynv modules: a cubin directly, PTX through the compiler VM's ptxas
// (tinyjit.h), the first cubin of a fatbin. Launches marshal kernelParams into the cubin's parameter layout, exactly as
// cudaLaunchKernel does, and go into a capture when their stream is being captured. Contexts are the runtime's
// devices: one primary context per device, current when the runtime's device is. Memory and stream calls forward to
// the runtime. Everything else in the driver API stays the generated stub (cuda_stub.c), which reports
// CUDA_ERROR_NOT_SUPPORTED.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <pthread.h>

#include "tinyjit.h"
#include "tinynv.h"

extern tinynv_device_t tinycudart_device_on(int ord);
extern tinynv_stream_t tinycudart_default_stream(void);
extern int tinycudart_capturing_nv(tinynv_stream_t s);
extern cudaError_t tinycudart_capture_launch(tinynv_kernel_t k, const char *name, unsigned gx, unsigned gy,
                                             unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                             const void *params, size_t plen);
extern void tinycudart_capture_offstream(const char *what, tinynv_stream_t s);
extern void tinycudart_count_launch(const char *name);

static CUresult from_rt(cudaError_t e) {
  switch (e) {
  case cudaSuccess: return CUDA_SUCCESS;
  case cudaErrorInvalidValue: return CUDA_ERROR_INVALID_VALUE;
  case cudaErrorMemoryAllocation: return CUDA_ERROR_OUT_OF_MEMORY;
  case cudaErrorInitializationError: return CUDA_ERROR_NOT_INITIALIZED;
  case cudaErrorNoDevice: return CUDA_ERROR_NO_DEVICE;
  case cudaErrorInvalidDevice: return CUDA_ERROR_INVALID_DEVICE;
  case cudaErrorInvalidResourceHandle: return CUDA_ERROR_INVALID_HANDLE;
  case cudaErrorNotReady: return CUDA_ERROR_NOT_READY;
  case cudaErrorNotSupported: return CUDA_ERROR_NOT_SUPPORTED;
  case cudaErrorStreamCaptureUnsupported: return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
  case cudaErrorStreamCaptureInvalidated: return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
  default: return CUDA_ERROR_UNKNOWN;
  }
}
static tinynv_stream_t nvs(CUstream s) {
  return (uintptr_t)s > 2 ? (tinynv_stream_t)s : tinycudart_default_stream();   // 0 legacy, 1, 2 per-thread
}

// ---- errors -------------------------------------------------------------------------------------------------------
static const struct { CUresult r; const char *name, *text; } ERRS[] = {
  {CUDA_SUCCESS, "CUDA_SUCCESS", "no error"},
  {CUDA_ERROR_INVALID_VALUE, "CUDA_ERROR_INVALID_VALUE", "invalid argument"},
  {CUDA_ERROR_OUT_OF_MEMORY, "CUDA_ERROR_OUT_OF_MEMORY", "out of memory"},
  {CUDA_ERROR_NOT_INITIALIZED, "CUDA_ERROR_NOT_INITIALIZED", "initialization error"},
  {CUDA_ERROR_NO_DEVICE, "CUDA_ERROR_NO_DEVICE", "no CUDA-capable device is detected"},
  {CUDA_ERROR_INVALID_DEVICE, "CUDA_ERROR_INVALID_DEVICE", "invalid device ordinal"},
  {CUDA_ERROR_INVALID_IMAGE, "CUDA_ERROR_INVALID_IMAGE", "device kernel image is invalid"},
  {CUDA_ERROR_INVALID_CONTEXT, "CUDA_ERROR_INVALID_CONTEXT", "invalid device context"},
  {CUDA_ERROR_NO_BINARY_FOR_GPU, "CUDA_ERROR_NO_BINARY_FOR_GPU", "no kernel image is available for execution on the device"},
  {CUDA_ERROR_INVALID_PTX, "CUDA_ERROR_INVALID_PTX", "a PTX JIT compilation failed"},
  {CUDA_ERROR_INVALID_SOURCE, "CUDA_ERROR_INVALID_SOURCE", "device kernel image is invalid"},
  {CUDA_ERROR_FILE_NOT_FOUND, "CUDA_ERROR_FILE_NOT_FOUND", "file not found"},
  {CUDA_ERROR_INVALID_HANDLE, "CUDA_ERROR_INVALID_HANDLE", "invalid resource handle"},
  {CUDA_ERROR_NOT_FOUND, "CUDA_ERROR_NOT_FOUND", "named symbol not found"},
  {CUDA_ERROR_NOT_READY, "CUDA_ERROR_NOT_READY", "device not ready"},
  {CUDA_ERROR_LAUNCH_FAILED, "CUDA_ERROR_LAUNCH_FAILED", "unspecified launch failure"},
  {CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES", "too many resources requested for launch"},
  {CUDA_ERROR_NOT_SUPPORTED, "CUDA_ERROR_NOT_SUPPORTED", "operation not supported"},
  {CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED", "operation not permitted when stream is capturing"},
  {CUDA_ERROR_STREAM_CAPTURE_INVALIDATED, "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED", "operation failed due to a previous error during capture"},
  {CUDA_ERROR_UNKNOWN, "CUDA_ERROR_UNKNOWN", "unknown error"},
};
CUresult cuGetErrorString(CUresult e, const char **s) {
  if (!s) return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < sizeof ERRS / sizeof *ERRS; i++) if (ERRS[i].r == e) { *s = ERRS[i].text; return CUDA_SUCCESS; }
  *s = NULL;
  return CUDA_ERROR_INVALID_VALUE;
}
CUresult cuGetErrorName(CUresult e, const char **s) {
  if (!s) return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < sizeof ERRS / sizeof *ERRS; i++) if (ERRS[i].r == e) { *s = ERRS[i].name; return CUDA_SUCCESS; }
  *s = NULL;
  return CUDA_ERROR_INVALID_VALUE;
}

// ---- initialisation, devices, contexts ----------------------------------------------------------------------------
CUresult cuInit(unsigned flags) {
  if (flags) return CUDA_ERROR_INVALID_VALUE;
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;
}
CUresult cuDriverGetVersion(int *v) {
  if (!v) return CUDA_ERROR_INVALID_VALUE;
  *v = 12080;
  return CUDA_SUCCESS;
}
CUresult cuDeviceGetCount(int *n) { return n ? from_rt(cudaGetDeviceCount(n)) : CUDA_ERROR_INVALID_VALUE; }
CUresult cuDeviceGet(CUdevice *d, int ordinal) {
  int n = 0;
  if (!d) return CUDA_ERROR_INVALID_VALUE;
  cudaGetDeviceCount(&n);
  if (ordinal < 0 || ordinal >= n) return CUDA_ERROR_INVALID_DEVICE;
  *d = ordinal;
  return CUDA_SUCCESS;
}
CUresult cuDeviceGetName(char *name, int len, CUdevice d) {
  struct cudaDeviceProp p;
  if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = from_rt(cudaGetDeviceProperties(&p, d));
  if (r == CUDA_SUCCESS) snprintf(name, (size_t)len, "%s", p.name);
  return r;
}
CUresult cuDeviceTotalMem(size_t *bytes, CUdevice d) {
  struct cudaDeviceProp p;
  if (!bytes) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = from_rt(cudaGetDeviceProperties(&p, d));
  if (r == CUDA_SUCCESS) *bytes = p.totalGlobalMem;
  return r;
}
// CUdevice_attribute and cudaDeviceAttr number the same attributes the same way.
CUresult cuDeviceGetAttribute(int *v, CUdevice_attribute a, CUdevice d) {
  return v ? from_rt(cudaDeviceGetAttribute(v, (enum cudaDeviceAttr)a, d)) : CUDA_ERROR_INVALID_VALUE;
}

struct CUctx_st { int magic, dev; };
#define CTX_MAGIC 0x63747831
static struct CUctx_st g_ctx[TINYNV_MAX_DEVICES];
static _Thread_local CUcontext t_stack[16];
static _Thread_local int t_depth;
static CUcontext ctx_of(int dev) {
  if (dev < 0 || dev >= TINYNV_MAX_DEVICES) return NULL;
  g_ctx[dev].magic = CTX_MAGIC, g_ctx[dev].dev = dev;
  return &g_ctx[dev];
}
static int ctx_ok(CUcontext c) { return c && c->magic == CTX_MAGIC; }
CUresult cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) {
  if (!c) return CUDA_ERROR_INVALID_VALUE;
  if (cuDeviceGet(&d, d) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_DEVICE;
  *c = ctx_of(d);
  return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice d) { return cuDeviceGet(&d, d); }
CUresult cuDevicePrimaryCtxReset(CUdevice d) { return cuDeviceGet(&d, d); }
CUresult cuDevicePrimaryCtxSetFlags(CUdevice d, unsigned flags) { (void)flags; return cuDeviceGet(&d, d); }
CUresult cuDevicePrimaryCtxGetState(CUdevice d, unsigned *flags, int *active) {
  if (!flags || !active) return CUDA_ERROR_INVALID_VALUE;
  if (cuDeviceGet(&d, d) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_DEVICE;
  *flags = 0, *active = 1;   // the runtime brings a device up on first use, as the primary context it shares
  return CUDA_SUCCESS;
}
CUresult cuCtxGetCurrent(CUcontext *c) {
  if (!c) return CUDA_ERROR_INVALID_VALUE;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
  *c = ctx_of(dev);
  return CUDA_SUCCESS;
}
CUresult cuCtxSetCurrent(CUcontext c) {
  if (!c) return CUDA_SUCCESS;
  if (!ctx_ok(c)) return CUDA_ERROR_INVALID_CONTEXT;
  return from_rt(cudaSetDevice(c->dev));
}
CUresult cuCtxPushCurrent(CUcontext c) {
  if (!ctx_ok(c)) return CUDA_ERROR_INVALID_CONTEXT;
  if (t_depth == 16) return CUDA_ERROR_INVALID_VALUE;
  CUcontext cur; cuCtxGetCurrent(&cur);
  t_stack[t_depth++] = cur;
  return cuCtxSetCurrent(c);
}
CUresult cuCtxPopCurrent(CUcontext *c) {
  CUcontext cur; cuCtxGetCurrent(&cur);
  if (c) *c = cur;
  if (!t_depth) return CUDA_ERROR_INVALID_CONTEXT;
  return cuCtxSetCurrent(t_stack[--t_depth]);
}
CUresult cuCtxGetDevice(CUdevice *d) {
  int dev = 0;
  if (!d) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = from_rt(cudaGetDevice(&dev));
  *d = dev;
  return r;
}
CUresult cuCtxSynchronize(void) { return from_rt(cudaDeviceSynchronize()); }

// ---- modules ------------------------------------------------------------------------------------------------------
struct CUmod_st { int magic, dev; tinynv_module_t m; };
struct CUfunc_st { int magic; tinynv_kernel_t k; char *name; int max_dyn; struct CUmod_st *mod; };
#define MOD_MAGIC 0x6d6f6431
#define FN_MAGIC 0x666e6331
static char g_last_log[8192];   // the last JIT log, for CU_JIT_ERROR_LOG_BUFFER callers and for errors

static size_t elf_size(const unsigned char *e) {
  uint64_t shoff, phoff; uint16_t shent, shnum, phent, phnum;
  memcpy(&phoff, e + 0x20, 8); memcpy(&shoff, e + 0x28, 8);
  memcpy(&phent, e + 0x36, 2); memcpy(&phnum, e + 0x38, 2);
  memcpy(&shent, e + 0x3a, 2); memcpy(&shnum, e + 0x3c, 2);
  uint64_t a = shoff + (uint64_t)shent * shnum, b = phoff + (uint64_t)phent * phnum;
  return (size_t)(a > b ? a : b);
}
// The image a caller hands over, as a cubin: an ELF as it is, PTX through ptxas, a fatbin's first sm cubin.
static CUresult image_cubin(const void *image, tj_buf *owned, const void **cubin, size_t *len) {
  const unsigned char *p = image;
  uint32_t magic;
  memcpy(&magic, p, 4);
  if (magic == 0x466243b1) {                       // a fatbin wrapper: {magic, version, data, filename}
    const void *data;
    memcpy(&data, p + 8, sizeof data);
    return data ? image_cubin(data, owned, cubin, len) : CUDA_ERROR_INVALID_IMAGE;
  }
  if (!memcmp(p, "\177ELF", 4) && p[4] == 2) { *cubin = p; *len = elf_size(p); return CUDA_SUCCESS; }
  if (magic == 0xBA55ED50) {                        // fatbin: header {magic, u16 version, u16 header size, u64 size}
    uint64_t fsize; uint16_t hsize;
    memcpy(&hsize, p + 6, 2); memcpy(&fsize, p + 8, 8);
    for (uint64_t i = hsize; i + 64 < hsize + fsize; i++)
      if (!memcmp(p + i, "\177ELF", 4) && p[i + 4] == 2) { *cubin = p + i; *len = elf_size(p + i); return CUDA_SUCCESS; }
    return CUDA_ERROR_NO_BINARY_FOR_GPU;            // only PTX, or compressed entries
  }
  const char *t = image;                            // PTX text
  size_t n = strnlen(t, 64u << 20);
  if (n && (strstr(t, ".version") || strstr(t, ".target"))) {
    tj_buf log = {0};
    int rc = tj_ptx_to_cubin(t, n, 86, owned, &log);
    snprintf(g_last_log, sizeof g_last_log, "%s", log.p ? log.p : "");
    free(log.p);
    if (rc) return CUDA_ERROR_INVALID_PTX;
    *cubin = owned->p; *len = owned->n;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_IMAGE;
}
static CUresult load(CUmodule *out, const void *image) {
  if (!out || !image) return CUDA_ERROR_INVALID_VALUE;
  cudaFree(0);                                      // the runtime's device session, as the driver's context
  int dev = 0;
  cudaGetDevice(&dev);
  tj_buf owned = {0};
  const void *cubin; size_t len;
  CUresult r = image_cubin(image, &owned, &cubin, &len);
  if (r != CUDA_SUCCESS) { free(owned.p); return r; }
  struct CUmod_st *m = calloc(1, sizeof *m);
  if (!m) { free(owned.p); return CUDA_ERROR_OUT_OF_MEMORY; }
  tinynv_status_t st = tinynv_module_load(tinycudart_device_on(dev), cubin, len, &m->m);
  free(owned.p);
  if (st != TINYNV_OK) { free(m); return st == TINYNV_ERR_OOM ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_ERROR_INVALID_IMAGE; }
  m->magic = MOD_MAGIC, m->dev = dev;
  *out = m;
  return CUDA_SUCCESS;
}
CUresult cuModuleLoadData(CUmodule *m, const void *image) { return load(m, image); }
CUresult cuModuleLoadFatBinary(CUmodule *m, const void *fat) { return load(m, fat); }
CUresult cuModuleLoadDataEx(CUmodule *m, const void *image, unsigned n, CUjit_option *opts, void **vals) {
  CUresult r = load(m, image);
  // the JIT's log buffers, when given, receive ptxas's output
  for (unsigned i = 0; i < n && opts && vals; i++)
    if ((opts[i] == CU_JIT_ERROR_LOG_BUFFER || opts[i] == CU_JIT_INFO_LOG_BUFFER) && vals[i]) {
      size_t cap = 0;
      for (unsigned j = 0; j < n; j++)
        if (opts[j] == (opts[i] == CU_JIT_ERROR_LOG_BUFFER ? CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES : CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES))
          cap = (size_t)(uintptr_t)vals[j];
      if (cap) snprintf((char *)vals[i], cap, "%s", r == CUDA_SUCCESS && opts[i] == CU_JIT_ERROR_LOG_BUFFER ? "" : g_last_log);
    }
  return r;
}
CUresult cuModuleLoad(CUmodule *m, const char *fname) {
  if (!fname) return CUDA_ERROR_INVALID_VALUE;
  tj_buf b = {0};
  if (tj_read(fname, &b)) return CUDA_ERROR_FILE_NOT_FOUND;
  tj_put(&b, "", 1);
  CUresult r = load(m, b.p);
  free(b.p);
  return r;
}
CUresult cuModuleUnload(CUmodule m) {
  if (!m || m->magic != MOD_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
  tinynv_status_t st = tinynv_module_unload(m->m);
  if (st != TINYNV_OK) return CUDA_ERROR_UNKNOWN;
  m->magic = 0;
  free(m);
  return CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction *f, CUmodule m, const char *name) {
  if (!f || !name) return CUDA_ERROR_INVALID_VALUE;
  if (!m || m->magic != MOD_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
  tinynv_kernel_t k;
  if (tinynv_get_kernel(m->m, name, &k) != TINYNV_OK || !k) return CUDA_ERROR_NOT_FOUND;
  struct CUfunc_st *fn = calloc(1, sizeof *fn);
  if (!fn) return CUDA_ERROR_OUT_OF_MEMORY;
  tinynv_kernel_info_t ki;
  fn->magic = FN_MAGIC, fn->k = k, fn->name = strdup(name), fn->mod = m;
  fn->max_dyn = tinynv_kernel_info(k, &ki) == TINYNV_OK ? 48 * 1024 - ki.static_smem : 48 * 1024;
  *f = fn;
  return CUDA_SUCCESS;
}
CUresult cuModuleGetGlobal(CUdeviceptr *dp, size_t *bytes, CUmodule m, const char *name) {
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  if (!m || m->magic != MOD_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
  tinynv_devptr_t a = 0; size_t n = 0;
  if (tinynv_get_global_on(tinycudart_device_on(m->dev), m->m, name, &a, &n) != TINYNV_OK) return CUDA_ERROR_NOT_FOUND;
  if (dp) *dp = (CUdeviceptr)a;
  if (bytes) *bytes = n;
  return CUDA_SUCCESS;
}

// ---- functions and launches ---------------------------------------------------------------------------------------
static int fn_ok(CUfunction f) { return f && f->magic == FN_MAGIC; }
CUresult cuFuncGetName(const char **name, CUfunction f) {
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  if (!fn_ok(f)) return CUDA_ERROR_INVALID_HANDLE;
  *name = f->name;
  return CUDA_SUCCESS;
}
CUresult cuFuncGetAttribute(int *v, CUfunction_attribute a, CUfunction f) {
  if (!v) return CUDA_ERROR_INVALID_VALUE;
  if (!fn_ok(f)) return CUDA_ERROR_INVALID_HANDLE;
  tinynv_kernel_info_t ki;
  memset(&ki, 0, sizeof ki);
  if (tinynv_kernel_info(f->k, &ki) != TINYNV_OK) return CUDA_ERROR_INVALID_HANDLE;
  switch (a) {
  case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *v = ki.max_threads > 0 ? ki.max_threads : 1024; break;
  case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *v = ki.static_smem; break;
  case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: *v = ki.const_size_bytes; break;
  case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: *v = ki.local_size_bytes; break;
  case CU_FUNC_ATTRIBUTE_NUM_REGS: *v = ki.regs; break;
  case CU_FUNC_ATTRIBUTE_PTX_VERSION: *v = ki.ptx_version ? ki.ptx_version : 86; break;
  case CU_FUNC_ATTRIBUTE_BINARY_VERSION: *v = 86; break;
  case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA: *v = ki.cache_mode_ca; break;
  case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *v = f->max_dyn; break;
  case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: *v = -1; break;
  default: *v = 0; break;
  }
  return CUDA_SUCCESS;
}
CUresult cuFuncSetAttribute(CUfunction f, CUfunction_attribute a, int v) {
  if (!fn_ok(f)) return CUDA_ERROR_INVALID_HANDLE;
  tinynv_kernel_info_t ki;
  memset(&ki, 0, sizeof ki);
  tinynv_kernel_info(f->k, &ki);
  if (a == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
    if (v < 0 || v + ki.static_smem > 99 * 1024) return CUDA_ERROR_INVALID_VALUE;   // sm_86: 99 KB a block
    f->max_dyn = v;
    return CUDA_SUCCESS;
  }
  if (a == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) return CUDA_SUCCESS;
  return CUDA_ERROR_INVALID_VALUE;
}
CUresult cuFuncSetCacheConfig(CUfunction f, CUfunc_cache c) { (void)c; return fn_ok(f) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE; }

CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream hs, void **params, void **extra) {
  if (!fn_ok(f)) return CUDA_ERROR_INVALID_HANDLE;
  if (!gx || !gy || !gz || !bx || !by || !bz) return CUDA_ERROR_INVALID_VALUE;
  tinynv_kernel_info_t ki;
  if (tinynv_kernel_info(f->k, &ki) != TINYNV_OK) return CUDA_ERROR_INVALID_HANDLE;
  if ((int)smem > f->max_dyn) return CUDA_ERROR_INVALID_VALUE;
  unsigned char blob[4096];
  size_t len = 0;
  memset(blob, 0, sizeof blob);
  if (params) {
    for (int i = 0; i < ki.num_params; i++) {
      size_t off = (size_t)ki.params[i].offset, sz = (size_t)ki.params[i].size;
      if (off + sz > sizeof blob || !params[i]) return CUDA_ERROR_INVALID_VALUE;
      memcpy(blob + off, params[i], sz);
      if (off + sz > len) len = off + sz;
    }
  } else if (extra) {
    // CU_LAUNCH_PARAM_BUFFER_POINTER: the arguments already packed, at the offsets the kernel declares
    void *buf = NULL; size_t bsz = 0;
    for (int i = 0; extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
      if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) buf = extra[i + 1];
      else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) bsz = *(size_t *)extra[i + 1];
      else return CUDA_ERROR_INVALID_VALUE;
    }
    if (!buf || bsz > sizeof blob) return CUDA_ERROR_INVALID_VALUE;
    memcpy(blob, buf, bsz);
    len = bsz;
  } else if (ki.num_params) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  tinynv_stream_t s = nvs(hs);
  if (tinycudart_capturing_nv(s))
    return from_rt(tinycudart_capture_launch(f->k, f->name, gx, gy, gz, bx, by, bz, smem, blob, len));
  tinycudart_capture_offstream("a driver-API kernel launch on another stream", s);
  tinycudart_count_launch(f->name);
  tinynv_status_t st = tinynv_launch(s, f->k, gx, gy, gz, bx, by, bz, smem, blob, len);
  return st == TINYNV_OK ? CUDA_SUCCESS : st == TINYNV_ERR_OOM ? CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES : CUDA_ERROR_LAUNCH_FAILED;
}
// grid-wide synchronisation needs hardware support this driver does not expose (cudaDevAttrCooperativeLaunch is 0)
CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                                   unsigned bz, unsigned smem, CUstream s, void **params) {
  (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)s; (void)params;
  return CUDA_ERROR_NOT_SUPPORTED;
}

// sm_86: 1536 threads, 16 blocks, 64 K registers (allocated per warp in units of 256) and 100 KB of shared memory an
// SM, 1 KB of it reserved per block.
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *n, CUfunction f, int block, size_t dyn, unsigned fl) {
  (void)fl;
  if (!n || block <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (!fn_ok(f)) return CUDA_ERROR_INVALID_HANDLE;
  tinynv_kernel_info_t ki;
  memset(&ki, 0, sizeof ki);
  tinynv_kernel_info(f->k, &ki);
  int warps = (block + 31) / 32;
  int by_threads = 1536 / (warps * 32);
  int regs = ki.regs > 0 ? ki.regs : 32;
  int per_warp = ((regs * 32 + 255) / 256) * 256;
  int by_regs = 65536 / (per_warp * warps);
  size_t sm = (size_t)ki.static_smem + dyn + 1024;
  int by_smem = (int)((100 * 1024) / sm);
  int b = 16;
  if (by_threads < b) b = by_threads;
  if (by_regs < b) b = by_regs;
  if (by_smem < b) b = by_smem;
  *n = b < 0 ? 0 : b;
  return CUDA_SUCCESS;
}
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *n, CUfunction f, int block, size_t dyn) {
  return cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(n, f, block, dyn, 0);
}

// ---- linking: one input, as a module image ------------------------------------------------------------------------
struct CUlinkState_st { tj_buf image; int n; };
CUresult cuLinkCreate(unsigned n, CUjit_option *o, void **v, CUlinkState *out) {
  (void)n; (void)o; (void)v;
  if (!out) return CUDA_ERROR_INVALID_VALUE;
  *out = calloc(1, sizeof **out);
  return *out ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuLinkAddData(CUlinkState st, CUjitInputType type, void *data, size_t size, const char *name, unsigned n,
                       CUjit_option *o, void **v) {
  (void)name; (void)n; (void)o; (void)v;
  if (!st || !data) return CUDA_ERROR_INVALID_VALUE;
  if (st->n) return CUDA_ERROR_NOT_SUPPORTED;   // linking several objects needs nvlink
  if (type == CU_JIT_INPUT_PTX) {
    size_t len = strnlen(data, size ? size : (64u << 20));
    tj_buf log = {0};
    int rc = tj_ptx_to_cubin(data, len, 86, &st->image, &log);
    snprintf(g_last_log, sizeof g_last_log, "%s", log.p ? log.p : "");
    free(log.p);
    if (rc) return CUDA_ERROR_INVALID_PTX;
  } else if (type == CU_JIT_INPUT_CUBIN || type == CU_JIT_INPUT_FATBINARY) {
    const void *c; size_t len; tj_buf owned = {0};
    CUresult r = image_cubin(data, &owned, &c, &len);
    if (r != CUDA_SUCCESS) { free(owned.p); return r; }
    tj_put(&st->image, c, len);
    free(owned.p);
  } else {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  st->n++;
  return CUDA_SUCCESS;
}
CUresult cuLinkAddFile(CUlinkState st, CUjitInputType type, const char *path, unsigned n, CUjit_option *o, void **v) {
  tj_buf b = {0};
  if (!path || tj_read(path, &b)) return CUDA_ERROR_FILE_NOT_FOUND;
  tj_put(&b, "", 1);
  CUresult r = cuLinkAddData(st, type, b.p, b.n, path, n, o, v);
  free(b.p);
  return r;
}
CUresult cuLinkComplete(CUlinkState st, void **cubin, size_t *size) {
  if (!st || !cubin) return CUDA_ERROR_INVALID_VALUE;
  if (!st->n) return CUDA_ERROR_INVALID_VALUE;
  *cubin = st->image.p;
  if (size) *size = st->image.n;
  return CUDA_SUCCESS;
}
CUresult cuLinkDestroy(CUlinkState st) {
  if (!st) return CUDA_ERROR_INVALID_VALUE;
  free(st->image.p);
  free(st);
  return CUDA_SUCCESS;
}

// ---- memory and streams, forwarded to the runtime -----------------------------------------------------------------
CUresult cuMemGetInfo(size_t *f, size_t *t) { return from_rt(cudaMemGetInfo(f, t)); }
CUresult cuMemAlloc(CUdeviceptr *p, size_t n) {
  void *q = NULL;
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = from_rt(cudaMalloc(&q, n));
  *p = (CUdeviceptr)(uintptr_t)q;
  return r;
}
CUresult cuMemFree(CUdeviceptr p) { return from_rt(cudaFree((void *)(uintptr_t)p)); }
CUresult cuMemcpyHtoD(CUdeviceptr d, const void *s, size_t n) { return from_rt(cudaMemcpy((void *)(uintptr_t)d, s, n, cudaMemcpyHostToDevice)); }
CUresult cuMemcpyDtoH(void *d, CUdeviceptr s, size_t n) { return from_rt(cudaMemcpy(d, (void *)(uintptr_t)s, n, cudaMemcpyDeviceToHost)); }
CUresult cuMemcpyDtoD(CUdeviceptr d, CUdeviceptr s, size_t n) { return from_rt(cudaMemcpy((void *)(uintptr_t)d, (void *)(uintptr_t)s, n, cudaMemcpyDeviceToDevice)); }
CUresult cuMemcpyHtoDAsync(CUdeviceptr d, const void *s, size_t n, CUstream st) { return from_rt(cudaMemcpyAsync((void *)(uintptr_t)d, s, n, cudaMemcpyHostToDevice, (cudaStream_t)st)); }
CUresult cuMemcpyDtoHAsync(void *d, CUdeviceptr s, size_t n, CUstream st) { return from_rt(cudaMemcpyAsync(d, (void *)(uintptr_t)s, n, cudaMemcpyDeviceToHost, (cudaStream_t)st)); }
CUresult cuMemcpyDtoDAsync(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) { return from_rt(cudaMemcpyAsync((void *)(uintptr_t)d, (void *)(uintptr_t)s, n, cudaMemcpyDeviceToDevice, (cudaStream_t)st)); }
CUresult cuMemsetD8(CUdeviceptr d, unsigned char v, size_t n) { return from_rt(cudaMemset((void *)(uintptr_t)d, v, n)); }
CUresult cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, CUstream st) { return from_rt(cudaMemsetAsync((void *)(uintptr_t)d, v, n, (cudaStream_t)st)); }
// 32-bit fills: equal bytes go to cudaMemset; any other pattern is written from the host.
CUresult cuMemsetD32(CUdeviceptr d, unsigned v, size_t n) {
  if (((v & 0xff) * 0x01010101u) == v) return from_rt(cudaMemset((void *)(uintptr_t)d, (int)(v & 0xff), n * 4));
  unsigned *h = malloc(n * 4 ? n * 4 : 4);
  if (!h) return CUDA_ERROR_OUT_OF_MEMORY;
  for (size_t i = 0; i < n; i++) h[i] = v;
  CUresult r = from_rt(cudaMemcpy((void *)(uintptr_t)d, h, n * 4, cudaMemcpyHostToDevice));
  free(h);
  return r;
}
CUresult cuMemsetD32Async(CUdeviceptr d, unsigned v, size_t n, CUstream st) {
  if (((v & 0xff) * 0x01010101u) == v) return from_rt(cudaMemsetAsync((void *)(uintptr_t)d, (int)(v & 0xff), n * 4, (cudaStream_t)st));
  CUresult r = from_rt(cudaStreamSynchronize((cudaStream_t)st));
  return r == CUDA_SUCCESS ? cuMemsetD32(d, v, n) : r;
}
CUresult cuPointerGetAttribute(void *data, CUpointer_attribute a, CUdeviceptr p) {
  if (!data) return CUDA_ERROR_INVALID_VALUE;
  struct cudaPointerAttributes at;
  memset(&at, 0, sizeof at);
  CUresult r = from_rt(cudaPointerGetAttributes(&at, (void *)(uintptr_t)p));
  if (r != CUDA_SUCCESS) return r;
  int unregistered = at.type == cudaMemoryTypeUnregistered;
  switch (a) {
  case CU_POINTER_ATTRIBUTE_CONTEXT:
    if (unregistered) return CUDA_ERROR_INVALID_VALUE;
    *(CUcontext *)data = ctx_of(at.device); break;
  case CU_POINTER_ATTRIBUTE_MEMORY_TYPE:
    if (unregistered) return CUDA_ERROR_INVALID_VALUE;
    *(unsigned *)data = at.type == cudaMemoryTypeHost ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE; break;
  case CU_POINTER_ATTRIBUTE_DEVICE_POINTER:
    if (unregistered) return CUDA_ERROR_INVALID_VALUE;
    *(CUdeviceptr *)data = (CUdeviceptr)(uintptr_t)at.devicePointer; break;
  case CU_POINTER_ATTRIBUTE_HOST_POINTER:
    if (!at.hostPointer) return CUDA_ERROR_INVALID_VALUE;
    *(void **)data = at.hostPointer; break;
  case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
    if (unregistered) return CUDA_ERROR_INVALID_VALUE;
    *(int *)data = at.device; break;
  case CU_POINTER_ATTRIBUTE_IS_MANAGED: *(unsigned *)data = 0; break;
  case CU_POINTER_ATTRIBUTE_MAPPED: *(unsigned *)data = !unregistered; break;
  default: return CUDA_ERROR_NOT_SUPPORTED;
  }
  return CUDA_SUCCESS;
}
CUresult cuStreamCreate(CUstream *s, unsigned flags) { return from_rt(cudaStreamCreateWithFlags((cudaStream_t *)s, flags)); }
CUresult cuStreamDestroy(CUstream s) { return from_rt(cudaStreamDestroy((cudaStream_t)s)); }
CUresult cuStreamSynchronize(CUstream s) { return from_rt(cudaStreamSynchronize((cudaStream_t)s)); }
