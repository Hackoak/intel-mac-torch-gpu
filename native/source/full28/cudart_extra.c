// Runtime entry points that Clang's CUDA >= 9.2 host code needs and the pinned
// libtinycudart (intel-mac-cuda 8e730e5) does not provide. Linked beside it.
//
// The <<<grid, block, shmem, stream>>> launch expands to
//   __cudaPushCallConfiguration(grid, block, shmem, stream);
//   stub(args...);   // calls __cudaPopCallConfiguration then cudaLaunchKernel
// Configurations nest (a kernel argument expression may itself launch), so
// keep a small per-thread stack rather than a single slot.
#include <cuda_runtime_api.h>
#include <stddef.h>

enum { DEPTH = 16 };
static _Thread_local struct {
  dim3 grid, block;
  size_t shmem;
  void *stream;
} stack[DEPTH];
static _Thread_local int depth;

unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shmem,
                                     void *stream) {
  if (depth >= DEPTH)
    return cudaErrorLaunchFailure;
  stack[depth].grid = grid;
  stack[depth].block = block;
  stack[depth].shmem = shmem;
  stack[depth].stream = stream;
  ++depth;
  return cudaSuccess;
}

cudaError_t __cudaPopCallConfiguration(dim3 *grid, dim3 *block, size_t *shmem,
                                       void *stream) {
  if (depth <= 0)
    return cudaErrorMissingConfiguration;
  --depth;
  *grid = stack[depth].grid;
  *block = stack[depth].block;
  *shmem = stack[depth].shmem;
  *(void **)stream = stack[depth].stream;
  return cudaSuccess;
}

// ---- Calls PyTorch's c10_cuda makes that libtinycudart lacks ----
#include <stdlib.h>

// Use the TinyGPU firmware service unless the caller chose otherwise, so a
// plain `import torch` reaches the GPU without environment setup.
__attribute__((constructor)) static void tinygpu_defaults(void) {
  setenv("TINYNV_FW_SERVER", "1", 0);
  setenv("TINYNV_SOCKET", "/tmp/tinygpu-fw.sock", 0);
}

// The runtime implements the CUDA 12.8 interface; report a matching driver.
cudaError_t cudaDriverGetVersion(int *v) {
  if (!v)
    return cudaErrorInvalidValue;
  *v = 12080;
  return cudaSuccess;
}
// One hardware queue priority.
cudaError_t cudaDeviceGetStreamPriorityRange(int *least, int *greatest) {
  if (least)
    *least = 0;
  if (greatest)
    *greatest = 0;
  return cudaSuccess;
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t *s, unsigned flags,
                                         int priority) {
  (void)priority;
  return cudaStreamCreateWithFlags(s, flags);
}
static _Thread_local enum cudaStreamCaptureMode capture_mode =
    cudaStreamCaptureModeGlobal;
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *m) {
  if (!m)
    return cudaErrorInvalidValue;
  enum cudaStreamCaptureMode old = capture_mode;
  capture_mode = *m;
  *m = old;
  return cudaSuccess;
}
// CUDA IPC (P2.7 27-B). The firmware server shares one session's video memory with another session
// (RM_CMD_VRAM_EXPORT / IMPORT, patches/fw-server/vram-ipc.patch); the handle carries the export id, the pointer's
// offset in its allocation and the allocation's size. Opening maps the same pages into this process's GPU address
// space; closing unmaps them. A server without the capability answers cudaErrorNotSupported.
#include <pthread.h>
#include <stdint.h>
#include <tinynv.h>
#include <string.h>
#include <unistd.h>
extern tinynv_device_t tinycudart_device(void);
extern void tinycudart_devrange_add(uint64_t va, uint64_t size);
extern void tinycudart_devrange_del(uint64_t va);
typedef struct { char magic[8]; uint64_t id, offset, size; int32_t pid; } tiny_ipc_mem_t;
_Static_assert(sizeof(tiny_ipc_mem_t) <= sizeof(cudaIpcMemHandle_t), "IPC handle layout");
typedef struct { uintptr_t ptr, base; } tiny_ipc_open_t;
static tiny_ipc_open_t g_ipc_open[1024];
static int g_nipc_open;
static pthread_mutex_t g_ipc_lock = PTHREAD_MUTEX_INITIALIZER;
cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t *h, void *p) {
  if (!h || !p) return cudaErrorInvalidValue;
  uint64_t id = 0, off = 0, size = 0;
  tinynv_status_t st = tinynv_ipc_export(tinycudart_device(), (tinynv_devptr_t)p, &id, &off, &size);
  if (st == TINYNV_ERR_UNSUPPORTED) return cudaErrorNotSupported;
  if (st != TINYNV_OK) return cudaErrorInvalidValue;
  tiny_ipc_mem_t m = {.id = id, .offset = off, .size = size, .pid = (int32_t)getpid()};
  memcpy(m.magic, "TNYIPC1", 8);
  memset(h, 0, sizeof(*h));
  memcpy(h, &m, sizeof(m));
  return cudaSuccess;
}
cudaError_t cudaIpcOpenMemHandle(void **p, cudaIpcMemHandle_t h, unsigned flags) {
  (void)flags;   // cudaIpcMemLazyEnablePeerAccess: one card, nothing to enable
  if (!p) return cudaErrorInvalidValue;
  tiny_ipc_mem_t m;
  memcpy(&m, &h, sizeof(m));
  if (memcmp(m.magic, "TNYIPC1", 8)) return cudaErrorInvalidValue;
  if (m.pid == (int32_t)getpid()) return cudaErrorDeviceUninitialized;   // CUDA refuses opening in the exporting process
  tinynv_devptr_t base = 0;
  uint64_t size = 0;
  tinynv_status_t st = tinynv_ipc_import(tinycudart_device(), m.id, &base, &size);
  if (st == TINYNV_ERR_UNSUPPORTED) return cudaErrorNotSupported;
  if (st != TINYNV_OK) return cudaErrorInvalidResourceHandle;
  pthread_mutex_lock(&g_ipc_lock);
  if (g_nipc_open == 1024) { pthread_mutex_unlock(&g_ipc_lock); tinynv_free(tinycudart_device(), base); return cudaErrorTooManyPeers; }
  g_ipc_open[g_nipc_open++] = (tiny_ipc_open_t){(uintptr_t)base + m.offset, (uintptr_t)base};
  pthread_mutex_unlock(&g_ipc_lock);
  tinycudart_devrange_add((uint64_t)base, size);
  *p = (void *)((uintptr_t)base + m.offset);
  return cudaSuccess;
}
cudaError_t cudaIpcCloseMemHandle(void *p) {
  uintptr_t base = 0;
  pthread_mutex_lock(&g_ipc_lock);
  for (int i = 0; i < g_nipc_open; i++)
    if (g_ipc_open[i].ptr == (uintptr_t)p) { base = g_ipc_open[i].base; g_ipc_open[i] = g_ipc_open[--g_nipc_open]; break; }
  pthread_mutex_unlock(&g_ipc_lock);
  if (!base) return cudaErrorInvalidValue;
  cudaDeviceSynchronize();   // work still using the mapping finishes first
  tinycudart_devrange_del((uint64_t)base);
  return tinynv_free(tinycudart_device(), (tinynv_devptr_t)base) == TINYNV_OK ? cudaSuccess : cudaErrorInvalidValue;
}
// Stream-ordered allocation and memory pools (P2.7 27-A).
//
// One pool per device by default (cudaDeviceGetDefaultMemPool), plus any made
// with cudaMemPoolCreate. Memory comes from cudaMalloc in blocks; a block freed
// with cudaFreeAsync stays in its pool with an event recorded on the freeing
// stream. It is reused by a later cudaMallocAsync on the same stream at once
// (stream order makes that safe), or on any stream once its event has
// completed. Release (cudaMemPoolTrimTo, the release threshold) returns only
// blocks whose events have completed. Blocks freed while their stream is
// capturing are kept and never reused or released, so graph replays stay
// valid (P2.7 limit).
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

struct pool_block {
  void *ptr;
  size_t size;
  cudaStream_t stream; // freeing stream
  cudaEvent_t event;   // recorded at the free; NULL for a fresh or captured block
  int busy, captured;
  struct pool_block *next;
};
struct CUmemPoolHandle_st {
  pthread_mutex_t mu;
  struct pool_block *blocks;
  struct cudaMemPoolProps props;
  uint64_t threshold, reserved, reservedHigh, used, usedHigh;
  int followEvents, opportunistic, internal;
  cudaEvent_t spare[64]; // the runtime never frees events; recycle them
  int nspare;
  struct CUmemPoolHandle_st *next_pool; // registry, for cudaFreeAsync
};
static struct CUmemPoolHandle_st default_pool = {PTHREAD_MUTEX_INITIALIZER};
static cudaMemPool_t current_pool = &default_pool, all_pools = &default_pool;
static pthread_mutex_t pools_mu = PTHREAD_MUTEX_INITIALIZER;

static size_t pool_round(size_t n) { return n ? (n + 511) & ~(size_t)511 : 512; }
static cudaEvent_t pool_event(cudaMemPool_t p) {
  if (p->nspare)
    return p->spare[--p->nspare];
  cudaEvent_t e = NULL;
  return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess ? e : NULL;
}
static void pool_unevent(cudaMemPool_t p, struct pool_block *b) {
  if (b->event && p->nspare < 64)
    p->spare[p->nspare++] = b->event;
  b->event = NULL;
}
static int pool_done(struct pool_block *b) { return !b->event || cudaEventQuery(b->event) == cudaSuccess; }
// Release idle, completed blocks until at most `keep` bytes stay reserved.
static void pool_release(cudaMemPool_t p, uint64_t keep) {
  struct pool_block **link = &p->blocks;
  while (*link && p->reserved > keep) {
    struct pool_block *b = *link;
    if (!b->busy && !b->captured && pool_done(b)) {
      *link = b->next;
      pool_unevent(p, b);
      cudaFree(b->ptr);
      p->reserved -= b->size;
      free(b);
    } else {
      link = &b->next;
    }
  }
}
static int stream_capturing(cudaStream_t s) {
  enum cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusActive;
}
static cudaError_t pool_alloc(void **out, size_t n, cudaMemPool_t p, cudaStream_t s) {
  if (!out)
    return cudaErrorInvalidValue;
  if (!p)
    return cudaErrorInvalidValue;
  size_t need = pool_round(n);
  pthread_mutex_lock(&p->mu);
  struct pool_block *best = NULL;
  for (struct pool_block *b = p->blocks; b; b = b->next) {
    if (b->busy || b->captured || b->size < need || b->size > 2 * need + (1 << 20))
      continue; // keep reuse tight: at most twice the request plus 1 MiB
    if (!(b->stream == s || pool_done(b)))
      continue;
    if (!best || b->size < best->size)
      best = b;
  }
  if (best) {
    best->busy = 1;
    pool_unevent(p, best);
    p->used += best->size;
    if (p->used > p->usedHigh)
      p->usedHigh = p->used;
    *out = best->ptr;
    pthread_mutex_unlock(&p->mu);
    return cudaSuccess;
  }
  struct pool_block *b = calloc(1, sizeof *b);
  if (!b) {
    pthread_mutex_unlock(&p->mu);
    return cudaErrorMemoryAllocation;
  }
  cudaError_t e = cudaMalloc(&b->ptr, need);
  if (e != cudaSuccess) { // make room from idle blocks, then retry once
    pool_release(p, 0);
    e = cudaMalloc(&b->ptr, need);
  }
  if (e != cudaSuccess) {
    free(b);
    pthread_mutex_unlock(&p->mu);
    return e;
  }
  b->size = need;
  b->busy = 1;
  b->next = p->blocks;
  p->blocks = b;
  p->reserved += need;
  p->used += need;
  if (p->reserved > p->reservedHigh)
    p->reservedHigh = p->reserved;
  if (p->used > p->usedHigh)
    p->usedHigh = p->used;
  *out = b->ptr;
  pthread_mutex_unlock(&p->mu);
  return cudaSuccess;
}
// Return a block to whichever pool owns it.
static cudaError_t pool_free(void *ptr, cudaStream_t s) {
  if (!ptr)
    return cudaSuccess;
  int capturing = stream_capturing(s);
  pthread_mutex_lock(&pools_mu);
  for (cudaMemPool_t p = all_pools; p; p = p->next_pool) {
    pthread_mutex_lock(&p->mu);
    for (struct pool_block *b = p->blocks; b; b = b->next) {
      if (b->ptr != ptr || !b->busy)
        continue;
      b->busy = 0;
      b->stream = s;
      p->used -= b->size;
      if (capturing) {
        b->captured = 1; // a graph may still use it on replay
      } else {
        b->event = pool_event(p);
        if (b->event)
          cudaEventRecord(b->event, s);
        if (p->reserved > p->threshold)
          pool_release(p, p->threshold);
      }
      pthread_mutex_unlock(&p->mu);
      pthread_mutex_unlock(&pools_mu);
      return cudaSuccess;
    }
    pthread_mutex_unlock(&p->mu);
  }
  pthread_mutex_unlock(&pools_mu);
  return cudaErrorInvalidValue;
}

cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *p, int d) {
  if (!p)
    return cudaErrorInvalidValue;
  if (d != 0)
    return cudaErrorInvalidDevice;
  *p = &default_pool;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetMemPool(cudaMemPool_t *p, int d) {
  if (!p)
    return cudaErrorInvalidValue;
  if (d != 0)
    return cudaErrorInvalidDevice;
  pthread_mutex_lock(&pools_mu);
  *p = current_pool;
  pthread_mutex_unlock(&pools_mu);
  return cudaSuccess;
}
cudaError_t cudaDeviceSetMemPool(int d, cudaMemPool_t p) {
  if (d != 0)
    return cudaErrorInvalidDevice;
  if (!p)
    return cudaErrorInvalidValue;
  pthread_mutex_lock(&pools_mu);
  current_pool = p;
  pthread_mutex_unlock(&pools_mu);
  return cudaSuccess;
}
cudaError_t cudaMemPoolCreate(cudaMemPool_t *p, const struct cudaMemPoolProps *props) {
  if (!p || !props)
    return cudaErrorInvalidValue;
  if (props->allocType != cudaMemAllocationTypePinned || props->location.type != cudaMemLocationTypeDevice ||
      props->location.id != 0)
    return cudaErrorNotSupported;
  if (props->handleTypes != cudaMemHandleTypeNone)
    return cudaErrorNotSupported; // shareable (IPC) pools: 27-B
  struct CUmemPoolHandle_st *n = calloc(1, sizeof *n);
  if (!n)
    return cudaErrorMemoryAllocation;
  pthread_mutex_init(&n->mu, NULL);
  n->props = *props;
  pthread_mutex_lock(&pools_mu);
  n->next_pool = all_pools;
  all_pools = n;
  pthread_mutex_unlock(&pools_mu);
  *p = n;
  return cudaSuccess;
}
cudaError_t cudaMemPoolDestroy(cudaMemPool_t p) {
  if (!p || p == &default_pool)
    return cudaErrorInvalidValue;
  pthread_mutex_lock(&pools_mu);
  if (current_pool == p)
    current_pool = &default_pool;
  for (cudaMemPool_t *link = &all_pools; *link; link = &(*link)->next_pool)
    if (*link == p) {
      *link = p->next_pool;
      break;
    }
  pthread_mutex_unlock(&pools_mu);
  pthread_mutex_lock(&p->mu);
  for (struct pool_block *b = p->blocks; b;) { // CUDA frees outstanding memory at destroy
    struct pool_block *next = b->next;
    if (b->event)
      cudaEventSynchronize(b->event);
    cudaFree(b->ptr);
    free(b);
    b = next;
  }
  pthread_mutex_unlock(&p->mu);
  pthread_mutex_destroy(&p->mu);
  free(p);
  return cudaSuccess;
}
cudaError_t cudaMallocAsync(void **p, size_t n, cudaStream_t s) {
  cudaMemPool_t pool;
  pthread_mutex_lock(&pools_mu);
  pool = current_pool;
  pthread_mutex_unlock(&pools_mu);
  return pool_alloc(p, n, pool, s);
}
cudaError_t cudaMallocFromPoolAsync(void **p, size_t n, cudaMemPool_t pool, cudaStream_t s) {
  return pool_alloc(p, n, pool, s);
}
cudaError_t cudaFreeAsync(void *p, cudaStream_t s) { return pool_free(p, s); }
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t p, size_t keep) {
  if (!p)
    return cudaErrorInvalidValue;
  pthread_mutex_lock(&p->mu);
  pool_release(p, keep);
  pthread_mutex_unlock(&p->mu);
  return cudaSuccess;
}
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void *v) {
  if (!p || !v)
    return cudaErrorInvalidValue;
  pthread_mutex_lock(&p->mu);
  cudaError_t e = cudaSuccess;
  switch (a) {
  case cudaMemPoolReuseFollowEventDependencies: p->followEvents = *(int *)v; break;
  case cudaMemPoolReuseAllowOpportunistic: p->opportunistic = *(int *)v; break;
  case cudaMemPoolReuseAllowInternalDependencies: p->internal = *(int *)v; break;
  case cudaMemPoolAttrReleaseThreshold: p->threshold = *(uint64_t *)v; break;
  case cudaMemPoolAttrReservedMemHigh:
    if (*(uint64_t *)v) e = cudaErrorInvalidValue; else p->reservedHigh = p->reserved;
    break;
  case cudaMemPoolAttrUsedMemHigh:
    if (*(uint64_t *)v) e = cudaErrorInvalidValue; else p->usedHigh = p->used;
    break;
  default: e = cudaErrorInvalidValue; break;
  }
  pthread_mutex_unlock(&p->mu);
  return e;
}
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void *v) {
  if (!p || !v)
    return cudaErrorInvalidValue;
  pthread_mutex_lock(&p->mu);
  cudaError_t e = cudaSuccess;
  switch (a) {
  case cudaMemPoolReuseFollowEventDependencies: *(int *)v = p->followEvents; break;
  case cudaMemPoolReuseAllowOpportunistic: *(int *)v = p->opportunistic; break;
  case cudaMemPoolReuseAllowInternalDependencies: *(int *)v = p->internal; break;
  case cudaMemPoolAttrReleaseThreshold: *(uint64_t *)v = p->threshold; break;
  case cudaMemPoolAttrReservedMemCurrent: *(uint64_t *)v = p->reserved; break;
  case cudaMemPoolAttrReservedMemHigh: *(uint64_t *)v = p->reservedHigh; break;
  case cudaMemPoolAttrUsedMemCurrent: *(uint64_t *)v = p->used; break;
  case cudaMemPoolAttrUsedMemHigh: *(uint64_t *)v = p->usedHigh; break;
  default: e = cudaErrorInvalidValue; break;
  }
  pthread_mutex_unlock(&p->mu);
  return e;
}
cudaError_t cudaMemPoolSetAccess(cudaMemPool_t p, const struct cudaMemAccessDesc *d, size_t n) {
  if (!p || (n && !d))
    return cudaErrorInvalidValue;
  for (size_t i = 0; i < n; i++) // one GPU: its own access is always read-write
    if (d[i].location.type != cudaMemLocationTypeDevice || d[i].location.id != 0)
      return cudaErrorInvalidDevice;
  return cudaSuccess;
}
cudaError_t cudaMemPoolGetAccess(enum cudaMemAccessFlags *flags, cudaMemPool_t p, struct cudaMemLocation *loc) {
  if (!flags || !p || !loc)
    return cudaErrorInvalidValue;
  *flags = loc->type == cudaMemLocationTypeDevice && loc->id == 0 ? cudaMemAccessFlagsProtReadWrite
                                                                    : cudaMemAccessFlagsProtNone;
  return cudaSuccess;
}

// Driver entry points (c10's DriverAPI table, expandable segments). Resolve
// against the libcuda stand-in installed beside this library; its functions
// report CUDA_ERROR_NOT_SUPPORTED except for a few startup queries.
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
static void *driver_library(void) {
  static void *lib;
  if (!lib) {
    Dl_info info;
    char path[PATH_MAX];
    if (dladdr((void *)&cudaDriverGetVersion, &info) && info.dli_fname) {
      const char *slash = strrchr(info.dli_fname, '/');
      int dir = slash ? (int)(slash - info.dli_fname) : 0;
      snprintf(path, sizeof path, "%.*s/libcuda.1.dylib", dir, info.dli_fname);
      lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    if (!lib)
      lib = dlopen("libcuda.1.dylib", RTLD_NOW | RTLD_LOCAL);
  }
  return lib;
}
static cudaError_t entry_point(const char *symbol, void **fn,
                               enum cudaDriverEntryPointQueryResult *status) {
  if (!symbol || !fn)
    return cudaErrorInvalidValue;
  void *lib = driver_library();
  void *p = lib ? dlsym(lib, symbol) : NULL;
  if (!p && lib) { // versioned driver exports carry a suffix, e.g. _v2
    char alt[256];
    snprintf(alt, sizeof alt, "%s_v2", symbol);
    p = dlsym(lib, alt);
  }
  *fn = p;
  if (status)
    *status = p ? cudaDriverEntryPointSuccess : cudaDriverEntryPointSymbolNotFound;
  return cudaSuccess;
}
cudaError_t cudaGetDriverEntryPoint(const char *symbol, void **fn,
                                    unsigned long long flags,
                                    enum cudaDriverEntryPointQueryResult *status) {
  (void)flags;
  return entry_point(symbol, fn, status);
}
cudaError_t cudaGetDriverEntryPointByVersion(
    const char *symbol, void **fn, unsigned int version,
    unsigned long long flags, enum cudaDriverEntryPointQueryResult *status) {
  (void)version;
  (void)flags;
  return entry_point(symbol, fn, status);
}

// ---- Further calls libtorch_cuda makes ----
#include <stdint.h>
extern int tinycudart_device_owns(const void *p);
extern int tinycudart_device_of(const void *p);
extern int tinycudart_host_owns(const void *p);
extern int tinycudart_host_devptr(const void *p, uint64_t *dev);

cudaError_t cudaEventCreate(cudaEvent_t *e) { return cudaEventCreateWithFlags(e, 0); }
cudaError_t cudaEventRecordWithFlags(cudaEvent_t e, cudaStream_t s, unsigned int flags) {
  // cudaEventRecordExternal inside a capture: an event record node, recorded at every replay (P2.7 27-D). Outside a
  // capture, and without the flag, a plain record (inside a capture that is a join between captured streams).
  extern int tiny_capture_event_node(const void *, cudaStream_t);
  if (flags & cudaEventRecordExternal) {
    int r = tiny_capture_event_node(e, s);
    if (r) return r > 0 ? cudaSuccess : cudaErrorMemoryAllocation;
  }
  return cudaEventRecord(e, s);
}
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *exec, cudaGraph_t graph,
                                          unsigned long long flags) {
  return cudaGraphInstantiate(exec, graph, flags);
}
cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags) {
  (void)graph; (void)path; (void)flags;
  return cudaErrorNotSupported;
}
cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t stream,
                                        enum cudaStreamCaptureStatus *status,
                                        unsigned long long *id, cudaGraph_t *graph,
                                        const cudaGraphNode_t **deps, size_t *ndeps) {
  if (!status) return cudaErrorInvalidValue;
  cudaError_t e = cudaStreamIsCapturing(stream, status);
  if (id) *id = 0;
  if (graph) *graph = NULL;
  if (deps) *deps = NULL;
  if (ndeps) *ndeps = 0;
  return e;
}

// Device ranges come from cudaMalloc; pinned host memory from cudaMallocHost /
// cudaHostRegister. ATen's copy path uses this to pick pinned transfers.
cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *a, const void *p) {
  if (!a) return cudaErrorInvalidValue;
  a->type = cudaMemoryTypeUnregistered;
  a->device = 0;
  a->devicePointer = NULL;
  a->hostPointer = NULL;
  if (!p) return cudaSuccess;
  extern int tiny_managed_range(const void *p);
  if (tiny_managed_range(p)) {      // managed: one address for both sides
    a->type = cudaMemoryTypeManaged;
    a->device = 0;
    a->devicePointer = (void *)p;
    a->hostPointer = (void *)p;
    return cudaSuccess;
  }
  if (tinycudart_device_owns(p)) {
    int d = tinycudart_device_of(p);
    a->type = cudaMemoryTypeDevice;
    a->device = d < 0 ? 0 : d;
    a->devicePointer = (void *)p;
    return cudaSuccess;
  }
  uint64_t dev = 0;
  int mapped = tinycudart_host_devptr(p, &dev) == 0;
  if (mapped || tinycudart_host_owns(p)) {
    a->type = cudaMemoryTypeHost;
    a->hostPointer = (void *)p;
    a->devicePointer = mapped ? (void *)(uintptr_t)dev : NULL;
  }
  return cudaSuccess;
}

const char *cudaGetErrorName(cudaError_t e) {
  switch (e) {
  case cudaSuccess: return "cudaSuccess";
  case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
  case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
  case cudaErrorInitializationError: return "cudaErrorInitializationError";
  case cudaErrorMissingConfiguration: return "cudaErrorMissingConfiguration";
  case cudaErrorInvalidDeviceFunction: return "cudaErrorInvalidDeviceFunction";
  case cudaErrorNoDevice: return "cudaErrorNoDevice";
  case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
  case cudaErrorNotReady: return "cudaErrorNotReady";
  case cudaErrorLaunchFailure: return "cudaErrorLaunchFailure";
  case cudaErrorLaunchOutOfResources: return "cudaErrorLaunchOutOfResources";
  case cudaErrorNotSupported: return "cudaErrorNotSupported";
  case cudaErrorSymbolNotFound: return "cudaErrorSymbolNotFound";
  case cudaErrorStreamCaptureUnsupported: return "cudaErrorStreamCaptureUnsupported";
  default: return "cudaErrorUnknown";
  }
}

// ---- Calls torch/_C makes (resolved at import through dynamic lookup) ----
cudaError_t cudaStreamCreate(cudaStream_t *s) { return cudaStreamCreateWithFlags(s, 0); }
cudaError_t cudaStreamGetPriority(cudaStream_t s, int *priority) {
  (void)s;
  if (!priority) return cudaErrorInvalidValue;
  *priority = 0; // one hardware queue priority
  return cudaSuccess;
}
// Host callbacks run after the stream's earlier work, as CUDA requires; here
// the caller waits for that work instead of the callback being queued.
cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void *user) {
  if (!fn) return cudaErrorInvalidValue;
  cudaError_t e = cudaStreamSynchronize(s);
  if (e) return e;
  fn(user);
  return cudaSuccess;
}
cudaError_t cudaProfilerStart(void) { return cudaSuccess; } // no profiler to start
cudaError_t cudaProfilerStop(void) { return cudaSuccess; }
// Interprocess events (P2.7 27-B): a record of one waits for its stream (cudart_api.c), so the event is complete
// before its handle can reach another process; the opened event there is one that is complete.
extern int tinycudart_event_interprocess(const void *e);
cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t *h, cudaEvent_t e) {
  if (!h || !e) return cudaErrorInvalidValue;
  if (!tinycudart_event_interprocess(e)) return cudaErrorInvalidResourceHandle;   // needs cudaEventInterprocess
  memset(h, 0, sizeof(*h));
  memcpy(h->reserved, "TNYIPE1", 8);
  int32_t pid = (int32_t)getpid();
  memcpy(h->reserved + 8, &pid, sizeof(pid));
  return cudaSuccess;
}
cudaError_t cudaIpcOpenEventHandle(cudaEvent_t *e, cudaIpcEventHandle_t h) {
  if (!e) return cudaErrorInvalidValue;
  if (memcmp(h.reserved, "TNYIPE1", 8)) return cudaErrorInvalidValue;
  return cudaEventCreateWithFlags(e, cudaEventDisableTiming | cudaEventInterprocess);
}


// ---- Managed memory (LocalLLM P2.7) ---------------------------------------------------------------------------------
// cudaMallocManaged: mapped host pages (cudaHostAlloc with cudaHostAllocMapped) that the card reaches at its own address
// D, made visible to this process at that same address. The card's window is reserved in this process with no access
// (tinynv_reserve_gpu_window), so D is never host memory; mach_vm_remap puts an alias of the host pages there, and one
// pointer then works for host code and kernels, over the same physical pages. The card reaches them over PCIe (zero-copy
// managed memory, as on platforms without page migration: cudaDevAttrConcurrentManagedAccess stays 0); x86 keeps the
// two views coherent. cudaFree(D) puts the reservation back and frees the pages.
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <unistd.h>
typedef struct { uintptr_t dev; void *host; size_t size; } managed_t;
static managed_t *g_managed;
static size_t g_nmanaged, g_capmanaged;
static pthread_mutex_t g_managed_lock = PTHREAD_MUTEX_INITIALIZER;
int tiny_managed_range(const void *p) {
  uintptr_t a = (uintptr_t)p;
  int hit = 0;
  pthread_mutex_lock(&g_managed_lock);
  for (size_t i = 0; i < g_nmanaged && !hit; i++) hit = a >= g_managed[i].dev && a < g_managed[i].dev + g_managed[i].size;
  pthread_mutex_unlock(&g_managed_lock);
  return hit;
}
cudaError_t tiny_malloc_managed(void **out, size_t n, unsigned flags) {
  if (!out) return cudaErrorInvalidValue;
  *out = NULL;
  if (!n) return cudaErrorInvalidValue;
  if (flags != cudaMemAttachGlobal && flags != cudaMemAttachHost) return cudaErrorInvalidValue;
  size_t page = (size_t)getpagesize();
  size_t size = (n + page - 1) / page * page;
  void *host = NULL, *dev = NULL;
  cudaError_t r = cudaHostAlloc(&host, size, cudaHostAllocMapped);
  if (r != cudaSuccess || !host) { cudaGetLastError(); return cudaErrorMemoryAllocation; }
  r = cudaHostGetDevicePointer(&dev, host, 0);
  if (r != cudaSuccess || !dev || ((uintptr_t)dev % page)) { cudaFreeHost(host); cudaGetLastError(); return cudaErrorMemoryAllocation; }
  mach_vm_address_t at = (mach_vm_address_t)(uintptr_t)dev;
  vm_prot_t cur, max;
  kern_return_t kr = mach_vm_remap(mach_task_self(), &at, size, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(),
                                   (mach_vm_address_t)(uintptr_t)host, FALSE, &cur, &max, VM_INHERIT_NONE);
  if (kr != KERN_SUCCESS || at != (mach_vm_address_t)(uintptr_t)dev) {
    fprintf(stderr, "[tinycudart] cudaMallocManaged: cannot alias %zu bytes at %p (%s)\n", size, dev, mach_error_string(kr));
    cudaFreeHost(host);
    return cudaErrorMemoryAllocation;
  }
  pthread_mutex_lock(&g_managed_lock);
  if (g_nmanaged == g_capmanaged) {
    size_t c = g_capmanaged ? g_capmanaged * 2 : 16;
    managed_t *m = realloc(g_managed, c * sizeof *m);
    if (!m) {
      pthread_mutex_unlock(&g_managed_lock);
      mmap(dev, size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0);
      cudaFreeHost(host);
      return cudaErrorMemoryAllocation;
    }
    g_managed = m, g_capmanaged = c;
  }
  g_managed[g_nmanaged++] = (managed_t){(uintptr_t)dev, host, size};
  pthread_mutex_unlock(&g_managed_lock);
  *out = dev;
  return cudaSuccess;
}
// Called first by cudaFree: 1 when p was a managed allocation (and is now freed), 0 otherwise.
int tiny_managed_free(void *p) {
  uintptr_t a = (uintptr_t)p;
  managed_t m = {0, NULL, 0};
  pthread_mutex_lock(&g_managed_lock);
  for (size_t i = 0; i < g_nmanaged; i++)
    if (g_managed[i].dev == a) { m = g_managed[i]; g_managed[i] = g_managed[--g_nmanaged]; break; }
  pthread_mutex_unlock(&g_managed_lock);
  if (!m.dev) return 0;
  cudaDeviceSynchronize();   // cudaFree waits for the device, and a kernel may still be using these pages
  // the alias goes back to a no-access reservation, so the address is never host memory again
  mmap((void *)m.dev, m.size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0);
  cudaFreeHost(m.host);
  return 1;
}
// Placement hints: managed pages live in host memory and the card reads them where they are, so there is nothing to
// move; the calls validate their arguments and succeed, as CUDA's do on a device without concurrent managed access.
cudaError_t cudaMemPrefetchAsync(const void *p, size_t n, int device, cudaStream_t s) {
  (void)n; (void)s;
  if (!p || (device != cudaCpuDeviceId && device != 0)) return cudaErrorInvalidValue;
  return tiny_managed_range(p) ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t cudaMemAdvise(const void *p, size_t n, enum cudaMemoryAdvise advice, int device) {
  (void)n; (void)advice; (void)device;
  return p && tiny_managed_range(p) ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t cudaStreamAttachMemAsync(cudaStream_t s, void *p, size_t n, unsigned flags) {
  (void)s; (void)n; (void)flags;
  return p && tiny_managed_range(p) ? cudaSuccess : cudaErrorInvalidValue;
}
