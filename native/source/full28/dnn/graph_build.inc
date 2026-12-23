// Included after graph.c and capture.inc (P2.7 27-C): CUDA graphs built by
// hand. A captured graph is a recording in issue order; this adds node handles
// with dependency edges on top of the same recording:
//   kernel, memcpy, memset, empty and child-graph nodes, cudaGraphAddDependencies
//   and RemoveDependencies, cudaStreamBeginCaptureToGraph, node queries and
//   parameter updates (graph and executable), cudaGraphClone, DestroyNode.
// A handle covers a range of the graph's recorded nodes (one node, or a whole
// capture-to-graph block) or a child graph. cudaGraphInstantiate flattens the
// handles in dependency order (creation order breaks ties, child graphs expand
// in place) into one recording: this runtime runs everything on one in-order
// queue, so any topological order is a correct schedule. Graphs that were only
// captured keep the original single-recording path.

#define NODE_MAGIC 0x4e4f4445 // gnode_t starts with kind 0..3, so handles are told apart

struct CUgraphNode_st {
  int magic;
  struct CUgraph_st *g;
  enum cudaGraphNodeType type;
  size_t first, count;       // range of g->nodes (empty and child nodes: count 0)
  struct CUgraph_st *child;  // child graph: a clone owned by this node
  struct CUgraphNode_st **deps;
  size_t ndeps, capdeps, order;
  int dead;                  // removed with cudaGraphDestroyNode
};
typedef struct {
  struct CUgraph_st *g;
  struct CUgraphNode_st **h;
  size_t n, cap, next_order;
} gbuild_t;
typedef struct {
  struct CUgraphExec_st *e;
  struct CUgraphNode_st **h;  // handles of the source graph at instantiation
  size_t *at, n;              // flat index of each handle's first node, or SIZE_MAX
} gexec_map_t;
static gbuild_t *g_builds;
static size_t g_nbuilds, g_capbuilds;
static gexec_map_t *g_maps;
static size_t g_nmaps, g_capmaps;
static pthread_mutex_t g_build_lock = PTHREAD_MUTEX_INITIALIZER;
// Capture-to-graph slots: the capture records into the caller's graph, and its
// nodes become one handle behind these dependencies when it ends.
typedef struct {
  capture_t *c;
  struct CUgraph_st *g;
  size_t start;
  struct CUgraphNode_st **deps;
  size_t ndeps;
} gto_t;
static gto_t g_to[CAP_SLOTS];

static cudaError_t tiny_end_capture_flat(cudaStream_t s, cudaGraph_t *pGraph);
static cudaError_t tiny_instantiate_flat(cudaGraphExec_t *pExec, cudaGraph_t graph, unsigned long long flags);
static cudaError_t tiny_destroy_flat(cudaGraph_t graph);
static cudaError_t tiny_exec_update_flat(cudaGraphExec_t exec, cudaGraph_t graph,
                                         cudaGraphExecUpdateResultInfo *info);
static cudaError_t tiny_exec_destroy_flat(cudaGraphExec_t exec);

// Drop recorded nodes from `start` on (an invalidated capture-to-graph).
static void free_nodes_tail(struct CUgraph_st *g, size_t start) {
  for (size_t i = start; i < g->n; i++)
    free(g->nodes[i].params);
  if (start < g->n)
    g->n = start;
}
// (under g_build_lock)
static gbuild_t *build_of(struct CUgraph_st *g, int create) {
  for (size_t i = 0; i < g_nbuilds; i++)
    if (g_builds[i].g == g)
      return &g_builds[i];
  if (!create)
    return NULL;
  if (g_nbuilds == g_capbuilds) {
    size_t c = g_capbuilds ? g_capbuilds * 2 : 16;
    gbuild_t *p = realloc(g_builds, c * sizeof *p);
    if (!p)
      return NULL;
    g_builds = p;
    g_capbuilds = c;
  }
  gbuild_t *b = &g_builds[g_nbuilds++];
  memset(b, 0, sizeof *b);
  b->g = g;
  return b;
}
static struct CUgraphNode_st *handle_new(gbuild_t *b, enum cudaGraphNodeType type, size_t first, size_t count) {
  if (b->n == b->cap) {
    size_t c = b->cap ? b->cap * 2 : 16;
    struct CUgraphNode_st **p = realloc(b->h, c * sizeof *p);
    if (!p)
      return NULL;
    b->h = p;
    b->cap = c;
  }
  struct CUgraphNode_st *h = calloc(1, sizeof *h);
  if (!h)
    return NULL;
  h->magic = NODE_MAGIC;
  h->g = b->g;
  h->type = type;
  h->first = first;
  h->count = count;
  h->order = b->next_order++;
  b->h[b->n++] = h;
  return h;
}
static int add_dep(struct CUgraphNode_st *to, struct CUgraphNode_st *from) {
  for (size_t i = 0; i < to->ndeps; i++)
    if (to->deps[i] == from)
      return 1;
  if (to->ndeps == to->capdeps) {
    size_t c = to->capdeps ? to->capdeps * 2 : 4;
    struct CUgraphNode_st **p = realloc(to->deps, c * sizeof *p);
    if (!p)
      return 0;
    to->deps = p;
    to->capdeps = c;
  }
  to->deps[to->ndeps++] = from;
  return 1;
}
// A captured graph that gets hand-built nodes: its recording becomes one handle first.
static gbuild_t *build_for_edit(struct CUgraph_st *g) {
  gbuild_t *b = build_of(g, 0);
  if (b)
    return b;
  b = build_of(g, 1);
  if (b && g->n && !handle_new(b, cudaGraphNodeTypeGraph, 0, g->n))
    return NULL;
  return b;
}
static int node_ok(cudaGraphNode_t n) { return n && ((struct CUgraphNode_st *)n)->magic == NODE_MAGIC; }
static void node_extra_forget(const void *node);
static void node_extra_forget_range(const gnode_t *nodes, size_t n);
static gnode_t *append_node(struct CUgraph_st *g, size_t *index) {
  if (g->n == g->cap) {
    size_t c = g->cap ? g->cap * 2 : 64;
    gnode_t *p = realloc(g->nodes, c * sizeof *p);
    if (!p)
      return NULL;
    g->nodes = p;
    g->cap = c;
  }
  *index = g->n;
  gnode_t *nd = &g->nodes[g->n++];
  memset(nd, 0, sizeof *nd);
  return nd;
}
// Add a handle covering [first, first+count) with the given dependencies.
static cudaError_t add_handle(cudaGraphNode_t *out, struct CUgraph_st *g, const cudaGraphNode_t *deps, size_t ndeps,
                              enum cudaGraphNodeType type, size_t first, size_t count, struct CUgraph_st *child) {
  for (size_t i = 0; i < ndeps; i++)
    if (!node_ok(deps[i]) || ((struct CUgraphNode_st *)deps[i])->g != g)
      return E(cudaErrorInvalidValue);
  gbuild_t *b = build_for_edit(g);
  struct CUgraphNode_st *h = b ? handle_new(b, type, first, count) : NULL;
  if (!h)
    return E(cudaErrorMemoryAllocation);
  h->child = child;
  for (size_t i = 0; i < ndeps; i++)
    if (!add_dep(h, (struct CUgraphNode_st *)deps[i]))
      return E(cudaErrorMemoryAllocation);
  if (out)
    *out = (cudaGraphNode_t)h;
  return E(cudaSuccess);
}
// Marshal a kernel's argument array into the constant-bank layout its cubin
// declares (as cudaLaunchKernel does).
extern tinynv_kernel_t tinycudart_kernel_for(const void *fn);
extern const char *tinycudart_kernel_name(const void *fn);
static cudaError_t kernel_node(gnode_t *nd, const struct cudaKernelNodeParams *p) {
  if (!p || !p->func || p->extra)
    return p && p->extra ? cudaErrorNotSupported : cudaErrorInvalidValue;
  tinynv_kernel_t k = tinycudart_kernel_for(p->func);
  tinynv_kernel_info_t ki;
  if (!k || tinynv_kernel_info(k, &ki) != TINYNV_OK)
    return cudaErrorInvalidDeviceFunction;
  unsigned char blob[4096];
  size_t len = 0;
  memset(blob, 0, sizeof blob);
  for (int i = 0; i < ki.num_params; i++) {
    size_t off = (size_t)ki.params[i].offset, sz = (size_t)ki.params[i].size;
    if (off + sz > sizeof blob || !p->kernelParams)
      return cudaErrorInvalidValue;
    memcpy(blob + off, p->kernelParams[i], sz);
    if (off + sz > len)
      len = off + sz;
  }
  unsigned char *params = len ? malloc(len) : NULL;
  if (len && !params)
    return cudaErrorMemoryAllocation;
  if (len)
    memcpy(params, blob, len);
  free(nd->params);
  nd->kind = 0;
  nd->k = k;
  nd->name = tinycudart_kernel_name(p->func);
  nd->g[0] = p->gridDim.x, nd->g[1] = p->gridDim.y, nd->g[2] = p->gridDim.z;
  nd->b[0] = p->blockDim.x, nd->b[1] = p->blockDim.y, nd->b[2] = p->blockDim.z;
  nd->smem = p->sharedMemBytes;
  nd->params = params;
  nd->plen = len;
  return cudaSuccess;
}

cudaError_t cudaGraphCreate(cudaGraph_t *pGraph, unsigned int flags) {
  if (!pGraph || flags)
    return E(cudaErrorInvalidValue);
  struct CUgraph_st *g = calloc(1, sizeof *g);
  if (!g)
    return E(cudaErrorMemoryAllocation);
  pthread_mutex_lock(&g_build_lock);
  gbuild_t *b = build_of(g, 1);
  pthread_mutex_unlock(&g_build_lock);
  if (!b) {
    free(g);
    return E(cudaErrorMemoryAllocation);
  }
  *pGraph = (cudaGraph_t)g;
  return E(cudaSuccess);
}
cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t ndeps,
                                   const struct cudaKernelNodeParams *params) {
  if (!pNode || !graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  size_t at;
  gnode_t *nd = append_node(graph, &at);
  cudaError_t r = nd ? kernel_node(nd, params) : cudaErrorMemoryAllocation;
  if (r != cudaSuccess) {
    if (nd)
      graph->n--;
    pthread_mutex_unlock(&g_build_lock);
    return E(r);
  }
  r = add_handle(pNode, graph, deps, ndeps, cudaGraphNodeTypeKernel, at, 1, NULL);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}
cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                     size_t ndeps, void *dst, const void *src, size_t count, enum cudaMemcpyKind kind) {
  if (!pNode || !graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  size_t at;
  gnode_t *nd = append_node(graph, &at);
  if (!nd) {
    pthread_mutex_unlock(&g_build_lock);
    return E(cudaErrorMemoryAllocation);
  }
  nd->kind = 1, nd->dst = dst, nd->src = src, nd->n = count, nd->mkind = kind;
  cudaError_t r = add_handle(pNode, graph, deps, ndeps, cudaGraphNodeTypeMemcpy, at, 1, NULL);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}
// Linear and pitched 2D copies (depth 1, no CUDA arrays).
static cudaError_t memcpy_node(gnode_t *nd, const struct cudaMemcpy3DParms *p) {
  if (!p)
    return cudaErrorInvalidValue;
  if (p->srcArray || p->dstArray || p->extent.depth > 1 || p->srcPos.z || p->dstPos.z)
    return cudaErrorNotSupported;
  const char *src = (const char *)p->srcPtr.ptr + p->srcPos.x + p->srcPos.y * p->srcPtr.pitch;
  char *dst = (char *)p->dstPtr.ptr + p->dstPos.x + p->dstPos.y * p->dstPtr.pitch;
  size_t height = p->extent.height ? p->extent.height : 1;
  if (height == 1) {
    nd->kind = 1, nd->dst = dst, nd->src = src, nd->n = p->extent.width, nd->mkind = p->kind;
  } else {
    nd->kind = 3, nd->dst = dst, nd->src = src, nd->mkind = p->kind;
    nd->dpitch = p->dstPtr.pitch, nd->spitch = p->srcPtr.pitch, nd->width = p->extent.width, nd->height = height;
  }
  return cudaSuccess;
}
cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                   size_t ndeps, const struct cudaMemcpy3DParms *params) {
  if (!pNode || !graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  size_t at;
  gnode_t *nd = append_node(graph, &at);
  cudaError_t r = nd ? memcpy_node(nd, params) : cudaErrorMemoryAllocation;
  if (r != cudaSuccess) {
    if (nd)
      graph->n--;
    pthread_mutex_unlock(&g_build_lock);
    return E(r);
  }
  r = add_handle(pNode, graph, deps, ndeps, cudaGraphNodeTypeMemcpy, at, 1, NULL);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}
// Fills: one byte fill per row. Wider elements are supported when all their
// bytes are equal (zero, all ones), the cases a byte fill can express.
cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                   size_t ndeps, const struct cudaMemsetParams *p) {
  if (!pNode || !graph || !p || !(p->elementSize == 1 || p->elementSize == 2 || p->elementSize == 4))
    return E(cudaErrorInvalidValue);
  unsigned v = p->value, byte = v & 0xff;
  for (unsigned i = 1; i < p->elementSize; i++)
    if (((v >> (8 * i)) & 0xff) != byte)
      return E(cudaErrorNotSupported);
  size_t height = p->height ? p->height : 1, first = 0;
  pthread_mutex_lock(&g_build_lock);
  for (size_t row = 0; row < height; row++) {
    size_t at;
    gnode_t *nd = append_node(graph, &at);
    if (!nd) {
      pthread_mutex_unlock(&g_build_lock);
      return E(cudaErrorMemoryAllocation);
    }
    if (!row)
      first = at;
    nd->kind = 2, nd->dst = (char *)p->dst + row * p->pitch, nd->value = (int)byte, nd->n = p->width * p->elementSize;
  }
  cudaError_t r = add_handle(pNode, graph, deps, ndeps, cudaGraphNodeTypeMemset, first, height, NULL);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}
cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                  size_t ndeps) {
  if (!pNode || !graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  cudaError_t r = add_handle(pNode, graph, deps, ndeps, cudaGraphNodeTypeEmpty, 0, 0, NULL);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}

// ---- Flattening -----------------------------------------------------------------
typedef struct { gnode_t *nodes; size_t n, cap; } flat_t;
static int flat_push(flat_t *f, const gnode_t *nd) {
  if (f->n == f->cap) {
    size_t c = f->cap ? f->cap * 2 : 64;
    gnode_t *p = realloc(f->nodes, c * sizeof *p);
    if (!p)
      return 0;
    f->nodes = p;
    f->cap = c;
  }
  f->nodes[f->n] = *nd;
  if (nd->plen) {
    f->nodes[f->n].params = malloc(nd->plen);
    if (!f->nodes[f->n].params)
      return 0;
    memcpy(f->nodes[f->n].params, nd->params, nd->plen);
  }
  f->n++;
  return 1;
}
// (under g_build_lock) Append graph g's nodes in dependency order. `at`, when
// given, receives each live handle's first flat index (SIZE_MAX if empty).
static cudaError_t flatten(struct CUgraph_st *g, flat_t *f, size_t *at, int depth) {
  if (depth > 32)
    return cudaErrorInvalidValue; // child graphs nested too deep
  gbuild_t *b = build_of(g, 0);
  if (!b) { // a captured graph: its recording in order
    for (size_t i = 0; i < g->n; i++)
      if (!flat_push(f, &g->nodes[i]))
        return cudaErrorMemoryAllocation;
    return cudaSuccess;
  }
  size_t n = b->n, done = 0;
  unsigned char *emitted = calloc(n ? n : 1, 1);
  if (!emitted)
    return cudaErrorMemoryAllocation;
  for (size_t i = 0; i < n; i++)
    if (b->h[i]->dead)
      emitted[i] = 1, done++;
  while (done < n) {
    size_t pick = SIZE_MAX; // the oldest handle whose dependencies have all been emitted
    for (size_t i = 0; i < n; i++) {
      if (emitted[i])
        continue;
      int ready = 1;
      for (size_t d = 0; d < b->h[i]->ndeps && ready; d++) {
        struct CUgraphNode_st *dep = b->h[i]->deps[d];
        if (dep->dead)
          continue;
        for (size_t j = 0; j < n; j++)
          if (b->h[j] == dep) {
            ready = emitted[j];
            break;
          }
      }
      if (ready && (pick == SIZE_MAX || b->h[i]->order < b->h[pick]->order))
        pick = i;
    }
    if (pick == SIZE_MAX) {
      free(emitted);
      return cudaErrorInvalidValue; // a dependency cycle
    }
    struct CUgraphNode_st *h = b->h[pick];
    if (at)
      at[pick] = h->count || h->child ? f->n : SIZE_MAX;
    for (size_t i = 0; i < h->count; i++)
      if (!flat_push(f, &g->nodes[h->first + i])) {
        free(emitted);
        return cudaErrorMemoryAllocation;
      }
    if (h->child) {
      cudaError_t r = flatten(h->child, f, NULL, depth + 1);
      if (r != cudaSuccess) {
        free(emitted);
        return r;
      }
    }
    emitted[pick] = 1;
    done++;
  }
  free(emitted);
  return cudaSuccess;
}
cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                       size_t ndeps, cudaGraph_t child) {
  if (!pNode || !graph || !child || child == graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  // The node owns a clone of the child, as CUDA's does.
  flat_t f = {0};
  cudaError_t r = flatten(child, &f, NULL, 0);
  struct CUgraph_st *copy = r == cudaSuccess ? calloc(1, sizeof *copy) : NULL;
  if (!copy) {
    free_nodes(f.nodes, f.n);
    pthread_mutex_unlock(&g_build_lock);
    return E(r == cudaSuccess ? cudaErrorMemoryAllocation : r);
  }
  copy->nodes = f.nodes, copy->n = f.n, copy->cap = f.cap;
  r = add_handle(pNode, graph, deps, ndeps, cudaGraphNodeTypeGraph, 0, 0, copy);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}
cudaError_t cudaGraphChildGraphNodeGetGraph(cudaGraphNode_t node, cudaGraph_t *pGraph) {
  if (!node_ok(node) || !pGraph || !((struct CUgraphNode_st *)node)->child)
    return E(cudaErrorInvalidValue);
  *pGraph = (cudaGraph_t)((struct CUgraphNode_st *)node)->child;
  return E(cudaSuccess);
}
cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                     size_t n) {
  if (!graph || (n && (!from || !to)))
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  cudaError_t r = cudaSuccess;
  for (size_t i = 0; i < n && r == cudaSuccess; i++) {
    struct CUgraphNode_st *a = (struct CUgraphNode_st *)from[i], *b = (struct CUgraphNode_st *)to[i];
    if (!node_ok(from[i]) || !node_ok(to[i]) || a->g != graph || b->g != graph || a == b)
      r = cudaErrorInvalidValue;
    else if (!add_dep(b, a))
      r = cudaErrorMemoryAllocation;
  }
  pthread_mutex_unlock(&g_build_lock);
  return E(r);
}
cudaError_t cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to,
                                        size_t n) {
  if (!graph || (n && (!from || !to)))
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  cudaError_t r = cudaSuccess;
  for (size_t i = 0; i < n && r == cudaSuccess; i++) {
    struct CUgraphNode_st *a = (struct CUgraphNode_st *)from[i], *b = (struct CUgraphNode_st *)to[i];
    if (!node_ok(from[i]) || !node_ok(to[i]) || b->g != graph) {
      r = cudaErrorInvalidValue;
      continue;
    }
    size_t k = 0;
    while (k < b->ndeps && b->deps[k] != a)
      k++;
    if (k == b->ndeps)
      r = cudaErrorInvalidValue;
    else
      b->deps[k] = b->deps[--b->ndeps];
  }
  pthread_mutex_unlock(&g_build_lock);
  return E(r);
}
cudaError_t cudaGraphDestroyNode(cudaGraphNode_t node) {
  if (!node_ok(node))
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  ((struct CUgraphNode_st *)node)->dead = 1; // its recorded nodes stay but are no longer emitted
  pthread_mutex_unlock(&g_build_lock);
  return E(cudaSuccess);
}

// ---- Capture into an existing graph ------------------------------------------------
cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t s, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                          const cudaGraphEdgeData *edgeData, size_t ndeps,
                                          enum cudaStreamCaptureMode mode) {
  (void)mode, (void)edgeData; // edge data only carries programmatic-launch hints
  if (!graph)
    return E(cudaErrorInvalidValue);
  for (size_t i = 0; i < ndeps; i++)
    if (!node_ok(deps[i]) || ((struct CUgraphNode_st *)deps[i])->g != graph)
      return E(cudaErrorInvalidValue);
  struct CUgraphNode_st **copy = ndeps ? malloc(ndeps * sizeof *copy) : NULL;
  if (ndeps && !copy)
    return E(cudaErrorMemoryAllocation);
  for (size_t i = 0; i < ndeps; i++)
    copy[i] = (struct CUgraphNode_st *)deps[i];
  pthread_mutex_lock(&g_build_lock);
  gbuild_t *b = build_for_edit(graph); // existing recorded nodes become a handle first
  pthread_mutex_unlock(&g_build_lock);
  if (!b) {
    free(copy);
    return E(cudaErrorMemoryAllocation);
  }
  tinynv_stream_t nvs = nvs_of(s);
  pthread_mutex_lock(&cap_lock);
  capture_t *c = NULL;
  int slot = -1;
  if (!cap_of(nvs))
    for (int k = 0; k < CAP_SLOTS && !c; k++)
      if (!caps[k].active)
        c = &caps[k], slot = k;
  if (!c) {
    pthread_mutex_unlock(&cap_lock);
    free(copy);
    return E(cudaErrorStreamCaptureUnsupported);
  }
  memset(c, 0, sizeof *c);
  c->g = graph;
  c->nvs = nvs;
  c->owner = pthread_self();
  c->active = 1;
  g_to[slot] = (gto_t){c, graph, graph->n, copy, ndeps};
  atomic_fetch_add(&cap_count, 1);
  g_captures++;
  pthread_mutex_unlock(&cap_lock);
  return E(cudaSuccess);
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t *pGraph) {
  tinynv_stream_t nvs = nvs_of(s);
  pthread_mutex_lock(&cap_lock);
  int slot = -1;
  for (int k = 0; k < CAP_SLOTS && slot < 0; k++)
    if (caps[k].active && caps[k].nvs == nvs && g_to[k].c == &caps[k])
      slot = k;
  if (slot < 0) {
    pthread_mutex_unlock(&cap_lock);
    return tiny_end_capture_flat(s, pGraph); // an ordinary capture
  }
  capture_t *c = &caps[slot];
  gto_t to = g_to[slot];
  int invalid = c->invalid;
  c->active = 0;
  c->g = NULL;
  c->njoined = c->nevs = 0;
  g_to[slot].c = NULL;
  atomic_fetch_sub(&cap_count, 1);
  pthread_mutex_unlock(&cap_lock);
  if (t_hit == c)
    t_hit = NULL;
  cudaError_t r = cudaSuccess;
  pthread_mutex_lock(&g_build_lock);
  if (invalid) { // the caller's graph keeps what it had; drop this capture's nodes
    free_nodes_tail(to.g, to.start);
    r = cudaErrorStreamCaptureInvalidated;
  } else {
    r = add_handle(NULL, to.g, (const cudaGraphNode_t *)to.deps, to.ndeps, cudaGraphNodeTypeGraph, to.start,
                   to.g->n - to.start, NULL);
  }
  pthread_mutex_unlock(&g_build_lock);
  free(to.deps);
  if (pGraph)
    *pGraph = r == cudaSuccess ? (cudaGraph_t)to.g : NULL;
  return E(r);
}

// ---- Instantiate, update, destroy ------------------------------------------------------
static cudaError_t flat_graph(struct CUgraph_st *graph, struct CUgraph_st *out, size_t **at, size_t *nh,
                              struct CUgraphNode_st ***handles) {
  memset(out, 0, sizeof *out);
  out->ranges = graph->ranges; // allocation identities checked at launch (capture.inc)
  flat_t f = {0};
  gbuild_t *b = build_of(graph, 0);
  size_t n = b ? b->n : 0;
  size_t *idx = n ? malloc(n * sizeof *idx) : NULL;
  if (n && !idx)
    return cudaErrorMemoryAllocation;
  for (size_t i = 0; i < n; i++)
    idx[i] = SIZE_MAX;
  cudaError_t r = flatten(graph, &f, idx, 0);
  if (r != cudaSuccess) {
    free(idx);
    free_nodes(f.nodes, f.n);
    return r;
  }
  out->nodes = f.nodes, out->n = f.n, out->cap = f.cap;
  if (at)
    *at = idx;
  else
    free(idx);
  if (nh)
    *nh = n;
  if (handles) {
    *handles = n ? malloc(n * sizeof **handles) : NULL;
    if (n && *handles)
      memcpy(*handles, b->h, n * sizeof **handles);
  }
  return cudaSuccess;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *pExec, cudaGraph_t graph, unsigned long long flags) {
  if (!pExec || !graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  int built = build_of(graph, 0) != NULL;
  if (!built) {
    pthread_mutex_unlock(&g_build_lock);
    return tiny_instantiate_flat(pExec, graph, flags);
  }
  struct CUgraph_st flat;
  size_t *at = NULL, nh = 0;
  struct CUgraphNode_st **handles = NULL;
  cudaError_t r = flat_graph(graph, &flat, &at, &nh, &handles);
  pthread_mutex_unlock(&g_build_lock);
  if (r != cudaSuccess)
    return E(r);
  r = tiny_instantiate_flat(pExec, &flat, flags);
  free_nodes(flat.nodes, flat.n);
  if (r != cudaSuccess) {
    free(at);
    free(handles);
    return r;
  }
  pthread_mutex_lock(&g_build_lock); // remember where each handle landed, for ExecKernelNodeSetParams
  if (g_nmaps == g_capmaps) {
    size_t c = g_capmaps ? g_capmaps * 2 : 16;
    gexec_map_t *p = realloc(g_maps, c * sizeof *p);
    if (p)
      g_maps = p, g_capmaps = c;
  }
  if (g_nmaps < g_capmaps)
    g_maps[g_nmaps++] = (gexec_map_t){*pExec, handles, at, nh};
  else
    free(at), free(handles);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo *info) {
  if (!exec || !graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  if (!build_of(graph, 0)) {
    pthread_mutex_unlock(&g_build_lock);
    return tiny_exec_update_flat(exec, graph, info);
  }
  struct CUgraph_st flat;
  cudaError_t r = flat_graph(graph, &flat, NULL, NULL, NULL);
  pthread_mutex_unlock(&g_build_lock);
  if (r != cudaSuccess)
    return E(r);
  r = tiny_exec_update_flat(exec, &flat, info);
  free_nodes(flat.nodes, flat.n);
  return r;
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
  pthread_mutex_lock(&g_build_lock);
  for (size_t i = 0; i < g_nmaps; i++)
    if (g_maps[i].e == exec) {
      free(g_maps[i].at);
      free(g_maps[i].h);
      g_maps[i] = g_maps[--g_nmaps];
      break;
    }
  pthread_mutex_unlock(&g_build_lock);
  return tiny_exec_destroy_flat(exec);
}
cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  if (!graph)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  gbuild_t *b = build_of(graph, 0);
  if (b) {
    for (size_t i = 0; i < b->n; i++) {
      if (b->h[i]->child) {
        free_nodes(b->h[i]->child->nodes, b->h[i]->child->n);
        free(b->h[i]->child);
      }
      free(b->h[i]->deps);
      node_extra_forget(b->h[i]);
      free(b->h[i]);
    }
    free(b->h);
    *b = g_builds[--g_nbuilds];
  }
  node_extra_forget_range(graph->nodes, graph->n); // extras keyed by this graph's recorded nodes
  pthread_mutex_unlock(&g_build_lock);
  return tiny_destroy_flat(graph);
}
cudaError_t cudaGraphClone(cudaGraph_t *pClone, cudaGraph_t original) {
  if (!pClone || !original)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  struct CUgraph_st flat;
  cudaError_t r = flat_graph(original, &flat, NULL, NULL, NULL);
  pthread_mutex_unlock(&g_build_lock);
  if (r != cudaSuccess)
    return E(r);
  struct CUgraph_st *g = calloc(1, sizeof *g);
  if (!g) {
    free_nodes(flat.nodes, flat.n);
    return E(cudaErrorMemoryAllocation);
  }
  *g = flat;
  g->ranges = (tiny_ranges){0}; // a clone is a fresh recording in dependency order
  if (!replace_ranges(&g->ranges, &original->ranges)) {
    free_nodes(g->nodes, g->n);
    free(g);
    return E(cudaErrorMemoryAllocation);
  }
  *pClone = (cudaGraph_t)g;
  return E(cudaSuccess);
}

// ---- Queries and parameter updates --------------------------------------------------------
cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t *nodes, size_t *count) {
  if (!g || !count)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  gbuild_t *b = build_of(g, 0);
  size_t live = 0;
  if (b) {
    for (size_t i = 0; i < b->n; i++)
      if (!b->h[i]->dead) {
        if (nodes && live < *count)
          nodes[live] = (cudaGraphNode_t)b->h[i];
        live++;
      }
  } else { // captured graph: each recorded node is its own node
    live = g->n;
    if (nodes)
      for (size_t i = 0; i < *count && i < g->n; i++)
        nodes[i] = (cudaGraphNode_t)&g->nodes[i];
  }
  pthread_mutex_unlock(&g_build_lock);
  if (nodes)
    for (size_t i = live; i < *count; i++)
      nodes[i] = NULL;
  if (!nodes || *count > live)
    *count = live;
  return E(cudaSuccess);
}
cudaError_t cudaGraphGetRootNodes(cudaGraph_t g, cudaGraphNode_t *nodes, size_t *count) {
  if (!g || !count)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  gbuild_t *b = build_of(g, 0);
  size_t roots = 0;
  if (b) {
    for (size_t i = 0; i < b->n; i++) {
      struct CUgraphNode_st *h = b->h[i];
      int live_deps = 0;
      for (size_t d = 0; d < h->ndeps; d++)
        live_deps += !h->deps[d]->dead;
      if (h->dead || live_deps)
        continue;
      if (nodes && roots < *count)
        nodes[roots] = (cudaGraphNode_t)h;
      roots++;
    }
  } else if (g->n) { // a captured recording runs in order: its first node is the root
    if (nodes && *count)
      nodes[0] = (cudaGraphNode_t)&g->nodes[0];
    roots = 1;
  }
  pthread_mutex_unlock(&g_build_lock);
  if (!nodes || *count > roots)
    *count = roots;
  return E(cudaSuccess);
}
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType *type) {
  if (!node || !type)
    return E(cudaErrorInvalidValue);
  if (node_ok(node)) {
    *type = ((struct CUgraphNode_st *)node)->type;
    return E(cudaSuccess);
  }
  switch (((gnode_t *)node)->kind) { // a node of a captured recording
  case 0: *type = cudaGraphNodeTypeKernel; break;
  case 1:
  case 3: *type = cudaGraphNodeTypeMemcpy; break;
  case 2: *type = cudaGraphNodeTypeMemset; break;
  case 4: *type = cudaGraphNodeTypeEventRecord; break;
  case 5: *type = cudaGraphNodeTypeWaitEvent; break;
  default: return E(cudaErrorNotSupported);
  }
  return E(cudaSuccess);
}
cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t *deps, size_t *count) {
  if (!node_ok(node) || !count)
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  struct CUgraphNode_st *h = (struct CUgraphNode_st *)node;
  size_t live = 0;
  for (size_t i = 0; i < h->ndeps; i++)
    if (!h->deps[i]->dead) {
      if (deps && live < *count)
        deps[live] = (cudaGraphNode_t)h->deps[i];
      live++;
    }
  pthread_mutex_unlock(&g_build_lock);
  if (!deps || *count > live)
    *count = live;
  return E(cudaSuccess);
}
static gnode_t *kernel_of(cudaGraphNode_t node) {
  if (node_ok(node)) {
    struct CUgraphNode_st *h = (struct CUgraphNode_st *)node;
    return h->type == cudaGraphNodeTypeKernel && h->count == 1 ? &h->g->nodes[h->first] : NULL;
  }
  return node && ((gnode_t *)node)->kind == 0 ? (gnode_t *)node : NULL;
}
cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node, const struct cudaKernelNodeParams *params) {
  pthread_mutex_lock(&g_build_lock);
  gnode_t *nd = kernel_of(node);
  cudaError_t r = nd ? kernel_node(nd, params) : cudaErrorInvalidValue;
  pthread_mutex_unlock(&g_build_lock);
  return E(r);
}
// Update one kernel node of an executable graph instantiated from a hand-built graph.
cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node,
                                             const struct cudaKernelNodeParams *params) {
  if (!exec || !node_ok(node))
    return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  cudaError_t r = cudaErrorInvalidValue;
  for (size_t i = 0; i < g_nmaps && r == cudaErrorInvalidValue; i++) {
    if (g_maps[i].e != exec)
      continue;
    for (size_t j = 0; j < g_maps[i].n; j++)
      if (g_maps[i].h[j] == (struct CUgraphNode_st *)node && g_maps[i].at[j] != SIZE_MAX &&
          ((struct CUgraphNode_st *)node)->type == cudaGraphNodeTypeKernel) {
        r = kernel_node(&exec->nodes[g_maps[i].at[j]], params);
        if (r == cudaSuccess)
          drop_resident(exec); // the driver's resident copy of this recording is stale now
        break;
      }
  }
  pthread_mutex_unlock(&g_build_lock);
  return E(r);
}

// ---- Kernel node parameters and attributes (P2.7 27-D, M-4) ---------------------------
// Per-node extras, keyed by the node handle: the kernelParams pointer array handed out by GetParams (valid until the
// node's parameters change, as in CUDA) and launch attributes set on the node. Attributes are stored and read back;
// this runtime launches every kernel the same way (one in-order queue, no priorities, no persisting L2 window), so
// values it cannot honour are refused as an Ampere GPU refuses them - cooperative launch, clusters larger than 1x1x1 -
// and the rest are recorded hints, the same as cudaLaunchKernelExC's attributes.
typedef struct {
  const void *node;
  void **ptrs;
  unsigned set;                          // bit per attribute id set on this node
  cudaLaunchAttributeValue v[16];
} node_extra_t;
static node_extra_t *g_extra;
static size_t g_nextra, g_capextra;
static node_extra_t *node_extra(const void *node, int create) {
  for (size_t i = 0; i < g_nextra; i++) if (g_extra[i].node == node) return &g_extra[i];
  if (!create) return NULL;
  if (g_nextra == g_capextra) {
    size_t c = g_capextra ? g_capextra * 2 : 32;
    node_extra_t *n = realloc(g_extra, c * sizeof *n);
    if (!n) return NULL;
    g_extra = n, g_capextra = c;
  }
  node_extra_t *e = &g_extra[g_nextra++];
  memset(e, 0, sizeof *e);
  e->node = node;
  return e;
}
static void node_extra_forget(const void *node) {
  for (size_t i = 0; i < g_nextra; i++)
    if (g_extra[i].node == node) { free(g_extra[i].ptrs); g_extra[i] = g_extra[--g_nextra]; return; }
}
static void node_extra_forget_range(const gnode_t *nodes, size_t n) {
  for (size_t i = 0; i < g_nextra;) {
    const gnode_t *k = (const gnode_t *)g_extra[i].node;
    if (nodes && k >= nodes && k < nodes + n) { free(g_extra[i].ptrs); g_extra[i] = g_extra[--g_nextra]; }
    else i++;
  }
}
extern const void *tiny_func_for_name(const char *name);
cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t node, struct cudaKernelNodeParams *p) {
  if (!p) return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  gnode_t *nd = kernel_of(node);
  tinynv_kernel_info_t ki;
  if (!nd || !nd->k || tinynv_kernel_info(nd->k, &ki) != TINYNV_OK) { pthread_mutex_unlock(&g_build_lock); return E(cudaErrorInvalidValue); }
  node_extra_t *e = node_extra(node, 1);
  void **ptrs = ki.num_params ? calloc((size_t)ki.num_params, sizeof *ptrs) : NULL;
  if (!e || (ki.num_params && !ptrs)) { free(ptrs); pthread_mutex_unlock(&g_build_lock); return E(cudaErrorMemoryAllocation); }
  for (int i = 0; i < ki.num_params; i++) ptrs[i] = nd->params ? nd->params + ki.params[i].offset : NULL;
  free(e->ptrs);
  e->ptrs = ptrs;
  memset(p, 0, sizeof *p);
  p->func = (void *)tiny_func_for_name(nd->name);
  p->gridDim = (dim3){nd->g[0], nd->g[1], nd->g[2]};
  p->blockDim = (dim3){nd->b[0], nd->b[1], nd->b[2]};
  p->sharedMemBytes = nd->smem;
  p->kernelParams = ptrs;
  p->extra = NULL;
  pthread_mutex_unlock(&g_build_lock);
  return E(p->func ? cudaSuccess : cudaErrorInvalidDeviceFunction);
}
static cudaError_t attr_check(cudaLaunchAttributeID id, const cudaLaunchAttributeValue *v) {
  switch (id) {
  case cudaLaunchAttributeCooperative: return v->cooperative ? cudaErrorNotSupported : cudaSuccess;  // cudaDevAttrCooperativeLaunch is 0
  case cudaLaunchAttributeClusterDimension:                                                         // clusters are sm_90+
    return (v->clusterDim.x <= 1 && v->clusterDim.y <= 1 && v->clusterDim.z <= 1) ? cudaSuccess : cudaErrorNotSupported;
  case cudaLaunchAttributeAccessPolicyWindow: case cudaLaunchAttributePriority: case cudaLaunchAttributeSynchronizationPolicy:
  case cudaLaunchAttributeClusterSchedulingPolicyPreference: case cudaLaunchAttributeMemSyncDomainMap:
  case cudaLaunchAttributeMemSyncDomain: case cudaLaunchAttributeProgrammaticStreamSerialization:
    return cudaSuccess;
  default: return (unsigned)id < 16 ? cudaErrorNotSupported : cudaErrorInvalidValue;
  }
}
static void attr_default(cudaLaunchAttributeID id, cudaLaunchAttributeValue *v) {
  memset(v, 0, sizeof *v);
  if (id == cudaLaunchAttributeClusterDimension) v->clusterDim.x = v->clusterDim.y = v->clusterDim.z = 1;
}
cudaError_t cudaGraphKernelNodeGetAttribute(cudaGraphNode_t node, cudaLaunchAttributeID id, cudaLaunchAttributeValue *out) {
  if (!out || (unsigned)id >= 16) return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  if (!kernel_of(node)) { pthread_mutex_unlock(&g_build_lock); return E(cudaErrorInvalidValue); }
  node_extra_t *e = node_extra(node, 0);
  if (e && (e->set >> id & 1u)) *out = e->v[id];
  else attr_default(id, out);
  pthread_mutex_unlock(&g_build_lock);
  return E(cudaSuccess);
}
cudaError_t cudaGraphKernelNodeSetAttribute(cudaGraphNode_t node, cudaLaunchAttributeID id, const cudaLaunchAttributeValue *v) {
  if (!v || (unsigned)id >= 16) return E(cudaErrorInvalidValue);
  cudaError_t r = attr_check(id, v);
  if (r != cudaSuccess) return E(r);
  pthread_mutex_lock(&g_build_lock);
  node_extra_t *e = kernel_of(node) ? node_extra(node, 1) : NULL;
  if (e) { e->v[id] = *v; e->set |= 1u << id; }
  pthread_mutex_unlock(&g_build_lock);
  return E(e ? cudaSuccess : cudaErrorInvalidValue);
}
cudaError_t cudaGraphKernelNodeCopyAttributes(cudaGraphNode_t dst, cudaGraphNode_t src) {
  pthread_mutex_lock(&g_build_lock);
  if (!kernel_of(dst) || !kernel_of(src)) { pthread_mutex_unlock(&g_build_lock); return E(cudaErrorInvalidValue); }
  node_extra_t *s = node_extra(src, 0);
  node_extra_t *d = node_extra(dst, 1);
  if (d) {
    d->set = s ? s->set : 0;
    if (s) memcpy(d->v, s->v, sizeof d->v);
  }
  pthread_mutex_unlock(&g_build_lock);
  return E(d ? cudaSuccess : cudaErrorMemoryAllocation);
}

// ---- Event record and wait nodes (P2.7 27-D, part of C-1) ------------------------------
// cudaEventRecordWithFlags(e, s, cudaEventRecordExternal) on a capturing stream: a node that records e at replay, as
// CUDA makes one. Ordinary records inside a capture stay what they were - joins between captured streams - and add no
// node, so graphs that only use events to join streams keep their shape (and resident-token eligibility).
int tiny_capture_event_node(const void *e, cudaStream_t s) {
  if (!e || !tinycudart_capturing_nv(nvs_of(s))) return 0;
  gnode_t *nd = node_new();
  if (!nd) { if (t_hit) t_hit->invalid = 1; return -1; }
  nd->kind = 4; nd->dst = (void *)e; nd->name = "cudaEventRecord";
  return 1;
}
static cudaError_t add_event_node(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps, size_t ndeps,
                                  cudaEvent_t ev, int kind, enum cudaGraphNodeType type) {
  if (!pNode || !graph || !ev) return E(cudaErrorInvalidValue);
  pthread_mutex_lock(&g_build_lock);
  size_t at;
  gnode_t *nd = append_node(graph, &at);
  if (!nd) { pthread_mutex_unlock(&g_build_lock); return E(cudaErrorMemoryAllocation); }
  nd->kind = kind; nd->dst = (void *)ev; nd->name = kind == 4 ? "cudaEventRecord" : "cudaStreamWaitEvent";
  cudaError_t r = add_handle(pNode, graph, deps, ndeps, type, at, 1, NULL);
  pthread_mutex_unlock(&g_build_lock);
  return r;
}
cudaError_t cudaGraphAddEventRecordNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                        size_t ndeps, cudaEvent_t ev) {
  return add_event_node(pNode, graph, deps, ndeps, ev, 4, cudaGraphNodeTypeEventRecord);
}
cudaError_t cudaGraphAddEventWaitNode(cudaGraphNode_t *pNode, cudaGraph_t graph, const cudaGraphNode_t *deps,
                                      size_t ndeps, cudaEvent_t ev) {
  return add_event_node(pNode, graph, deps, ndeps, ev, 5, cudaGraphNodeTypeWaitEvent);
}
static gnode_t *event_of(cudaGraphNode_t node, int kind) {
  if (node_ok(node)) {
    struct CUgraphNode_st *h = (struct CUgraphNode_st *)node;
    return h->count == 1 && h->g->nodes[h->first].kind == kind ? &h->g->nodes[h->first] : NULL;
  }
  return node && ((gnode_t *)node)->kind == kind ? (gnode_t *)node : NULL;
}
cudaError_t cudaGraphEventRecordNodeGetEvent(cudaGraphNode_t node, cudaEvent_t *out) {
  pthread_mutex_lock(&g_build_lock);
  gnode_t *nd = out ? event_of(node, 4) : NULL;
  if (nd) *out = (cudaEvent_t)nd->dst;
  pthread_mutex_unlock(&g_build_lock);
  return E(nd ? cudaSuccess : cudaErrorInvalidValue);
}
cudaError_t cudaGraphEventRecordNodeSetEvent(cudaGraphNode_t node, cudaEvent_t ev) {
  pthread_mutex_lock(&g_build_lock);
  gnode_t *nd = ev ? event_of(node, 4) : NULL;
  if (nd) nd->dst = (void *)ev;
  pthread_mutex_unlock(&g_build_lock);
  return E(nd ? cudaSuccess : cudaErrorInvalidValue);
}
cudaError_t cudaGraphEventWaitNodeGetEvent(cudaGraphNode_t node, cudaEvent_t *out) {
  pthread_mutex_lock(&g_build_lock);
  gnode_t *nd = out ? event_of(node, 5) : NULL;
  if (nd) *out = (cudaEvent_t)nd->dst;
  pthread_mutex_unlock(&g_build_lock);
  return E(nd ? cudaSuccess : cudaErrorInvalidValue);
}
