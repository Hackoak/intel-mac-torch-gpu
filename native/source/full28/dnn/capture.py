"""Generate private runtime sources from the pinned TinyGPU tree."""

import sys
from pathlib import Path

src, dest = map(Path, sys.argv[1:])
text = (src / "compat_newer.c").read_text()
(dest / "compat_newer.c").write_text(
    text[: text.index("cudaError_t cudaGraphGetNodes(")]
    # P2.7 27-D: graph_build.inc implements cudaGraphKernelNodeGetAttribute, so its stub goes too.
    + text[text.index("}\n", text.index("cudaError_t cudaGraphKernelNodeGetAttribute(")) + 2 :]
)

text = (src / "cudart.c").read_text()


def change(old, new, count=1):
    global text
    assert text.count(old) == count, old
    text = text.replace(old, new)


change(
    "int dev; } devrange_t;",
    "int dev; uint64_t id; } devrange_t;\nstatic uint64_t next_range_id;",
)
change(
    "va, size, tinycudart_current_device()};",
    "va, size, tinycudart_current_device(), ++next_range_id};",
)
change("va, size, dev};", "va, size, dev, ++next_range_id};")
change(
    '{ extern void tinycudart_capture_note(const char*); tinycudart_capture_note("cudaMalloc"); }',
    "extern void tiny_capture_allocation(uint64_t);",
)
# P2.7: cudaFree hands managed allocations (cudart_extra.c) back first.
change(
    "cudaError_t cudaFree(void* p){ ",
    "cudaError_t cudaFree(void* p){ { extern int tiny_managed_free(void *); if (p && tiny_managed_free(p)) return g_lasterr=cudaSuccess; } ",
)
change(
    "if (s==TINYNV_OK && d) devrange_add((uint64_t)d, sz ? sz : 1);",
    "if (s==TINYNV_OK && d) { devrange_add((uint64_t)d, sz ? sz : 1); tiny_capture_allocation((uint64_t)d); }",
)
text += """
uint64_t tiny_range_id(uint64_t address) {
  int device = tinycudart_current_device();
  uint64_t id = 0;
  pthread_mutex_lock(&g_devr_lock);
  for (size_t i=0; i<g_ndevr; ++i)
    if (g_devr[i].va==address && g_devr[i].dev==device) {
      id=g_devr[i].id;
      break;
    }
  pthread_mutex_unlock(&g_devr_lock);
  return id;
}
"""
# P2.7 27-D: cudaGraphKernelNodeGetParams hands back the host function; a recorded node keeps the registered name.
text += """
const void *tiny_func_for_name(const char *name) {
  if (!name) return NULL;
  for (size_t i = 0; i < g_fcap; i++) if (g_funcs[i].hostfun && g_funcs[i].name == name) return g_funcs[i].hostfun;
  for (size_t i = 0; i < g_fcap; i++) if (g_funcs[i].hostfun && g_funcs[i].name && !strcmp(g_funcs[i].name, name)) return g_funcs[i].hostfun;
  return NULL;
}
"""
(dest / "cudart.c").write_text(text)
text = (src / "graph.c").read_text()
change(
    "struct CUgraph_st {",
    """typedef struct { uint64_t address,id; } tiny_range;
typedef struct { size_t count,capacity; tiny_range *items; } tiny_ranges;
static int replace_ranges(tiny_ranges *to,const tiny_ranges *from) {
  size_t bytes=from->count*sizeof(tiny_range);
  tiny_range *copy=bytes?malloc(bytes):NULL;
  if(bytes && !copy)return 0;
  if(bytes)memcpy(copy,from->items,bytes);
  free(to->items);
  *to=(tiny_ranges){from->count,from->count,copy};
  return 1;
}
extern uint64_t tiny_range_id(uint64_t);
struct CUgraph_st { tiny_ranges ranges;""",
)
change("struct CUgraphExec_st {", "struct CUgraphExec_st { tiny_ranges ranges;")
change(
    "free_nodes(g->nodes, g->n); free(g);",
    "free_nodes(g->nodes,g->n); free(g->ranges.items); free(g);",
    2,
)
change(
    "free_nodes(e->nodes, e->n); free(e);",
    "free_nodes(e->nodes,e->n); free(e->ranges.items); free(e);",
)
change(
    "if (!e->nodes) { free(e); return E(cudaErrorMemoryAllocation); }",
    """if (!e->nodes || !replace_ranges(&e->ranges,&g->ranges)) {
    if(e->nodes)free_nodes(e->nodes,g->n);
    free(e);
    return E(cudaErrorMemoryAllocation);
  }""",
)
change(
    "if (!fresh) return E(cudaErrorMemoryAllocation);",
    """if (!fresh || !replace_ranges(&e->ranges,&g->ranges)) {
    if(fresh)free_nodes(fresh,g->n);
    return E(cudaErrorMemoryAllocation);
  }""",
)
change(
    "  cudaError_t r;\n  // its recording",
    """  for (size_t i=0; i<e->ranges.count; ++i)
    if (tiny_range_id(e->ranges.items[i].address) != e->ranges.items[i].id)
      return E(cudaErrorInvalidDevicePointer);
  cudaError_t r;
  // its recording""",
)
# P2.7 27-C: graph_build.inc wraps these with hand-built-graph support.
for name, flat in [("cudaStreamEndCapture", "tiny_end_capture_flat"), ("cudaGraphInstantiate", "tiny_instantiate_flat"),
                   ("cudaGraphDestroy", "tiny_destroy_flat"), ("cudaGraphExecUpdate", "tiny_exec_update_flat"),
                   ("cudaGraphExecDestroy", "tiny_exec_destroy_flat")]:
    change(f"cudaError_t {name}(", f"static cudaError_t {flat}(")
# P2.7 27-D: event record nodes (kind 4, an external-flag cudaEventRecord inside a capture or
# cudaGraphAddEventRecordNode) record their event at replay; event wait nodes (kind 5) need nothing on one in-order
# queue, where everything submitted before the replay has already been ordered ahead of it.
change(
    "static cudaError_t run_other(const gnode_t *nd, cudaStream_t s, tinynv_stream_t nvs, int as_chain) {\n",
    "static cudaError_t run_other(const gnode_t *nd, cudaStream_t s, tinynv_stream_t nvs, int as_chain) {\n"
    "  if (nd->kind == 4) return cudaEventRecord((cudaEvent_t)nd->dst, s);\n"
    "  if (nd->kind == 5) return cudaSuccess;\n",
)
(dest / "graph.c").write_text(
    text + "\n" + Path("capture.inc").read_text() + "\n" + Path("graph_build.inc").read_text()
)
(dest / "extra.c").write_text(
    Path("../cudart_extra.c").read_text()
    + "\nint tiny_capture_relaxed(void) { return capture_mode == cudaStreamCaptureModeRelaxed; }\n"
)
