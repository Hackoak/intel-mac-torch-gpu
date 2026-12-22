// Included after graph.c. PyTorch's private allocator owns relaxed-mode
// allocations through replay. Check their allocation identities before launch.
extern uint64_t tiny_range_id(uint64_t address);
extern int tiny_capture_relaxed(void);
// The runtime's own allocations (an event's timestamp slot, created when PyTorch first records an event, which can be
// inside a capture) are not the caller's work and are neither counted nor tied to the capture (P2.7 27-D).
static _Thread_local int t_internal_alloc;
void tiny_capture_internal(int on) { t_internal_alloc = on; }
void tiny_capture_allocation(uint64_t address) {
  if (t_internal_alloc || !my_capture_open())
    return;
  if (!tiny_capture_relaxed()) {
    tinycudart_capture_note("cudaMalloc");
    return;
  }
  uint64_t id = tiny_range_id(address);
  pthread_mutex_lock(&cap_lock);
  for (int i = 0; i < CAP_SLOTS; ++i) {
    if (!caps[i].active || !pthread_equal(caps[i].owner, pthread_self()))
      continue;
    tiny_ranges *r = &caps[i].g->ranges;
    if (!id) {
      caps[i].invalid = 1;
      continue;
    }
    if (r->count == r->capacity) {
      if (r->capacity > SIZE_MAX / 2 / sizeof(tiny_range)) {
        caps[i].invalid = 1;
        continue;
      }
      size_t cap = r->capacity ? r->capacity * 2 : 16;
      tiny_range *tmp = realloc(r->items, cap * sizeof(tiny_range));
      if (!tmp) {
        caps[i].invalid = 1;
        continue;
      }
      r->items = tmp;
      r->capacity = cap;
    }
    r->items[r->count++] = (tiny_range){address, id};
  }
  pthread_mutex_unlock(&cap_lock);
}
// cudaGraphGetNodes and cudaGraphNodeGetType: graph_build.inc (P2.7 27-C).
