// Build an immutable schedule before launch. Unique IDs must denote one
// consistent tensor. Virtual intermediates live after the shared scratch area.

bool binary(const Operation &o) {
  return o.mode < 0 || o.mode == CUDNN_POINTWISE_ADD ||
         o.mode == CUDNN_POINTWISE_MUL || o.mode == CUDNN_POINTWISE_SUB ||
         o.mode == CUDNN_POINTWISE_DIV || o.mode == tinyMatmul;
}
S validatePoint(const Operation &o) {
  cudnnTensorStruct x, y, b;
  if (tensor(o.x, x) != ok || tensor(o.y, y) != ok || !same(x, y))
    return recordError(bad);
  if (binary(o)) {
    if (tensor(o.w, b) != ok || b.type != x.type)
      return recordError(bad);
    for (int i = 0; i < 4; i++)
      if (o.w.dims[i] != 1 && o.w.dims[i] != o.x.dims[i])
        return recordError(no);
  }
  return ok;
}
// A dynamic graph shares its dispatch order and kernel choices. Every
// concrete shape still gets validated dimensions and its own scratch offsets.
struct Topology {
  struct Step {
    int mode;
    int64_t input, rhs, output;
    cudnnDataType_t dtype;
    bool temporary;
  };
  std::vector<Step> steps;
  std::vector<int> order;
  int size = 0;
};
struct Schedule {
  bool dynamic = false;
  Topology topology() const {
    Topology result;
    result.size = size;
    result.steps.resize(size);
    result.order = order;
    for (int i = 0; i < size; i++) {
      const auto &o = ops[i];
      result.steps[i] = {o.mode, o.x.id, o.w.id, o.y.id, o.y.dtype, o.y.temp};
    }
    return result;
  }
  bool specialize(const Topology &cached) {
    if (!dynamic || size != cached.size)
      return false;
    for (int i = 0; i < size; i++) {
      const auto &o = ops[i];
      const auto &step = cached.steps[i];
      if (o.mode != step.mode || o.x.id != step.input || o.w.id != step.rhs ||
          o.y.id != step.output || o.y.dtype != step.dtype ||
          o.y.temp != step.temporary)
        return false;
    }
    order = cached.order;
    return true;
  }
  std::vector<Operation> ops;
  std::vector<Tensor> tensors;
  std::vector<int> order;
  int size = 0, used = 0;
  size_t bytes = 0;
  int find(int64_t id) const {
    for (int i = 0; i < used; i++)
      if (tensors[i].id == id)
        return i;
    return -1;
  }
  int add(Tensor t) {
    int idx = find(t.id);
    if (idx < 0) {
      tensors.push_back(t);
      return used++;
    }
    auto &orig = tensors[idx];
    if (orig.dtype != t.dtype || orig.temp != t.temp ||
        orig.alignment != t.alignment ||
        std::memcmp(orig.dims, t.dims, sizeof(t.dims)) ||
        std::memcmp(orig.strides, t.strides, sizeof(t.strides)))
      return -1;
    return idx;
  }
  S compile() {
    used = 0;
    bytes = 0;
    tensors.clear();
    order.resize(size);
    std::vector<int> producer(3 * size, -1);
    for (int i = 0; i < size; i++) {
      auto &o = ops[i];
      int out = add(o.y);
      if (out < 0 || producer[out] >= 0 || add(o.x) < 0 ||
          (binary(o) && add(o.w) < 0))
        return recordError(bad);
      if (o.mode < 0 && o.y.temp && o.beta != 0)
        return recordError(bad);
      producer[out] = i;
      bytes = std::max(bytes, o.bytes);
    }
    std::vector<char> available(used), done(size);
    for (int i = 0; i < used; i++) {
      auto &t = tensors[i];
      available[i] = producer[i] < 0;
      if (!t.temp)
        continue;
      if (available[i] || t.alignment > 256)
        return recordError(bad);
      const size_t extent = size_t(t.dims[0]) * t.dims[1] * t.dims[2] *
                            t.dims[3] * (t.dtype == CUDNN_DATA_FLOAT ? 4 : 2);
      if (bytes > size_t(INT64_MAX) - 255 - extent)
        return recordError(no);
      bytes = (bytes + 255) & ~size_t(255);
      t.offset = bytes;
      bytes += extent;
    }
    for (int step = 0; step < size; step++) {
      int i = 0;
      for (; i < size; i++) {
        auto &o = ops[i];
        if (done[i] || !available[find(o.x.id)] ||
            (binary(o) && !available[find(o.w.id)]))
          continue;
        order[step] = i;
        done[i] = true;
        available[find(o.y.id)] = true;
        break;
      }
      if (i == size)
        return recordError(bad);
    }
    return ok;
  }
};
