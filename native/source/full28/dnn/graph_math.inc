// Contiguous batched matrix products (rank 3 or 4, broadcast batch dims) and
// reductions over any set of axes (each output dim equals the input's or 1).
S validateMath(const Operation &op, unsigned mask) {
  cudnnTensorStruct x, b, y;
  if (tensor(op.x, x) != ok || tensor(op.y, y) != ok || x.type != y.type)
    return recordError(bad);
  if (op.mode == tinyMatmul) {
    if (mask != 15 || tensor(op.w, b) != ok || b.type != x.type || x.w != b.h ||
        x.h != y.h || b.w != y.w)
      return recordError(bad);
    for (int i = 0; i < 2; i++) {
      int a = op.x.dims[i], r = op.w.dims[i];
      if ((a != r && a != 1 && r != 1) || op.y.dims[i] != std::max(a, r))
        return recordError(bad);
    }
  } else {
    if (mask != 13)
      return recordError(no);
    int a[] = {x.n, x.c, x.h, x.w}, r[] = {y.n, y.c, y.h, y.w};
    for (int i = 0; i < 4; i++)
      if (r[i] != a[i] && r[i] != 1)
        return recordError(bad);
  }
  return ok;
}
