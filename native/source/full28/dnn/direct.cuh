// A thread owns one result and accumulates its entire reduction in FP32.
// No temporary matrices, atomics or cross-block reductions are required.
template <class T>
__global__ void directConv(Op op, Plan p, const T *a, const T *b, T *out,
                           float alpha, float beta) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto x = p.x, w = p.w, y = p.y;
  auto d = p.conv;
  auto shape = op == Forward ? y : (op == Data ? x : w);
  if (i >= shape.n * shape.c * shape.h * shape.w)
    return;
  int col = i % shape.w, row = i / shape.w % shape.h;
  int channel = i / shape.w / shape.h % shape.c,
      batch = i / shape.w / shape.h / shape.c;
  float sum = 0;
  if (op == Forward) {
    int first = channel / p.channels * w.c;
    for (int c = 0; c < w.c; c++)
      for (int r = 0; r < w.h; r++) {
        int h = row * d.sh - d.ph + r * d.dh;
        if (h < 0 || h >= x.h)
          continue;
        for (int s = 0; s < w.w; s++) {
          int j = col * d.sw - d.pw + s * d.dw;
          if (j >= 0 && j < x.w)
            sum += float(a[((batch * x.c + first + c) * x.h + h) * x.w + j]) *
                   float(b[((channel * w.c + c) * w.h + r) * w.w + s]);
        }
      }
  } else if (op == Data) {
    int first = channel / w.c * p.channels;
    for (int k = first; k < first + p.channels; k++)
      for (int r = 0; r < w.h; r++) {
        int h = row + d.ph - r * d.dh;
        if (h < 0 || h % d.sh || h / d.sh >= y.h)
          continue;
        for (int s = 0; s < w.w; s++) {
          int j = col + d.pw - s * d.dw;
          if (j >= 0 && j % d.sw == 0 && j / d.sw < y.w)
            sum +=
                float(a[((k * w.c + channel % w.c) * w.h + r) * w.w + s]) *
                float(b[((batch * y.c + k) * y.h + h / d.sh) * y.w + j / d.sw]);
        }
      }
  } else {
    int c = batch / p.channels * w.c + channel;
    for (int n = 0; n < x.n; n++)
      for (int h = 0; h < y.h; h++) {
        int r = h * d.sh - d.ph + row * d.dh;
        if (r < 0 || r >= x.h)
          continue;
        for (int j = 0; j < y.w; j++) {
          int s = j * d.sw - d.pw + col * d.dw;
          if (s >= 0 && s < x.w)
            sum += float(a[((n * x.c + c) * x.h + r) * x.w + s]) *
                   float(b[((n * y.c + batch) * y.h + h) * y.w + j]);
        }
      }
  }
  store(out + i, sum, alpha, beta);
}
