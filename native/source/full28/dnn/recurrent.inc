// cudnnRNN* v8 API on the recurrent engine in recurrent.cuh. Supported: FP32,
// RNN (ReLU, tanh), LSTM and GRU, any number of layers, one or two
// directions, LSTM projection, per-sequence lengths and the three data
// layouts. Accepted limits: double bias only, linear input, no dropout
// between layers, FP32 data.
//
// Weight space, per pseudo-layer (layer * dirs + direction), in floats:
//   W [G][H][In]  U [G][H][P]  input bias [G][H]  recurrent bias [G][H]
//   then Wr [P][H] for LSTM projection. In is the input width for layer 0
//   and dirs * P above it. This matches PyTorch's parameter order.
// Workspace: device lengths, per-batch carries, two ping-pong
//   [T][B][max(In, dirs*P)] buffers. Reserve (training): the gathered input,
//   every layer's output, then per pseudo-layer gate slots and, with a
//   projection, o*tanh(c) and the projected output gradient.
namespace {
using R = cudnnRNNDescriptor_t;
using D = cudnnRNNDataDescriptor_t;
bool projected(R r) { return r->mode == CUDNN_LSTM && r->proj != r->hidden; }
int inWidth(R r, int layer) { return layer ? r->dirs * r->proj : r->input; }
size_t layerFloats(R r, int layer) {
  size_t G = r->gates, H = r->hidden, P = r->proj;
  return G * H * (inWidth(r, layer) + P + 2) + (projected(r) ? P * H : 0);
}
size_t weightFloats(R r) {
  size_t n = 0;
  for (int l = 0; l < r->layers; l++)
    n += r->dirs * layerFloats(r, l);
  return n;
}
size_t weightOffset(R r, int pseudo) {
  size_t n = 0;
  for (int i = 0; i < pseudo; i++)
    n += layerFloats(r, i / r->dirs);
  return n;
}
size_t weights(R r) { return sizeof(float) * weightFloats(r); }
// Workspace and reserve layouts, in 4-byte units.
struct Layout {
  size_t T, B, In, H, P, wide, ints, carries, work;
  size_t x0, ys, gates, proj, reserve;
};
Layout layout(R r, D x) {
  Layout s{};
  s.T = x->steps;
  s.B = x->batch;
  s.In = r->input;
  s.H = r->hidden;
  s.P = r->proj;
  s.wide = std::max<size_t>(s.In, r->dirs * s.P);
  s.ints = s.B;
  s.carries = 5 * s.B * s.H + s.B * s.P;
  s.work = s.ints + s.carries + 2 * s.T * s.B * s.wide;
  s.x0 = s.T * s.B * s.In;
  s.ys = r->layers * s.T * s.B * r->dirs * s.P;
  s.gates = s.T * s.B * s.H * 8;
  s.proj = projected(r) ? s.T * s.B * (s.H + s.P) : 0;
  s.reserve = s.x0 + s.ys + r->layers * r->dirs * (s.gates + s.proj);
  return s;
}
bool rnnInput(R r, D x) {
  return r && x && r->hidden > 0 && x->steps > 0 && x->width == r->input &&
         int64_t(x->steps) * x->batch * std::max(r->hidden * 8, x->width) <
             INT_MAX;
}
bool hidden(X d, R r, D x, int width) {
  return d && same(*d, {r->layers * r->dirs, x->batch, width, 1,
                        CUDNN_DATA_FLOAT});
}
struct Run {
  Layout s;
  int *len;
  float *cell, *dh, *dc, *dm, *carry, *mstep, *bufA, *bufB;
  // Reserve (training)
  float *x0, *ys;
};
float *gatesOf(R r, const Run &u, float *reserve, int pseudo) {
  return reserve + u.s.x0 + u.s.ys + pseudo * (u.s.gates + u.s.proj);
}
// Validate the call and upload lengths and row tables into the workspace.
S prepare(H h, R r, const int32_t *devLengths, D x, D y, X hd, X cd,
          bool training, size_t nw, const void *w, size_t nb, void *work,
          size_t nr, void *reserve, Run &u) {
  if (!h || !rnnInput(r, x) || !y || x->steps != y->steps ||
      x->batch != y->batch || x->layout != y->layout ||
      x->lengths != y->lengths || y->width != r->dirs * r->proj ||
      !hidden(hd, r, x, r->proj) ||
      (cd && r->mode == CUDNN_LSTM && !hidden(cd, r, x, r->hidden)) ||
      nw < weights(r) || !w)
    return recordError(bad);
  u = {};
  u.s = layout(r, x);
  if (nb < u.s.work * 4 || !work || (training && (!reserve || nr < u.s.reserve * 4)))
    return recordError(bad);
  if (r->algo == CUDNN_RNN_ALGO_PERSIST_DYNAMIC && r->built != x->batch)
    return recordError(bad);
  auto ints = static_cast<int *>(work);
  u.len = ints;
  auto f = reinterpret_cast<float *>(ints + u.s.ints);
  size_t BH = u.s.B * u.s.H;
  u.cell = f;
  u.dc = f + BH;
  u.dm = f + 2 * BH;
  u.carry = f + 3 * BH;
  u.mstep = f + 4 * BH;
  u.dh = f + 5 * BH;
  u.bufA = f + u.s.carries;
  u.bufB = u.bufA + u.s.T * u.s.B * u.s.wide;
  if (training) {
    u.x0 = static_cast<float *>(reserve);
    u.ys = u.x0 + u.s.x0;
  }
  // Device lengths, without touching host memory when possible so the call
  // can be captured into a CUDA graph: the caller's devSeqLengths, or a fill
  // when every sequence has the same length.
  auto &L = x->lengths;
  bool equal = std::all_of(L.begin(), L.end(), [&](int v) { return v == L[0]; });
  cudaError_t e;
  if (devLengths)
    e = cudaMemcpyAsync(u.len, devLengths, u.s.B * 4, cudaMemcpyDeviceToDevice,
                        h->stream);
  else if (equal)
    e = recurrentFill(h->stream, u.len, int(u.s.B), L[0]) == ok
            ? cudaSuccess
            : cudaErrorLaunchFailure;
  else // host lengths: wait so the vector may be released on return
    e = cudaMemcpyAsync(u.len, L.data(), u.s.B * 4, cudaMemcpyHostToDevice,
                        h->stream) == cudaSuccess
            ? cudaStreamSynchronize(h->stream)
            : cudaErrorInvalidValue;
  if (e != cudaSuccess)
    return recordError(CUDNN_STATUS_EXECUTION_FAILED);
  return ok;
}
// Engine parameters for one layer and direction.
Recurrent engine(R r, const Run &u, const void *w, float *reserve, int layer,
                 int dir, bool training) {
  Recurrent p{};
  int pseudo = layer * r->dirs + dir;
  p.r = *r;
  p.T = u.s.T;
  p.B = u.s.B;
  p.In = inWidth(r, layer);
  p.H = r->hidden;
  p.P = r->proj;
  p.G = r->gates;
  p.reverse = dir == 1;
  p.training = training;
  p.len = u.len;
  auto base = static_cast<const float *>(w) + weightOffset(r, pseudo);
  size_t GH = size_t(p.G) * p.H;
  p.W = base;
  p.U = p.W + GH * p.In;
  p.bx = p.U + GH * p.P;
  p.bh = p.bx + GH;
  p.Wr = projected(r) ? p.bh + GH : nullptr;
  p.yStride = r->dirs * p.P;
  p.off = dir * p.P;
  p.cell = u.cell;
  p.dh = u.dh;
  p.dc = u.dc;
  p.dm = u.dm;
  p.carry = u.carry;
  p.m = u.mstep;
  if (training) {
    p.gates = gatesOf(r, u, reserve, pseudo);
    if (p.Wr) {
      p.m = p.gates + u.s.gates;
      p.dh_total = p.m + u.s.T * u.s.B * u.s.H;
    }
  }
  return p;
}
const float *layerInput(const Run &u, int layer, int dirsP) {
  return layer ? u.ys + size_t(layer - 1) * u.s.T * u.s.B * dirsP : u.x0;
}
} // namespace
extern "C" {
DESCRIPTOR(RNN, R)
DESCRIPTOR(RNNData, D)
S cudnnSetRNNDescriptor_v8(R r, cudnnRNNAlgo_t algo, cudnnRNNMode_t mode,
                           cudnnRNNBiasMode_t bias, cudnnDirectionMode_t dir,
                           cudnnRNNInputMode_t in, cudnnDataType_t dt,
                           cudnnDataType_t prec, cudnnMathType_t math,
                           int32_t I, int32_t Hn, int32_t proj, int32_t layers,
                           cudnnDropoutDescriptor_t drop, uint32_t flags) {
  if (!r || I <= 0 || Hn <= 0 || layers <= 0 || mode < CUDNN_RNN_RELU ||
      mode > CUDNN_GRU || (dir != CUDNN_UNIDIRECTIONAL && dir != CUDNN_BIDIRECTIONAL) ||
      proj <= 0 || proj > Hn || (mode != CUDNN_LSTM && proj != Hn))
    return recordError(bad);
  if (algo < CUDNN_RNN_ALGO_STANDARD || algo >= CUDNN_RNN_ALGO_COUNT || bias != CUDNN_RNN_DOUBLE_BIAS ||
      in != CUDNN_LINEAR_INPUT || dt != CUDNN_DATA_FLOAT || prec != CUDNN_DATA_FLOAT ||
      (math != CUDNN_DEFAULT_MATH && math != CUDNN_FMA_MATH) ||
      (drop && drop->prob != 0) || flags > 1)
    return recordError(no);
  int gates = mode == CUDNN_LSTM ? 4 : mode == CUDNN_GRU ? 3 : 1;
  int dirs = dir == CUDNN_BIDIRECTIONAL ? 2 : 1;
  int64_t wide = std::max<int64_t>(I, int64_t(dirs) * proj);
  if (int64_t(gates) * Hn * (wide + proj + 2 + Hn) * layers * dirs > INT_MAX)
    return recordError(no);
  *r = {int(mode), I, Hn, gates, math, drop, flags};
  r->algo = algo;
  r->proj = proj;
  r->layers = layers;
  r->dirs = dirs;
  return ok;
}
S cudnnSetRNNDataDescriptor(D d, cudnnDataType_t type,
                            cudnnRNNDataLayout_t layout, int T, int B,
                            int width, const int *lengths, void *pad) {
  if (!d || !lengths || T < 1 || B < 1 || width < 1 || T > INT_MAX / B / width ||
      (layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED &&
       layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED &&
       layout != CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED))
    return recordError(bad);
  for (int i = 0; i < B; i++)
    if (lengths[i] < 0 || lengths[i] > T ||
        (layout == CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED && i &&
         lengths[i] > lengths[i - 1])) // packed batches sort by length
      return recordError(bad);
  if (type != CUDNN_DATA_FLOAT)
    return recordError(no);
  d->steps = T;
  d->batch = B;
  d->width = width;
  d->fill = pad != nullptr;
  d->padding = pad ? *static_cast<float *>(pad) : 0.f;
  d->layout = layout;
  d->lengths.assign(lengths, lengths + B);
  return ok;
}
S cudnnGetRNNTempSpaceSizes(H h, R r, cudnnForwardMode_t mode, D x,
                            size_t *work, size_t *save) {
  if (!h || !rnnInput(r, x) || (!work && !save) ||
      (mode != CUDNN_FWD_MODE_TRAINING && mode != CUDNN_FWD_MODE_INFERENCE))
    return recordError(bad);
  auto s = layout(r, x);
  if (work)
    *work = s.work * 4;
  if (save)
    *save = mode == CUDNN_FWD_MODE_TRAINING ? s.reserve * 4 : 0;
  return ok;
}
S cudnnGetRNNWeightSpaceSize(H h, R r, size_t *n) {
  if (!h || !r || !r->hidden || !n)
    return recordError(bad);
  *n = weights(r);
  return ok;
}
S cudnnGetRNNWeightParams(H h, R r, int32_t pseudo, size_t n, const void *buf,
                          int32_t id, X md, void **mat, X bd, void **bias) {
  int G = r ? r->gates : 0;
  bool proj = r && projected(r) && id == 8;
  if (!h || !r || !r->hidden || !buf || n < weights(r) || pseudo < 0 ||
      pseudo >= r->layers * r->dirs || id < 0 || (id >= 2 * G && !proj) ||
      (!md && !bd))
    return recordError(bad);
  int In = inWidth(r, pseudo / r->dirs), K = r->hidden, P = r->proj;
  auto base = (float *)buf + weightOffset(r, pseudo);
  float *biases = base + size_t(G) * K * (In + P);
  if (md) {
    // Projection [P][H]; gate matrices [H][In] (input) or [H][P] (recurrent).
    int rows = proj ? P : K, width = proj ? K : id < G ? In : P;
    int dims[] = {1, rows, width}, stride[] = {rows * width, width, 1};
    auto err =
        cudnnSetTensorNdDescriptor(md, CUDNN_DATA_FLOAT, 3, dims, stride);
    if (err != ok)
      return err;
    if (mat)
      *mat = proj ? biases + 2 * G * K
             : id < G ? base + size_t(id) * K * In
                      : base + size_t(G) * K * In + size_t(id - G) * K * P;
  }
  if (bd) {
    if (proj) { // the projection has no bias
      if (bias)
        *bias = nullptr;
    } else {
      int dims[] = {1, K, 1}, stride[] = {K, 1, 1};
      auto err =
          cudnnSetTensorNdDescriptor(bd, CUDNN_DATA_FLOAT, 3, dims, stride);
      if (err != ok)
        return err;
      if (bias)
        *bias = biases + size_t(id) * K;
    }
  }
  return ok;
}
S cudnnRNNForward(H h, R r, cudnnForwardMode_t mode, const int32_t *lengths,
                  D x, const void *src, D y, void *out, X hd, const void *hx,
                  void *hy, X cd, const void *cx, void *cy, size_t nw,
                  const void *w, size_t nb, void *work, size_t nr,
                  void *reserve) {
  if (!src || !out || (r && r->mode == CUDNN_LSTM && !cd) ||
      (mode != CUDNN_FWD_MODE_TRAINING && mode != CUDNN_FWD_MODE_INFERENCE))
    return recordError(bad);
  bool training = mode == CUDNN_FWD_MODE_TRAINING;
  Run u;
  auto err = prepare(h, r, lengths, x, y, hd, cd, training, nw, w, nb, work,
                     nr, reserve, u);
  if (err != ok)
    return err;
  auto s = h->stream;
  size_t T = u.s.T, B = u.s.B, dirsP = r->dirs * u.s.P;
  float *input = training ? u.x0 : u.bufA;
  err = recurrentGather(s, T, B, u.s.In, x->layout, u.len, (const float *)src, input);
  float *output = nullptr;
  for (int l = 0; l < r->layers && err == ok; l++) {
    output = training ? u.ys + l * T * B * dirsP : (input == u.bufA ? u.bufB : u.bufA);
    for (int d = 0; d < r->dirs && err == ok; d++) {
      auto p = engine(r, u, w, (float *)reserve, l, d, training);
      int pseudo = l * r->dirs + d;
      p.x = input;
      p.y = output;
      p.hx = hx ? (const float *)hx + pseudo * B * u.s.P : nullptr;
      p.hy = hy ? (float *)hy + pseudo * B * u.s.P : nullptr;
      p.cx = cx && r->mode == CUDNN_LSTM ? (const float *)cx + pseudo * B * u.s.H : nullptr;
      p.cy = cy && r->mode == CUDNN_LSTM ? (float *)cy + pseudo * B * u.s.H : nullptr;
      for (int step = 0; step < int(T) && err == ok; step++) {
        p.step = step;
        err = recurrentForwardStep(s, p);
      }
    }
    input = output;
  }
  if (err == ok)
    err = recurrentScatter(s, T, B, dirsP, y->layout, u.len, output, (float *)out,
                           y->fill, y->padding);
  return recordError(err);
}
S cudnnRNNBackwardData_v8(H h, R r, const int32_t *lengths, D y,
                          const void *out, const void *dy, D x, void *dx, X hd,
                          const void *hx, const void *dhy, void *dhx, X cd,
                          const void *, const void *dcy, void *dcx, size_t nw,
                          const void *w, size_t nb, void *work, size_t nr,
                          void *reserve) {
  if (!out || !dy || !dx || (r && r->mode == CUDNN_LSTM && !cd))
    return recordError(bad);
  Run u;
  auto err = prepare(h, r, lengths, x, y, hd, cd, true, nw, w, nb, work, nr,
                     reserve, u);
  if (err != ok)
    return err;
  auto s = h->stream;
  size_t T = u.s.T, B = u.s.B, P = u.s.P, Hn = u.s.H, dirsP = r->dirs * P;
  float *grad = u.bufA, *next = u.bufB; // gradient of the current layer output
  err = recurrentGather(s, T, B, dirsP, y->layout, u.len, (const float *)dy, grad);
  for (int l = r->layers - 1; l >= 0 && err == ok; l--) {
    for (int d = 0; d < r->dirs && err == ok; d++) {
      auto p = engine(r, u, w, (float *)reserve, l, d, true);
      int pseudo = l * r->dirs + d;
      p.x = layerInput(u, l, dirsP);
      p.y = u.ys + l * T * B * dirsP;
      p.dy = grad;
      p.dx = next;
      p.hx = hx ? (const float *)hx + pseudo * B * P : nullptr;
      p.dhx = dhx ? (float *)dhx + pseudo * B * P : nullptr;
      p.dcx = dcx && r->mode == CUDNN_LSTM ? (float *)dcx + pseudo * B * Hn : nullptr;
      auto init = [&](float *dst, const void *src, size_t n) {
        return src ? cudaMemcpyAsync(dst, (const float *)src + pseudo * n,
                                     n * 4, cudaMemcpyDeviceToDevice, s)
                   : cudaMemsetAsync(dst, 0, n * 4, s);
      };
      if (init(u.dh, dhy, B * P) != cudaSuccess ||
          init(u.dc, r->mode == CUDNN_LSTM ? dcy : nullptr, B * Hn) != cudaSuccess) {
        err = CUDNN_STATUS_EXECUTION_FAILED;
        break;
      }
      for (int step = int(T) - 1; step >= 0 && err == ok; step--) {
        p.step = step;
        err = recurrentBackwardStep(s, p);
      }
      if (err == ok)
        err = recurrentInputGrad(s, p, d == 1);
      if (err == ok)
        err = recurrentFinish(s, p);
    }
    std::swap(grad, next);
  }
  if (err == ok) // grad now holds the gradient of the gathered input
    err = recurrentScatter(s, T, B, u.s.In, x->layout, u.len, grad, (float *)dx,
                           x->fill, x->padding);
  return recordError(err);
}
S cudnnRNNBackwardWeights_v8(H h, R r, cudnnWgradMode_t mode,
                             const int32_t *lengths, D x, const void *src, X hd,
                             const void *hx, D y, const void *out, size_t nw,
                             void *dw, size_t nb, void *work, size_t nr,
                             void *reserve) {
  if (!src || !out ||
      (mode != CUDNN_WGRAD_MODE_SET && mode != CUDNN_WGRAD_MODE_ADD))
    return recordError(bad);
  Run u;
  auto err = prepare(h, r, lengths, x, y, hd, nullptr, true, nw, dw, nb, work,
                     nr, reserve, u);
  if (err != ok)
    return err;
  size_t T = u.s.T, B = u.s.B, P = u.s.P, dirsP = r->dirs * P;
  for (int l = 0; l < r->layers && err == ok; l++)
    for (int d = 0; d < r->dirs && err == ok; d++) {
      // dW mirrors the weight layout, so engine() locates its gradient blocks.
      auto p = engine(r, u, dw, (float *)reserve, l, d, true);
      int pseudo = l * r->dirs + d;
      p.x = layerInput(u, l, dirsP);
      p.y = u.ys + l * T * B * dirsP;
      p.hx = hx ? (const float *)hx + pseudo * B * P : nullptr;
      p.dW = (float *)p.W;
      p.dU = (float *)p.U;
      p.dbx = (float *)p.bx;
      p.dbh = (float *)p.bh;
      p.dWr = (float *)p.Wr;
      p.add = mode == CUDNN_WGRAD_MODE_ADD;
      err = recurrentWeightGrad(h->stream, p);
    }
  return recordError(err);
}
}
