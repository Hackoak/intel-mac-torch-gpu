// Additional entry points for the pinned cuDNN C interface.
namespace {
Shape logical(X x) {
  return valid(x->quantized) ? x->quantized : static_cast<Shape>(*x);
}
size_t byteCount(Shape x) {
  return size_t(x.n) * x.c * x.h * x.w *
         (x.type == CUDNN_DATA_INT8    ? 1
          : x.type == CUDNN_DATA_FLOAT ? 4
                                       : 2);
}
bool nanPolicy(cudnnNanPropagation_t n) {
  return n == CUDNN_PROPAGATE_NAN || n == CUDNN_NOT_PROPAGATE_NAN;
}
size_t elements(Shape x) { return size_t(x.n) * x.c * x.h * x.w; }
} // namespace
struct cudnnLRNStruct {
  unsigned n = 5;
  double alpha = 1e-4, beta = .75, k = 2;
};
struct cudnnOpTensorStruct {
  cudnnOpTensorOp_t op{};
  cudnnNanPropagation_t nan{};
  bool ready = false;
};
struct cudnnReduceTensorStruct {
  cudnnReduceTensorOp_t op{};
  cudnnNanPropagation_t nan{};
  bool ready = false;
  cudnnReduceTensorIndices_t idx{};
};
struct cudnnTensorTransformStruct {
  int before[4]{}, after[4]{};
  cudnnFoldingDirection_t dir{};
  bool ready = false;
};
extern "C" {
DESCRIPTOR(LRN, cudnnLRNDescriptor_t)
DESCRIPTOR(OpTensor, cudnnOpTensorDescriptor_t)
DESCRIPTOR(ReduceTensor, cudnnReduceTensorDescriptor_t)
DESCRIPTOR(TensorTransform, cudnnTensorTransformDescriptor_t)
S cudnnGraphVersionCheck(void) {
  return cudnnGetVersion() == tinydnn_version::number
             ? ok
             : recordError(CUDNN_STATUS_VERSION_MISMATCH);
}
S cudnnCnnVersionCheck(void) {
  return cudnnGetVersion() == tinydnn_version::number
             ? ok
             : recordError(CUDNN_STATUS_VERSION_MISMATCH);
}
S cudnnOpsVersionCheck(void) {
  return cudnnGetVersion() == tinydnn_version::number
             ? ok
             : recordError(CUDNN_STATUS_VERSION_MISMATCH);
}
S cudnnAdvVersionCheck(void) {
  return cudnnGetVersion() == tinydnn_version::number
             ? ok
             : recordError(CUDNN_STATUS_VERSION_MISMATCH);
}
S cudnnGetConvolution2dDescriptor(const cudnnConvolutionDescriptor_t c, int *ph,
                                  int *pw, int *sh, int *sw, int *dh, int *dw,
                                  cudnnConvolutionMode_t *m,
                                  cudnnDataType_t *t) {
  if (!c || !c->sh || !ph || !pw || !sh || !sw || !dh || !dw || !m || !t)
    return recordError(bad);
  *ph = c->ph;
  *pw = c->pw;
  *sh = c->sh;
  *sw = c->sw;
  *dh = c->dh;
  *dw = c->dw;
  *m = c->flip ? CUDNN_CONVOLUTION : CUDNN_CROSS_CORRELATION;
  *t = CUDNN_DATA_FLOAT;
  return ok;
}
S cudnnGetConvolutionGroupCount(cudnnConvolutionDescriptor_t c, int *g) {
  if (!c || !g)
    return recordError(bad);
  *g = c->groups;
  return ok;
}
S cudnnGetConvolutionMathType(cudnnConvolutionDescriptor_t c,
                              cudnnMathType_t *m) {
  if (!c || !m)
    return recordError(bad);
  *m = CUDNN_DEFAULT_MATH;
  return ok;
}
S cudnnGetConvolutionNdDescriptor(const cudnnConvolutionDescriptor_t c, int req,
                                  int *n, int p[], int s[], int d[],
                                  cudnnConvolutionMode_t *m,
                                  cudnnDataType_t *t) {
  if (!n || !p || !s || !d)
    return recordError(bad);
  if (req < 2)
    return recordError(bad);
  *n = 2;
  return cudnnGetConvolution2dDescriptor(c, p, p + 1, s, s + 1, d, d + 1, m, t);
}
S cudnnGetConvolutionNdForwardOutputDim(const cudnnConvolutionDescriptor_t c,
                                        const cudnnTensorDescriptor_t x,
                                        const cudnnFilterDescriptor_t w, int n,
                                        int a[]) {
  if (!a)
    return recordError(bad);
  if (n != 4)
    return recordError(bad);
  return cudnnGetConvolution2dForwardOutputDim(c, x, w, a, a + 1, a + 2, a + 3);
}
S cudnnGetConvolutionReorderType(cudnnConvolutionDescriptor_t c,
                                 cudnnReorderType_t *t) {
  if (!c || !t)
    return recordError(bad);
  *t = c->reorder;
  return ok;
}
S cudnnSetConvolutionReorderType(cudnnConvolutionDescriptor_t c,
                                 cudnnReorderType_t t) {
  if (!c)
    return recordError(bad);
  if (t != CUDNN_DEFAULT_REORDER && t != CUDNN_NO_REORDER)
    return recordError(bad);
  c->reorder = t;
  return ok;
}
S cudnnFindConvolutionBackwardDataAlgorithm(
    cudnnHandle_t h, const cudnnFilterDescriptor_t a,
    const cudnnTensorDescriptor_t b, const cudnnConvolutionDescriptor_t c,
    const cudnnTensorDescriptor_t d, const int n, int *count,
    cudnnConvolutionBwdDataAlgoPerf_t *perf) {
  return cudnnGetConvolutionBackwardDataAlgorithm_v7(h, a, b, c, d, n, count,
                                                     perf);
}
S cudnnFindConvolutionBackwardFilterAlgorithm(
    cudnnHandle_t h, const cudnnTensorDescriptor_t a,
    const cudnnTensorDescriptor_t b, const cudnnConvolutionDescriptor_t c,
    const cudnnFilterDescriptor_t d, const int n, int *count,
    cudnnConvolutionBwdFilterAlgoPerf_t *perf) {
  return cudnnGetConvolutionBackwardFilterAlgorithm_v7(h, a, b, c, d, n, count,
                                                       perf);
}
S cudnnFindConvolutionForwardAlgorithm(cudnnHandle_t h,
                                       const cudnnTensorDescriptor_t a,
                                       const cudnnFilterDescriptor_t b,
                                       const cudnnConvolutionDescriptor_t c,
                                       const cudnnTensorDescriptor_t d,
                                       const int n, int *count,
                                       cudnnConvolutionFwdAlgoPerf_t *perf) {
  return cudnnGetConvolutionForwardAlgorithm_v7(h, a, b, c, d, n, count, perf);
}
S cudnnGetActivationDescriptor(const cudnnActivationDescriptor_t a,
                               cudnnActivationMode_t *m,
                               cudnnNanPropagation_t *n, double *c) {
  if (!a || !a->ready || !m || !n || !c)
    return recordError(bad);
  *m = a->mode;
  *n = a->nan;
  *c = a->coef;
  return ok;
}
S cudnnGetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t a,
                                        double *b) {
  if (!a || !b)
    return recordError(bad);
  *b = a->swish;
  return ok;
}
S cudnnSetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t a,
                                        double b) {
  if (!a)
    return recordError(bad);
  if (!std::isfinite(b))
    return recordError(bad);
  a->swish = b;
  return ok;
}
S cudnnGetDropoutDescriptor(cudnnDropoutDescriptor_t d, cudnnHandle_t h,
                            float *p, void **s, unsigned long long *seed) {
  if (!d || !h || !p || !s || !seed)
    return recordError(bad);
  if (d->prob < 0)
    return recordError(bad);
  *p = d->prob;
  *s = d->state;
  *seed = d->seed;
  return ok;
}
S cudnnGetFilter4dDescriptor(const cudnnFilterDescriptor_t x,
                             cudnnDataType_t *t, cudnnTensorFormat_t *f, int *n,
                             int *c, int *h, int *w) {
  if (!x || !valid(*x) || !t || !f || !n || !c || !h || !w)
    return recordError(bad);
  *t = x->type;
  *f = CUDNN_TENSOR_NCHW;
  *n = x->n;
  *c = x->c;
  *h = x->h;
  *w = x->w;
  return ok;
}
S cudnnGetFilterSizeInBytes(const cudnnFilterDescriptor_t x, size_t *bytes) {
  if (!x || !valid(*x) || !bytes)
    return recordError(bad);
  *bytes = byteCount(*x);
  return ok;
}
S cudnnGetTensorSizeInBytes(const cudnnTensorDescriptor_t x, size_t *bytes) {
  if (!x || !bytes)
    return recordError(bad);
  if (x->vol[0]) {
    size_t v = 4;
    for (int i = 0; i < 5; i++)
      v *= x->vol[i];
    *bytes = v;
    return ok;
  }
  if (!valid(logical(x)))
    return recordError(bad);
  *bytes = byteCount(logical(x));
  return ok;
}
S cudnnGetTensor4dDescriptor(const cudnnTensorDescriptor_t x,
                             cudnnDataType_t *t, int *n, int *c, int *h, int *w,
                             int *sn, int *sc, int *sh, int *sw) {
  if (!n || !c || !h || !w || !sn || !sc || !sh || !sw)
    return recordError(bad);
  int d[4], s[4], rank;
  auto r = cudnnGetTensorNdDescriptor(x, 4, t, &rank, d, s);
  if (r != ok)
    return r;
  if (rank != 4)
    return recordError(bad);
  *n = d[0];
  *c = d[1];
  *h = d[2];
  *w = d[3];
  *sn = s[0];
  *sc = s[1];
  *sh = s[2];
  *sw = s[3];
  return ok;
}
S cudnnSetTensor4dDescriptorEx(cudnnTensorDescriptor_t x, cudnnDataType_t t,
                               int n, int c, int h, int w, int sn, int sc,
                               int sh, int sw) {
  int d[] = {n, c, h, w}, s[] = {sn, sc, sh, sw};
  return cudnnSetTensorNdDescriptor(x, t, 4, d, s);
}
S cudnnSetTensorNdDescriptorEx(cudnnTensorDescriptor_t x, cudnnTensorFormat_t f,
                               cudnnDataType_t t, int n, const int d[]) {
  if (!x || !d)
    return recordError(bad);
  if (n == 4)
    return cudnnSetTensor4dDescriptor(x, f, t, d[0], d[1], d[2], d[3]);
  if (f != CUDNN_TENSOR_NCHW || n < 3 || n > 5)
    return recordError(no);
  int s[5], v = 1;
  for (int i = n - 1; i >= 0; --i) {
    if (d[i] < 1 || v > INT_MAX / d[i])
      return recordError(bad);
    s[i] = v;
    v *= d[i];
  }
  return cudnnSetTensorNdDescriptor(x, t, n, d, s);
}
S cudnnGetPooling2dDescriptor(const cudnnPoolingDescriptor_t p,
                              cudnnPoolingMode_t *m, cudnnNanPropagation_t *nan,
                              int *kh, int *kw, int *ph, int *pw, int *sh,
                              int *sw) {
  if (!p || !p->kh || !m || !nan || !kh || !kw || !ph || !pw || !sh || !sw)
    return recordError(bad);
  if (p->kd)
    return recordError(bad);
  *m = p->mode;
  *nan = CUDNN_NOT_PROPAGATE_NAN;
  *kh = p->kh;
  *kw = p->kw;
  *ph = p->ph;
  *pw = p->pw;
  *sh = p->sh;
  *sw = p->sw;
  return ok;
}
S cudnnGetPooling2dForwardOutputDim(const cudnnPoolingDescriptor_t p,
                                    const cudnnTensorDescriptor_t x, int *n,
                                    int *c, int *h, int *w) {
  if (!p || !p->kh || !x || !n || !c || !h || !w)
    return recordError(bad);
  if (p->kd)
    return recordError(bad);
  Shape a = logical(x);
  if (!valid(a))
    return recordError(bad);
  auto dim = [](int i, int pad, int k, int s) {
    auto v = 1LL * i + 2LL * pad - k;
    return v < 0 || v / s >= INT_MAX ? 0 : int(v / s + 1);
  };
  *n = a.n;
  *c = a.c;
  *h = dim(a.h, p->ph, p->kh, p->sh);
  *w = dim(a.w, p->pw, p->kw, p->sw);
  return *h && *w ? ok : recordError(bad);
}
S cudnnGetPoolingNdDescriptor(const cudnnPoolingDescriptor_t p, int req,
                              cudnnPoolingMode_t *m, cudnnNanPropagation_t *nan,
                              int *n, int k[], int pad[], int s[]) {
  if (!k || !pad || !s || !n)
    return recordError(bad);
  if (p->kd) {
    if (req < 3)
      return recordError(bad);
    *n = 3;
    *m = p->mode;
    *nan = CUDNN_NOT_PROPAGATE_NAN;
    int a[] = {p->kd, p->kh, p->kw}, b[] = {p->pd, p->ph, p->pw},
        c[] = {p->sd, p->sh, p->sw};
    std::copy_n(a, 3, k);
    std::copy_n(b, 3, pad);
    std::copy_n(c, 3, s);
    return ok;
  }
  if (req < 2)
    return recordError(bad);
  *n = 2;
  return cudnnGetPooling2dDescriptor(p, m, nan, k, k + 1, pad, pad + 1, s,
                                     s + 1);
}
S cudnnGetPoolingNdForwardOutputDim(const cudnnPoolingDescriptor_t p,
                                    const cudnnTensorDescriptor_t x, int n,
                                    int d[]) {
  if (!d)
    return recordError(bad);
  if (p->kd) {
    if (n != 5 || !x->vol[0] || !pool3dDims(*p, x->vol, d))
      return recordError(bad);
    return ok;
  }
  if (n != 4)
    return recordError(bad);
  return cudnnGetPooling2dForwardOutputDim(p, x, d, d + 1, d + 2, d + 3);
}
S cudnnSetPoolingNdDescriptor(cudnnPoolingDescriptor_t p,
                              const cudnnPoolingMode_t m,
                              const cudnnNanPropagation_t nan, int n,
                              const int k[], const int pad[], const int s[]) {
  if (!k || !pad || !s)
    return recordError(bad);
  if (n == 2)
    return cudnnSetPooling2dDescriptor(p, m, nan, k[0], k[1], pad[0], pad[1],
                                       s[0], s[1]);
  if (n != 3)
    return recordError(no);
  if (!p || k[0] <= 0 || s[0] <= 0 || pad[0] < 0 || pad[0] >= k[0])
    return recordError(bad);
  auto r = cudnnSetPooling2dDescriptor(p, m, nan, k[1], k[2], pad[1], pad[2],
                                       s[1], s[2]);
  if (r != ok)
    return r;
  p->kd = k[0];
  p->pd = pad[0];
  p->sd = s[0];
  return ok;
}
S cudnnDeriveBNTensorDescriptor(cudnnTensorDescriptor_t y,
                                const cudnnTensorDescriptor_t x,
                                cudnnBatchNormMode_t m) {
  if (!x || !valid(*x))
    return recordError(bad);
  if (m != CUDNN_BATCHNORM_PER_ACTIVATION && m != CUDNN_BATCHNORM_SPATIAL &&
      m != CUDNN_BATCHNORM_SPATIAL_PERSISTENT)
    return recordError(bad);
  bool spatial = m != CUDNN_BATCHNORM_PER_ACTIVATION;
  return cudnnSetTensor4dDescriptor(y, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1,
                                    x->c, spatial ? 1 : x->h,
                                    spatial ? 1 : x->w);
}
S cudnnDeriveNormTensorDescriptor(cudnnTensorDescriptor_t y,
                                  cudnnTensorDescriptor_t z,
                                  const cudnnTensorDescriptor_t x,
                                  cudnnNormMode_t m, int groups) {
  if (!z)
    return recordError(bad);
  if (groups != 1 ||
      (m != CUDNN_NORM_PER_CHANNEL && m != CUDNN_NORM_PER_ACTIVATION))
    return recordError(no);
  auto r = cudnnDeriveBNTensorDescriptor(y, x,
                                         m == CUDNN_NORM_PER_CHANNEL
                                             ? CUDNN_BATCHNORM_SPATIAL
                                             : CUDNN_BATCHNORM_PER_ACTIVATION);
  if (r == ok)
    *z = *y;
  return r;
}
S cudnnGetLRNDescriptor(cudnnLRNDescriptor_t d, unsigned *n, double *a,
                        double *b, double *k) {
  if (!d || !n || !a || !b || !k)
    return recordError(bad);
  *n = d->n;
  *a = d->alpha;
  *b = d->beta;
  *k = d->k;
  return ok;
}
S cudnnSetLRNDescriptor(cudnnLRNDescriptor_t d, unsigned n, double a, double b,
                        double k) {
  if (!d)
    return recordError(bad);
  if (n < 1 || n > 16 || !(k >= CUDNN_LRN_MIN_K) ||
      !(b >= CUDNN_LRN_MIN_BETA) || !std::isfinite(a))
    return recordError(bad);
  *d = {n, a, b, k};
  return ok;
}
S cudnnGetOpTensorDescriptor(const cudnnOpTensorDescriptor_t d,
                             cudnnOpTensorOp_t *op, cudnnDataType_t *t,
                             cudnnNanPropagation_t *nan) {
  if (!d || !d->ready || !op || !t || !nan)
    return recordError(bad);
  *op = d->op;
  *t = CUDNN_DATA_FLOAT;
  *nan = d->nan;
  return ok;
}
S cudnnSetOpTensorDescriptor(cudnnOpTensorDescriptor_t d, cudnnOpTensorOp_t op,
                             cudnnDataType_t t, cudnnNanPropagation_t nan) {
  if (!d || !nanPolicy(nan))
    return recordError(bad);
  if (t != CUDNN_DATA_FLOAT || op < 0 || op > CUDNN_OP_TENSOR_NOT)
    return recordError(no);
  *d = {op, nan, true};
  return ok;
}
S cudnnGetReduceTensorDescriptor(const cudnnReduceTensorDescriptor_t d,
                                 cudnnReduceTensorOp_t *op, cudnnDataType_t *t,
                                 cudnnNanPropagation_t *nan,
                                 cudnnReduceTensorIndices_t *idx,
                                 cudnnIndicesType_t *it) {
  if (!d || !d->ready || !op || !t || !nan || !idx || !it)
    return recordError(bad);
  *op = d->op;
  *t = CUDNN_DATA_FLOAT;
  *nan = d->nan;
  *idx = d->idx;
  *it = CUDNN_32BIT_INDICES;
  return ok;
}
S cudnnSetReduceTensorDescriptor(cudnnReduceTensorDescriptor_t d,
                                 cudnnReduceTensorOp_t op, cudnnDataType_t t,
                                 cudnnNanPropagation_t nan,
                                 cudnnReduceTensorIndices_t idx,
                                 cudnnIndicesType_t it) {
  if (!d || !nanPolicy(nan))
    return recordError(bad);
  if (idx != CUDNN_REDUCE_TENSOR_NO_INDICES &&
      idx != CUDNN_REDUCE_TENSOR_FLATTENED_INDICES)
    return recordError(bad);
  if (t != CUDNN_DATA_FLOAT || op < 0 ||
      op > CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS || it != CUDNN_32BIT_INDICES ||
      (idx && op != CUDNN_REDUCE_TENSOR_MIN && op != CUDNN_REDUCE_TENSOR_MAX))
    return recordError(no);
  *d = {op, nan, true, idx};
  return ok;
}
S cudnnGetCTCLossDescriptor(cudnnCTCLossDescriptor_t d, cudnnDataType_t *t) {
  if (!d || !d->limit || !t)
    return recordError(bad);
  *t = CUDNN_DATA_FLOAT;
  return ok;
}
S cudnnGetCTCLossDescriptorEx(cudnnCTCLossDescriptor_t d, cudnnDataType_t *t,
                              cudnnLossNormalizationMode_t *m,
                              cudnnNanPropagation_t *g) {
  if (!d || !d->limit || !t || !m || !g)
    return recordError(bad);
  *t = CUDNN_DATA_FLOAT;
  *m = CUDNN_LOSS_NORMALIZATION_SOFTMAX;
  *g = d->skip ? CUDNN_PROPAGATE_NAN : CUDNN_NOT_PROPAGATE_NAN;
  return ok;
}
S cudnnGetCTCLossDescriptor_v8(cudnnCTCLossDescriptor_t d, cudnnDataType_t *t,
                               cudnnLossNormalizationMode_t *m,
                               cudnnNanPropagation_t *g, int *l) {
  if (!d || !d->limit || !t || !m || !g || !l)
    return recordError(bad);
  *t = CUDNN_DATA_FLOAT;
  *m = CUDNN_LOSS_NORMALIZATION_SOFTMAX;
  *g = d->skip ? CUDNN_PROPAGATE_NAN : CUDNN_NOT_PROPAGATE_NAN;
  *l = d->limit;
  return ok;
}
S cudnnGetCTCLossDescriptor_v9(cudnnCTCLossDescriptor_t d, cudnnDataType_t *t,
                               cudnnLossNormalizationMode_t *m,
                               cudnnCTCGradMode_t *g, int *l) {
  if (!d || !d->limit || !t || !m || !g || !l)
    return recordError(bad);
  *t = CUDNN_DATA_FLOAT;
  *m = CUDNN_LOSS_NORMALIZATION_SOFTMAX;
  *g = d->skip ? CUDNN_CTC_SKIP_OOB_GRADIENTS : CUDNN_CTC_ZERO_OOB_GRADIENTS;
  *l = d->limit;
  return ok;
}
S cudnnGetRNNDataDescriptor(cudnnRNNDataDescriptor_t d, cudnnDataType_t *t,
                            cudnnRNNDataLayout_t *layout, int *steps,
                            int *batch, int *width, int req, int lengths[],
                            void *pad) {
  if (!d || !d->steps || !t || !layout || !steps || !batch || !width)
    return recordError(bad);
  if (req < 0 || (req && !lengths))
    return recordError(bad);
  *t = CUDNN_DATA_FLOAT;
  *layout = cudnnRNNDataLayout_t(d->layout);
  *steps = d->steps;
  *batch = d->batch;
  *width = d->width;
  if (req)
    std::copy_n(d->lengths.data(), std::min(req, d->batch), lengths);
  if (pad)
    *(float *)pad = d->padding;
  return ok;
}
S cudnnGetRNNDescriptor_v8(cudnnRNNDescriptor_t r, cudnnRNNAlgo_t *a,
                           cudnnRNNMode_t *m, cudnnRNNBiasMode_t *b,
                           cudnnDirectionMode_t *dir, cudnnRNNInputMode_t *in,
                           cudnnDataType_t *t, cudnnDataType_t *prec,
                           cudnnMathType_t *math, int32_t *i, int32_t *h,
                           int32_t *proj, int32_t *layers,
                           cudnnDropoutDescriptor_t *drop, uint32_t *flags) {
  if (!r || !r->input || !a || !m || !b || !dir || !in || !t || !prec ||
      !math || !i || !h || !proj || !layers || !drop || !flags)
    return recordError(bad);
  *a = cudnnRNNAlgo_t(r->algo);
  *m = cudnnRNNMode_t(r->mode);
  *b = CUDNN_RNN_DOUBLE_BIAS;
  *dir = r->dirs == 2 ? CUDNN_BIDIRECTIONAL : CUDNN_UNIDIRECTIONAL;
  *in = CUDNN_LINEAR_INPUT;
  *t = *prec = CUDNN_DATA_FLOAT;
  *math = r->math;
  *i = r->input;
  *h = r->hidden;
  *proj = r->proj;
  *layers = r->layers;
  *drop = r->drop;
  *flags = r->flags;
  return ok;
}
}
namespace {
using E = Element;
bool expands(Shape a, Shape b) {
  return (a.n == 1 || a.n == b.n) && (a.c == 1 || a.c == b.c) &&
         (a.h == 1 || a.h == b.h) && (a.w == 1 || a.w == b.w);
}
S runElement(H h, ElementArgs p) {
  if (!h || !valid(p.x) || !valid(p.y) || !p.dst || (!p.src && p.op != E::Fill))
    return recordError(bad);
  if (p.x.type != CUDNN_DATA_FLOAT || p.y.type != CUDNN_DATA_FLOAT)
    return recordError(no);
  if (p.src == p.dst &&
      (p.op == E::Softmax || p.op == E::SoftmaxGrad || p.op == E::Pool ||
       p.op == E::PoolGrad || p.op == E::LRN || p.op == E::LRNGrad ||
       p.op == E::Div || p.op == E::DivGrad || p.op == E::Pad ||
       p.op == E::Columns || !same(p.x, p.y)))
    return recordError(no);
  if (p.rhs == p.dst && p.rhs &&
      (p.op != E::ActivationGrad && (p.op != E::Binary || !same(p.b, p.y))))
    return recordError(no);
  return recordError(elementLaunch(h->stream, p));
}
bool normMode(cudnnNormMode_t m, cudnnNormOps_t o, cudnnNormAlgo_t a, int g) {
  return (m == CUDNN_NORM_PER_CHANNEL || m == CUDNN_NORM_PER_ACTIVATION) &&
         g == 1 && a == CUDNN_NORM_ALGO_STANDARD && o >= 0 &&
         o <= CUDNN_NORM_OPS_NORM_ADD_ACTIVATION;
}
} // namespace
extern "C" {
S cudnnSetTensor(cudnnHandle_t h, const cudnnTensorDescriptor_t x, void *dst,
                 const void *a) {
  if (!x || !a)
    return recordError(bad);
  return runElement(h, {E::Fill,
                        *x,
                        *x,
                        {},
                        nullptr,
                        nullptr,
                        (float *)dst,
                        1,
                        0,
                        0,
                        scalar(a)});
}
S cudnnScaleTensor(cudnnHandle_t h, const cudnnTensorDescriptor_t x, void *dst,
                   const void *a) {
  if (!x || !a)
    return recordError(bad);
  return runElement(h, {E::Scale,
                        *x,
                        *x,
                        {},
                        (float *)dst,
                        nullptr,
                        (float *)dst,
                        scalar(a),
                        0});
}
S cudnnAddTensor(cudnnHandle_t h, const void *a,
                 const cudnnTensorDescriptor_t x, const void *src,
                 const void *b, const cudnnTensorDescriptor_t y, void *dst) {
  if (!x || !y || !a || !b)
    return recordError(bad);
  if (!expands(*x, *y))
    return recordError(bad);
  return runElement(h, {E::Copy,
                        *x,
                        *y,
                        {},
                        (const float *)src,
                        nullptr,
                        (float *)dst,
                        scalar(a),
                        scalar(b)});
}
S cudnnTransformTensor(cudnnHandle_t h, const void *a,
                       const cudnnTensorDescriptor_t x, const void *src,
                       const void *b, const cudnnTensorDescriptor_t y,
                       void *dst) {
  if (!x || !y || !a || !b)
    return recordError(bad);
  if (!same(*x, *y))
    return recordError(bad);
  return runElement(h, {E::Copy,
                        *x,
                        *y,
                        {},
                        (const float *)src,
                        nullptr,
                        (float *)dst,
                        scalar(a),
                        scalar(b)});
}
S cudnnOpTensor(cudnnHandle_t h, const cudnnOpTensorDescriptor_t d,
                const void *a, const cudnnTensorDescriptor_t x, const void *src,
                const void *b, const cudnnTensorDescriptor_t z, const void *rhs,
                const void *beta, const cudnnTensorDescriptor_t y, void *dst) {
  if (!d || !d->ready || !a || !beta || !x || !y || !same(*x, *y))
    return recordError(bad);
  bool unary = d->op == CUDNN_OP_TENSOR_SQRT || d->op == CUDNN_OP_TENSOR_NOT;
  if (!unary && (!b || !z || !rhs || !valid(*z) ||
                 z->type != CUDNN_DATA_FLOAT || !expands(*z, *y)))
    return recordError(bad);
  return runElement(h, {E::Binary, *x, *y, unary ? Shape{} : Shape(*z),
                        (const float *)src,
                        unary ? nullptr : (const float *)rhs, (float *)dst, 1,
                        scalar(beta), d->op, unary ? 0 : scalar(b), scalar(a),
                        0, d->nan == CUDNN_PROPAGATE_NAN});
}
S cudnnGetReductionIndicesSize(cudnnHandle_t h,
                               const cudnnReduceTensorDescriptor_t d,
                               const cudnnTensorDescriptor_t x,
                               const cudnnTensorDescriptor_t y, size_t *bytes) {
  if (!h || !d || !d->ready || !x || !y || !valid(*x) || !valid(*y) ||
      !expands(*y, *x) || !bytes)
    return recordError(bad);
  if (x->type != CUDNN_DATA_FLOAT || y->type != x->type)
    return recordError(no);
  *bytes = d->idx ? elements(*y) * 4 : 0;
  return ok;
}
S cudnnGetReductionWorkspaceSize(cudnnHandle_t h,
                                 const cudnnReduceTensorDescriptor_t d,
                                 const cudnnTensorDescriptor_t x,
                                 const cudnnTensorDescriptor_t y,
                                 size_t *bytes) {
  if (!h || !d || !d->ready || !x || !y || !valid(*x) || !valid(*y) ||
      !expands(*y, *x) || !bytes)
    return recordError(bad);
  if (x->type != CUDNN_DATA_FLOAT || y->type != x->type)
    return recordError(no);
  *bytes = 0;
  return ok;
}
S cudnnReduceTensor(cudnnHandle_t h, const cudnnReduceTensorDescriptor_t d,
                    void *idx, size_t ni, void *ws, size_t nw, const void *a,
                    const cudnnTensorDescriptor_t x, const void *src,
                    const void *b, const cudnnTensorDescriptor_t y, void *dst) {
  if (!a || !b)
    return recordError(bad);
  size_t bytes;
  auto status = cudnnGetReductionWorkspaceSize(h, d, x, y, &bytes);
  if (status != ok)
    return status;
  if (d->idx && (!idx || ni < elements(*y) * 4))
    return recordError(bad);
  ElementArgs q{E::Reduce,
                *x,
                *y,
                {},
                (const float *)src,
                nullptr,
                (float *)dst,
                scalar(a),
                scalar(b),
                d->op,
                1,
                0,
                0,
                d->nan == CUDNN_PROPAGATE_NAN};
  if (d->idx)
    q.indices = (unsigned *)idx;
  return runElement(h, q);
}
S cudnnActivationBackward(cudnnHandle_t h, cudnnActivationDescriptor_t d,
                          const void *a, const cudnnTensorDescriptor_t out,
                          const void *value, const cudnnTensorDescriptor_t dy,
                          const void *rhs, const cudnnTensorDescriptor_t x,
                          const void *src, const void *b,
                          const cudnnTensorDescriptor_t y, void *dst) {
  if (!a || !b || !x || !y || !same(*x, *y) || !d || !out || !value || !dy ||
      !same(*dy, *x) || !same(*out, *x) || !rhs || !d->ready)
    return recordError(bad);
  ElementArgs p{E::ActivationGrad,
                *x,
                *y,
                {},
                (const float *)src,
                (const float *)rhs,
                (float *)dst,
                scalar(a),
                scalar(b),
                d->mode,
                d->mode == CUDNN_ACTIVATION_SWISH ? float(d->swish) : 1.f,
                float(d->coef),
                0,
                d->nan == CUDNN_PROPAGATE_NAN};
  return runElement(h, p);
}
S cudnnActivationForward(cudnnHandle_t h, cudnnActivationDescriptor_t d,
                         const void *a, const cudnnTensorDescriptor_t x,
                         const void *src, const void *b,
                         const cudnnTensorDescriptor_t y, void *dst) {
  if (!a || !b || !x || !y || !same(*x, *y) || !d || !d->ready)
    return recordError(bad);
  ElementArgs p{E::Activation,
                *x,
                *y,
                {},
                (const float *)src,
                nullptr,
                (float *)dst,
                scalar(a),
                scalar(b),
                d->mode,
                d->mode == CUDNN_ACTIVATION_SWISH ? float(d->swish) : 1.f,
                float(d->coef),
                0,
                d->nan == CUDNN_PROPAGATE_NAN};
  return runElement(h, p);
}
S cudnnSoftmaxBackward(cudnnHandle_t h, cudnnSoftmaxAlgorithm_t algo,
                       cudnnSoftmaxMode_t mode, const void *a,
                       const cudnnTensorDescriptor_t x, const void *src,
                       const cudnnTensorDescriptor_t dy, const void *rhs,
                       const void *b, const cudnnTensorDescriptor_t y,
                       void *dst) {
  if (!a || !b || !x || !y || !same(*x, *y) || !dy || !same(*dy, *x) || !rhs)
    return recordError(bad);
  if (algo < 0 || algo > 2 || mode < 0 || mode > 1)
    return recordError(bad);
  ElementArgs p{E::SoftmaxGrad,
                *x,
                *y,
                {},
                (const float *)src,
                (const float *)rhs,
                (float *)dst,
                scalar(a),
                scalar(b),
                algo,
                float(mode)};
  return runElement(h, p);
}
S cudnnSoftmaxForward(cudnnHandle_t h, cudnnSoftmaxAlgorithm_t algo,
                      cudnnSoftmaxMode_t mode, const void *a,
                      const cudnnTensorDescriptor_t x, const void *src,
                      const void *b, const cudnnTensorDescriptor_t y,
                      void *dst) {
  if (!a || !b || !x || !y || !same(*x, *y))
    return recordError(bad);
  if (algo < 0 || algo > 2 || mode < 0 || mode > 1)
    return recordError(bad);
  ElementArgs p{E::Softmax,         *x,      *y,           {},
                (const float *)src, nullptr, (float *)dst, scalar(a),
                scalar(b),          algo,    float(mode)};
  return runElement(h, p);
}
S cudnnLRNCrossChannelBackward(cudnnHandle_t h, cudnnLRNDescriptor_t d,
                               cudnnLRNMode_t mode, const void *a,
                               const cudnnTensorDescriptor_t out,
                               const void *value,
                               const cudnnTensorDescriptor_t dy,
                               const void *rhs, const cudnnTensorDescriptor_t x,
                               const void *src, const void *b,
                               const cudnnTensorDescriptor_t y, void *dst) {
  if (!a || !b || !x || !y || !same(*x, *y) || !d || !out || !value || !dy ||
      !same(*dy, *x) || !same(*out, *x) || !rhs)
    return recordError(bad);
  if (mode != 0)
    return recordError(no);
  ElementArgs p{E::LRNGrad,
                *x,
                *y,
                {},
                (const float *)src,
                (const float *)rhs,
                (float *)dst,
                scalar(a),
                scalar(b),
                int(d->n),
                float(d->alpha / d->n),
                float(d->k),
                float(d->beta)};
  return runElement(h, p);
}
S cudnnLRNCrossChannelForward(cudnnHandle_t h, cudnnLRNDescriptor_t d,
                              cudnnLRNMode_t mode, const void *a,
                              const cudnnTensorDescriptor_t x, const void *src,
                              const void *b, const cudnnTensorDescriptor_t y,
                              void *dst) {
  if (!a || !b || !x || !y || !same(*x, *y) || !d)
    return recordError(bad);
  if (mode != 0)
    return recordError(no);
  ElementArgs p{E::LRN,
                *x,
                *y,
                {},
                (const float *)src,
                nullptr,
                (float *)dst,
                scalar(a),
                scalar(b),
                int(d->n),
                float(d->alpha / d->n),
                float(d->k),
                float(d->beta)};
  return runElement(h, p);
}
S cudnnDivisiveNormalizationBackward(
    cudnnHandle_t h, cudnnLRNDescriptor_t d, cudnnDivNormMode_t mode,
    const void *a, const cudnnTensorDescriptor_t x, const void *src,
    const void *means, const void *rhs, void *tmp, void *tmp2, const void *b,
    const cudnnTensorDescriptor_t y, void *dst, void *dm) {
  if (!a || !b || !x || !y || !same(*x, *y) || !d || !rhs)
    return recordError(bad);
  if (mode != 0)
    return recordError(no);
  ElementArgs p{E::DivGrad,
                *x,
                *y,
                {},
                (const float *)src,
                (const float *)rhs,
                (float *)dst,
                scalar(a),
                scalar(b),
                int(d->n),
                float(d->alpha / d->n / d->n),
                float(d->k),
                float(d->beta)};
  p.means = (const float *)means;
  if (means && means == dst)
    return recordError(no);
  p.dm = (float *)dm;
  if (dm && (dm == dst || dm == means || dm == src || dm == rhs))
    return recordError(bad);
  return runElement(h, p);
}
S cudnnDivisiveNormalizationForward(cudnnHandle_t h, cudnnLRNDescriptor_t d,
                                    cudnnDivNormMode_t mode, const void *a,
                                    const cudnnTensorDescriptor_t x,
                                    const void *src, const void *means,
                                    void *tmp, void *tmp2, const void *b,
                                    const cudnnTensorDescriptor_t y,
                                    void *dst) {
  if (!a || !b || !x || !y || !same(*x, *y) || !d)
    return recordError(bad);
  if (mode != 0)
    return recordError(no);
  ElementArgs p{E::Div,
                *x,
                *y,
                {},
                (const float *)src,
                nullptr,
                (float *)dst,
                scalar(a),
                scalar(b),
                int(d->n),
                float(d->alpha / d->n / d->n),
                float(d->k),
                float(d->beta)};
  p.means = (const float *)means;
  if (means && means == dst)
    return recordError(no);
  return runElement(h, p);
}
S cudnnPoolingBackward(cudnnHandle_t h, const cudnnPoolingDescriptor_t p,
                       const void *a, const cudnnTensorDescriptor_t y,
                       const void *out, const cudnnTensorDescriptor_t dy,
                       const void *rhs, const cudnnTensorDescriptor_t x,
                       const void *src, const void *b,
                       const cudnnTensorDescriptor_t dx, void *dst) {
  if (!p || !a || !b || !x || !y || !dx || !dy || !out || !rhs ||
      !same(*x, *dx) || !same(*y, *dy))
    return recordError(bad);
  if (p->kd || x->vol[0]) {
    int o[5];
    if (!h || !p->kd || !x->vol[0] || !pool3dDims(*p, x->vol, o) ||
        !std::equal(o, o + 5, y->vol) ||
        !std::equal(x->vol, x->vol + 5, dx->vol) ||
        !std::equal(y->vol, y->vol + 5, dy->vol))
      return recordError(bad);
    return recordError(pool3dLaunch(
        h->stream, *p, x->vol, y->vol, (const float *)src, nullptr,
        (const float *)rhs, (float *)dst, scalar(a), scalar(b), true));
  }
  int n, c, r, s;
  if (cudnnGetPooling2dForwardOutputDim(p, x, &n, &c, &r, &s) != ok ||
      !same(*y, {n, c, r, s, x->type}))
    return recordError(bad);
  ElementArgs q{
      E::PoolGrad,        *y,           *x,        {},       (const float *)src,
      (const float *)rhs, (float *)dst, scalar(a), scalar(b)};
  q.window = *p;
  return runElement(h, q);
}
S cudnnIm2Col(cudnnHandle_t h, const cudnnTensorDescriptor_t x, const void *src,
              const cudnnFilterDescriptor_t w,
              const cudnnConvolutionDescriptor_t c, void *dst) {
  int n, k, r, s;
  auto status = cudnnGetConvolution2dForwardOutputDim(c, x, w, &n, &k, &r, &s);
  if (status != ok)
    return status;
  if (x->c > INT_MAX / w->h / w->w)
    return recordError(no);
  ElementArgs q{E::Columns,
                *x,
                {n, x->c * w->h * w->w, r, s, x->type},
                {},
                (const float *)src,
                nullptr,
                (float *)dst,
                1,
                0};
  q.window = {w->h, w->w, c->ph, c->pw, c->sh, c->sw};
  q.pad[0] = c->dh;
  q.pad[1] = c->dw;
  q.mode = c->flip;
  return runElement(h, q);
}
S cudnnSetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t d, const uint32_t n,
    const cudnnTensorFormat_t f, const int32_t before[], const int32_t after[],
    const uint32_t fold[], const cudnnFoldingDirection_t dir) {
  if (!d)
    return recordError(bad);
  if (n != 4 || f != CUDNN_TENSOR_NCHW ||
      (dir != CUDNN_TRANSFORM_FOLD && dir != CUDNN_TRANSFORM_UNFOLD))
    return recordError(no);
  cudnnTensorTransformStruct next{};
  for (int i = 0; i < 4; i++) {
    if (fold && fold[i] != 1)
      return recordError(no);
    next.before[i] = before ? before[i] : 0;
    next.after[i] = after ? after[i] : 0;
  }
  next.ready = true;
  next.dir = dir;
  *d = next;
  return ok;
}
S cudnnGetTensorTransformDescriptor(cudnnTensorTransformDescriptor_t d,
                                    uint32_t n, cudnnTensorFormat_t *f,
                                    int32_t before[], int32_t after[],
                                    uint32_t fold[],
                                    cudnnFoldingDirection_t *dir) {
  if (!d || !d->ready || !f || !before || !after || !fold || !dir)
    return recordError(bad);
  if (n < 4)
    return recordError(bad);
  *f = CUDNN_TENSOR_NCHW;
  *dir = d->dir;
  std::copy_n(d->before, 4, before);
  std::copy_n(d->after, 4, after);
  std::fill_n(fold, 4, 1);
  return ok;
}
S cudnnInitTransformDest(const cudnnTensorTransformDescriptor_t d,
                         const cudnnTensorDescriptor_t x,
                         cudnnTensorDescriptor_t y, size_t *bytes) {
  if (!d || !d->ready || !x || !valid(*x) || !y || !bytes)
    return recordError(bad);
  int dims[] = {x->n, x->c, x->h, x->w};
  for (int i = 0; i < 4; i++) {
    long long v = 1LL * dims[i] + d->before[i] + d->after[i];
    if (v < 1 || v > INT_MAX || d->before[i] < -dims[i] ||
        d->after[i] < -dims[i])
      return recordError(bad);
    dims[i] = v;
  }
  auto r = cudnnSetTensorNdDescriptorEx(y, CUDNN_TENSOR_NCHW, x->type, 4, dims);
  return r == ok ? cudnnGetTensorSizeInBytes(y, bytes) : r;
}
S cudnnTransformTensorEx(cudnnHandle_t h,
                         const cudnnTensorTransformDescriptor_t d,
                         const void *a, const cudnnTensorDescriptor_t x,
                         const void *src, const void *b,
                         const cudnnTensorDescriptor_t y, void *dst) {
  if (!a || !b || !y)
    return recordError(bad);
  cudnnTensorStruct expected;
  size_t bytes;
  auto status = cudnnInitTransformDest(d, x, &expected, &bytes);
  if (status != ok)
    return status;
  if (!same(expected, *y))
    return recordError(bad);
  ElementArgs p{E::Pad,  *x,           *y,        {},       (const float *)src,
                nullptr, (float *)dst, scalar(a), scalar(b)};
  std::copy_n(d->before, 4, p.pad);
  return runElement(h, p);
}
S cudnnTransformFilter(cudnnHandle_t h,
                       const cudnnTensorTransformDescriptor_t d, const void *a,
                       const cudnnFilterDescriptor_t x, const void *src,
                       const void *b, const cudnnFilterDescriptor_t y,
                       void *dst) {
  if (!x || !y)
    return recordError(bad);
  cudnnTensorStruct u{*x}, v{*y};
  return cudnnTransformTensorEx(h, d, a, &u, src, b, &v, dst);
}
S cudnnGetNormalizationBackwardWorkspaceSize(
    cudnnHandle_t h, cudnnNormMode_t m, cudnnNormOps_t o, cudnnNormAlgo_t algo,
    const cudnnTensorDescriptor_t x, const cudnnTensorDescriptor_t y,
    const cudnnTensorDescriptor_t dy, const cudnnTensorDescriptor_t dz,
    const cudnnTensorDescriptor_t dx, const cudnnTensorDescriptor_t p,
    const cudnnActivationDescriptor_t act, const cudnnTensorDescriptor_t mv,
    size_t *bytes, int g) {
  if (!p || !mv || !same(*p, *mv))
    return recordError(bad);
  if (!normMode(m, o, algo, g))
    return recordError(no);
  return cudnnGetBatchNormalizationBackwardExWorkspaceSize(
      h,
      m == CUDNN_NORM_PER_CHANNEL ? CUDNN_BATCHNORM_SPATIAL
                                  : CUDNN_BATCHNORM_PER_ACTIVATION,
      O(o), x, y, dy, dz, dx, p, act, bytes);
}
S cudnnGetNormalizationForwardTrainingWorkspaceSize(
    cudnnHandle_t h, cudnnNormMode_t m, cudnnNormOps_t o, cudnnNormAlgo_t algo,
    const cudnnTensorDescriptor_t x, const cudnnTensorDescriptor_t z,
    const cudnnTensorDescriptor_t y, const cudnnTensorDescriptor_t p,
    const cudnnActivationDescriptor_t act, const cudnnTensorDescriptor_t mv,
    size_t *bytes, int g) {
  if (!p || !mv || !same(*p, *mv))
    return recordError(bad);
  if (!normMode(m, o, algo, g))
    return recordError(no);
  return cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
      h,
      m == CUDNN_NORM_PER_CHANNEL ? CUDNN_BATCHNORM_SPATIAL
                                  : CUDNN_BATCHNORM_PER_ACTIVATION,
      O(o), x, z, y, p, act, bytes);
}
S cudnnGetNormalizationTrainingReserveSpaceSize(
    cudnnHandle_t h, cudnnNormMode_t m, cudnnNormOps_t o, cudnnNormAlgo_t algo,
    const cudnnActivationDescriptor_t act, const cudnnTensorDescriptor_t x,
    size_t *bytes, int g) {
  if (!normMode(m, o, algo, g))
    return recordError(no);
  return cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
      h,
      m == CUDNN_NORM_PER_CHANNEL ? CUDNN_BATCHNORM_SPATIAL
                                  : CUDNN_BATCHNORM_PER_ACTIVATION,
      O(o), act, x, bytes);
}
S cudnnNormalizationBackward(
    cudnnHandle_t h, cudnnNormMode_t m, cudnnNormOps_t o, cudnnNormAlgo_t algo,
    const void *a, const void *b, const void *pa, const void *pb,
    const cudnnTensorDescriptor_t x, const void *src,
    const cudnnTensorDescriptor_t y, const void *out,
    const cudnnTensorDescriptor_t dy, const void *grad,
    const cudnnTensorDescriptor_t dz, void *res,
    const cudnnTensorDescriptor_t dx, void *dst,
    const cudnnTensorDescriptor_t p, const void *scale, const void *bias,
    void *ds, void *db, double eps, const cudnnTensorDescriptor_t mv,
    const void *sm, const void *si, cudnnActivationDescriptor_t act, void *work,
    size_t nw, void *save, size_t ns, int g) {
  if (!p || !mv || !same(*p, *mv))
    return recordError(bad);
  if (!normMode(m, o, algo, g))
    return recordError(no);
  return cudnnBatchNormalizationBackwardEx(
      h,
      m == CUDNN_NORM_PER_CHANNEL ? CUDNN_BATCHNORM_SPATIAL
                                  : CUDNN_BATCHNORM_PER_ACTIVATION,
      O(o), a, b, pa, pb, x, src, y, out, dy, grad, dz, res, dx, dst, p, scale,
      bias, ds, db, eps, sm, si, act, work, nw, save, ns);
}
S cudnnNormalizationForwardInference(
    cudnnHandle_t h, cudnnNormMode_t m, cudnnNormOps_t o, cudnnNormAlgo_t algo,
    const void *a, const void *b, const cudnnTensorDescriptor_t x,
    const void *src, const cudnnTensorDescriptor_t p, const void *scale,
    const void *bias, const cudnnTensorDescriptor_t mv, const void *mean,
    const void *var, const cudnnTensorDescriptor_t z, const void *res,
    cudnnActivationDescriptor_t act, const cudnnTensorDescriptor_t y, void *dst,
    double eps, int g) {
  if (!p || !mv || !same(*p, *mv))
    return recordError(bad);
  if (!normMode(m, o, algo, g) || o != CUDNN_NORM_OPS_NORM)
    return recordError(no);
  return cudnnBatchNormalizationForwardInference(
      h,
      m == CUDNN_NORM_PER_CHANNEL ? CUDNN_BATCHNORM_SPATIAL
                                  : CUDNN_BATCHNORM_PER_ACTIVATION,
      a, b, x, src, y, dst, p, scale, bias, mean, var, eps);
}
S cudnnNormalizationForwardTraining(
    cudnnHandle_t h, cudnnNormMode_t m, cudnnNormOps_t o, cudnnNormAlgo_t algo,
    const void *a, const void *b, const cudnnTensorDescriptor_t x,
    const void *src, const cudnnTensorDescriptor_t p, const void *scale,
    const void *bias, double factor, const cudnnTensorDescriptor_t mv,
    void *mean, void *var, double eps, void *sm, void *si,
    cudnnActivationDescriptor_t act, const cudnnTensorDescriptor_t z,
    const void *res, const cudnnTensorDescriptor_t y, void *dst, void *work,
    size_t nw, void *save, size_t ns, int g) {
  if (!p || !mv || !same(*p, *mv))
    return recordError(bad);
  if (!normMode(m, o, algo, g))
    return recordError(no);
  return cudnnBatchNormalizationForwardTrainingEx(
      h,
      m == CUDNN_NORM_PER_CHANNEL ? CUDNN_BATCHNORM_SPATIAL
                                  : CUDNN_BATCHNORM_PER_ACTIVATION,
      O(o), a, b, x, src, z, res, y, dst, p, scale, bias, factor, mean, var,
      eps, sm, si, act, work, nw, save, ns);
}
}
