#include <algorithm>
#include <chrono>
#include <mutex>
#include "internal.h"
#include <climits>
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <new>

namespace {
using H = cudnnHandle_t;
using X = cudnnTensorDescriptor_t;
using W = cudnnFilterDescriptor_t;
using C = cudnnConvolutionDescriptor_t;
using S = cudnnStatus_t;
constexpr S ok = CUDNN_STATUS_SUCCESS, bad = CUDNN_STATUS_BAD_PARAM,
            no = CUDNN_STATUS_NOT_SUPPORTED;
thread_local S lastError = ok;
// cudnnSetCallback state. Errors are reported at CUDNN_SEV_ERROR.
struct Callback {
  unsigned mask = 0;
  void *udata = nullptr;
  cudnnCallback_t fptr = nullptr;
};
std::mutex callbackLock;
Callback callback;
void notify(S code) {
  thread_local bool inside = false;
  Callback c;
  {
    std::lock_guard<std::mutex> lock(callbackLock);
    c = callback;
  }
  if (inside || !(c.mask & CUDNN_SEV_ERROR_EN))
    return;
  inside = true;
  cudnnDebug_t dbg{};
  dbg.cudnn_version = unsigned(cudnnGetVersion());
  dbg.cudnnStatus = code;
  auto now = std::chrono::system_clock::now().time_since_epoch();
  auto us = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
  dbg.time_sec = unsigned(us / 1000000);
  dbg.time_usec = unsigned(us % 1000000);
  cudaGetDevice(&dbg.cudaDeviceId);
  const char *msg = cudnnGetErrorString(code);
  if (c.fptr)
    c.fptr(CUDNN_SEV_ERROR, c.udata, &dbg, msg);
  else
    std::fprintf(stderr, "TinyDNN error %d: %s\n", int(code), msg);
  inside = false;
}
S recordError(S code) {
  if (code != ok) {
    lastError = code;
    notify(code);
  }
  return code;
}
float scalar(const void *p) { return *static_cast<const float *>(p); }
bool valid(Shape s) {
  return s.n > 0 && s.c > 0 && s.h > 0 && s.w > 0 &&
         s.n <= INT_MAX / s.c / s.h / s.w;
}
bool same(Shape x, Shape y) {
  return x.n == y.n && x.c == y.c && x.h == y.h && x.w == y.w &&
         x.type == y.type;
}
S set(Shape *p, cudnnTensorFormat_t format, cudnnDataType_t type, int n, int c,
      int h, int w) {
  Shape s{n, c, h, w, type};
  if (!p || !valid(s))
    return recordError(bad);
  if (format != CUDNN_TENSOR_NCHW ||
      (type != CUDNN_DATA_FLOAT && type != CUDNN_DATA_HALF &&
       type != CUDNN_DATA_BFLOAT16))
    return recordError(no);
  *p = s;
  return ok;
}
S plan(X x, W w, C c, X y, Plan &p, bool direct = false) {
  // Convolution mode (flipped filters) is accepted for cudnnIm2Col only.
  if (c && c->flip)
    return recordError(no);
  int n, k, h, l;
  if (!y || !valid(*y) ||
      cudnnGetConvolution2dForwardOutputDim(c, x, w, &n, &k, &h, &l) != ok ||
      !same(*y, Shape{n, k, h, l, x->type}))
    return recordError(bad);
  int rows = n * h * l;
  if (direct) {
    p = {*x, *w, *y, *c, rows, w->c * w->h * w->w, k / c->groups, 0};
    return ok;
  }
  if (w->c > INT_MAX / rows / c->groups / w->h / w->w)
    return recordError(no);
  int cols = w->c * w->h * w->w;
  size_t packed = (size_t(rows) * cols * c->groups + 127) / 128 * 128;
  size_t bytes =
      (packed + size_t(rows) * k) * (x->type == CUDNN_DATA_FLOAT ? 4 : 2);
  p = {*x, *w, *y, *c, rows, cols, k / c->groups, bytes};
  return ok;
}
int directAlgo(Op op) {
  if (op == Forward)
    return CUDNN_CONVOLUTION_FWD_ALGO_DIRECT;
  if (op == Data)
    return CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  return CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
}
int fftAlgo(Op op) {
  if (op == Forward)
    return CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING;
  if (op == Data)
    return CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING;
  return CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING;
}
int winogradAlgo(Op op) {
  if (op == Forward)
    return CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD;
  if (op == Data)
    return CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD;
  return CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED;
}
bool transformSupported(Op op, int algo, X x, W w, C c) {
  if (!x || !w || !c || x->type != CUDNN_DATA_FLOAT || c->sh != 1 ||
      c->sw != 1 || c->dh != 1 || c->dw != 1)
    return false;
  if (algo == fftAlgo(op))
    return w->h <= 9 && w->w <= 9;
  return algo == winogradAlgo(op) && w->h == 3 && w->w == 3;
}
S query(Op op, H h, X x, W w, C c, X y, int algo, size_t *bytes) {
  if (!h || !bytes)
    return recordError(bad);
  if (algo && algo != directAlgo(op) && !transformSupported(op, algo, x, w, c))
    return recordError(no);
  Plan p;
  auto s = plan(x, w, c, y, p, algo != 0);
  if (s == ok)
    *bytes = p.workspace;
  return s;
}
S launch(Op op, H h, X x, W w, C c, X y, int algo, void *ws, size_t bytes,
         const void *a, const void *b, const void *lhs, const void *rhs,
         void *dst) {
  if (!h || !a || !b || !lhs || !rhs || !dst || (!algo && !ws))
    return recordError(bad);
  if (algo && algo != directAlgo(op) && !transformSupported(op, algo, x, w, c))
    return recordError(no);
  Plan p;
  auto s = plan(x, w, c, y, p, algo != 0);
  if (s != ok)
    return s;
  if (bytes < p.workspace)
    return recordError(bad);
  if (algo && algo != directAlgo(op))
    return recordError(transformConv(op, h, p, algo == fftAlgo(op), lhs, rhs,
                                     dst, scalar(a), scalar(b)));
  return recordError(convolution(op, h, p, lhs, rhs, dst, algo ? nullptr : ws,
                                 scalar(a), scalar(b)));
}
S check_bn(H h, cudnnBatchNormMode_t mode, X x, X y, X param, double eps) {
  if (mode != CUDNN_BATCHNORM_SPATIAL && mode != CUDNN_BATCHNORM_PER_ACTIVATION)
    return recordError(no);
  bool spatial = mode == CUDNN_BATCHNORM_SPATIAL;
  if (!h || !x || !y || !param || !valid(*x) || !same(*x, *y) ||
      !std::isfinite(eps) || eps < 1e-5 ||
      !same(*param, Shape{1, x->c, spatial ? 1 : x->h, spatial ? 1 : x->w,
                          CUDNN_DATA_FLOAT}) ||
      (!spatial && int64_t(x->c) * x->h * x->w > INT_MAX))
    return recordError(bad);
  return ok;
}
// Output dims of a 3-D pooling window over a packed NCDHW volume.
bool pool3dDims(const cudnnPoolingStruct &p, const int *x, int *y) {
  int k[] = {p.kd, p.kh, p.kw}, pad[] = {p.pd, p.ph, p.pw},
      s[] = {p.sd, p.sh, p.sw};
  y[0] = x[0];
  y[1] = x[1];
  for (int i = 0; i < 3; i++) {
    long long span = 1LL * x[2 + i] + 2LL * pad[i] - k[i];
    if (span < 0)
      return false;
    y[2 + i] = int(span / s[i] + 1);
  }
  return true;
}
// Per-activation statistics are spatial statistics of an (N, C*H*W, 1, 1)
// view, so both modes share the verified spatial kernels.
Shape bnShape(cudnnBatchNormMode_t mode, X x) {
  if (mode == CUDNN_BATCHNORM_SPATIAL)
    return *x;
  return Shape{x->n, x->c * x->h * x->w, 1, 1, x->type};
}
} // namespace
extern "C" {
const char *cudnnGetErrorString(S s) {
  switch (s) {
  case ok:
    return "success";
  case no:
    return "unsupported TinyDNN operation";
  case bad:
    return "invalid TinyDNN parameter";
  case CUDNN_STATUS_NOT_INITIALIZED:
    return "TinyDNN BLAS initialization failed";
  case CUDNN_STATUS_EXECUTION_FAILED:
    return "TinyDNN CUDA execution failed";
  default:
    return "TinyDNN runtime failure";
  }
}
void cudnnGetLastErrorString(char *message, size_t maxSize) {
  if (!message || !maxSize)
    return;
  if (lastError == ok)
    message[0] = 0;
  else
    std::snprintf(message, maxSize, "%s (status %d)",
                  cudnnGetErrorString(lastError), int(lastError));
  lastError = ok;
}
S cudnnCreate(H *h) {
  if (!h)
    return recordError(bad);
  *h = new (std::nothrow) cudnnContext{};
  if (!*h)
    return recordError(CUDNN_STATUS_ALLOC_FAILED);
  // TinyBLAS lazily populates a process-wide module and kernel cache.
  // Serialize construction only. Each handle keeps its own CUDA stream.
  static std::mutex initialization;
  std::lock_guard<std::mutex> lock(initialization);
  if (cublasCreate(&(*h)->blas) != CUBLAS_STATUS_SUCCESS) {
    delete *h;
    *h = nullptr;
    return recordError(CUDNN_STATUS_NOT_INITIALIZED);
  }
  return ok;
}
S cudnnDestroy(H h) {
  if (!h)
    return recordError(bad);
  auto s = cublasDestroy(h->blas);
  delete h;
  return s == CUBLAS_STATUS_SUCCESS
             ? ok
             : recordError(CUDNN_STATUS_EXECUTION_FAILED);
}
S cudnnSetStream(H h, cudaStream_t stream) {
  if (!h)
    return recordError(bad);
  if (cublasSetStream(h->blas, stream) != CUBLAS_STATUS_SUCCESS)
    return recordError(CUDNN_STATUS_EXECUTION_FAILED);
  h->stream = stream;
  return ok;
}
S cudnnGetStream(H h, cudaStream_t *stream) {
  if (!h || !stream)
    return recordError(bad);
  *stream = h->stream;
  return ok;
}
#define DESCRIPTOR(Name, Type)                                                 \
  S cudnnCreate##Name##Descriptor(Type *p) {                                   \
    if (!p)                                                                    \
      return recordError(bad);                                                 \
    *p = new (std::nothrow) cudnn##Name##Struct{};                             \
    return *p ? ok : recordError(CUDNN_STATUS_ALLOC_FAILED);                   \
  }                                                                            \
  S cudnnDestroy##Name##Descriptor(Type p) {                                   \
    delete p;                                                                  \
    return ok;                                                                 \
  }
DESCRIPTOR(Tensor, X)
DESCRIPTOR(Pooling, cudnnPoolingDescriptor_t)
S cudnnSetPooling2dDescriptor(cudnnPoolingDescriptor_t p,
                              cudnnPoolingMode_t mode,
                              cudnnNanPropagation_t nan, int kh, int kw, int ph,
                              int pw, int sh, int sw) {
  if (!p || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || ph < 0 || pw < 0 ||
      ph >= kh || pw >= kw)
    return recordError(bad);
  // Average modes run on the FP32 element kernels only.
  if (mode < CUDNN_POOLING_MAX || mode > CUDNN_POOLING_MAX_DETERMINISTIC ||
      nan != CUDNN_NOT_PROPAGATE_NAN)
    return recordError(no);
  *p = {kh, kw, ph, pw, sh, sw, mode};
  return ok;
}
S cudnnPoolingForward(H h, const cudnnPoolingDescriptor_t p, const void *alpha,
                      const X x, const void *src, const void *beta, const X y,
                      void *dst) {
  if (!h || !p || !p->kh || !alpha || !beta || !x || !y || !src || !dst ||
      src == dst)
    return recordError(bad);
  if (p->kd || x->vol[0] || y->vol[0]) {
    int out[5];
    if (!p->kd || !x->vol[0] || !y->vol[0] || !pool3dDims(*p, x->vol, out) ||
        !std::equal(out, out + 5, y->vol))
      return recordError(bad);
    return recordError(pool3dLaunch(h->stream, *p, x->vol, y->vol,
                                    (const float *)src, nullptr, nullptr,
                                    (float *)dst, scalar(alpha), scalar(beta),
                                    false));
  }
  if(valid(*x)&&valid(*y)){
    int n,c,r,s;
    if(cudnnGetPooling2dForwardOutputDim(p,x,&n,&c,&r,&s)!=ok||!same(*y,{n,c,r,s,x->type}))return recordError(bad);
    if(x->type!=CUDNN_DATA_FLOAT)return recordError(no);
    ElementArgs q{Element::Pool,*x,*y,{},(const float*)src,nullptr,(float*)dst,scalar(alpha),scalar(beta)};
    q.window=*p;
    return recordError(elementLaunch(h->stream,q));
  }
  auto a = x->quantized, b = y->quantized;
  if (p->mode != CUDNN_POOLING_MAX && p->mode != CUDNN_POOLING_MAX_DETERMINISTIC)
    return recordError(no);
  if (!valid(a) || !valid(b) || *static_cast<const float *>(alpha) != 1 ||
      *static_cast<const float *>(beta) != 0)
    return recordError(no);
  auto fits = [](int in, int out, int k, int pad, int stride) {
    long long last = 1LL * (out - 1) * stride - pad;
    long long span = 1LL * in + 2LL * pad - k;
    return last < in && span > -stride &&
           (out == span / stride + 1 ||
            out == (span + stride - 1) / stride + 1);
  };
  if (a.n != b.n || a.c != b.c || !fits(a.h, b.h, p->kh, p->ph, p->sh) ||
      !fits(a.w, b.w, p->kw, p->pw, p->sw))
    return recordError(bad);
  auto status =
      poolMax(h->stream, *p, a, b, x->channelsLast, y->channelsLast, src, dst);
  return status == ok ? ok : recordError(status);
}
DESCRIPTOR(Filter, W)
DESCRIPTOR(Convolution, C)
S cudnnSetTensor4dDescriptor(X x, cudnnTensorFormat_t f, cudnnDataType_t t,
                             int n, int ch, int h, int w) {
  if (t == CUDNN_DATA_INT8) {
    Shape shape{n, ch, h, w, t};
    if (!x || !valid(shape))
      return recordError(bad);
    if (f != CUDNN_TENSOR_NCHW && f != CUDNN_TENSOR_NHWC)
      return recordError(no);
    *x = {};
    x->quantized = shape;
    x->channelsLast = f == CUDNN_TENSOR_NHWC;
    return ok;
  }
  auto status = set(x, f, t, n, ch, h, w);
  if (status == ok)
    x->quantized = {};
  if (status == ok) {
    x->rank = 4;
    std::fill_n(x->vol, 5, 0);
  }
  return status;
}
S cudnnSetFilter4dDescriptor(W x, cudnnDataType_t t, cudnnTensorFormat_t f,
                             int n, int ch, int h, int w) {
  auto status = set(x, f, t, n, ch, h, w);
  return status;
}
S cudnnSetConvolution2dDescriptor(C c, int ph, int pw, int sh, int sw, int dh,
                                  int dw, cudnnConvolutionMode_t m,
                                  cudnnDataType_t t) {
  if (!c || ph < 0 || pw < 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0)
    return recordError(bad);
  if ((m != CUDNN_CROSS_CORRELATION && m != CUDNN_CONVOLUTION) ||
      t != CUDNN_DATA_FLOAT)
    return recordError(no);
  *c = {ph, pw, sh, sw, dh, dw, c->groups,c->reorder};
  c->flip = m == CUDNN_CONVOLUTION;
  return ok;
}
S cudnnSetConvolutionGroupCount(C c, int g) {
  if (!c || g <= 0)
    return recordError(bad);
  c->groups = g;
  return ok;
}
S cudnnGetConvolution2dForwardOutputDim(C c, X x, W w, int *n, int *k, int *h,
                                        int *l) {
  if (!c || !x || !w || !n || !k || !h || !l || !valid(*x) || !valid(*w) ||
      !c->sh || !c->sw || x->type != w->type ||
      x->c != int64_t(w->c) * c->groups || w->n % c->groups)
    return recordError(bad);
  auto dim = [](int i, int f, int p, int s, int d) {
    int64_t span = i + 2LL * p, effective = int64_t(f - 1) * d + 1;
    return span < effective || span > INT_MAX ? 0
                                              : int((span - effective) / s + 1);
  };
  *n = x->n;
  *k = w->n;
  *h = dim(x->h, w->h, c->ph, c->sh, c->dh);
  *l = dim(x->w, w->w, c->pw, c->sw, c->dw);
  return valid({*n, *k, *h, *l, x->type}) ? ok : recordError(bad);
}
S cudnnGetConvolutionForwardWorkspaceSize(H h, X x, W w, C c, X y,
                                          cudnnConvolutionFwdAlgo_t a,
                                          size_t *b) {
  return query(Forward, h, x, w, c, y, a, b);
}
S cudnnGetConvolutionBackwardDataWorkspaceSize(H h, W w, X y, C c, X x,
                                               cudnnConvolutionBwdDataAlgo_t a,
                                               size_t *b) {
  return query(Data, h, x, w, c, y, a, b);
}
S cudnnGetConvolutionBackwardFilterWorkspaceSize(
    H h, X x, X y, C c, W w, cudnnConvolutionBwdFilterAlgo_t a, size_t *b) {
  return query(Filter, h, x, w, c, y, a, b);
}
S cudnnConvolutionForward(H h, const void *a, X x, const void *src, W w,
                          const void *wt, C c, cudnnConvolutionFwdAlgo_t algo,
                          void *ws, size_t bytes, const void *b, X y,
                          void *dst) {
  return launch(Forward, h, x, w, c, y, algo, ws, bytes, a, b, src, wt, dst);
}
S cudnnConvolutionBackwardData(H h, const void *a, W w, const void *wt, X y,
                               const void *dy, C c,
                               cudnnConvolutionBwdDataAlgo_t algo, void *ws,
                               size_t bytes, const void *b, X x, void *dx) {
  return launch(Data, h, x, w, c, y, algo, ws, bytes, a, b, wt, dy, dx);
}
S cudnnConvolutionBackwardFilter(H h, const void *a, X x, const void *src, X y,
                                 const void *dy, C c,
                                 cudnnConvolutionBwdFilterAlgo_t algo, void *ws,
                                 size_t bytes, const void *b, W w, void *dst) {
  return launch(Filter, h, x, w, c, y, algo, ws, bytes, a, b, src, dy, dst);
}
S cudnnConvolutionBackwardBias(H h, const void *a, X y, const void *dy,
                               const void *b, X x, void *dx) {
  if (!h || !a || !b || !x || !y || !dy || !dx || !valid(*y) ||
      !same(*x, {1, y->c, 1, 1, y->type}))
    return recordError(bad);
  BN p{};
  p.x = *y;
  p.dy = dy;
  p.output = dx;
  p.alpha = scalar(a);
  p.beta = scalar(b);
  return recordError(normalize(Bias, h, p));
}
static S tinyBNForwardTraining(H h, cudnnBatchNormMode_t mode, const void *a,
                               const void *b, X x, const void *src, X y,
                               void *dst, X param, const void *scale,
                               const void *bias, double factor, void *rm,
                               void *rv, double eps, void *sm, void *si,
                               const void *z, cudnnActivationDescriptor_t act,
                               void *reserve) {
  auto s = check_bn(h, mode, x, y, param, eps);
  if (s != ok)
    return s;
  Shape view = bnShape(mode, x);
  if (!a || !b || !src || !dst || !scale || !bias || !!rm != !!rv ||
      !!sm != !!si || view.n * view.h * view.w < 2 ||
      !(factor >= 0 && factor <= 1))
    return recordError(bad);
  BN p{};
  p.residual = z;
  p.mask = static_cast<unsigned char *>(reserve);
  p.relu = act && act->mode == CUDNN_ACTIVATION_RELU;
  p.propagate = act && act->nan == CUDNN_PROPAGATE_NAN;
  p.x = bnShape(mode, x);
  p.input = src;
  p.output = dst;
  p.scale = (const float *)scale;
  p.bias = (const float *)bias;
  p.alpha = scalar(a);
  p.beta = scalar(b);
  p.eps = eps;
  p.factor = factor;
  p.running_mean = (float *)rm;
  p.running_var = (float *)rv;
  p.save_mean = (float *)sm;
  p.save_inv = (float *)si;
  return recordError(normalize(Train, h, p));
}
S cudnnBatchNormalizationForwardTraining(H h, cudnnBatchNormMode_t mode,
                                         const void *a, const void *b, X x,
                                         const void *src, X y, void *dst,
                                         X param, const void *scale,
                                         const void *bias, double factor,
                                         void *rm, void *rv, double eps,
                                         void *sm, void *si) {
  return tinyBNForwardTraining(h, mode, a, b, x, src, y, dst, param, scale,
                               bias, factor, rm, rv, eps, sm, si, nullptr,
                               nullptr, nullptr);
}
S cudnnBatchNormalizationForwardInference(H h, cudnnBatchNormMode_t mode,
                                          const void *a, const void *b, X x,
                                          const void *src, X y, void *dst,
                                          X param, const void *scale,
                                          const void *bias, const void *mean,
                                          const void *var, double eps) {
  auto s = check_bn(h, mode, x, y, param, eps);
  if (s != ok)
    return s;
  if (!a || !b || !src || !dst || !scale || !bias || !mean || !var)
    return recordError(bad);
  BN p{};
  p.x = bnShape(mode, x);
  p.input = src;
  p.output = dst;
  p.scale = (const float *)scale;
  p.bias = (const float *)bias;
  p.alpha = scalar(a);
  p.beta = scalar(b);
  p.eps = eps;
  p.mean = (const float *)mean;
  p.inv = (const float *)var;
  return recordError(normalize(Infer, h, p));
}
static S tinyBNBackward(H h, cudnnBatchNormMode_t mode, const void *a,
                        const void *b, const void *pa, const void *pb, X x,
                        const void *src, X y, const void *dy, X dx, void *dest,
                        X param, const void *scale, void *ds, void *db,
                        double eps, const void *sm, const void *si, void *dz,
                        void *reserve) {
  auto s = check_bn(h, mode, x, y, param, eps);
  if (s != ok)
    return s;
  if (!a || !b || !pa || !pb || !src || !dy || !dx || !dest || !same(*dx, *x) ||
      !scale || !ds || !db || !sm || !si)
    return recordError(bad);
  BN p{};
  p.dz = dz;
  p.mask = static_cast<unsigned char *>(reserve);
  p.x = bnShape(mode, x);
  p.input = src;
  p.dy = dy;
  p.output = dest;
  p.scale = (const float *)scale;
  p.mean = (const float *)sm;
  p.inv = (const float *)si;
  p.alpha = scalar(a);
  p.beta = scalar(b);
  p.pa = scalar(pa);
  p.pb = scalar(pb);
  p.eps = eps;
  p.dscale = (float *)ds;
  p.dbias = (float *)db;
  return recordError(normalize(Grad, h, p));
}
S cudnnBatchNormalizationBackward(H h, cudnnBatchNormMode_t mode, const void *a,
                                  const void *b, const void *pa, const void *pb,
                                  X x, const void *src, X y, const void *dy,
                                  X dx, void *dest, X param, const void *scale,
                                  void *ds, void *db, double eps,
                                  const void *sm, const void *si) {
  return tinyBNBackward(h, mode, a, b, pa, pb, x, src, y, dy, dx, dest, param,
                        scale, ds, db, eps, sm, si, nullptr, nullptr);
}
}

#include <algorithm>
#include <mutex>
#include <chrono>
namespace {
using A = cudnnActivationDescriptor_t;
using ST = cudnnSpatialTransformerDescriptor_t;
using M = cudnnBatchNormMode_t;
using O = cudnnBatchNormOps_t;
using PF = cudnnConvolutionFwdAlgoPerf_t;
using PD = cudnnConvolutionBwdDataAlgoPerf_t;
using PW = cudnnConvolutionBwdFilterAlgoPerf_t;

S readShape(const Shape *s, int req, cudnnDataType_t *t, int *count, int *dims,
            int *strides) {
  if (!s || !valid(*s) || req < 0 || !t || !count || (req && !dims))
    return recordError(bad);
  *count = 4;
  *t = s->type;
  int d[] = {s->n, s->c, s->h, s->w};
  int step = 1;
  for (int i = 3; i >= 0; --i) {
    if (i < req) {
      dims[i] = d[i];
      if (strides)
        strides[i] = step;
    }
    step *= d[i];
  }
  return ok;
}
template <class Perf>
S candidate(Op op, H h, X x, W w, C c, X y, int requested, int *count,
            Perf *result) {
  if (!count || !result || requested < 1)
    return recordError(bad);
  *count = 0;
  size_t bytes;
  auto err = query(op, h, x, w, c, y, 0, &bytes);
  if (err != ok)
    return err;
  *result = {};
  result->status = ok;
  result->memory = bytes;
  result->determinism = CUDNN_NON_DETERMINISTIC;
  result->mathType = CUDNN_DEFAULT_MATH;
  *count = 1;
  if (requested >= 2) {
    result[1] = {};
    result[1].algo = static_cast<decltype(result->algo)>(directAlgo(op));
    result[1].status = ok;
    result[1].determinism = CUDNN_DETERMINISTIC;
    result[1].mathType = CUDNN_DEFAULT_MATH;
    *count = 2;
    for (int mode : {fftAlgo(op), winogradAlgo(op)}) {
      if (*count >= requested)
        break;
      if (transformSupported(op, mode, x, w, c)) {
        result[*count] = result[1];
        result[*count].algo = static_cast<decltype(result->algo)>(mode);
        ++*count;
      }
    }
  }
  return ok;
}
template <class Perf>
S benchmark(Op op, H h, X x, W w, C c, X y, int req, int *count, Perf *result,
            const void *a, const void *b, void *dst, void *ws, size_t bytes) {
  if (!count || !result || req < 1 || (!ws && bytes))
    return recordError(bad);
  *count = 0;
  Perf options[4];
  int available = 0;
  auto err = candidate(op, h, x, w, c, y, 4, &available, options);
  if (err != ok)
    return err;
  float one = 1, zero = 0;
  if (cudaStreamSynchronize(h->stream) != cudaSuccess)
    return recordError(CUDNN_STATUS_EXECUTION_FAILED);
  for (int i = 0; i < available && *count < req; i++) {
    auto perf = options[i];
    if (perf.memory > bytes)
      continue;
    auto start = std::chrono::steady_clock::now();
    err =
        launch(op, h, x, w, c, y, perf.algo, ws, bytes, &one, &zero, a, b, dst);
    if (err != ok)
      return err;
    if (cudaStreamSynchronize(h->stream) != cudaSuccess)
      return recordError(CUDNN_STATUS_EXECUTION_FAILED);
    perf.time = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    result[(*count)++] = perf;
  }
  std::sort(result, result + *count,
            [](const Perf &a, const Perf &b) { return a.time < b.time; });
  return ok;
}
S fusion(O o, X x, X z, A act) {
  if (o == CUDNN_BATCHNORM_OPS_BN)
    return ok;
  if (o != CUDNN_BATCHNORM_OPS_BN_ACTIVATION &&
      o != CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION)
    return recordError(no);
  if (act && act->mode!=CUDNN_ACTIVATION_RELU && act->mode!=CUDNN_ACTIVATION_IDENTITY) return recordError(no);
  if (!act || !act->ready || !x ||
      (o == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION && (!z || !same(*x, *z))))
    return recordError(bad);
  return ok;
}
size_t reserveBytes(O o, X x) {
  return o == CUDNN_BATCHNORM_OPS_BN ? 0 : size_t(x->n) * x->c * x->h * x->w;
}
S bnSize(H h, M m, O o, X x, X z, X y, X param, A act, size_t *bytes) {
  if (!bytes)
    return recordError(bad);
  auto err = check_bn(h, m, x, y, param, 1e-5);
  if (err == ok)
    err = fusion(o, x, z, act);
  if (err == ok)
    *bytes = 0;
  return err;
}
bool sampler(H h, ST s, X x, X y) {
  return h && s && x && y && valid(*x) && valid(*s) && same(*s, *y) &&
         x->n == s->n && x->c == s->c && s->type == x->type;
}
} // namespace
extern "C" {
S cudnnSetTensorNdDescriptor(X x, cudnnDataType_t t, int n, const int *d,
                             const int *strides) {
  if (!d || !strides || !x)
    return recordError(bad);
  if (n == 5 && d[4] != 1) {
    // Packed NCDHW FP32, used by 3-D pooling (see cudnnTensorStruct::vol).
    long long total = 1;
    for (int i = 4; i >= 0; i--) {
      if (d[i] <= 0)
        return recordError(bad);
      if (strides[i] != total)
        return recordError(no);
      total *= d[i];
      if (total > INT_MAX)
        return recordError(bad);
    }
    if (t != CUDNN_DATA_FLOAT)
      return recordError(no);
    *x = {};
    x->type = t;
    x->rank = 5;
    std::copy_n(d, 5, x->vol);
    return ok;
  }
  if (n != 4 && n != 3 && !(n == 5 && d[4] == 1))
    return recordError(no);
  Shape s{d[0], d[1], d[2], n >= 4 ? d[3] : 1, t};
  if (!valid(s))
    return recordError(bad);
  if (t == CUDNN_DATA_INT8) {
    if (n != 4)
      return recordError(no);
    for (auto format : {CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC}) {
      bool last = format == CUDNN_TENSOR_NHWC;
      int expected[] = {s.c * s.h * s.w, last ? 1 : s.h * s.w,
                        last ? s.w * s.c : s.w, last ? s.c : 1};
      bool match = true;
      for (int i = 0; i < 4; i++)
        if (d[i] != 1 && strides[i] != expected[i])
          match = false;
      if (match)
        return cudnnSetTensor4dDescriptor(x, format, t, s.n, s.c, s.h, s.w);
    }
    return recordError(no);
  }
  int step = 1;
  for (int i = n - 1; i >= 0; i--) {
    if (strides[i] != step && d[i] != 1)
      return recordError(no);
    step *= d[i];
  }
  auto status = set(x, CUDNN_TENSOR_NCHW, t, s.n, s.c, s.h, s.w);
  if (status == ok) {
    x->quantized = {};
    x->rank = n;
    std::fill_n(x->vol, 5, 0);
  }
  return status;
}
S cudnnGetTensorNdDescriptor(X x, int req, cudnnDataType_t *t, int *count,
                             int *dims, int *steps) {
  if (req && !steps)
    return recordError(bad);
  if (!x)
    return recordError(bad);
  if (x->vol[0]) {
    if (req < 0 || !t || !count || (req && !dims))
      return recordError(bad);
    *t = x->type;
    *count = 5;
    int step = 1;
    for (int i = 4; i >= 0; i--) {
      if (i < req) {
        dims[i] = x->vol[i];
        steps[i] = step;
      }
      step *= x->vol[i];
    }
    return ok;
  }
  if (valid(x->quantized)) {
    auto q = x->quantized;
    auto status = readShape(&q, req, t, count, dims, steps);
    if (status == ok && x->channelsLast && req > 0) {
      int strides[] = {q.c * q.h * q.w, 1, q.w * q.c, q.c};
      std::copy_n(strides, std::min(req, 4), steps);
    }
    return status;
  }
  auto status = readShape(x, std::min(req, x->rank), t, count, dims, steps);
  if (status == ok) {
    *count = x->rank;
    if (x->rank == 5 && req >= 5) {
      dims[4] = 1;
      steps[4] = 1;
    }
  }
  return status;
}
S cudnnSetFilterNdDescriptor(W w, cudnnDataType_t t, cudnnTensorFormat_t f,
                             int n, const int *d) {
  if (!d)
    return recordError(bad);
  return n == 4 ? set(w, f, t, d[0], d[1], d[2], d[3]) : recordError(no);
}
S cudnnGetFilterNdDescriptor(W w, int req, cudnnDataType_t *t,
                             cudnnTensorFormat_t *f, int *count, int *dims) {
  if (!f)
    return recordError(bad);
  *f = CUDNN_TENSOR_NCHW;
  return readShape(w, req, t, count, dims, nullptr);
}
S cudnnSetConvolutionNdDescriptor(C c, int n, const int *p, const int *s,
                                  const int *d, cudnnConvolutionMode_t mode,
                                  cudnnDataType_t type) {
  if (!p || !s || !d)
    return recordError(bad);
  return n == 2 ? cudnnSetConvolution2dDescriptor(c, p[0], p[1], s[0], s[1],
                                                  d[0], d[1], mode, type)
                : recordError(no);
}
S cudnnSetConvolutionMathType(C c, cudnnMathType_t math) {
  if (!c)
    return recordError(bad);
  return math == CUDNN_DEFAULT_MATH ? ok : recordError(no);
}
S cudnnGetConvolutionForwardAlgorithmMaxCount(H h, int *n) {
  if (!h || !n)
    return recordError(bad);
  *n = 4;
  return ok;
}
S cudnnGetConvolutionBackwardDataAlgorithmMaxCount(H h, int *n) {
  return cudnnGetConvolutionForwardAlgorithmMaxCount(h, n);
}
S cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(H h, int *n) {
  return cudnnGetConvolutionForwardAlgorithmMaxCount(h, n);
}
S cudnnGetConvolutionForwardAlgorithm_v7(H h, X x, W w, C c, X y, int n,
                                         int *count, PF *p) {
  return candidate(Forward, h, x, w, c, y, n, count, p);
}
S cudnnGetConvolutionBackwardDataAlgorithm_v7(H h, W w, X y, C c, X x, int n,
                                              int *count, PD *p) {
  return candidate(Data, h, x, w, c, y, n, count, p);
}
S cudnnGetConvolutionBackwardFilterAlgorithm_v7(H h, X x, X y, C c, W w, int n,
                                                int *count, PW *p) {
  return candidate(Filter, h, x, w, c, y, n, count, p);
}
S cudnnFindConvolutionForwardAlgorithmEx(H h, X x, const void *a, W w,
                                         const void *b, C c, X y, void *dst,
                                         int n, int *count, PF *p, void *ws,
                                         size_t bytes) {
  return benchmark(Forward, h, x, w, c, y, n, count, p, a, b, dst, ws, bytes);
}
S cudnnFindConvolutionBackwardDataAlgorithmEx(H h, W w, const void *a, X y,
                                              const void *b, C c, X x,
                                              void *dst, int n, int *count,
                                              PD *p, void *ws, size_t bytes) {
  return benchmark(Data, h, x, w, c, y, n, count, p, a, b, dst, ws, bytes);
}
S cudnnFindConvolutionBackwardFilterAlgorithmEx(H h, X x, const void *a, X y,
                                                const void *b, C c, W w,
                                                void *dst, int n, int *count,
                                                PW *p, void *ws, size_t bytes) {
  return benchmark(Filter, h, x, w, c, y, n, count, p, a, b, dst, ws, bytes);
}
#include "bn_extra.inc"
DESCRIPTOR(Activation, A)
DESCRIPTOR(SpatialTransformer, ST)
S cudnnSetActivationDescriptor(A act, cudnnActivationMode_t mode,
                               cudnnNanPropagation_t nan, double coef) {
  if (!act || (nan != CUDNN_PROPAGATE_NAN && nan != CUDNN_NOT_PROPAGATE_NAN))
    return recordError(bad);
  if (mode < CUDNN_ACTIVATION_SIGMOID || mode > CUDNN_ACTIVATION_SWISH || !std::isfinite(coef))
    return recordError(no);
  *act = {mode, nan, true,coef,act->swish};
  return ok;
}
S cudnnConvolutionBiasActivationForward(
    H h, const void *a, X x, const void *src, W w, const void *wt, C c,
    cudnnConvolutionFwdAlgo_t algo, void *ws, size_t bytes, const void *b, X z,
    const void *res, X bias, const void *offset, A act, X y, void *dst) {
  if (act && act->mode!=CUDNN_ACTIVATION_RELU && act->mode!=CUDNN_ACTIVATION_IDENTITY) return recordError(no);
  if (!act || !act->ready || !b || !offset || !y || !bias ||
      !same(*bias, {1, y->c, 1, 1, y->type}))
    return recordError(bad);
  float scale = scalar(b);
  if (scale != 0 && (!res || !z || !same(*z, *y)))
    return recordError(bad);
  bool inplace = scale != 0 && res == dst;
  float beta = inplace ? scale : 0;
  auto err = cudnnConvolutionForward(h, a, x, src, w, wt, c, algo, ws, bytes,
                                     &beta, y, dst);
  if (err != ok)
    return err;
  return recordError(
      activate(h, *y, *act, offset, inplace ? 0 : scale, res, dst));
}
S cudnnSetSpatialTransformerNdDescriptor(ST s, cudnnSamplerType_t mode,
                                         cudnnDataType_t t, int n,
                                         const int *d) {
  if (!s || !d)
    return recordError(bad);
  if (n != 4 || mode != CUDNN_SAMPLER_BILINEAR || t != CUDNN_DATA_FLOAT)
    return recordError(no);
  Shape sh{d[0], d[1], d[2], d[3], t};
  if (!valid(sh) || sh.n > INT_MAX / 6 || sh.n > INT_MAX / 2 / sh.h / sh.w)
    return recordError(bad);
  static_cast<Shape &>(*s) = sh;
  return ok;
}
S cudnnSpatialTfGridGeneratorForward(H h, ST s, const void *src, void *dst) {
  if (!h || !s || !valid(*s) || !src || !dst)
    return recordError(bad);
  return recordError(affine(h, *s, src, dst, false));
}
S cudnnSpatialTfGridGeneratorBackward(H h, ST s, const void *src, void *dst) {
  if (!h || !s || !valid(*s) || !src || !dst)
    return recordError(bad);
  return recordError(affine(h, *s, src, dst, true));
}
S cudnnSpatialTfSamplerForward(H h, ST s, const void *a, X x, const void *src,
                               const void *g, const void *b, X y, void *dst) {
  if (!sampler(h, s, x, y) || !a || !b || !src || !g || !dst)
    return recordError(bad);
  return recordError(
      sample(h, {*x, *y, (const float *)src, (const float *)g, nullptr,
                 (float *)dst, nullptr, scalar(a), scalar(b), 0, 0}));
}
S cudnnSpatialTfSamplerBackward(H h, ST s, const void *a, X x, const void *src,
                                const void *b, X dx, void *dest, const void *ag,
                                X y, const void *dy, const void *g,
                                const void *bg, void *dg) {
  if (!sampler(h, s, x, y) || !dx || !same(*dx, *x) || !src || !dest || !dy ||
      !g || !dg || !a || !b || !ag || !bg)
    return recordError(bad);
  return recordError(sample(h, {*x, *y, (const float *)src, (const float *)g,
                                (const float *)dy, (float *)dest, (float *)dg,
                                scalar(a), scalar(b), scalar(ag), scalar(bg)}));
}
}

#include "graph.inc"
#include "recurrent.inc"
#include "sequence.inc"

#include "version.h"
extern "C" {
size_t cudnnGetVersion() { return tinydnn_version::number; }

size_t cudnnGetCudartVersion() { return CUDART_VERSION; }

S cudnnGetProperty(libraryPropertyType type, int *value) {
  if (!value)
    return recordError(bad);
  switch (type) {
  case MAJOR_VERSION:
    *value = tinydnn_version::major;
    break;
  case MINOR_VERSION:
    *value = tinydnn_version::minor;
    break;
  case PATCH_LEVEL:
    *value = tinydnn_version::patch;
    break;
  default:
    return recordError(bad);
  }
  return ok;
}
}
#include "compat.inc"
#include "missing.inc"
