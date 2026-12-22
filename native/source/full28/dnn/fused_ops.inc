// Legacy cudnnFusedOps* API. Supported subset (26-B): NCHW FP32 tensors,
// ReLU or identity activation, and these four fused operations:
//   SCALE_BIAS_ACTIVATION_CONV_BNSTATS   y = conv(act(x*s+b), w), sum(y), sum(y^2)
//   SCALE_BIAS_ACTIVATION_WGRAD          dw = wgrad(act(x*s+b), dy)
//   BN_FINALIZE_STATISTICS_TRAINING      sums -> eq scale/bias, saved and running stats
//   BN_FINALIZE_STATISTICS_INFERENCE     running stats -> eq scale/bias
// CONV_SCALE_BIAS_ADD_ACTIVATION, SCALE_BIAS_ADD_ACTIVATION_GEN_BITMASK and
// DACTIVATION_FORK_DBATCHNORM report CUDNN_STATUS_NOT_SUPPORTED at plan time.
namespace fused {
constexpr int constLabels = CUDNN_PARAM_BN_DBIAS_PLACEHOLDER + 1;
constexpr int ptrLabels = CUDNN_PTR_BN_DBIAS + 1;
enum Kind { Tensor, Filter, Conv, Activation, Value };
Kind kindOf(int label) {
  switch (label) {
  case CUDNN_PARAM_XDESC:
  case CUDNN_PARAM_BN_EQSCALEBIAS_DESC:
  case CUDNN_PARAM_YDESC:
  case CUDNN_PARAM_DYDESC:
  case CUDNN_PARAM_YSTATS_DESC:
  case CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC:
  case CUDNN_PARAM_ZDESC:
  case CUDNN_PARAM_BN_Z_EQSCALEBIAS_DESC:
  case CUDNN_PARAM_ACTIVATION_BITMASK_DESC:
  case CUDNN_PARAM_DXDESC:
  case CUDNN_PARAM_DZDESC:
    return Tensor;
  case CUDNN_PARAM_WDESC:
  case CUDNN_PARAM_DWDESC:
    return Filter;
  case CUDNN_PARAM_CONV_DESC:
    return Conv;
  case CUDNN_PARAM_ACTIVATION_DESC:
    return Activation;
  default:
    return Value; // BN mode or a pointer placeholder
  }
}
struct Slot {
  bool set = false;
  int value = 0;
  cudnnTensorStruct t{};
  cudnnFilterStruct f{};
  cudnnConvolutionStruct c{};
  cudnnActivationStruct a{};
};
} // namespace fused
struct cudnnFusedOpsConstParamStruct {
  cudnnFusedOps_t ops{};
  fused::Slot slot[fused::constLabels];
};
struct cudnnFusedOpsVariantParamStruct {
  cudnnFusedOps_t ops{};
  void *ptr[fused::ptrLabels]{};
  size_t workspaceBytes = 0;
  int64_t count = 0;
  double factor = 0, eps = 0;
};
struct cudnnFusedOpsPlanStruct {
  cudnnFusedOps_t ops{};
  bool ready = false;
  cudnnFusedOpsConstParamStruct params{};
  size_t staging = 0, convBytes = 0;
};
namespace fused {
using Const = cudnnFusedOpsConstParamPack_t;
using Variant = cudnnFusedOpsVariantParamPack_t;
using PlanT = cudnnFusedOpsPlan_t;
bool supported(cudnnFusedOps_t op) {
  return op >= CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS &&
         op <= CUDNN_FUSED_DACTIVATION_FORK_DBATCHNORM;
}
const Slot &get(const cudnnFusedOpsConstParamStruct &p, int label) {
  return p.slot[label];
}
bool placed(const cudnnFusedOpsConstParamStruct &p, int label) {
  return get(p, label).set && get(p, label).value != CUDNN_PTR_NULL;
}
bool plainTensor(const Slot &s) {
  return s.set && valid(s.t) && s.t.type == CUDNN_DATA_FLOAT &&
         !s.t.channelsLast && !valid(s.t.quantized);
}
bool channelVector(const Slot &s, int c) {
  return plainTensor(s) && same(s.t, {1, c, 1, 1, CUDNN_DATA_FLOAT});
}
bool applies(const cudnnFusedOpsConstParamStruct &p) {
  auto &a = get(p, CUDNN_PARAM_ACTIVATION_DESC);
  return placed(p, CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER) ||
         placed(p, CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER) ||
         (a.set && a.a.mode == CUDNN_ACTIVATION_RELU);
}
S make(H h, PlanT plan, const cudnnFusedOpsConstParamStruct &p) {
  auto op = plan->ops;
  auto &mode = get(p, CUDNN_PARAM_BN_MODE);
  if (mode.set && mode.value != CUDNN_BATCHNORM_SPATIAL &&
      mode.value != CUDNN_BATCHNORM_SPATIAL_PERSISTENT)
    return recordError(no);
  plan->staging = plan->convBytes = 0;
  if (op == CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING ||
      op == CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE) {
    auto &mv = get(p, CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC);
    if (!plainTensor(mv) || mv.t.n != 1 || mv.t.h != 1 || mv.t.w != 1)
      return recordError(bad);
    int c = mv.t.c;
    bool training = op == CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING;
    if (training && (!channelVector(get(p, CUDNN_PARAM_YSTATS_DESC), c) ||
                     !placed(p, CUDNN_PARAM_YSUM_PLACEHOLDER) ||
                     !placed(p, CUDNN_PARAM_YSQSUM_PLACEHOLDER)))
      return recordError(bad);
    if (!training && (!placed(p, CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER) ||
                      !placed(p, CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER)))
      return recordError(bad);
    if ((placed(p, CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER) ||
         placed(p, CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER)) &&
        !channelVector(get(p, CUDNN_PARAM_BN_EQSCALEBIAS_DESC), c))
      return recordError(bad);
    return ok;
  }
  if (op != CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS &&
      op != CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD)
    return recordError(no);
  bool wgrad = op == CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD;
  auto &x = get(p, CUDNN_PARAM_XDESC);
  auto &w = get(p, wgrad ? CUDNN_PARAM_DWDESC : CUDNN_PARAM_WDESC);
  auto &y = get(p, wgrad ? CUDNN_PARAM_DYDESC : CUDNN_PARAM_YDESC);
  auto &c = get(p, CUDNN_PARAM_CONV_DESC);
  auto &a = get(p, CUDNN_PARAM_ACTIVATION_DESC);
  if (!plainTensor(x) || !plainTensor(y) || !w.set || !c.set ||
      w.f.type != CUDNN_DATA_FLOAT ||
      !placed(p, CUDNN_PARAM_XDATA_PLACEHOLDER) ||
      !placed(p, wgrad ? CUDNN_PARAM_DWDATA_PLACEHOLDER
                       : CUDNN_PARAM_WDATA_PLACEHOLDER) ||
      !placed(p, wgrad ? CUDNN_PARAM_DYDATA_PLACEHOLDER
                       : CUDNN_PARAM_YDATA_PLACEHOLDER))
    return recordError(bad);
  if (a.set && a.a.mode != CUDNN_ACTIVATION_RELU &&
      a.a.mode != CUDNN_ACTIVATION_IDENTITY)
    return recordError(no);
  if ((placed(p, CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER) ||
       placed(p, CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER)) &&
      !channelVector(get(p, CUDNN_PARAM_BN_EQSCALEBIAS_DESC), x.t.c))
    return recordError(bad);
  if (!wgrad && (placed(p, CUDNN_PARAM_YSUM_PLACEHOLDER) ||
                 placed(p, CUDNN_PARAM_YSQSUM_PLACEHOLDER)) &&
      (!placed(p, CUDNN_PARAM_YSUM_PLACEHOLDER) ||
       !placed(p, CUDNN_PARAM_YSQSUM_PLACEHOLDER) ||
       !channelVector(get(p, CUDNN_PARAM_YSTATS_DESC), y.t.c)))
    return recordError(bad);
  auto xt = x.t, yt = y.t;
  auto wf = w.f;
  auto conv = c.c;
  int n, k, r, s;
  auto err = cudnnGetConvolution2dForwardOutputDim(&conv, &xt, &wf, &n, &k, &r,
                                                   &s);
  if (err != ok)
    return err;
  if (!same(yt, {n, k, r, s, CUDNN_DATA_FLOAT}))
    return recordError(bad);
  err = wgrad ? cudnnGetConvolutionBackwardFilterWorkspaceSize(
                    h, &xt, &yt, &conv, &wf, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0,
                    &plan->convBytes)
              : cudnnGetConvolutionForwardWorkspaceSize(
                    h, &xt, &wf, &conv, &yt,
                    CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, &plan->convBytes);
  if (err != ok)
    return err;
  if (applies(p))
    plan->staging = (byteCount(xt) + 255) / 256 * 256;
  return ok;
}
float *at(Variant v, int label) { return static_cast<float *>(v->ptr[label]); }
S execute(H h, PlanT plan, Variant v) {
  auto &p = plan->params;
  auto op = plan->ops;
  auto need = [&](int placeholder, int label) {
    return !placed(p, placeholder) || v->ptr[label];
  };
  if (op == CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING ||
      op == CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE) {
    bool training = op == CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING;
    FusedElement e{};
    e.mode = 2;
    e.c = get(p, CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC).t.c;
    e.training = training;
    e.sum = at(v, CUDNN_PTR_YSUM);
    e.sqsum = at(v, CUDNN_PTR_YSQSUM);
    e.bnScale = at(v, CUDNN_PTR_BN_SCALE);
    e.bnBias = at(v, CUDNN_PTR_BN_BIAS);
    e.eqScale = at(v, CUDNN_PTR_BN_EQSCALE);
    e.eqBias = at(v, CUDNN_PTR_BN_EQBIAS);
    e.savedMean = at(v, CUDNN_PTR_BN_SAVED_MEAN);
    e.savedInv = at(v, CUDNN_PTR_BN_SAVED_INVSTD);
    e.runMean = at(v, CUDNN_PTR_BN_RUNNING_MEAN);
    e.runVar = at(v, CUDNN_PTR_BN_RUNNING_VAR);
    e.count = double(v->count);
    e.eps = v->eps;
    e.factor = v->factor;
    // Only outputs the const pack declared are written.
    auto keep = [&](int placeholder, float *&ptr) {
      if (!placed(p, placeholder))
        ptr = nullptr;
    };
    keep(CUDNN_PARAM_BN_SCALE_PLACEHOLDER, *const_cast<float **>(&e.bnScale));
    keep(CUDNN_PARAM_BN_BIAS_PLACEHOLDER, *const_cast<float **>(&e.bnBias));
    keep(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, e.eqScale);
    keep(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, e.eqBias);
    keep(CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER, e.savedMean);
    keep(CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER, e.savedInv);
    if (training) {
      keep(CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER, e.runMean);
      keep(CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER, e.runVar);
    }
    if (!e.eps || e.eps < CUDNN_BN_MIN_EPSILON ||
        (training && (!e.sum || !e.sqsum || v->count <= 0 ||
                      !(e.factor >= 0 && e.factor <= 1))) ||
        (!training && (!e.runMean || !e.runVar)) ||
        !need(CUDNN_PARAM_BN_SCALE_PLACEHOLDER, CUDNN_PTR_BN_SCALE) ||
        !need(CUDNN_PARAM_BN_BIAS_PLACEHOLDER, CUDNN_PTR_BN_BIAS) ||
        !need(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE) ||
        !need(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS))
      return recordError(bad);
    return recordError(fusedLaunch(h->stream, e));
  }
  bool wgrad = op == CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD;
  auto xt = get(p, CUDNN_PARAM_XDESC).t;
  auto yt = get(p, wgrad ? CUDNN_PARAM_DYDESC : CUDNN_PARAM_YDESC).t;
  auto wf = get(p, wgrad ? CUDNN_PARAM_DWDESC : CUDNN_PARAM_WDESC).f;
  auto conv = get(p, CUDNN_PARAM_CONV_DESC).c;
  auto &act = get(p, CUDNN_PARAM_ACTIVATION_DESC);
  auto x = at(v, CUDNN_PTR_XDATA), w = at(v, wgrad ? CUDNN_PTR_DWDATA
                                                   : CUDNN_PTR_WDATA),
       y = at(v, wgrad ? CUDNN_PTR_DYDATA : CUDNN_PTR_YDATA);
  auto ws = static_cast<char *>(v->ptr[CUDNN_PTR_WORKSPACE]);
  size_t total = plan->staging + plan->convBytes;
  if (!x || !w || !y ||
      !need(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER, CUDNN_PTR_BN_EQSCALE) ||
      !need(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER, CUDNN_PTR_BN_EQBIAS) ||
      (total && (!ws || v->workspaceBytes < total)))
    return recordError(bad);
  const float *src = x;
  if (plan->staging) {
    FusedElement e{};
    e.mode = 0;
    e.n = xt.n;
    e.c = xt.c;
    e.hw = xt.h * xt.w;
    e.x = x;
    e.y = reinterpret_cast<float *>(ws);
    e.scale = placed(p, CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER)
                  ? at(v, CUDNN_PTR_BN_EQSCALE)
                  : nullptr;
    e.bias = placed(p, CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER)
                 ? at(v, CUDNN_PTR_BN_EQBIAS)
                 : nullptr;
    e.relu = act.set && act.a.mode == CUDNN_ACTIVATION_RELU;
    auto err = recordError(fusedLaunch(h->stream, e));
    if (err != ok)
      return err;
    src = e.y;
  }
  float one = 1, zero = 0;
  void *convWs = plan->convBytes ? ws + plan->staging : nullptr;
  if (wgrad)
    return cudnnConvolutionBackwardFilter(
        h, &one, &xt, src, &yt, y, &conv, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0,
        convWs, plan->convBytes, &zero, &wf, w);
  auto err = cudnnConvolutionForward(h, &one, &xt, src, &wf, w, &conv,
                                     CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
                                     convWs, plan->convBytes, &zero, &yt, y);
  if (err != ok || !placed(p, CUDNN_PARAM_YSUM_PLACEHOLDER))
    return err;
  FusedElement e{};
  e.mode = 1;
  e.n = yt.n;
  e.c = yt.c;
  e.hw = yt.h * yt.w;
  e.x = y;
  e.sum = at(v, CUDNN_PTR_YSUM);
  e.sqsum = at(v, CUDNN_PTR_YSQSUM);
  if (!e.sum || !e.sqsum)
    return recordError(bad);
  return recordError(fusedLaunch(h->stream, e));
}
} // namespace fused
extern "C" {
S cudnnCreateFusedOpsConstParamPack(fused::Const *p, cudnnFusedOps_t ops) {
  if (!p || !fused::supported(ops))
    return recordError(bad);
  *p = new (std::nothrow) cudnnFusedOpsConstParamStruct{};
  if (!*p)
    return recordError(CUDNN_STATUS_ALLOC_FAILED);
  (*p)->ops = ops;
  return ok;
}
S cudnnDestroyFusedOpsConstParamPack(fused::Const p) {
  delete p;
  return ok;
}
S cudnnSetFusedOpsConstParamPackAttribute(fused::Const p,
                                          cudnnFusedOpsConstParamLabel_t label,
                                          const void *param) {
  if (!p || label < 0 || label >= fused::constLabels)
    return recordError(bad);
  auto &s = p->slot[label];
  auto kind = fused::kindOf(label);
  if (kind == fused::Value) {
    if (!param)
      return recordError(bad);
    s.value = *static_cast<const int *>(param);
    if (label != CUDNN_PARAM_BN_MODE &&
        (s.value < CUDNN_PTR_NULL || s.value > CUDNN_PTR_16B_ALIGNED))
      return recordError(bad);
    s.set = true;
    return ok;
  }
  // Descriptor labels take the descriptor itself; NULL clears the slot.
  s.set = param != nullptr;
  if (!param)
    return ok;
  if (kind == fused::Tensor)
    s.t = *static_cast<const cudnnTensorStruct *>(param);
  else if (kind == fused::Filter)
    s.f = *static_cast<const cudnnFilterStruct *>(param);
  else if (kind == fused::Conv)
    s.c = *static_cast<const cudnnConvolutionStruct *>(param);
  else
    s.a = *static_cast<const cudnnActivationStruct *>(param);
  return ok;
}
S cudnnGetFusedOpsConstParamPackAttribute(const fused::Const p,
                                          cudnnFusedOpsConstParamLabel_t label,
                                          void *param, int *isNULL) {
  if (!p || !param || !isNULL || label < 0 || label >= fused::constLabels)
    return recordError(bad);
  auto &s = p->slot[label];
  *isNULL = !s.set;
  if (!s.set)
    return ok;
  switch (fused::kindOf(label)) {
  case fused::Value:
    *static_cast<int *>(param) = s.value;
    break;
  case fused::Tensor:
    *static_cast<cudnnTensorStruct *>(param) = s.t;
    break;
  case fused::Filter:
    *static_cast<cudnnFilterStruct *>(param) = s.f;
    break;
  case fused::Conv:
    *static_cast<cudnnConvolutionStruct *>(param) = s.c;
    break;
  case fused::Activation:
    *static_cast<cudnnActivationStruct *>(param) = s.a;
    break;
  }
  return ok;
}
S cudnnCreateFusedOpsVariantParamPack(fused::Variant *p, cudnnFusedOps_t ops) {
  if (!p || !fused::supported(ops))
    return recordError(bad);
  *p = new (std::nothrow) cudnnFusedOpsVariantParamStruct{};
  if (!*p)
    return recordError(CUDNN_STATUS_ALLOC_FAILED);
  (*p)->ops = ops;
  return ok;
}
S cudnnDestroyFusedOpsVariantParamPack(fused::Variant p) {
  delete p;
  return ok;
}
S cudnnSetFusedOpsVariantParamPackAttribute(
    fused::Variant p, cudnnFusedOpsVariantParamLabel_t label, void *ptr) {
  if (!p)
    return recordError(bad);
  if (label >= 0 && label < fused::ptrLabels) {
    p->ptr[label] = ptr;
    return ok;
  }
  if (!ptr)
    return recordError(bad);
  switch (label) {
  case CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES:
    p->workspaceBytes = *static_cast<size_t *>(ptr);
    return ok;
  case CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT:
    p->count = *static_cast<int64_t *>(ptr);
    return ok;
  case CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR:
    p->factor = *static_cast<double *>(ptr);
    return ok;
  case CUDNN_SCALAR_DOUBLE_BN_EPSILON:
    p->eps = *static_cast<double *>(ptr);
    return ok;
  default:
    return recordError(bad);
  }
}
S cudnnGetFusedOpsVariantParamPackAttribute(
    const fused::Variant p, cudnnFusedOpsVariantParamLabel_t label, void *ptr) {
  if (!p || !ptr)
    return recordError(bad);
  if (label >= 0 && label < fused::ptrLabels) {
    *static_cast<void **>(ptr) = p->ptr[label];
    return ok;
  }
  switch (label) {
  case CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES:
    *static_cast<size_t *>(ptr) = p->workspaceBytes;
    return ok;
  case CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT:
    *static_cast<int64_t *>(ptr) = p->count;
    return ok;
  case CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR:
    *static_cast<double *>(ptr) = p->factor;
    return ok;
  case CUDNN_SCALAR_DOUBLE_BN_EPSILON:
    *static_cast<double *>(ptr) = p->eps;
    return ok;
  default:
    return recordError(bad);
  }
}
S cudnnCreateFusedOpsPlan(fused::PlanT *p, cudnnFusedOps_t ops) {
  if (!p || !fused::supported(ops))
    return recordError(bad);
  *p = new (std::nothrow) cudnnFusedOpsPlanStruct{};
  if (!*p)
    return recordError(CUDNN_STATUS_ALLOC_FAILED);
  (*p)->ops = ops;
  return ok;
}
S cudnnDestroyFusedOpsPlan(fused::PlanT p) {
  delete p;
  return ok;
}
S cudnnMakeFusedOpsPlan(H h, fused::PlanT plan, const fused::Const pack,
                        size_t *bytes) {
  if (!h || !plan || !pack || !bytes || pack->ops != plan->ops)
    return recordError(bad);
  plan->ready = false;
  auto err = fused::make(h, plan, *pack);
  if (err != ok)
    return err;
  plan->params = *pack;
  plan->ready = true;
  *bytes = plan->staging + plan->convBytes;
  return ok;
}
S cudnnFusedOpsExecute(H h, const fused::PlanT plan, fused::Variant pack) {
  if (!h || !plan || !pack || !plan->ready || pack->ops != plan->ops)
    return recordError(bad);
  return fused::execute(h, plan, pack);
}
}
