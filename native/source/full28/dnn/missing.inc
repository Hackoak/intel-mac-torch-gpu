// Hand-written entry points that complete the pinned cuDNN 9.10.2 C interface.
// Each function either performs the documented operation for the subset listed
// in P2.6.md (26-B) or returns CUDNN_STATUS_NOT_SUPPORTED for inputs outside it.
extern "C" {
// Highest SM architecture this build carries device code for (sm_86).
size_t cudnnGetMaxDeviceVersion(void) { return 860; }

S cudnnSetCallback(unsigned mask, void *udata, cudnnCallback_t fptr) {
  std::lock_guard<std::mutex> lock(callbackLock);
  callback = {mask, udata, fptr};
  return ok;
}
S cudnnGetCallback(unsigned *mask, void **udata, cudnnCallback_t *fptr) {
  if (!mask || !udata || !fptr)
    return recordError(bad);
  std::lock_guard<std::mutex> lock(callbackLock);
  *mask = callback.mask;
  *udata = callback.udata;
  *fptr = callback.fptr;
  return ok;
}

// TinyDNN kernels raise no deferred device-side status, so the only runtime
// condition to report is whether queued work on the handle has finished.
S cudnnQueryRuntimeError(H h, S *rstatus, cudnnErrQueryMode_t mode,
                         cudnnRuntimeTag_t *tag) {
  if (!h || !rstatus || tag)
    return recordError(bad);
  switch (mode) {
  case CUDNN_ERRQUERY_RAWCODE:
    *rstatus = ok;
    return ok;
  case CUDNN_ERRQUERY_NONBLOCKING: {
    auto q = cudaStreamQuery(h->stream);
    if (q == cudaErrorNotReady) {
      *rstatus = CUDNN_STATUS_RUNTIME_IN_PROGRESS;
      return ok;
    }
    *rstatus = q == cudaSuccess ? ok : CUDNN_STATUS_EXECUTION_FAILED;
    return ok;
  }
  case CUDNN_ERRQUERY_BLOCKING:
    *rstatus = cudaStreamSynchronize(h->stream) == cudaSuccess
                   ? ok
                   : CUDNN_STATUS_EXECUTION_FAILED;
    return ok;
  default:
    return recordError(bad);
  }
}

// LSTM cell clipping. Applies to CUDNN_LSTM descriptors only.
S cudnnRNNSetClip_v8(cudnnRNNDescriptor_t r, cudnnRNNClipMode_t mode,
                     cudnnNanPropagation_t nan, double lclip, double rclip) {
  if (!r || !r->input ||
      (mode != CUDNN_RNN_CLIP_NONE && mode != CUDNN_RNN_CLIP_MINMAX) ||
      (nan != CUDNN_NOT_PROPAGATE_NAN && nan != CUDNN_PROPAGATE_NAN))
    return recordError(bad);
  if (mode == CUDNN_RNN_CLIP_MINMAX &&
      (r->mode != CUDNN_LSTM || !(lclip <= rclip) || !std::isfinite(lclip) ||
       !std::isfinite(rclip)))
    return recordError(bad);
  r->clip = mode;
  r->clipNan = nan;
  r->lclip = float(lclip);
  r->rclip = float(rclip);
  return ok;
}
S cudnnRNNGetClip_v8(cudnnRNNDescriptor_t r, cudnnRNNClipMode_t *mode,
                     cudnnNanPropagation_t *nan, double *lclip,
                     double *rclip) {
  if (!r || !r->input || !mode || !nan || !lclip || !rclip)
    return recordError(bad);
  *mode = cudnnRNNClipMode_t(r->clip);
  *nan = cudnnNanPropagation_t(r->clipNan);
  *lclip = r->lclip;
  *rclip = r->rclip;
  return ok;
}
S cudnnRNNSetClip_v9(cudnnRNNDescriptor_t r, cudnnRNNClipMode_t mode,
                     double lclip, double rclip) {
  return cudnnRNNSetClip_v8(r, mode, CUDNN_NOT_PROPAGATE_NAN, lclip, rclip);
}
S cudnnRNNGetClip_v9(cudnnRNNDescriptor_t r, cudnnRNNClipMode_t *mode,
                     double *lclip, double *rclip) {
  cudnnNanPropagation_t nan;
  return cudnnRNNGetClip_v8(r, mode, &nan, lclip, rclip);
}

// The persistent-dynamic algorithm binds a descriptor to one exact batch.
// All algorithms share the reference kernel, so results are identical.
S cudnnBuildRNNDynamic(H h, cudnnRNNDescriptor_t r, int miniBatch) {
  if (!h || !r || !r->input || miniBatch <= 0 ||
      r->algo != CUDNN_RNN_ALGO_PERSIST_DYNAMIC)
    return recordError(bad);
  r->built = miniBatch;
  return ok;
}

// TinyDNN convolution kernels read filters in their logical layout, so
// both reorder types produce an identical copy of the filter and bias.
S cudnnReorderFilterAndBias(H h, const cudnnFilterDescriptor_t w,
                            cudnnReorderType_t type, const void *filter,
                            void *outFilter, int reorderBias, const void *bias,
                            void *outBias) {
  if (!h || !w || !valid(*w) || !filter || !outFilter ||
      (type != CUDNN_DEFAULT_REORDER && type != CUDNN_NO_REORDER) ||
      (reorderBias && (!bias || !outBias)))
    return recordError(bad);
  size_t elem = w->type == CUDNN_DATA_FLOAT ? 4 : 2;
  if (filter != outFilter &&
      cudaMemcpyAsync(outFilter, filter, byteCount(*w), cudaMemcpyDeviceToDevice,
                      h->stream) != cudaSuccess)
    return recordError(CUDNN_STATUS_EXECUTION_FAILED);
  if (reorderBias && bias != outBias &&
      cudaMemcpyAsync(outBias, bias, size_t(w->n) * elem,
                      cudaMemcpyDeviceToDevice, h->stream) != cudaSuccess)
    return recordError(CUDNN_STATUS_EXECUTION_FAILED);
  return ok;
}

// Folding rewrites a strided data-gradient convolution as a unit-stride one.
// A unit-stride convolution is already folded: every folded descriptor
// equals its input and every transform is the identity. Strided folding
// needs channel-folding transforms TinyDNN does not implement.
S cudnnGetFoldedConvBackwardDataDescriptors(
    const H h, const cudnnFilterDescriptor_t w, const X dy, const C c,
    const X dx, const cudnnTensorFormat_t format, cudnnFilterDescriptor_t fw,
    X pdy, C fc, X fdx, cudnnTensorTransformDescriptor_t wt,
    cudnnTensorTransformDescriptor_t dyt, cudnnTensorTransformDescriptor_t dxt,
    cudnnTensorTransformDescriptor_t dxu) {
  if (!h || !w || !dy || !c || !dx || !fw || !pdy || !fc || !fdx || !wt ||
      !dyt || !dxt || !dxu || !valid(*w) || !valid(*dy) || !valid(*dx))
    return recordError(bad);
  if (format != CUDNN_TENSOR_NCHW)
    return recordError(no);
  int n, k, r, s;
  auto err = cudnnGetConvolution2dForwardOutputDim(c, dx, w, &n, &k, &r, &s);
  if (err != ok)
    return err;
  if (!same(*dy, {n, k, r, s, dx->type}))
    return recordError(bad);
  if (c->sh != 1 || c->sw != 1)
    return recordError(no);
  *fw = *w;
  *pdy = *dy;
  *fc = *c;
  *fdx = *dx;
  int zero[4]{}, one[4] = {1, 1, 1, 1};
  for (auto t : {wt, dyt, dxt})
    if ((err = cudnnSetTensorTransformDescriptor(t, 4, CUDNN_TENSOR_NCHW, zero,
                                                 zero, (const uint32_t *)one,
                                                 CUDNN_TRANSFORM_FOLD)) != ok)
      return err;
  return cudnnSetTensorTransformDescriptor(dxu, 4, CUDNN_TENSOR_NCHW, zero,
                                           zero, (const uint32_t *)one,
                                           CUDNN_TRANSFORM_UNFOLD);
}

// Deprecated: return a created backend descriptor to its initial state.
S cudnnBackendInitialize(graph::Desc d) try {
  auto node = static_cast<graph::Node *>(d);
  if (!node)
    return recordError(bad);
  *node = graph::Node{node->kind};
  return ok;
} catch (const std::bad_alloc &) {
  return recordError(CUDNN_STATUS_ALLOC_FAILED);
}

// Native CUDA graph population (P2.7 27-C): the plan runs on a private stream
// captured into the caller's graph with cudaStreamBeginCaptureToGraph. Update
// removes the graph's nodes and populates it again with the new variant pack;
// the caller then refreshes its executable graph (cudaGraphExecUpdate or a new
// instantiation), as with cuDNN. A plan whose kernels cannot be captured (one
// that synchronizes) reports NOT_SUPPORTED. The graph-construction calls are
// looked up at run time: they live in the wheel's runtime, not the toolkit's.
static S graphCall(H h, graph::Desc planDesc, graph::Desc variant,
                   cudaGraph_t g, bool update) {
  auto plan = static_cast<graph::Node *>(planDesc),
       pack = static_cast<graph::Node *>(variant);
  if (!h || !plan || !pack || !g || !plan->ready || !pack->ready ||
      plan->kind != CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR ||
      pack->kind != CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)
    return recordError(bad);
  using ToGraph = cudaError_t (*)(cudaStream_t, cudaGraph_t, const cudaGraphNode_t *, const void *, size_t,
                                  cudaStreamCaptureMode);
  using GetNodes = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t *, size_t *);
  using DestroyNode = cudaError_t (*)(cudaGraphNode_t);
  auto toGraph = reinterpret_cast<ToGraph>(dlsym(RTLD_DEFAULT, "cudaStreamBeginCaptureToGraph"));
  auto getNodes = reinterpret_cast<GetNodes>(dlsym(RTLD_DEFAULT, "cudaGraphGetNodes"));
  auto destroyNode = reinterpret_cast<DestroyNode>(dlsym(RTLD_DEFAULT, "cudaGraphDestroyNode"));
  if (!toGraph || !getNodes || !destroyNode)
    return recordError(no);
  if (update) {
    size_t n = 0;
    if (getNodes(g, nullptr, &n) != cudaSuccess)
      return recordError(bad);
    std::vector<cudaGraphNode_t> nodes(n);
    if (n && getNodes(g, nodes.data(), &n) != cudaSuccess)
      return recordError(bad);
    for (size_t i = 0; i < n; i++)
      if (destroyNode(nodes[i]) != cudaSuccess)
        return recordError(bad);
  }
  cudaStream_t s = nullptr;
  if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
    return recordError(CUDNN_STATUS_INTERNAL_ERROR);
  S r = ok;
  if (toGraph(s, g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
    r = recordError(no);
  } else {
    cudaStream_t old = h->stream;
    r = cudnnSetStream(h, s); // also moves the cuBLAS handle onto the captured stream
    if (r == ok)
      r = cudnnBackendExecute(h, planDesc, variant);
    cudnnSetStream(h, old);
    cudaGraph_t out = nullptr;
    if (cudaStreamEndCapture(s, &out) != cudaSuccess && r == ok)
      r = recordError(no); // the plan synchronized or did work a graph cannot hold
  }
  cudaStreamDestroy(s);
  return r;
}
S cudnnBackendPopulateCudaGraph(H h, graph::Desc plan, graph::Desc variant,
                                cudaGraph_t g) {
  return graphCall(h, plan, variant, g, false);
}
S cudnnBackendUpdateCudaGraph(H h, graph::Desc plan, graph::Desc variant,
                              cudaGraph_t g) {
  return graphCall(h, plan, variant, g, true);
}
}
#include "attention_mha.inc"
#include "fused_ops.inc"
