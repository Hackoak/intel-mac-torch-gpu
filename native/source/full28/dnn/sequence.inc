// Host entry points for sequence losses and dropout.
#include <vector>
namespace {
using Loss = cudnnCTCLossDescriptor_t;
using Algorithm = cudnnCTCLossAlgo_t;
using Drop = cudnnDropoutDescriptor_t;
constexpr size_t stateBytes = 2 * sizeof(unsigned long long);
S dropout(H h, Drop d, X x, const void *src, X y, void *dst, void *mask,
          size_t bytes, bool back) {
  if (!h || !d || d->prob < 0 || !x || !y || !valid(*x) || !same(*x, *y) ||
      !src || !dst || !mask)
    return recordError(bad);
  if (x->type != CUDNN_DATA_FLOAT)
    return recordError(no);
  int n = x->n * x->c * x->h * x->w;
  if (bytes < size_t(n))
    return recordError(bad);
  return recordError(dropoutKernel(h, *d, n, src, dst, mask, back));
}
S ctcSize(H h, Algorithm algo, Loss d, X x, X g, size_t *bytes) {
  if (!h || !x || !valid(*x) || !d || !d->limit || !bytes ||
      (g && !same(*g, *x)))
    return recordError(bad);
  if (x->type != CUDNN_DATA_FLOAT || x->w != 1 || x->h < 2 ||
      (algo != CUDNN_CTC_LOSS_ALGO_DETERMINISTIC &&
       algo != CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC))
    return recordError(no);
  size_t S = 2 * d->limit + 1;
  if (x->n > INT_MAX / S || x->c > INT_MAX / d->limit)
    return recordError(no);
  *bytes = sizeof(float) * size_t(x->c) *
           (size_t(x->n) * (x->h + S) + 2 * S + d->limit + 2);
  return ok;
}
S runCTC(H h, Algorithm algo, Loss d, X x, const void *data, const int *labels,
         const int *lengths, const int *inputs, void *costs, X g, void *grad,
         size_t bytes, void *workspace, bool device) {
  size_t required;
  auto err = ctcSize(h, algo, d, x, g, &required);
  if (err != ok)
    return err;
  if (!data || !lengths || !inputs || !costs || !workspace ||
      bytes < required || (grad && !g))
    return recordError(bad);
  int n = x->c;
  auto *meta = static_cast<int *>(workspace);
  auto fail = CUDNN_STATUS_EXECUTION_FAILED;
  std::vector<int> host;
  if (device) {
    try {
      host.resize(size_t(n) * 2);
    } catch (...) {
      return recordError(CUDNN_STATUS_ALLOC_FAILED);
    }
    if (cudaStreamSynchronize(h->stream) != cudaSuccess ||
        cudaMemcpy(host.data(), lengths, n * sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(host.data() + n, inputs, n * sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      return recordError(fail);
    lengths = host.data();
    inputs = lengths + n;
  }
  int total = 0;
  for (int i = 0; i < n; i++) {
    if (lengths[i] < 0 || lengths[i] > d->limit || inputs[i] < 0 ||
        inputs[i] > x->n)
      return recordError(bad);
    total += lengths[i];
  }
  if (total && !labels)
    return recordError(bad);
  std::vector<int> targets;
  if (device && total) {
    try {
      targets.resize(total);
    } catch (...) {
      return recordError(CUDNN_STATUS_ALLOC_FAILED);
    }
    if (cudaMemcpy(targets.data(), labels, total * sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      return recordError(fail);
    labels = targets.data();
  }
  for (int i = 0; i < total; i++)
    if (labels[i] < 0 || labels[i] >= x->h)
      return recordError(bad);
  if (cudaStreamSynchronize(h->stream) != cudaSuccess ||
      cudaMemcpy(meta, lengths, n * sizeof(int), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(meta + n, inputs, n * sizeof(int), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      (total && cudaMemcpy(meta + size_t(2) * n, labels, total * sizeof(int),
                           cudaMemcpyHostToDevice) != cudaSuccess))
    return recordError(fail);
  return recordError(lossKernel(
      h, {x->n, n, x->h, d->limit, d->skip, meta + size_t(2) * n, meta,
          meta + n, (const float *)data, (float *)costs, (float *)grad,
          (float *)(meta + size_t(n) * (2 + d->limit))}));
}
} // namespace
extern "C" {
DESCRIPTOR(Dropout, Drop)
DESCRIPTOR(CTCLoss, Loss)
S cudnnDropoutGetStatesSize(H h, size_t *bytes) {
  if (!h || !bytes)
    return recordError(bad);
  *bytes = stateBytes;
  return ok;
}
S cudnnRestoreDropoutDescriptor(Drop d, H h, float p, void *state, size_t bytes,
                                unsigned long long seed) {
  if (!h || !d || !(p >= 0 && p < 1) ||
      (p > 0 && (!state || bytes < stateBytes || uintptr_t(state) % 8)))
    return recordError(bad);
  *d = {p, (unsigned long long *)state,seed};
  return ok;
}
S cudnnSetDropoutDescriptor(Drop d, H h, float p, void *state, size_t bytes,
                            unsigned long long seed) {
  auto err = cudnnRestoreDropoutDescriptor(d, h, p, state, bytes, seed);
  if (err != ok || p == 0)
    return err;
  return recordError(seedKernel(h, d->state, seed));
}
S cudnnDropoutGetReserveSpaceSize(X x, size_t *bytes) {
  if (!x || !valid(*x) || !bytes)
    return recordError(bad);
  if (x->type != CUDNN_DATA_FLOAT)
    return recordError(no);
  *bytes = x->n * x->c * x->h * x->w;
  return ok;
}
S cudnnDropoutForward(H h, Drop d, X x, const void *src, X y, void *dst,
                      void *m, size_t bytes) {
  return dropout(h, d, x, src, y, dst, m, bytes, false);
}
S cudnnDropoutBackward(H h, Drop d, X x, const void *src, X y, void *dst,
                       void *m, size_t bytes) {
  return dropout(h, d, x, src, y, dst, m, bytes, true);
}
S cudnnSetCTCLossDescriptor_v9(Loss d, cudnnDataType_t t,
                               cudnnLossNormalizationMode_t norm,
                               cudnnCTCGradMode_t grad, int limit) {
  if (!d || limit < 1 || limit > 65535 ||
      (grad != CUDNN_CTC_ZERO_OOB_GRADIENTS &&
       grad != CUDNN_CTC_SKIP_OOB_GRADIENTS))
    return recordError(bad);
  if (t != CUDNN_DATA_FLOAT || norm != CUDNN_LOSS_NORMALIZATION_SOFTMAX)
    return recordError(no);
  *d = {limit, grad == CUDNN_CTC_SKIP_OOB_GRADIENTS};
  return ok;
}
S cudnnSetCTCLossDescriptor_v8(Loss d, cudnnDataType_t t,
                               cudnnLossNormalizationMode_t norm,
                               cudnnNanPropagation_t nan, int limit) {
  if (nan != CUDNN_PROPAGATE_NAN && nan != CUDNN_NOT_PROPAGATE_NAN)
    return recordError(bad);
  return cudnnSetCTCLossDescriptor_v9(d, t, norm,
                                      nan == CUDNN_PROPAGATE_NAN
                                          ? CUDNN_CTC_SKIP_OOB_GRADIENTS
                                          : CUDNN_CTC_ZERO_OOB_GRADIENTS,
                                      limit);
}
S cudnnSetCTCLossDescriptorEx(Loss d, cudnnDataType_t t,
                              cudnnLossNormalizationMode_t norm,
                              cudnnNanPropagation_t nan) {
  return cudnnSetCTCLossDescriptor_v8(d, t, norm, nan, 255);
}
S cudnnSetCTCLossDescriptor(Loss d, cudnnDataType_t t) {
  return cudnnSetCTCLossDescriptorEx(d, t, CUDNN_LOSS_NORMALIZATION_SOFTMAX,
                                     CUDNN_NOT_PROPAGATE_NAN);
}
S cudnnGetCTCLossWorkspaceSize_v8(H h, Algorithm a, Loss d, X x, X g,
                                  size_t *bytes) {
  return ctcSize(h, a, d, x, g, bytes);
}
S cudnnGetCTCLossWorkspaceSize(H h, X x, X g, const int *, const int *,
                               const int *, Algorithm a, Loss d,
                               size_t *bytes) {
  return ctcSize(h, a, d, x, g, bytes);
}
S cudnnCTCLoss(H h, X x, const void *src, const int *l, const int *len,
               const int *in, void *costs, X g, void *grad, Algorithm a, Loss d,
               void *ws, size_t bytes) {
  return runCTC(h, a, d, x, src, l, len, in, costs, g, grad, bytes, ws, false);
}
S cudnnCTCLoss_v8(H h, Algorithm a, Loss d, X x, const void *src, const int *l,
                  const int *len, const int *in, void *costs, X g, void *grad,
                  size_t bytes, void *ws) {
  return runCTC(h, a, d, x, src, l, len, in, costs, g, grad, bytes, ws, true);
}
}
