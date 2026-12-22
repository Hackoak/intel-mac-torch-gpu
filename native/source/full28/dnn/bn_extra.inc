S cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(H h, M m, O o, X x,
                                                           X z, X y, X param,
                                                           A act,
                                                           size_t *bytes) {
  return bnSize(h, m, o, x, z, y, param, act, bytes);
}
S cudnnGetBatchNormalizationBackwardExWorkspaceSize(H h, M m, O o, X x, X y,
                                                    X dy, X dz, X dx, X param,
                                                    A act, size_t *bytes) {
  if (!x || !dx || !same(*x, *dx) ||
      (o != CUDNN_BATCHNORM_OPS_BN && (!y || !same(*y, *x))))
    return recordError(bad);
  return bnSize(h, m, o, x, dz, dy, param, act, bytes);
}
S cudnnGetBatchNormalizationTrainingExReserveSpaceSize(H h, M m, O o, A act,
                                                       X x, size_t *bytes) {
  if (m != CUDNN_BATCHNORM_SPATIAL && m != CUDNN_BATCHNORM_PER_ACTIVATION)
    return recordError(no);
  if (!h || !x || !valid(*x) || !bytes)
    return recordError(bad);
  auto err = fusion(o, x, x, act);
  if (err == ok)
    *bytes = reserveBytes(o, x);
  return err;
}
S cudnnBatchNormalizationForwardTrainingEx(
    H h, M m, O o, const void *a, const void *b, X x, const void *src, X z,
    const void *residual, X y, void *dst, X p, const void *scale,
    const void *bias, double factor, void *rm, void *rv, double eps, void *sm,
    void *si, A act, void *, size_t, void *reserve, size_t bytes) {
  if (o == CUDNN_BATCHNORM_OPS_BN)
    return cudnnBatchNormalizationForwardTraining(h, m, a, b, x, src, y, dst, p,
                                                  scale, bias, factor, rm, rv,
                                                  eps, sm, si);
  auto err = fusion(o, x, z, act);
  if (err != ok)
    return err;
  bool add = o == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION;
  if (!reserve || bytes < reserveBytes(o, x) || (add && !residual))
    return recordError(bad);
  return tinyBNForwardTraining(h, m, a, b, x, src, y, dst, p, scale, bias,
                               factor, rm, rv, eps, sm, si,
                               add ? residual : nullptr, act, reserve);
}
S cudnnBatchNormalizationBackwardEx(
    H h, M m, O o, const void *a, const void *b, const void *pa, const void *pb,
    X x, const void *src, X y, const void *out, X dy, const void *grad, X dz,
    void *residual_grad, X dx, void *dst, X p, const void *scale,
    const void *bias, void *ds, void *db, double eps, const void *sm,
    const void *si, A act, void *, size_t, void *reserve, size_t bytes) {
  if (o == CUDNN_BATCHNORM_OPS_BN)
    return cudnnBatchNormalizationBackward(h, m, a, b, pa, pb, x, src, dy, grad,
                                           dx, dst, p, scale, ds, db, eps, sm,
                                           si);
  auto err = fusion(o, x, dz, act);
  if (err != ok)
    return err;
  bool add = o == CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION;
  if (!reserve || bytes < reserveBytes(o, x) || !y || !same(*x, *y) || !out ||
      !bias || (add && (!residual_grad || residual_grad == dst)))
    return recordError(bad);
  return tinyBNBackward(h, m, a, b, pa, pb, x, src, dy, grad, dx, dst, p, scale,
                        ds, db, eps, sm, si, add ? residual_grad : nullptr,
                        reserve);
}
