// cudnnMultiHeadAttn* and sequence data descriptors.
// Supported subset (26-B, 26-I): FP32 data with FP32 compute, or FP16 data
// with FP16 or FP32 compute precision (both accumulate in FP32). All four
// projections enabled with qProjSize == kProjSize, no attention or output
// dropout. Weights use the data type; reserve and workspace stay FP32.
// Weights are packed as Wq[H][pq][qSize], Wk[H][pk][kSize], Wv[H][pv][vSize],
// Wo[H][po][pv], then (with CUDNN_ATTN_ENABLE_PROJ_BIASES) bq, bk, bv, bo.
struct cudnnSeqDataStruct {
  cudnnDataType_t type{};
  int dims[CUDNN_SEQDATA_DIM_COUNT]{};
  cudnnSeqDataAxis_t axes[CUDNN_SEQDATA_DIM_COUNT]{};
  std::vector<int> lengths;
  double pad = 0;
  bool ready = false;
};
struct cudnnAttnStruct {
  unsigned mode = 0;
  int heads = 0;
  double scaler = 1;
  cudnnDataType_t type{}, prec{};
  cudnnMathType_t math{};
  cudnnDropoutDescriptor_t attnDrop{}, postDrop{};
  int qSize = 0, kSize = 0, vSize = 0, pq = 0, pk = 0, pv = 0, po = 0;
  int Tq = 0, Tk = 0, batch = 0, beam = 0;
  bool ready = false;
};
namespace {
using Seq = cudnnSeqDataDescriptor_t;
using Attn = cudnnAttnDescriptor_t;
SeqLayout layout(Seq d) {
  SeqLayout l;
  long long stride[4]{}, step = 1;
  for (int i = 3; i >= 0; i--) {
    stride[d->axes[i]] = step;
    step *= d->dims[d->axes[i]];
  }
  l.T = d->dims[CUDNN_SEQDATA_TIME_DIM];
  l.N = d->dims[CUDNN_SEQDATA_BATCH_DIM];
  l.B = d->dims[CUDNN_SEQDATA_BEAM_DIM];
  l.V = d->dims[CUDNN_SEQDATA_VECT_DIM];
  l.st = stride[CUDNN_SEQDATA_TIME_DIM];
  l.sn = stride[CUDNN_SEQDATA_BATCH_DIM];
  l.sb = stride[CUDNN_SEQDATA_BEAM_DIM];
  return l;
}
long long weightCount(const cudnnAttnStruct &a) {
  long long H = a.heads;
  long long n = H * (a.pq * a.qSize + a.pk * a.kSize + a.pv * a.vSize) +
                H * a.po * a.pv;
  if (a.mode & CUDNN_ATTN_ENABLE_PROJ_BIASES)
    n += H * (a.pq + a.pk + a.pv) + a.po;
  return n;
}
// Bytes of buffers for the given batch geometry; reserve adds gradients.
size_t mhaBytes(const cudnnAttnStruct &a, int N, int Bq, int Bk, int Tq,
                int Tk, bool reserve) {
  long long H = a.heads, NB = 1LL * N * Bq, NBk = 1LL * N * Bk;
  long long f = NB * H * Tq * a.pq + NBk * H * Tk * (a.pk + a.pv) +
                NB * H * Tq * (Tk + a.pv);
  if (reserve)
    f *= 2;
  long long i = NB + NBk + 2LL * Tq;
  return size_t(f + i) * 4;
}
void carve(Mha &p, void *base, bool reserve) {
  long long H = p.heads, NB = 1LL * p.N * p.Bq, NBk = 1LL * p.N * p.Bk;
  auto f = static_cast<float *>(base);
  auto take = [&](long long n) {
    auto r = f;
    f += n;
    return r;
  };
  p.qp = take(NB * H * p.Tq * p.pq);
  p.kp = take(NBk * H * p.Tk * p.pk);
  p.vp = take(NBk * H * p.Tk * p.pv);
  p.attn = take(NB * H * p.Tq * p.Tk);
  p.head = take(NB * H * p.Tq * p.pv);
  if (reserve) {
    p.dqp = take(NB * H * p.Tq * p.pq);
    p.dkp = take(NBk * H * p.Tk * p.pk);
    p.dvp = take(NBk * H * p.Tk * p.pv);
    p.dattn = take(NB * H * p.Tq * p.Tk);
    p.dhead = take(NB * H * p.Tq * p.pv);
  }
  auto ints = reinterpret_cast<int *>(f);
  p.slenQ = ints;
  p.slenK = ints + NB;
  p.lo = p.slenK + NBk;
  p.hi = p.lo + p.Tq;
}
size_t elemBytes(const cudnnAttnStruct &a) {
  return a.type == CUDNN_DATA_HALF ? 2 : 4;
}
size_t weightBytesOf(const cudnnAttnStruct &a) {
  return size_t(weightCount(a)) * elemBytes(a);
}
// IEEE binary16 conversions for the host-side padding value.
double halfToDouble(uint16_t h) {
  int e = (h >> 10) & 31, m = h & 1023;
  double v = e == 0    ? std::ldexp(m, -24)
             : e == 31 ? (m ? NAN : INFINITY)
                       : std::ldexp(m + 1024, e - 25);
  return h & 0x8000 ? -v : v;
}
uint16_t doubleToHalf(double v) {
  uint16_t sign = std::signbit(v) ? 0x8000 : 0;
  v = std::fabs(v);
  if (std::isnan(v))
    return 0x7e00;
  if (v >= 65520)
    return sign | 0x7c00;
  if (v < std::ldexp(1, -14)) // subnormal, step 2^-24
    return sign | uint16_t(std::nearbyint(std::ldexp(v, 24)));
  int e;
  double f = std::frexp(v, &e); // v = f * 2^e, f in [0.5, 1)
  long m = std::lrint(std::ldexp(f, 11)); // 11 significant bits
  if (m == 2048) {
    m = 1024;
    e++;
  }
  if (e + 14 >= 31)
    return sign | 0x7c00;
  return sign | uint16_t((e + 14) << 10) | uint16_t(m - 1024);
}
// Validate descriptors against the attention descriptor and fill geometry.
S geometry(Attn a, Seq q, Seq k, Seq v, Seq o, Mha &p) {
  if (!a || !a->ready || !q || !k || !v || !o || !q->ready || !k->ready ||
      !v->ready || !o->ready)
    return recordError(bad);
  if (q->type != a->type || k->type != a->type || v->type != a->type ||
      o->type != a->type)
    return recordError(bad);
  auto lq = layout(q), lk = layout(k), lv = layout(v), lo = layout(o);
  bool oneToOne = a->mode & CUDNN_ATTN_QUERYMAP_ONE_TO_ONE;
  if (lq.V != a->qSize || lk.V != a->kSize || lv.V != a->vSize ||
      lo.V != a->po || lq.T > a->Tq || lk.T > a->Tk || lq.N > a->batch ||
      lq.B > a->beam || lk.N != lq.N || lk.B != (oneToOne ? lq.B : 1) ||
      lv.T != lk.T || lv.N != lk.N || lv.B != lk.B || lo.T != lq.T ||
      lo.N != lq.N || lo.B != lq.B)
    return recordError(bad);
  p = {};
  p.heads = a->heads;
  p.qSize = a->qSize;
  p.kSize = a->kSize;
  p.vSize = a->vSize;
  p.pq = a->pq;
  p.pk = a->pk;
  p.pv = a->pv;
  p.po = a->po;
  p.Tq = lq.T;
  p.Tk = lk.T;
  p.N = lq.N;
  p.Bq = lq.B;
  p.Bk = lk.B;
  p.scaler = float(a->scaler);
  p.bias = a->mode & CUDNN_ATTN_ENABLE_PROJ_BIASES;
  p.half = a->type == CUDNN_DATA_HALF;
  p.q = lq;
  p.k = lk;
  p.v = lv;
  p.o = lo;
  return ok;
}
S launched(H h, const Mha &p, MhaPhase phase) {
  return recordError(mhaLaunch(h->stream, p, phase));
}
} // namespace
extern "C" {
DESCRIPTOR(SeqData, Seq)
DESCRIPTOR(Attn, Attn)
S cudnnSetSeqDataDescriptor(Seq d, cudnnDataType_t type, int nbDims,
                            const int dimA[], const cudnnSeqDataAxis_t axes[],
                            size_t lengthCount, const int lengths[],
                            void *paddingFill) {
  if (!d || nbDims != CUDNN_SEQDATA_DIM_COUNT || !dimA || !axes ||
      (type != CUDNN_DATA_FLOAT && type != CUDNN_DATA_HALF &&
       type != CUDNN_DATA_DOUBLE))
    return recordError(bad);
  bool seen[4]{};
  long long total = 1;
  for (int i = 0; i < 4; i++) {
    if (dimA[i] <= 0 || axes[i] < 0 || axes[i] > 3 || seen[axes[i]])
      return recordError(bad);
    seen[axes[i]] = true;
    total *= dimA[i];
  }
  if (axes[3] != CUDNN_SEQDATA_VECT_DIM || total > INT_MAX)
    return recordError(bad);
  size_t rows = size_t(dimA[CUDNN_SEQDATA_BATCH_DIM]) *
                dimA[CUDNN_SEQDATA_BEAM_DIM];
  if (lengthCount != rows || !lengths)
    return recordError(bad);
  for (size_t i = 0; i < rows; i++)
    if (lengths[i] < 0 || lengths[i] > dimA[CUDNN_SEQDATA_TIME_DIM])
      return recordError(bad);
  d->type = type;
  std::copy_n(dimA, 4, d->dims);
  std::copy_n(axes, 4, d->axes);
  d->lengths.assign(lengths, lengths + rows);
  d->pad = !paddingFill                ? 0
           : type == CUDNN_DATA_DOUBLE ? *static_cast<double *>(paddingFill)
           : type == CUDNN_DATA_FLOAT  ? *static_cast<float *>(paddingFill)
                                       : halfToDouble(*static_cast<uint16_t *>(paddingFill));
  d->ready = true;
  return ok;
}
S cudnnGetSeqDataDescriptor(const Seq d, cudnnDataType_t *type, int *nbDims,
                            int requested, int dimA[],
                            cudnnSeqDataAxis_t axes[], size_t *lengthCount,
                            size_t lengthRequested, int lengths[],
                            void *paddingFill) {
  if (!d || !d->ready || !type || !nbDims || !lengthCount || requested < 0 ||
      (requested && (!dimA || !axes)) || (lengthRequested && !lengths))
    return recordError(bad);
  *type = d->type;
  *nbDims = CUDNN_SEQDATA_DIM_COUNT;
  std::copy_n(d->dims, std::min(requested, 4), dimA);
  std::copy_n(d->axes, std::min(requested, 4), axes);
  *lengthCount = d->lengths.size();
  std::copy_n(d->lengths.data(), std::min(lengthRequested, d->lengths.size()),
              lengths);
  if (paddingFill) {
    if (d->type == CUDNN_DATA_DOUBLE)
      *static_cast<double *>(paddingFill) = d->pad;
    else if (d->type == CUDNN_DATA_FLOAT)
      *static_cast<float *>(paddingFill) = float(d->pad);
    else
      *static_cast<uint16_t *>(paddingFill) = doubleToHalf(d->pad);
  }
  return ok;
}
S cudnnSetAttnDescriptor(Attn a, unsigned mode, int heads, double scaler,
                         cudnnDataType_t type, cudnnDataType_t prec,
                         cudnnMathType_t math, cudnnDropoutDescriptor_t ad,
                         cudnnDropoutDescriptor_t pd, int qSize, int kSize,
                         int vSize, int pq, int pk, int pv, int po, int Tq,
                         int Tk, int batch, int beam) {
  if (!a || heads <= 0 || mode > 3 || !std::isfinite(scaler) || qSize <= 0 ||
      kSize <= 0 || vSize <= 0 || pq < 0 || pk < 0 || pv < 0 || po < 0 ||
      pq != pk || Tq <= 0 || Tk <= 0 || batch <= 0 || beam <= 0)
    return recordError(bad);
  // cuDNN pairs FP16 data with FP16 or FP32 compute, and FP32 with FP32.
  bool types = (type == CUDNN_DATA_FLOAT && prec == CUDNN_DATA_FLOAT) ||
               (type == CUDNN_DATA_HALF &&
                (prec == CUDNN_DATA_HALF || prec == CUDNN_DATA_FLOAT));
  if (!types || !pq || !pv || !po || (ad && ad->prob > 0) ||
      (pd && pd->prob > 0))
    return recordError(no);
  *a = {mode, heads, scaler, type, prec, math, ad, pd, qSize, kSize,
        vSize, pq, pk, pv, po, Tq, Tk, batch, beam, true};
  if (weightCount(*a) > INT_MAX)
    return recordError(no);
  return ok;
}
S cudnnGetAttnDescriptor(Attn a, unsigned *mode, int *heads, double *scaler,
                         cudnnDataType_t *type, cudnnDataType_t *prec,
                         cudnnMathType_t *math, cudnnDropoutDescriptor_t *ad,
                         cudnnDropoutDescriptor_t *pd, int *qSize, int *kSize,
                         int *vSize, int *pq, int *pk, int *pv, int *po,
                         int *Tq, int *Tk, int *batch, int *beam) {
  if (!a || !a->ready || !mode || !heads || !scaler || !type || !prec ||
      !math || !ad || !pd || !qSize || !kSize || !vSize || !pq || !pk ||
      !pv || !po || !Tq || !Tk || !batch || !beam)
    return recordError(bad);
  *mode = a->mode;
  *heads = a->heads;
  *scaler = a->scaler;
  *type = a->type;
  *prec = a->prec;
  *math = a->math;
  *ad = a->attnDrop;
  *pd = a->postDrop;
  *qSize = a->qSize;
  *kSize = a->kSize;
  *vSize = a->vSize;
  *pq = a->pq;
  *pk = a->pk;
  *pv = a->pv;
  *po = a->po;
  *Tq = a->Tq;
  *Tk = a->Tk;
  *batch = a->batch;
  *beam = a->beam;
  return ok;
}
S cudnnGetMultiHeadAttnBuffers(H h, const Attn a, size_t *weightBytes,
                               size_t *workBytes, size_t *reserveBytes) {
  if (!h || !a || !a->ready || !weightBytes || !workBytes)
    return recordError(bad);
  int Bk = a->mode & CUDNN_ATTN_QUERYMAP_ONE_TO_ONE ? a->beam : 1;
  *weightBytes = weightBytesOf(*a);
  // Training keeps every intermediate in reserve space and needs no workspace.
  if (reserveBytes) {
    *reserveBytes = mhaBytes(*a, a->batch, a->beam, Bk, a->Tq, a->Tk, true);
    *workBytes = 0;
  } else
    *workBytes = mhaBytes(*a, a->batch, a->beam, Bk, a->Tq, a->Tk, false);
  return ok;
}
S cudnnGetMultiHeadAttnWeights(H h, const Attn a,
                               cudnnMultiHeadAttnWeightKind_t kind,
                               size_t weightBytes, const void *weights, X wDesc,
                               void **wAddr) {
  if (!h || !a || !a->ready || !wDesc || !wAddr || !weights ||
      kind < CUDNN_MH_ATTN_Q_WEIGHTS || kind > CUDNN_MH_ATTN_O_BIASES ||
      weightBytes < weightBytesOf(*a))
    return recordError(bad);
  long long H = a->heads, offset = 0;
  int rows[] = {a->pq, a->pk, a->pv, a->po},
      cols[] = {a->qSize, a->kSize, a->vSize, a->pv};
  bool biases = a->mode & CUDNN_ATTN_ENABLE_PROJ_BIASES;
  if (kind >= CUDNN_MH_ATTN_Q_BIASES && !biases) {
    *wAddr = nullptr;
    return ok;
  }
  // Weight blocks precede every bias block.
  for (int i = 0; i < kind && i < 4; i++)
    offset += H * rows[i] * cols[i];
  for (int i = CUDNN_MH_ATTN_Q_BIASES; i < kind; i++)
    offset += H * rows[i - 4];
  int r = rows[kind % 4], c = kind < 4 ? cols[kind] : 1,
      heads = kind == CUDNN_MH_ATTN_O_BIASES ? 1 : a->heads;
  int dims[] = {heads, r, c}, strides[] = {r * c, c, 1};
  auto err = cudnnSetTensorNdDescriptor(wDesc, a->type, 3, dims, strides);
  if (err != ok)
    return err;
  *wAddr = (char *)weights + offset * elemBytes(*a);
  return ok;
}
S cudnnMultiHeadAttnForward(H h, const Attn a, int curr, const int lo[],
                            const int hi[], const int *lenQ, const int *lenK,
                            const Seq qd, const void *q, const void *res,
                            const Seq kd, const void *k, const Seq vd,
                            const void *v, const Seq od, void *out,
                            size_t weightBytes, const void *w, size_t workBytes,
                            void *work, size_t reserveBytes, void *reserve) {
  Mha p;
  if (!h)
    return recordError(bad);
  auto err = geometry(a, qd, kd, vd, od, p);
  if (err != ok)
    return err;
  bool training = reserve != nullptr;
  size_t need = mhaBytes(*a, p.N, p.Bq, p.Bk, p.Tq, p.Tk, training);
  if (!lo || !hi || !lenQ || !lenK || !q || !k || !v || !out || !w ||
      weightBytes < weightBytesOf(*a) || curr >= p.Tq ||
      (res && a->qSize != a->po) ||
      (training ? reserveBytes < need : (!work || workBytes < need)))
    return recordError(bad);
  p.t0 = curr < 0 ? 0 : curr;
  p.t1 = curr < 0 ? p.Tq : curr + 1;
  p.Q = q;
  p.K = k;
  p.V = v;
  p.res = res;
  p.out = out;
  p.W = w;
  p.lenQ = lenQ;
  p.lenK = lenK;
  carve(p, training ? reserve : work, training);
  // Window arrays are host memory. Copy them, then wait so the caller may
  // release them as soon as this call returns.
  if (cudaMemcpyAsync(p.lo, lo, 4 * p.Tq, cudaMemcpyHostToDevice, h->stream) !=
          cudaSuccess ||
      cudaMemcpyAsync(p.hi, hi, 4 * p.Tq, cudaMemcpyHostToDevice, h->stream) !=
          cudaSuccess ||
      cudaStreamSynchronize(h->stream) != cudaSuccess)
    return recordError(CUDNN_STATUS_EXECUTION_FAILED);
  return launched(h, p, MhaForward);
}
S cudnnMultiHeadAttnBackwardData(
    H h, const Attn a, const int lo[], const int hi[], const int *lenQ,
    const int *lenK, const Seq dod, const void *dout, const Seq dqd, void *dq,
    const void *q, const Seq dkd, void *dk, const void *k, const Seq dvd,
    void *dv, const void *v, size_t weightBytes, const void *w,
    size_t workBytes, void *work, size_t reserveBytes, void *reserve) {
  Mha p;
  if (!h)
    return recordError(bad);
  auto err = geometry(a, dqd, dkd, dvd, dod, p);
  if (err != ok)
    return err;
  if (!lo || !hi || !lenQ || !lenK || !dout || !dq || !dk || !dv || !w ||
      weightBytes < weightBytesOf(*a) || !reserve ||
      reserveBytes < mhaBytes(*a, p.N, p.Bq, p.Bk, p.Tq, p.Tk, true))
    return recordError(bad);
  p.dout = dout;
  p.dq = dq;
  p.dk = dk;
  p.dv = dv;
  p.W = w;
  carve(p, reserve, true);
  return launched(h, p, MhaData);
}
S cudnnMultiHeadAttnBackwardWeights(H h, const Attn a, cudnnWgradMode_t add,
                                    const Seq qd, const void *q, const Seq kd,
                                    const void *k, const Seq vd, const void *v,
                                    const Seq dod, const void *dout,
                                    size_t weightBytes, const void *w,
                                    void *dw, size_t workBytes, void *work,
                                    size_t reserveBytes, void *reserve) {
  Mha p;
  if (!h)
    return recordError(bad);
  auto err = geometry(a, qd, kd, vd, dod, p);
  if (err != ok)
    return err;
  if ((add != CUDNN_WGRAD_MODE_ADD && add != CUDNN_WGRAD_MODE_SET) || !q ||
      !k || !v || !dout || !w || !dw ||
      weightBytes < weightBytesOf(*a) || !reserve ||
      reserveBytes < mhaBytes(*a, p.N, p.Bq, p.Bk, p.Tq, p.Tk, true))
    return recordError(bad);
  p.Q = q;
  p.K = k;
  p.V = v;
  p.dout = dout;
  p.W = w;
  p.dW = dw;
  p.add = add == CUDNN_WGRAD_MODE_ADD;
  carve(p, reserve, true);
  return launched(h, p, MhaWeights);
}
}
