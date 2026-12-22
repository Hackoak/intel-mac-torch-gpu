// Private implementations of the opaque cuDNN 9 handles. No global context.
#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <vector>

struct cudnnContext {
  cudaStream_t stream{};
  cublasHandle_t blas{};
};
struct Shape {
  int n = 0, c = 0, h = 0, w = 0;
  cudnnDataType_t type{};
};
struct cudnnTensorStruct : Shape {
  int rank = 4;
  // Keep integer shapes separate so float-only kernels reject them.
  Shape quantized{};
  bool channelsLast=false;
  // Packed NCDHW FP32 tensors. The 4-D shape stays empty, so every 4-D
  // operation rejects them. Only 3-D pooling and descriptor queries read this.
  int vol[5]{};
};
struct cudnnFilterStruct : Shape {};
struct cudnnConvolutionStruct {
  int ph = 0, pw = 0, sh = 0, sw = 0, dh = 0, dw = 0, groups = 1;
  cudnnReorderType_t reorder{};
  bool flip = false; // CUDNN_CONVOLUTION mode: im2col only, convolutions reject it
};
struct Plan {
  Shape x, w, y;
  cudnnConvolutionStruct conv;
  int rows, cols, channels;
  size_t workspace;
};
enum Op { Forward, Data, Filter };
cudnnStatus_t convolution(Op, cudnnHandle_t, Plan, const void *, const void *,
                          void *, void *, float, float);
enum Norm { Train, Infer, Grad, Bias };
struct BN {
  Shape x;
  const void *input, *dy;
  void *output;
  const float *scale, *bias, *mean, *inv;
  float *dscale, *dbias, *running_mean, *running_var, *save_mean, *save_inv;
  float eps, factor, alpha, beta, pa, pb;
  const void *residual;
  void *dz;
  unsigned char *mask;
  bool relu, propagate;
};
cudnnStatus_t normalize(Norm, cudnnHandle_t, BN);

struct cudnnSpatialTransformerStruct : Shape {};
struct cudnnActivationStruct {
  cudnnActivationMode_t mode{};
  cudnnNanPropagation_t nan{};
  bool ready = false;
  double coef=0, swish=1;
};
struct Sample {
  Shape x, y;
  const float *src, *grid, *dy;
  float *out, *dg;
  float a, b, ag, bg;
};
cudnnStatus_t affine(cudnnHandle_t, Shape, const void *, void *, bool);
cudnnStatus_t sample(cudnnHandle_t, Sample);
cudnnStatus_t activate(cudnnHandle_t, Shape, cudnnActivationStruct,
                       const void *, float, const void *, void *);
struct cudnnCTCLossStruct {
  int limit = 0;
  bool skip = false;
};
struct cudnnDropoutStruct {
  float prob = -1;
  unsigned long long *state = nullptr;
  unsigned long long seed=0;
};
struct CTC {
  int steps, batch, classes, limit;
  bool skip;
  const int *labels, *lengths, *inputs;
  const float *logits;
  float *costs, *grad, *scratch;
};
cudnnStatus_t lossKernel(cudnnHandle_t, CTC);
cudnnStatus_t dropoutKernel(cudnnHandle_t, cudnnDropoutStruct, int,
                            const void *, void *, void *, bool);
cudnnStatus_t seedKernel(cudnnHandle_t, unsigned long long *,
                         unsigned long long);
struct cudnnRNNStruct {
  int mode = 0, input = 0, hidden = 0, gates = 0;
  cudnnMathType_t math{}; cudnnDropoutDescriptor_t drop{}; uint32_t flags{};
  // Algorithm, LSTM cell clipping and the batch fixed by cudnnBuildRNNDynamic.
  int algo = 0, clip = 0, clipNan = 0, built = 0;
  float lclip = 0, rclip = 0;
  // proj is the recurrent (output) width: hidden, or the LSTM projection size.
  int proj = 0, layers = 1, dirs = 1;
};
struct cudnnRNNDataStruct {
  int steps = 0, batch = 0, width = 0;
  float padding = 0;
  bool fill = false; // padding positions are written only when a fill was given
  int layout = 0;    // cudnnRNNDataLayout_t
  std::vector<int> lengths; // host copy, one entry per batch row
};
// One layer and direction of the recurrent engine. Every buffer here is
// internal, sequence-major and unpadded: row t * B + b. Step s visits time
// t = s, or t = len - 1 - s in the reverse direction; steps s >= len are padding.
struct Recurrent {
  cudnnRNNStruct r;
  int T, B, In, H, P, G, step;
  bool reverse, training, add;
  const int *len;
  const float *W, *U, *bx, *bh, *Wr; // this layer-direction's weights
  const float *x;     // layer input [T][B][In]
  float *y;           // layer output [T][B][dirs*P], this direction at column off
  int yStride, off;
  const float *hx, *cx;
  float *hy, *cy;
  float *gates;       // [T][B][H][8], indexed by step
  float *m;           // projection input o*tanh(c): [T][B][H] (training) or [B][H]
  float *dh_total;    // projected output gradient [T][B][P] (projection only)
  float *cell, *dh, *dc, *dm, *carry; // per-batch carries
  // Backward
  const float *dy;    // [T][B][dirs*P] gradient of y
  float *dx;          // [T][B][In] gradient of x; the second direction adds
  const float *dhy, *dcy;
  float *dhx, *dcx;
  float *dW, *dU, *dbx, *dbh, *dWr;
};
cudnnStatus_t recurrentForwardStep(cudaStream_t, const Recurrent &);
cudnnStatus_t recurrentBackwardStep(cudaStream_t, const Recurrent &);
cudnnStatus_t recurrentInputGrad(cudaStream_t, const Recurrent &, bool accumulate);
cudnnStatus_t recurrentWeightGrad(cudaStream_t, const Recurrent &);
cudnnStatus_t recurrentFinish(cudaStream_t, const Recurrent &);
// User data layout (cudnnRNNDataLayout_t) <-> internal [T][B][width]. Rows are
// computed on the device from the lengths, so no host table is needed.
cudnnStatus_t recurrentGather(cudaStream_t, int T, int B, int width, int layout,
                              const int *len, const float *src, float *dst);
cudnnStatus_t recurrentScatter(cudaStream_t, int T, int B, int width, int layout,
                               const int *len, const float *src, float *dst,
                               bool fill, float pad);
cudnnStatus_t recurrentFill(cudaStream_t, int *dst, int n, int value);

constexpr int tinyMatmul = 10000, tinySum = 10001, tinyMax = 10002, tinyMean = 10003;
struct Pointwise {
  Shape x,b,out;
  int mode;
  float alpha,scale;
};
cudnnStatus_t pointwise(cudnnHandle_t,Pointwise,const void*,const void*,void*);

struct cudnnPoolingStruct {
  int kh=0,kw=0,ph=0,pw=0,sh=0,sw=0;
  cudnnPoolingMode_t mode{};
  int kd=0,pd=0,sd=0; // depth window; kd > 0 marks a 3-D descriptor
};
cudnnStatus_t pool3dLaunch(cudaStream_t,const cudnnPoolingStruct&,const int*,const int*,const float*,const float*,const float*,float*,float,float,bool);
cudnnStatus_t poolMax(cudaStream_t,cudnnPoolingStruct,Shape,Shape,bool,bool,const void*,void*);
cudnnStatus_t transformConv(Op,cudnnHandle_t,Plan,bool,const void*,const void*,void*,float,float);

enum class Element {Fill,Scale,Copy,Binary,Reduce,Activation,ActivationGrad,Softmax,SoftmaxGrad,Pool,PoolGrad,LRN,LRNGrad,Div,DivGrad,Pad,Columns};
struct ElementArgs {
  Element op;
  Shape x,y,b;
  const float *src,*rhs;
  float *dst;
  float alpha,beta;
  int mode=0;
  float scale=1,offset=0,power=0;
  bool propagate=false;
  cudnnPoolingStruct window{};
  int pad[4]{};
  const float *means=nullptr;
  float *dm=nullptr;
  unsigned *indices=nullptr; // flattened MIN/MAX positions for Reduce
};
cudnnStatus_t elementLaunch(cudaStream_t,ElementArgs);

// Multi-head attention (cudnnMultiHeadAttn*). FP32 reference kernels.
struct SeqLayout {
  int T = 0, N = 0, B = 0, V = 0;
  long long st = 0, sn = 0, sb = 0; // element strides; vector stride is 1
};
struct Mha {
  int heads, qSize, kSize, vSize, pq, pk, pv, po;
  int Tq, Tk, N, Bq, Bk, t0, t1; // query steps [t0, t1) are computed
  float scaler;
  bool bias, add, half; // half: caller tensors and weights are FP16
  SeqLayout q, k, v, o;
  // Caller tensors (FP32 or FP16). Internal buffers below are always FP32.
  const void *Q, *K, *V, *res, *dout;
  void *out, *dq, *dk, *dv;
  const void *W;
  void *dW;
  const int *lenQ, *lenK; // device sequence lengths
  // Buffers carved from workspace or reserve space.
  float *qp, *kp, *vp, *attn, *head, *dqp, *dkp, *dvp, *dhead, *dattn;
  int *slenQ, *slenK, *lo, *hi;
};
enum MhaPhase { MhaForward, MhaData, MhaWeights };
cudnnStatus_t mhaLaunch(cudaStream_t, const Mha &, MhaPhase);

// Legacy fused operations (cudnnFusedOps*). NCHW FP32 elementwise helpers.
struct FusedElement {
  int mode; // 0 scale-bias-activation, 1 channel stats, 2 BN finalize
  int n, c, hw;
  const float *x, *scale, *bias;
  float *y, *sum, *sqsum;
  bool relu;
  // BN finalize
  const float *bnScale, *bnBias;
  float *eqScale, *eqBias, *savedMean, *savedInv, *runMean, *runVar;
  double count, eps, factor;
  bool training;
};
cudnnStatus_t fusedLaunch(cudaStream_t, const FusedElement &);
