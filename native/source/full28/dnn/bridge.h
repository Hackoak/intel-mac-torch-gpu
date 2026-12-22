#pragma once
#include <ATen/core/Tensor.h>
#include <ATen/native/ConvUtils.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cudnn.h>
#include <cstdlib>

namespace tinydnn {
using namespace at;
inline void check(cudnnStatus_t status) {
  TORCH_CHECK(status == CUDNN_STATUS_SUCCESS,
              "TinyDNN: ", cudnnGetErrorString(status));
}
template <class T, auto Create, auto Destroy> struct Resource {
  T p{};
  Resource() { check(Create(&p)); }
  ~Resource() { Destroy(p); }
  Resource(const Resource &) = delete;
  Resource &operator=(const Resource &) = delete;
  operator T() const { return p; }
};
using Handle = Resource<cudnnHandle_t, cudnnCreate, cudnnDestroy>;
using Desc = Resource<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
                      cudnnDestroyTensorDescriptor>;
using FilterDesc =
    Resource<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor,
             cudnnDestroyFilterDescriptor>;
using ConvDesc =
    Resource<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor,
             cudnnDestroyConvolutionDescriptor>;

inline cudnnDataType_t dtype(const Tensor &t) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 4 && t.numel() > 0 &&
                  t.numel() <= INT_MAX,
              "TinyDNN requires nonempty 4D CUDA tensors");
  switch (t.scalar_type()) {
  case kFloat:
    return CUDNN_DATA_FLOAT;
  case kHalf:
    return CUDNN_DATA_HALF;
  case kBFloat16:
    return CUDNN_DATA_BFLOAT16;
  default:
    TORCH_CHECK(false, "TinyDNN unsupported dtype");
  }
}
inline void describe(Desc &d, const Tensor &t) {
  check(cudnnSetTensor4dDescriptor(d, CUDNN_TENSOR_NCHW, dtype(t), t.size(0),
                                   t.size(1), t.size(2), t.size(3)));
}
inline void bind_stream(Handle &h) {
  check(cudnnSetStream(h, c10::cuda::getCurrentCUDAStream().stream()));
}
inline void match(const Tensor &x, const Tensor &y) {
  TORCH_CHECK(y.defined() && y.device() == x.device() &&
                  x.scalar_type() == y.scalar_type() && x.sizes() == y.sizes(),
              "TinyDNN gradient mismatch");
}
struct Conv {
  Handle h;
  Desc x, y;
  FilterDesc w;
  ConvDesc c;
  Tensor input, weight, workspace;
  int n, k, r, s;
  size_t bytes = 0;
  float one = 1, zero = 0;
  Conv(const Tensor &a, const Tensor &b, IntArrayRef pad, IntArrayRef stride,
       IntArrayRef dil, int64_t groups)
      : input(a.contiguous()), weight(b.contiguous()) {
    TORCH_CHECK(a.device() == b.device() &&
                    a.scalar_type() == b.scalar_type() && groups > 0 &&
                    groups <= INT_MAX,
                "invalid convolution operands");
    for (auto v : {pad, stride, dil})
      TORCH_CHECK(v.size() == 2 && v[0] >= 0 && v[1] >= 0 && v[0] <= INT_MAX &&
                      v[1] <= INT_MAX,
                  "invalid 2D geometry");
    bind_stream(h);
    describe(x, input);
    check(cudnnSetFilter4dDescriptor(w, dtype(weight), CUDNN_TENSOR_NCHW,
                                     b.size(0), b.size(1), b.size(2),
                                     b.size(3)));
    check(cudnnSetConvolution2dDescriptor(
        c, pad[0], pad[1], stride[0], stride[1], dil[0], dil[1],
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    check(cudnnSetConvolutionGroupCount(c, groups));
    check(cudnnGetConvolution2dForwardOutputDim(c, x, w, &n, &k, &r, &s));
    check(
        cudnnSetTensor4dDescriptor(y, CUDNN_TENSOR_NCHW, dtype(a), n, k, r, s));
    check(cudnnGetConvolutionForwardWorkspaceSize(
        h, x, w, c, y, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, &bytes));
    const char* direct = std::getenv("TINYDNN_DIRECT_CONV");
    if (!(direct && direct[0]=='1' && !direct[1])) {
      try {
        workspace = at::empty({int64_t(bytes)}, a.options().dtype(kByte));
      } catch (const c10::OutOfMemoryError&) {
        // The direct path computes each result independently without im2col.
      }
    }
    if (!workspace.defined()) bytes = 0;
  }
  void* scratch() const { return bytes ? workspace.data_ptr() : nullptr; }
  cudnnConvolutionFwdAlgo_t forward_algo() const {
    return bytes ? CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM : CUDNN_CONVOLUTION_FWD_ALGO_DIRECT;
  }
  Tensor forward() {
    Tensor out = at::empty({n, k, r, s}, input.options());
    check(cudnnConvolutionForward(
        h, &one, x, input.data_ptr(), w, weight.data_ptr(), c,
        forward_algo(), scratch(), bytes,
        &zero, y, out.data_ptr()));
    return out;
  }
  std::tuple<Tensor, Tensor> backward(const Tensor &grad,
                                      std::array<bool, 2> mask) {
    TORCH_CHECK(grad.device() == input.device() &&
                    grad.scalar_type() == input.scalar_type() &&
                    grad.sizes() == IntArrayRef({n, k, r, s}),
                "invalid TinyDNN output gradient");
    auto go = grad.contiguous();
    Tensor dx, dw;
    if (mask[0]) {
      dx = at::empty(input.sizes(), input.options());
      check(cudnnConvolutionBackwardData(
          h, &one, w, weight.data_ptr(), y, go.data_ptr(), c,
          bytes ? CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 : CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, scratch(), bytes, &zero,
          x, dx.data_ptr()));
    }
    if (mask[1]) {
      dw = at::empty(weight.sizes(), weight.options());
      check(cudnnConvolutionBackwardFilter(
          h, &one, x, input.data_ptr(), y, go.data_ptr(), c,
          bytes ? CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 : CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, scratch(), bytes,
          &zero, w, dw.data_ptr()));
    }
    return {dx, dw};
  }
};

struct Batch {
  Handle h;
  Desc x, param;
  Tensor input, weight;
  float one = 1, zero = 0;
  Batch(const Tensor &a, const Tensor &w)
      : input(a.contiguous()), weight(w.contiguous()) {
    bind_stream(h);
    describe(x, input);
    TORCH_CHECK(w.device() == a.device() && w.scalar_type() == kFloat &&
                    w.dim() == 1 && w.numel() == a.size(1),
                "TinyDNN requires FP32 channel parameters");
    check(cudnnSetTensor4dDescriptor(param, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                     1, a.size(1), 1, 1));
  }
  void *ptr(const std::optional<Tensor> &v) {
    if (!v || !v->defined())
      return nullptr;
    match(weight, *v);
    TORCH_CHECK(v->is_contiguous(), "TinyDNN expects contiguous statistics");
    return v->data_ptr();
  }
  Tensor channel() { return at::empty(weight.sizes(), weight.options()); }
  auto forward(const std::optional<Tensor> &bias,
               const std::optional<Tensor> &rm, const std::optional<Tensor> &rv,
               bool train, double momentum, double eps) {
    auto out = at::empty(input.sizes(), input.options());
    auto mean = train ? channel() : at::empty({0}, weight.options());
    auto inv = train ? channel() : at::empty({0}, weight.options());
    if (train)
      check(cudnnBatchNormalizationForwardTraining(
          h, CUDNN_BATCHNORM_SPATIAL, &one, &zero, x, input.data_ptr(), x,
          out.data_ptr(), param, weight.data_ptr(), ptr(bias), momentum,
          ptr(rm), ptr(rv), eps, mean.data_ptr(), inv.data_ptr()));
    else
      check(cudnnBatchNormalizationForwardInference(
          h, CUDNN_BATCHNORM_SPATIAL, &one, &zero, x, input.data_ptr(), x,
          out.data_ptr(), param, weight.data_ptr(), ptr(bias), ptr(rm), ptr(rv),
          eps));
    return std::make_tuple(out, mean, inv,
                           at::empty({0}, input.options().dtype(kByte)));
  }
  auto backward(const Tensor &grad, const std::optional<Tensor> &mean,
                const std::optional<Tensor> &inv, double eps) {
    match(input, grad);
    auto go = grad.contiguous(), dx = at::empty(input.sizes(), input.options()),
         dw = channel(), db = channel();
    check(cudnnBatchNormalizationBackward(
        h, CUDNN_BATCHNORM_SPATIAL, &one, &zero, &one, &zero, x,
        input.data_ptr(), x, go.data_ptr(), x, dx.data_ptr(), param,
        weight.data_ptr(), dw.data_ptr(), db.data_ptr(), eps, ptr(mean),
        ptr(inv)));
    return std::make_tuple(dx, dw, db);
  }
};
} // namespace tinydnn
