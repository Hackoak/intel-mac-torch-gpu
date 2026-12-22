#pragma once
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include "attention_params.h"

extern "C" int tinyAttentionEx(cudaStream_t, int, int, int, int, float, int,
                               const float *, const float *, const float *,
                               float *, float *, const float *, float *,
                               float *, float *, TinyAttentionParams);

namespace tinydnn_sdp {
inline bool supported(const at::Tensor &q, const at::Tensor &k,
                      const at::Tensor &v, bool gqa,
                      const std::optional<at::Tensor> &bias) {
  auto type = q.scalar_type();
  if (type != at::kFloat && type != at::kHalf && type != at::kBFloat16)
    return false;
  for (const auto &t : {q, k, v})
    if (!t.is_cuda() || t.device() != q.device() || t.scalar_type() != type ||
        t.is_nested() || t.layout() != at::kStrided || t.dim() != 4 ||
        !t.numel() || t.numel() > INT_MAX)
      return false;
  if (bias && (bias->device() != q.device() || bias->requires_grad() ||
               bias->layout() != at::kStrided || bias->dim() > 4))
    return false;
  return q.size(3) <= 256 && v.size(3) <= 256 &&
         q.numel() / q.size(3) <= INT_MAX / v.size(3) &&
         q.size(0) * q.size(1) <=
             INT_MAX / k.size(2) / std::max(q.size(3), v.size(3)) &&
         q.size(3) == k.size(3) && q.size(0) == k.size(0) &&
         (q.size(1) == k.size(1) || (gqa && q.size(1) % k.size(1) == 0)) &&
         (q.size(1) == v.size(1) || (gqa && q.size(1) % v.size(1) == 0)) &&
         k.size(0) == v.size(0) && k.size(2) == v.size(2);
}

inline void launch(const at::Tensor &q, const at::Tensor &k,
                   const at::Tensor &v, float scale, bool causal,
                   const std::optional<at::Tensor> &bias, double dropout,
                   const at::Tensor &seed, const at::Tensor &offset,
                   at::Tensor &out, at::Tensor &stats,
                   const at::Tensor &grad = {}, at::Tensor *dq = nullptr,
                   at::Tensor *dk = nullptr, at::Tensor *dv = nullptr) {
  TORCH_CHECK(supported(q, k, v, true, bias),
              "Unsupported TinyDNN attention shape, type or device");
  c10::cuda::CUDAGuard guard(q.device());
  auto x = q.to(at::kFloat).contiguous(), y = k.to(at::kFloat).contiguous(),
       z = v.to(at::kFloat).contiguous();
  at::Tensor o, lse, g, dx, dy, dz;
  TinyAttentionParams opt{};
  opt.width = v.size(3);
  opt.heads = q.size(1);
  opt.ratio = q.size(1) / k.size(1);
  opt.value_ratio = q.size(1) / v.size(1);
  opt.dropout = dropout;
  if (dropout) {
    TORCH_CHECK(seed.device() == q.device() && offset.device() == q.device() &&
                    seed.numel() == 1 && offset.numel() == 1,
                "Invalid attention RNG state");
    opt.seed = seed.data_ptr<int64_t>();
    opt.offset = offset.data_ptr<int64_t>();
  }
  at::Tensor expanded;
  if (bias) {
    TORCH_CHECK(bias->is_floating_point(), "Expected additive attention bias");
    expanded = bias->to(at::kFloat)
                   .expand({q.size(0), q.size(1), q.size(2), k.size(2)});
    opt.bias = expanded.data_ptr<float>();
    for (int i = 0; i < 4; i++)
      opt.strides[i] = expanded.stride(i);
  }
  auto shape = q.sizes().vec();
  shape[3] = opt.width;
  bool backward = grad.defined();
  if (backward) {
    TORCH_CHECK(out.device() == q.device() && grad.device() == q.device() &&
                    stats.device() == q.device() &&
                    grad.sizes() == at::IntArrayRef(shape) &&
                    out.sizes() == at::IntArrayRef(shape) &&
                    stats.numel() == q.numel() / q.size(3) &&
                    stats.scalar_type() == at::kFloat && dq && dk && dv,
                "Invalid TinyDNN saved attention tensors");
    at::globalContext().alertNotDeterministic("tinydnn_attention_backward");
    o = out.to(at::kFloat).contiguous();
    lse = stats.contiguous();
    g = grad.to(at::kFloat).contiguous();
    dx = at::empty_like(x);
    dy = at::empty_like(y);
    dz = at::empty_like(z);
  } else {
    o = at::empty(shape, x.options());
    lse = at::empty({q.size(0), q.size(1), q.size(2)}, x.options());
  }
  auto status = tinyAttentionEx(
      c10::cuda::getCurrentCUDAStream().stream(), q.size(0) * q.size(1),
      q.size(2), k.size(2), q.size(3), scale, causal, x.data_ptr<float>(),
      y.data_ptr<float>(), z.data_ptr<float>(), o.data_ptr<float>(),
      lse.data_ptr<float>(), backward ? g.data_ptr<float>() : nullptr,
      backward ? dx.data_ptr<float>() : nullptr,
      backward ? dy.data_ptr<float>() : nullptr,
      backward ? dz.data_ptr<float>() : nullptr, opt);
  C10_CUDA_CHECK(static_cast<cudaError_t>(status));
  if (backward) {
    dq->copy_(dx);
    dk->copy_(dy);
    dv->copy_(dz);
  } else {
    if (q.size(3) == opt.width && !q.is_contiguous()) {
      out = at::empty_like(q);
      out.copy_(o);
    } else
      out = o.to(q.scalar_type());
    stats = lse;
  }
}
} // namespace tinydnn_sdp
