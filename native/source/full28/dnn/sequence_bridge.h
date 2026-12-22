#pragma once
#include "stacked.h"
#include <ATen/ops/linear.h>
#include <ATen/ops/constant_pad_nd.h>
namespace at::native::tinydnn_stack {
using Result = std::tuple<Tensor, Tensor, Tensor>;
inline bool eligible(const Tensor &x, const Tensor &h, const Tensor &c,
                     TensorList weights, bool bias, int64_t layers, bool both) {
  if (!at::globalContext().userEnabledCuDNN() || !x.is_cuda() || !x.numel() ||
      (x.dim() != 2 && x.dim() != 3) || h.dim() != 3 || !h.numel() ||
      h.device() != x.device() || h.scalar_type() != x.scalar_type() ||
      !(x.scalar_type() == kFloat || x.scalar_type() == kHalf ||
        x.scalar_type() == kBFloat16) ||
      layers <= 0 || layers > INT_MAX / 8 ||
      h.size(0) != layers * (both ? 2 : 1))
    return false;
  if (c.defined() &&
      (c.dim() != 3 || c.device() != x.device() ||
       c.scalar_type() != x.scalar_type() || c.size(0) != h.size(0) ||
       c.size(1) != h.size(1) || c.size(2) < h.size(2)))
    return false;
  bool projected = c.defined() && c.size(2) > h.size(2);
  if (weights.size() != size_t(h.size(0) * ((bias ? 4 : 2) + projected)))
    return false;
  for (const auto &w : weights)
    if (w.device() != x.device() || w.scalar_type() != x.scalar_type())
      return false;
  int64_t hidden = c.defined() ? c.size(2) : h.size(2);
  return x.numel() <= INT_MAX &&
         hidden <= INT_MAX / 8 / (x.numel() / x.size(-1));
}

// A projected state has P entries. Zero-extend it and the recurrent weight
// columns to H for a native LSTM step, then apply W_hr before feedback.
inline Result projected(Tensor x, const Tensor &hx, const Tensor &cx,
                        TensorList params, bool bias, int64_t layers,
                        double dropout, bool train, bool both,
                        bool batchFirst) {
  const int64_t H = cx.size(2), P = hx.size(2), stride = bias ? 5 : 3,
                dirs = both ? 2 : 1;
  auto dtype = x.scalar_type();
  if (batchFirst)
    x = x.transpose(0, 1);
  TORCH_CHECK(hx.size(1) == x.size(1), "Invalid projected LSTM batch");
  x = x.to(kFloat);
  std::vector<Tensor> hidden, cells;
  for (int64_t layer = 0; layer < layers; layer++) {
    std::vector<Tensor> directions;
    for (int dir = 0; dir < dirs; dir++) {
      auto idx = layer * dirs + dir, base = idx * stride;
      auto proj = params[base + stride - 1].to(kFloat);
      TORCH_CHECK(proj.sizes() == IntArrayRef({P, H}) &&
                      params[base + 1].dim() == 2 &&
                      params[base + 1].size(1) == P,
                  "Invalid projection shape");
      std::vector<Tensor> weights{
          params[base].to(kFloat),
          at::constant_pad_nd(params[base + 1].to(kFloat), {0, H - P}, 0)};
      if (bias) {
        weights.push_back(params[base + 2].to(kFloat));
        weights.push_back(params[base + 3].to(kFloat));
      }
      Tensor h = hx.narrow(0, idx, 1).to(kFloat),
             c = cx.narrow(0, idx, 1).to(kFloat);
      std::vector<Tensor> outputs(x.size(0));
      for (int64_t t = 0; t < x.size(0); t++) {
        auto step = dir ? x.size(0) - 1 - t : t;
        auto result =
            run(2, x.narrow(0, step, 1), at::constant_pad_nd(h, {0, H - P}, 0),
                c, weights, bias, 1, 0, train, false, false);
        h = at::linear(std::get<0>(result), proj);
        c = std::get<2>(result);
        outputs[step] = h;
      }
      directions.push_back(at::cat(outputs, 0));
      hidden.push_back(h);
      cells.push_back(c);
    }
    x = both ? at::cat(directions, 2) : directions.front();
    if (layer + 1 < layers && train && dropout > 0)
      x = at::dropout(x, dropout, true);
  }
  return {(batchFirst ? x.transpose(0, 1) : x).to(dtype),
          at::cat(hidden, 0).to(dtype), at::cat(cells, 0).to(dtype)};
}

// PackedSequence rows are sorted by decreasing length. Group equal lengths,
// preserving dropout, reverse directions, the final states and autograd.
inline Result packed(int mode, const Tensor &data, const Tensor &sizes,
                     const Tensor &h, const Tensor &c, TensorList params,
                     bool bias, int64_t layers, double dropout, bool train,
                     bool both) {
  TORCH_CHECK(sizes.device().is_cpu() && sizes.scalar_type() == kLong &&
                  sizes.dim() == 1 && sizes.is_contiguous() &&
                  sizes.numel() > 0,
              "Invalid packed batch sizes");
  auto counts = sizes.const_data_ptr<int64_t>();
  int64_t steps = sizes.numel(), batch = h.size(1), offset = 0;
  TORCH_CHECK(counts[0] == batch, "Packed batch size mismatch");
  std::vector<int64_t> start(steps);
  for (int64_t t = 0; t < steps; t++) {
    TORCH_CHECK(counts[t] > 0 && counts[t] <= (t ? counts[t - 1] : batch) &&
                    counts[t] <= data.size(0) - offset,
                "Invalid packed lengths");
    start[t] = offset;
    offset += counts[t];
  }
  TORCH_CHECK(offset == data.size(0), "Packed data size mismatch");
  std::vector<std::vector<Tensor>> parts(steps);
  std::vector<Tensor> hidden, cells;
  for (int64_t first = 0, length = steps; first < batch;) {
    while (length > 0 && counts[length - 1] <= first)
      --length;
    auto width = counts[length - 1] - first;
    std::vector<Tensor> rows;
    for (int64_t t = 0; t < length; t++)
      rows.push_back(data.narrow(0, start[t] + first, width));
    auto x = at::cat(rows, 0).view({length, width, data.size(1)});
    auto hx = h.narrow(1, first, width),
         cx = c.defined() ? c.narrow(1, first, width) : Tensor();
    auto result = c.defined() && c.size(2) != h.size(2)
                      ? projected(x, hx, cx, params, bias, layers, dropout,
                                  train, both, false)
                      : run(mode, x, hx, cx, params, bias, layers, dropout,
                            train, both, false);
    hidden.push_back(std::get<1>(result));
    if (c.defined())
      cells.push_back(std::get<2>(result));
    for (int64_t t = 0; t < length; t++)
      parts[t].push_back(std::get<0>(result).select(0, t));
    first += width;
  }
  std::vector<Tensor> rows;
  for (auto &step : parts)
    rows.push_back(at::cat(step, 0));
  return {at::cat(rows, 0), at::cat(hidden, 1),
          c.defined() ? at::cat(cells, 1) : Tensor()};
}
} // namespace at::native::tinydnn_stack
