  // Strided nested tensors carry a separate sequence length per example.
  // Use differentiable unbind/pack so backward reuses each dense SDPA
  // operation's saved statistics and RNG state without padding the batch.
  if (query_.is_cuda() && query_.is_nested() && key.is_nested() &&
      value.is_nested() && query_.dim() == 4 && key.dim() == 4 &&
      value.dim() == 4 && !attn_mask_.has_value() &&
      at::globalContext().userEnabledCuDNN() &&
      at::globalContext().userEnabledCuDNNSDP() && query_.size(0) > 0 &&
      key.size(0) == query_.size(0) && value.size(0) == query_.size(0)) {
    auto qs = query_.unbind(0);
    auto ks = key.unbind(0);
    auto vs = value.unbind(0);
    std::vector<Tensor> parts;
    parts.reserve(qs.size());
    for (size_t i = 0; i < qs.size(); ++i) {
      auto out = at::scaled_dot_product_attention(
          qs[i].unsqueeze(0), ks[i].unsqueeze(0), vs[i].unsqueeze(0),
          std::nullopt, dropout_p, is_causal, scale, enable_gqa);
      parts.push_back(out.squeeze(0));
    }
    return at::_nested_tensor_from_tensor_list(parts);
  }
