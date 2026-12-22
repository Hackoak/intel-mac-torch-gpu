"""Local selectors and guarded upstream CUDA source changes for the isolated wheel."""


def extend(native, edits, patch):
    def insert(file, text):
        marker = "#define TORCH_ASSERT_ONLY_METHOD_OPERATORS"
        patch(file, marker, marker + "\n" + text)

    insert("RNN.cpp", '#include "stacked.h"')
    old = "    if (at::cudnn_is_acceptable(_input)) {"
    code = """    if(tinydnn_stack::supported(_input,hx,_params,num_layers,bidirectional,has_biases)){
      constexpr int mode=std::string_view(#NAME)=="gru"?3:std::string_view(#NAME)=="rnn_relu"?0:1;
      auto local=tinydnn_stack::run(mode,_input,hx,Tensor(),_params,has_biases,num_layers,dropout_p,train,bidirectional,batch_first);
      return std::make_tuple(std::get<0>(local),std::get<1>(local));
    }"""
    patch("RNN.cpp", old, (" " + chr(92) + "\n").join(code.splitlines() + [old]))
    old = '  TORCH_CHECK(hx.size() == 2, "lstm expects two hidden states");'
    edits["RNN.cpp"] = edits["RNN.cpp"].replace(
        old,
        old
        + """
  if(tinydnn_stack::supported(_input,hx[0],_params,num_layers,bidirectional,has_biases)
      && hx[1].sizes()==hx[0].sizes() && hx[1].scalar_type()==hx[0].scalar_type() && hx[1].device()==hx[0].device())
    return tinydnn_stack::run(2,_input,hx[0],hx[1],_params,has_biases,num_layers,dropout_p,train,bidirectional,batch_first);""",
        1,
    )
    guard = """input.is_cuda() && grid.is_cuda() && input.device()==grid.device() &&
      input.scalar_type()==kFloat && grid.scalar_type()==kFloat && input.dim()==4 &&
      grid.dim()==4 && input.numel()>0 && grid.numel()>0 && input.numel()<=INT_MAX &&
      grid.numel()<=INT_MAX && input.size(1)<=INT_MAX/(grid.numel()/2)"""
    insert("GridSampler.cpp", "#include <ATen/Context.h>")
    patch(
        "GridSampler.cpp",
        "if (cond_cudnn_grid_sampler(input, grid) &&",
        "if (at::globalContext().userEnabledCuDNN() && !at::globalContext().deterministicAlgorithms() && "
        + guard
        + " &&",
    )
    insert(
        "AffineGridGenerator.cpp",
        """#include <ATen/Context.h>
#include <ATen/ops/cudnn_affine_grid_generator.h>
#include <ATen/ops/cudnn_affine_grid_generator_backward.h>""",
    )
    for suffix, var in [("", "theta"), ("_backward", "grad")]:
        old = "    return affine_grid_generator_4D" + suffix + "("
        patch(
            "AffineGridGenerator.cpp",
            old,
            f"""    if (align_corners && at::globalContext().userEnabledCuDNN() && {var}.is_cuda() &&
        {var}.scalar_type()==kFloat && size[0]>0 && size[1]>0 && size[2]>0 && size[3]>0 &&
        size[0]<=INT_MAX/6 && size[0]<=INT_MAX/size[2]/size[3]/std::max<int64_t>(2,size[1]))
      return at::cudnn_affine_grid_generator{suffix}({var},size[0],size[1],size[2],size[3]);
"""
            + old,
        )
    for name in ["RNN", "GridSampler", "LossCTC", "AffineGridGenerator"]:
        file = "cudnn/" + name + ".cpp"
        edits[file] = (native / file).read_text()
    file = "cudnn/GridSampler.cpp"
    edits[file] = (
        edits[file]
        .replace(
            "cond_cudnn_grid_sampler(input_t, grid_t)",
            guard.replace("input.", "input_t.").replace("grid.", "grid_t."),
        )
        .replace("contiguousIfZeroInStrides(input_t)", "input_t.contiguous()")
        .replace(
            "contiguousIfZeroInStrides(grad_output_t)", "grad_output_t.contiguous()"
        )
    )
    file = "cudnn/RNN.cpp"
    patch(
        file,
        "  // LSTM with projections only works with standard algorithm",
        "  return CUDNN_RNN_ALGO_STANDARD;",
    )
    file = "cudnn/LossCTC.cpp"
    edits[file] = edits[file].replace(
        "ctx.userEnabledCuDNN() && (BLANK == 0)",
        "ctx.userEnabledCuDNN() && log_probs.is_contiguous() && log_probs.numel()>0 && (BLANK == 0)",
    )
    patch(
        file,
        "  if (use_cudnn) {\n    if (at::cuda::currentStreamCaptureStatus()",
        """  if (input_lengths.numel()!=target_lengths.numel() || input_lengths.numel()!=log_probs.size(1))return false;
  if (use_cudnn) {
    if (at::cuda::currentStreamCaptureStatus()""",
    )
    edits[file] = (
        edits[file]
        .replace(
            "CUDNN_LOSS_NORMALIZATION_SOFTMAX, CUDNN_PROPAGATE_NAN",
            "CUDNN_LOSS_NORMALIZATION_SOFTMAX, CUDNN_NOT_PROPAGATE_NAN",
        )
        .replace("      CUDNN_PROPAGATE_NAN,", "      CUDNN_NOT_PROPAGATE_NAN,")
    )
    # Avoid reusing a gate buffer mutated by the recurrent weight-gradient pass.
    file = "cudnn/RNN.cpp"
    edits[file] = edits[file].replace(
        "    const Tensor& reserve,\n    std::array<bool, 4> output_mask) {",
        """    const Tensor& saved_reserve,
    std::array<bool, 4> output_mask) {
  auto reserve=saved_reserve.clone();""",
    )
    patch(
        file,
        "  if (!weight_buf.defined()) {\n    TORCH_WARN(WEIGHT_FORMAT_WARN);\n  }",
        "  // The local stack packs each direction independently.",
    )
    # The default NVIDIA selectors assume support for projections, packed RNNs
    # and transposed convolution. Only use the guarded selectors above.
    patch(
        "Convolution.cpp",
        "    if (!detail::getCUDAHooks().compiledWithCuDNN()) {",
        "    if (!detail::getCUDAHooks().compiledWithCuDNN() || detail::getCUDAHooks().versionCuDNN()<8500) {",
    )
    patch(
        "RNN.cpp",
        "  return detail::getCUDAHooks().compiledWithCuDNN();",
        "  return false; // locally packed per layer and direction",
    )
    for arg in ("data", "_input"):
        old = "if (at::cudnn_is_acceptable(" + arg + "))"
        assert edits["RNN.cpp"].count(old) == 2
        edits["RNN.cpp"] = edits["RNN.cpp"].replace(
            old,
            "if (at::cudnn_is_acceptable("
            + arg
            + ") && detail::getCUDAHooks().versionCuDNN()>=8500)",
        )
    file = "cudnn/LossCTC.cpp"
    patch(
        file,
        "  std::vector<int> input_lengths(input_lengths_.begin(), input_lengths_.end());",
        """  TORCH_CHECK(std::accumulate(target_lengths_.begin(),target_lengths_.end(),int64_t(0))==targets_t.numel(), "CTC target size mismatch");
  std::vector<int> input_lengths(input_lengths_.begin(), input_lengths_.end());""",
    )
    patch(
        file,
        "  int64_t input_lengths_size =",
        """  TORCH_CHECK(target_lengths_.sum().item<int64_t>()==targets_t_.numel(), "CTC target size mismatch");
  int64_t input_lengths_size =""",
    )
    edits[file] = "#include <numeric>\n" + edits[file]

    hooks = "../cuda/detail/CUDAHooks.cpp"
    patch(hooks, "  return CUDNN_VERSION;", "  return cudnnGetVersion();")
    patch(
        hooks,
        '  oss << "  - CuDNN ";',
        '  oss << "  - TinyDNN (cuDNN compatibility) ";',
    )
    for feature in (
        "DilatedConvolutionWithCuDNN",
        "DepthwiseConvolutionWithCuDNN",
        "BFloat16ConvolutionWithCuDNNv8",
    ):
        marker = "bool CUDAHooks::supports" + feature + "() const {"
        patch(
            hooks,
            marker,
            marker + "\n  return false; // do not select vendor-only paths",
        )
    conv = "cudnn/ConvPlaceholders.cpp"
    patch(conv, '#include "bridge.h"', '#include "conv_extra.h"')
    patch(
        conv,
        "  return tinydnn::Conv(input,weight,padding,stride,dilation,groups).forward();",
        """  auto result=input.dim()==5 ?
        tinydnn::Volume(input,weight,padding,stride,dilation,groups).forward() :
        tinydnn::Conv(input,weight,padding,stride,dilation,groups).forward();
  return result.contiguous(tinydnn::layout(input,weight));""",
    )
    patch(
        conv,
        "  return tinydnn::Conv(input,weight,padding,stride,dilation,groups).backward(grad_output,output_mask);",
        """  if(input.dim()==5)return tinydnn::Volume(input,weight,padding,stride,dilation,groups).backward(grad_output,output_mask);
  return tinydnn::Conv(input,weight,padding,stride,dilation,groups).backward(grad_output,output_mask);""",
    )

    def body(name, replacement):
        start = edits[conv].index(" " + name + "(")
        left = edits[conv].index("{", start) + 1
        right = edits[conv].index("\n}", left)
        edits[conv] = edits[conv][:left] + "\n" + replacement + edits[conv][right:]

    body(
        "cudnn_convolution_transpose",
        """  c10::cuda::CUDAGuard guard(input.device());
  return tinydnn::transpose(input,weight,padding,output_padding,stride,dilation,groups);""",
    )
    body(
        "cudnn_convolution_transpose_backward",
        """  c10::cuda::CUDAGuard guard(input.device());
  tinydnn::Conv op(grad_output,weight,padding,stride,dilation,groups);
  Tensor dx,dw;
  if(output_mask[0])dx=op.forward();
  if(output_mask[1])dw=std::get<1>(op.backward(input,{false,true}));
  return {dx,dw};""",
    )
    body(
        "cudnn_convolution_relu",
        "  return tinydnn::fused(input_t,weight_t,bias_t,stride,padding,dilation,groups);",
    )
    body(
        "cudnn_convolution_add_relu",
        "  return tinydnn::fused(input_t,weight_t,bias_t,stride,padding,dilation,groups,z_t,alpha?alpha->toFloat():1.f);",
    )
    patch(
        conv,
        "REGISTER_CUDA_DISPATCH(cudnn_convolution_backward_stub,",
        "REGISTER_CUDA_DISPATCH(cudnn_convolution_transpose_backward_stub, &cudnn_convolution_transpose_backward)\nREGISTER_CUDA_DISPATCH(cudnn_convolution_backward_stub,",
    )
    patch(
        "Convolution.cpp",
        "  if (params.cudnn_enabled && !params.transposed && input.is_cuda() &&",
        """  if (params.cudnn_enabled && !params.deterministic && input.is_cuda() &&
      input.numel()>0 && weight.numel()>0 && weight.numel()<=INT_MAX &&
      (input.scalar_type()==kFloat || input.scalar_type()==kHalf || input.scalar_type()==kBFloat16)
      && !params.is_dilated()) {
    if(params.transposed && input.dim()==4 && weight.dim()==4 && !params.is_output_padding_big()
        && input.numel()<=(1LL<<25)/weight.size(2)/weight.size(3))
      return ConvBackend::CudnnTranspose;
    if(!params.transposed && input.dim()==5 && weight.dim()==5 &&
        input.numel()<=(1LL<<27)/weight.size(2)/weight.size(3)/weight.size(4))
      return ConvBackend::Cudnn;
  }
  if (params.cudnn_enabled && !params.transposed && input.is_cuda() &&""",
    )
    patch(
        "Convolution.cpp",
        "        backend_memory_format = cudnn_conv_suggest_memory_format(input, weight);",
        """        auto fmt=input.dim()==5?at::MemoryFormat::ChannelsLast3d:at::MemoryFormat::ChannelsLast;
        if(input.suggest_memory_format()==fmt||weight.suggest_memory_format()==fmt)backend_memory_format=fmt;""",
    )
    patch(
        "cudnn/BatchNorm.cpp",
        "  return tinydnn::Batch(input,weight).forward(bias_opt,running_mean_opt,running_var_opt,training,exponential_average_factor,epsilon);",
        """  auto result=tinydnn::Batch(input,weight).forward(bias_opt,running_mean_opt,running_var_opt,training,exponential_average_factor,epsilon);
  std::get<0>(result)=std::get<0>(result).contiguous(input.suggest_memory_format());
  return result;""",
    )
    patch(
        "RNN.cpp",
        "  return false; // locally packed per layer and direction",
        "  return detail::getCUDAHooks().compiledWithCuDNN();",
    )
    file = "cudnn/RNN.cpp"
    start = edits[file].index("  // returns flat weight_buf")
    end = edits[file].index("\n}", start)
    edits[file] = (
        edits[file][:start]
        + """  int64_t total=0;
  for(const auto& w:weight_arr)total+=w.numel();
  auto buffer=at::empty({total},weight_arr[0].options());
  int64_t offset=0;
  for(const auto& w:weight_arr){
    auto view=buffer.narrow(0,offset,w.numel()).view(w.sizes());
    view.copy_(w);
    auto shared=w;
    shared.set_(view);
    offset+=w.numel();
  }
  return buffer;"""
        + edits[file][end:]
    )

    # NVIDIA uses a different numeric version layout after 9.0. Keep the
    # implementation and declaration versions unambiguous in torch.__config__.
    patch(
        hooks,
        '  if (cudnnVersion != CUDNN_VERSION) {\n    oss << "    - Built with CuDNN ";\n    printCudnnStyleVersion(CUDNN_VERSION);\n    oss << "\\n";\n  }',
        '  oss << "    - cuDNN API headers " << CUDNN_MAJOR << "." << CUDNN_MINOR << "." << CUDNN_PATCHLEVEL << "\\n";',
    )
    file = "cudnn/LossCTC.cpp"
    patch(
        file,
        "  if (input_lengths.device().type() == at::kCPU) {\n    target_lengths_",
        "  if (target_lengths.device().type() == at::kCPU) {\n    target_lengths_",
    )
    patch(
        file,
        "  TORCH_CHECK(target_lengths_.sum()",
        """  input_lengths_=input_lengths_.contiguous();
  target_lengths_=target_lengths_.contiguous();
  TORCH_CHECK(target_lengths_.sum()""",
    )
    edits[file] = edits[file].replace(
        "log_probs.is_contiguous() && log_probs.numel()>0",
        "log_probs.is_contiguous() && log_probs.numel()>0 && log_probs.dim()==3 && log_probs.size(2)>1",
    )
