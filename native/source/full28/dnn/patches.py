from dispatch import extend


def native_sources(native):
    edits = {}

    def patch(file, old, new):
        original = edits.get(file) or (native / file).read_text()
        if original.count(old) != 1:
            raise ValueError((file, old, original.count(old)))
        edits[file] = original.replace(old, new)

    # Restrict automatic routing to supported shapes. Register TinyDNN through the CUDA hooks separately.
    patch(
        "Convolution.cpp",
        "  if (params.is_depthwise(input, weight)) {",
        """
  if (params.cudnn_enabled && !params.transposed && input.is_cuda() &&
      input.dim()==4 && weight.dim()==4 && input.numel()>0 && input.numel() <= INT_MAX &&
      weight.numel()>0 && weight.numel()<=INT_MAX &&
      (input.scalar_type()==kFloat || input.scalar_type()==kHalf || input.scalar_type()==kBFloat16)
      && !params.is_depthwise(input,weight) && !params.deterministic &&
      !params.is_dilated() && input.numel() <= (1LL<<27)/weight.size(2)/weight.size(3)
      && weight.size(0) <= (1LL<<27)/(input.size(0)*input.size(2)*input.size(3))) {
    return ConvBackend::Cudnn;
  }
  if (params.is_depthwise(input, weight)) {""",
    )
    patch(
        "Normalization.cpp",
        "  bool cudnn_enabled = ctx.userEnabledCuDNN();",
        """  bool cudnn_enabled = ctx.userEnabledCuDNN();
  if (cudnn_enabled && input.is_cuda() && input.dim()==4 && input.numel()>0 &&
      input.numel()<=INT_MAX && (input.scalar_type()==kFloat ||
      input.scalar_type()==kHalf || input.scalar_type()==kBFloat16) &&
      weight.defined() && bias.defined() && bias.is_contiguous() && weight.scalar_type()==kFloat &&
      bias.scalar_type()==kFloat && running_mean.defined() && running_var.defined() &&
      running_mean.scalar_type()==kFloat && running_var.scalar_type()==kFloat &&
      running_mean.is_contiguous() && running_var.is_contiguous() && eps>=1e-5) {
    return BatchNormBackend::Cudnn;
  }""",
    )
    conv = "cudnn/ConvPlaceholders.cpp"
    bn = "cudnn/BatchNorm.cpp"
    for file in [conv, bn]:
        patch(
            file,
            "#define TORCH_ASSERT_ONLY_METHOD_OPERATORS",
            '#define TORCH_ASSERT_ONLY_METHOD_OPERATORS\n#include "bridge.h"',
        )
    patch(
        conv,
        '  TORCH_CHECK(false, "cudnn_convolution: ATen not compiled with cuDNN support");',
        """  c10::cuda::CUDAGuard guard(input.device());
  return tinydnn::Conv(input,weight,padding,stride,dilation,groups).forward();""",
    )
    patch(
        conv,
        '  TORCH_CHECK(\n      false, "cudnn_convolution_out: ATen not compiled with cuDNN support");',
        """  auto tmp=at::native::cudnn_convolution(input_t,weight_t,padding,stride,dilation,groups,benchmark,deterministic,allow_tf32);
  return output_t.resize_(tmp.sizes()).copy_(tmp);""",
    )
    patch(
        conv,
        '  TORCH_CHECK(\n      false,\n      "cudnn_convolution_backward: ATen not compiled with cuDNN support");',
        """  c10::cuda::CUDAGuard guard(input.device());
  return tinydnn::Conv(input,weight,padding,stride,dilation,groups).backward(grad_output,output_mask);""",
    )
    patch(
        conv,
        "#endif // AT_CUDNN_ENABLED",
        """REGISTER_CUDA_DISPATCH(cudnn_convolution_backward_stub, &cudnn_convolution_backward)
#endif // AT_CUDNN_ENABLED""",
    )
    patch(
        bn,
        '  TORCH_CHECK(false, "cudnn_batch_norm: ATen not compiled with cuDNN support");',
        """  c10::cuda::CUDAGuard guard(input.device());
  return tinydnn::Batch(input,weight).forward(bias_opt,running_mean_opt,running_var_opt,training,exponential_average_factor,epsilon);""",
    )
    patch(
        bn,
        '  TORCH_CHECK(\n      false, "cudnn_batch_norm_backward: ATen not compiled with cuDNN support");',
        """  c10::cuda::CUDAGuard guard(input.device());
  return tinydnn::Batch(input,weight).backward(grad_output,save_mean_opt,save_var_opt,epsilon);""",
    )
    patch(
        bn,
        '  TORCH_CHECK(\n      false,\n      "_get_cudnn_batch_norm_reserve_space_size: ATen not compiled with cuDNN support");',
        "  return 0;",
    )

    extend(native, edits, patch)
    return edits


def binding_source(text):
    # The compile version is the implementation we link. The 9.x headers
    # supply function declarations only. Keep Python's ABI check intact.
    text = text.replace(
        "#include <cudnn.h>", '#include <cudnn.h>\n#include "version.h"'
    )
    old = "version_tuple(CUDNN_MAJOR, CUDNN_MINOR, CUDNN_PATCHLEVEL)"
    assert text.count(old) == 1
    text = text.replace(
        old,
        "version_tuple(tinydnn_version::major,tinydnn_version::minor,tinydnn_version::patch)",
    )
    text = text.replace(
        'cudnn.attr("is_cuda") = true;',
        """cudnn.attr("is_cuda") = true;
  cudnn.attr("implementation") = "TinyDNN";
  cudnn.attr("header_version") = CUDNN_VERSION;""",
    ).replace("libcudnn.so bindings", "TinyDNN local cuDNN compatibility bindings")
    return text


def dropout_source(source):
    text = source.read_text().replace(
        "namespace at::native {", '#include "dropout.h"\nnamespace at::native {', 1
    )
    old = "  double p1m = 1. - p;"
    assert text.count(old) == 1
    text = text.replace(
        old,
        """  if(at::globalContext().userEnabledCuDNN() && self.scalar_type()==kFloat &&
     !self.is_nested() && self.is_contiguous() && self.numel()>=256 && self.numel()<=INT_MAX &&
     float(p)>0 && float(p)<1 && at::cuda::currentStreamCaptureStatus()==at::cuda::CaptureStatus::None)
    return localDropout(self,float(p),gen);
"""
        + old,
    )
    return text
