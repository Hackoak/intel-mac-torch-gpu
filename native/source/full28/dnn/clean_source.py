"""Apply the same operator edits to a separate source tree for a full compile."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from patches import binding_source, dropout_source, native_sources  # noqa: E402

root = here.parents[2] / "build/cache/torch28-full"
base = root / "src"
dest = root / "dnn/clean/src"
assert dest.is_dir() and not dest.samefile(base)
native = base / "aten/src/ATen/native"


def write(file, text):
    target = dest / file.relative_to(base)
    assert target.resolve().is_relative_to(dest.resolve())
    if not target.exists() or target.read_text() != text:
        target.write_text(text)


for name, text in native_sources(native).items():
    if name == "RNN.cpp":
        text = text.replace('#include "stacked.h"', '#include "sequence_bridge.h"')
        marker = "    if (at::cudnn_is_acceptable(data)"
        assert text.count(marker) == 1
        code = """    if(data.dim()==2 && tinydnn_stack::eligible(data,hx,Tensor(),_params,has_biases,num_layers,bidirectional)){
      constexpr int mode=std::string_view(#NAME)=="gru"?3:std::string_view(#NAME)=="rnn_relu"?0:1;
      auto local=tinydnn_stack::packed(mode,data,batch_sizes,hx,Tensor(),_params,has_biases,num_layers,dropout_p,train,bidirectional);
      return std::make_tuple(std::get<0>(local),std::get<1>(local));
    }"""
        text = text.replace(
            marker, (" " + chr(92) + "\n").join(code.splitlines() + [marker])
        )
        marker = "  if (at::cudnn_is_acceptable(data)"
        i = text.rindex(marker)
        text = (
            text[:i]
            + """  if(data.dim()==2 && tinydnn_stack::eligible(data,hx[0],hx[1],_params,has_biases,num_layers,bidirectional))
    return tinydnn_stack::packed(2,data,batch_sizes,hx[0],hx[1],_params,has_biases,num_layers,dropout_p,train,bidirectional);
"""
            + text[i:]
        )
        marker = "  if(tinydnn_stack::supported(_input,hx[0]"
        assert text.count(marker) == 1
        text = text.replace(
            marker,
            """  if(_input.dim()==3 && tinydnn_stack::eligible(_input,hx[0],hx[1],_params,has_biases,num_layers,bidirectional) && hx[1].size(2)>hx[0].size(2))
    return tinydnn_stack::projected(_input,hx[0],hx[1],_params,has_biases,num_layers,dropout_p,train,bidirectional,batch_first);
"""
            + marker,
        )
    if name in ("cudnn/ConvPlaceholders.cpp", "cudnn/BatchNorm.cpp"):
        assert text.count("#if !AT_CUDNN_ENABLED()") == 1
        text = text.replace(
            "#if !AT_CUDNN_ENABLED()", "#if defined(USE_TINYDNN) || !AT_CUDNN_ENABLED()"
        )
    write(native / name, text)
for name in ("Conv_v7", "Conv_v8"):
    file = native / f"cudnn/{name}.cpp"
    write(
        file,
        file.read_text().replace(
            "#if AT_CUDNN_ENABLED()",
            "#if AT_CUDNN_ENABLED() && !defined(USE_TINYDNN)",
            1,
        ),
    )
# P2.7 D-1: eager dropout runs PyTorch's own Philox kernel, as dropout inside a CUDA graph does, so the two agree
# (TinyDNN's cuDNN dropout stays reachable through the cuDNN API). dropout_source is the P2.6 routing, kept for
# reference by the staged-wheel path.
file = native / "cuda/Dropout.cu"
write(file, file.read_text())
file = base / "torch/csrc/cuda/shared/cudnn.cpp"
write(file, binding_source(file.read_text()))
# Keep local headers beside their translation units to avoid shadowing torch headers.
for subdir, names in [
    ("aten/src/ATen/native", ["stacked.h", "sequence_bridge.h"]),
    ("aten/src/ATen/native/cudnn", ["bridge.h", "conv_extra.h"]),
    ("aten/src/ATen/native/cuda", ["dropout.h"]),
    ("torch/csrc/cuda/shared", ["version.h"]),
]:
    for name in names:
        write(base / subdir / name, (here / name).read_text())

# Add the CUDA implementation to a translation unit already compiled by ATen.
for folder in ("cudnn", "transformers/cuda"):
    write(
        native / folder / "attention_params.h",
        (here / "attention_params.h").read_text(),
    )
    write(native / folder / "tiny_attention.h", (here / "attention.h").read_text())
write(
    native / "transformers/cuda/tiny_attention.cuh", (here / "attention.cu").read_text()
)
# Preserve standard right-aligned mask broadcasting and fully masked rows.
file = native / "transformers/attention.cpp"
text = file.read_text()
marker = "  validate_sdpa_input(query_, key, value, attn_mask_, dropout_p, is_causal, scale);"
assert text.count(marker) == 1
text = text.replace(marker, marker + "\n" + (here / "nested_attention.inc").read_text())
assert text.count("-65504.0") == 1
text = text.replace("-65504.0", "-std::numeric_limits<double>::infinity()")
write(
    file,
    "#include <ATen/ops/_nested_tensor_from_tensor_list.h>\n#include <ATen/ops/scaled_dot_product_attention.h>\n"
    + text,
)
for name in ("attention.cu", "attention_backward.cu"):
    file = native / "transformers/cuda" / name
    text = file.read_text()
    start = text.index("    if (attn_bias_.has_value()) {\n      const auto bias_dim")
    end = text.index("\n    }", start) + 6
    text = text[:start] + text[end:]
    if name == "attention.cu":
        text += '\n#include "tiny_attention.cuh"\n'
    write(file, text)
file = native / "transformers/cuda/sdp_utils.cpp"
marker = "bool can_use_cudnn_attention(const sdp_params& params, bool debug) {"
text = file.read_text()
assert text.count(marker) == 1
write(
    file,
    '#include "tiny_attention.h"\n'
    + text.replace(
        marker,
        marker
        + """
#ifdef USE_TINYDNN
  return check_runtime_disabled_cudnn(params,debug) && at::globalContext().userEnabledCuDNN() &&
         check_cudnn_deterministic(params,debug) && params.dropout>=0 && params.dropout<=1 &&
         tinydnn_sdp::supported(params.query,params.key,params.value,params.enable_gqa,params.attn_mask);
#endif
""",
    ),
)
file = native / "cudnn/MHA.cpp"
text = file.read_text().split("#else // AT_CUDNN_ENABLED")[0]
text = (
    text[: text.index("#if defined(USE_ROCM)")]
    + '#include "tiny_attention.h"\n'
    + text[text.index("namespace at {") :]
)
for suffix, code in [
    (
        "fprop",
        "tinydnn_sdp::launch(q,k,v,scaling_factor,is_causal,attn_bias,dropout_probability,dropoutseed,dropoutoffset,o,softmaxstats);",
    ),
    (
        "bprop",
        "auto saved=o, stats=softmaxstats; tinydnn_sdp::launch(q,k,v,scaling_factor,is_causal,attn_bias,dropout_probability,dropoutseed,dropoutoffset,saved,stats,dO,&dQ,&dK,&dV);",
    ),
]:
    start = text.index("{", text.index("void run_cudnn_SDP_" + suffix + "(")) + 1
    end = text.index("\n}", start)
    text = (
        text[:start]
        + """

  """
        + code
        + text[end:]
    )
write(
    file,
    text.replace(
        "PyTorch was not compiled with cuDNN Flash Attention enabled!",
        "TinyDNN does not support nested attention",
    ),
)

# PyTorch identifies generated sources by their build-directory prefix.
# Keep both paths lexical so the external-volume symlink does not break the
# match or change the source key used by set_source_files_properties.
file = base / "caffe2/CMakeLists.txt"
text = file.read_text()
old = 'get_filename_component(source_file "${source_file}" REALPATH)'
assert text.count(old) == 1
write(file, text.replace(old, old.replace("REALPATH", "ABSOLUTE")))
file = native / "cpu/ReducedPrecisionFloatGemvFastPathKernel.cpp"
write(file, file.read_text())

# Check the quantized pooling launch and release the descriptor on every exit.
file = native / "quantized/cudnn/Pooling.cpp"
text = file.read_text()
marker = "  AT_CUDNN_CHECK_WITH_SHAPES(cudnnCreatePoolingDescriptor(&poolingDesc));"
assert text.count(marker) == 1
text = text.replace(
    marker,
    marker
    + """
  struct PoolGuard {
    cudnnPoolingDescriptor_t desc;
    ~PoolGuard() { cudnnDestroyPoolingDescriptor(desc); }
  } guard{poolingDesc};""",
)
text = text.replace(
    "  cudnnPoolingForward(handle,", "  AT_CUDNN_CHECK(cudnnPoolingForward(handle,"
)
text = text.replace("qy.data_ptr<int8_t>());", "qy.data_ptr<int8_t>()));")
write(file, text)

# Quantized convolution shares upstream's parameter packing even when the
# ordinary convolution implementations are supplied by TinyDNN.
file = native / "cudnn/ConvShared.cpp"
text = file.read_text()
start = text.index("void setConvolutionParams(")
end = text.index("\n}", start) + 2
write(
    file,
    text[: text.index("#if AT_CUDNN_ENABLED()")]
    + "#include <ATen/native/cudnn/ConvShared.h>\nnamespace at::native {\n"
    + text[start:end]
    + "\n}\n",
)


# P2.7 27-H: torch.cuda.jiterator. The built-in ops keep their ahead-of-time kernels (AT_USE_JITERATOR() stays false in
# jit_macros.h, so nothing depends on runtime compilation); only the user API that compiles a kernel string through
# NVRTC is enabled, in the two translation units that implement and bind it.
JIT_ON = "#include <ATen/jit_macros.h>\n#undef AT_USE_JITERATOR\n#define AT_USE_JITERATOR() true  // the user API only (P2.7)\n"
for rel in ("aten/src/ATen/cuda/jiterator.cu", "torch/csrc/cuda/Module.cpp"):
    file = base / rel
    write(file, JIT_ON + file.read_text())

# P2.7 27-J: flash attention. Clang needs typename on the dependent MMA types nvcc accepts without it.
import re  # noqa: E402
flash = base / "third_party/flash-attention/csrc/flash_attn/src"
for file in sorted(flash.glob("*.h")):
    text = re.sub(r"<Kernel_traits::(TiledMma\w*)>", r"<typename Kernel_traits::\1>", file.read_text())
    write(file, text)
# Built without the target-wide USE_FLASH_ATTENTION (which would change every torch_cuda compile command): the flash
# kernels' object library is linked in and only the four sources that read the macro get it (TINYDNN_FLASH=ON).
file = base / "aten/src/ATen/CMakeLists.txt"
text = file.read_text()
old = "if(USE_FLASH_ATTENTION)\n  list(APPEND native_transformers_cuda_cpp ${native_flash_attn_api_cpp})"
assert text.count(old) == 1
write(file, text.replace(old, old.replace("if(USE_FLASH_ATTENTION)", "if(USE_FLASH_ATTENTION OR TINYDNN_FLASH)")))
file = base / "caffe2/CMakeLists.txt"
text = (dest / "caffe2/CMakeLists.txt").read_text()  # on top of the REALPATH -> ABSOLUTE edit written above
old = "  if(USE_MEM_EFF_ATTENTION)\n    target_compile_definitions(torch_cuda PRIVATE USE_MEM_EFF_ATTENTION)"
assert text.count(old) == 1
block = """  if(TINYDNN_FLASH AND NOT USE_FLASH_ATTENTION)
    target_sources(torch_cuda PRIVATE $<TARGET_OBJECTS:flash_attention>)
    set(tinydnn_flash_users
      ${PROJECT_SOURCE_DIR}/aten/src/ATen/native/transformers/cuda/attention.cu
      ${PROJECT_SOURCE_DIR}/aten/src/ATen/native/transformers/cuda/attention_backward.cu
      ${PROJECT_SOURCE_DIR}/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp
      ${PROJECT_SOURCE_DIR}/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
    set_property(SOURCE ${tinydnn_flash_users} APPEND PROPERTY COMPILE_DEFINITIONS
      USE_FLASH_ATTENTION FLASHATTENTION_DISABLE_ALIBI FLASHATTENTION_DISABLE_SOFTCAP FLASH_NAMESPACE=pytorch_flash UNFUSE_FMA)
    set_property(SOURCE ${tinydnn_flash_users} APPEND PROPERTY INCLUDE_DIRECTORIES
      ${PROJECT_SOURCE_DIR}/third_party/flash-attention/csrc
      ${PROJECT_SOURCE_DIR}/third_party/flash-attention/include
      ${PROJECT_SOURCE_DIR}/third_party/cutlass/include
      ${PROJECT_SOURCE_DIR}/third_party/flash-attention/csrc/flash_attn/src)
  endif()
"""
if "TINYDNN_FLASH AND NOT" not in text:
    write(file, text.replace(old, block + old))
