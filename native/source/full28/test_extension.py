import os, torch
from torch.utils.cpp_extension import load_inline
cuda_src = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
__global__ void axpb(const float* x, float* y, float a, float b, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + b;
}
torch::Tensor affine(torch::Tensor x, double a, double b) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat && x.is_contiguous());
  auto y = torch::empty_like(x);
  int64_t n = x.numel();
  axpb<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), y.data_ptr<float>(), (float)a, (float)b, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
'''
cpp_src = "torch::Tensor affine(torch::Tensor x, double a, double b);"
mod = load_inline(name="affine_ext", cpp_sources=cpp_src, cuda_sources=cuda_src, functions=["affine"], verbose=False,
                  build_directory=os.environ["EXT_BUILD"])
x = torch.randn(100003, device="cuda")
y = mod.affine(x, 2.5, -1.0)
e = (y.cpu() - (2.5 * x.cpu() - 1.0)).abs().max().item()
print(("PASS" if e < 1e-5 else "FAIL"), f"load_inline CUDA kernel, max error {e:.2e}")
