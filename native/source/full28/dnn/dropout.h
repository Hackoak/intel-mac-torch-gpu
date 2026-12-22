#pragma once
#include <ATen/Context.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/record_function.h>
#include <ATen/cudnn/Handle.h>
#include <ATen/cuda/Exceptions.h>

namespace at::native {
inline std::tuple<Tensor,Tensor> localDropout(const Tensor& x, float p, CUDAGeneratorImpl* gen){
  RECORD_FUNCTION("tinydnn::dropout",std::vector<c10::IValue>());
  auto h=getCudnnHandle();
  auto y=at::empty_like(x);
  auto mask=at::empty_like(x,x.options().dtype(kBool));
  size_t bytes=0;
  AT_CUDNN_CHECK(cudnnDropoutGetStatesSize(h,&bytes));
  auto state=at::empty({static_cast<int64_t>(bytes)},x.options().dtype(kByte));
  uint64_t seed;
  {
    std::lock_guard<std::mutex> lock(gen->mutex_);
    auto rng=gen->philox_engine_inputs(x.numel());
    seed=rng.first+0x9e3779b97f4a7c15ULL*rng.second;
  }
  struct Resources {
    cudnnDropoutDescriptor_t drop=nullptr;
    cudnnTensorDescriptor_t desc=nullptr;
    ~Resources(){
      if(drop)cudnnDestroyDropoutDescriptor(drop);
      if(desc)cudnnDestroyTensorDescriptor(desc);
    }
  } r;
  AT_CUDNN_CHECK(cudnnCreateDropoutDescriptor(&r.drop));
  AT_CUDNN_CHECK(cudnnCreateTensorDescriptor(&r.desc));
  AT_CUDNN_CHECK(cudnnSetDropoutDescriptor(r.drop,h,p,state.data_ptr(),bytes,seed));
  AT_CUDNN_CHECK(cudnnSetTensor4dDescriptor(r.desc,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,1,1,1,x.numel()));
  AT_CUDNN_CHECK(cudnnDropoutForward(h,r.drop,r.desc,x.const_data_ptr(),r.desc,y.data_ptr(),mask.data_ptr(),mask.nbytes()));
  return {y,mask};
}
}
