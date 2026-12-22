#pragma once
#include "bridge.h"
#include <ATen/ops/constant_pad_nd.h>
#include <ATen/ops/unfold_backward.h>
#include <ATen/ops/zeros.h>

namespace tinydnn {
inline MemoryFormat layout(const Tensor& x,const Tensor& w){
  auto fmt=x.dim()==5?MemoryFormat::ChannelsLast3d:MemoryFormat::ChannelsLast;
  // Use the filter layout for 2D output, including mixed input layouts.
  if (x.dim()==4) return w.suggest_memory_format();
  return x.suggest_memory_format()==fmt||w.suggest_memory_format()==fmt?fmt:MemoryFormat::Contiguous;
}

// Fold each depth window into the channel dimension. Groups stay contiguous.
// The adjoint of unfold adds contributions to overlapping depth planes.
struct Volume {
  Tensor windows, filters;
  int64_t n,c,d,h,w,k,step,pad,count,groups;
  IntArrayRef padding,stride,dilation;
  Volume(const Tensor& a,const Tensor& b,IntArrayRef p,IntArrayRef s,IntArrayRef dil,int64_t g)
      : groups(g),padding(p.slice(1)),stride(s.slice(1)),dilation(dil.slice(1)){
    TORCH_CHECK(a.dim()==5&&b.dim()==5&&p.size()==3&&s.size()==3&&dil.size()==3&&dil[0]==1&&s[0]>0&&p[0]>=0&&p[0]<=INT_MAX,"invalid depth geometry");
    n=a.size(0);c=a.size(1);d=a.size(2);h=a.size(3);w=a.size(4);k=b.size(2);
    step=s[0];pad=p[0];
    TORCH_CHECK(k>0&&d+2*pad>=k,"invalid depth window");
    auto padded=pad?at::constant_pad_nd(a,{0,0,0,0,pad,pad},0):a;
    auto u=padded.unfold(2,k,step);
    count=u.size(2);
    windows=u.permute({0,2,1,5,3,4}).reshape({n*count,c*k,h,w});
    filters=b.reshape({b.size(0),b.size(1)*k,b.size(3),b.size(4)});
  }
  Conv conv(){return Conv(windows,filters,padding,stride,dilation,groups);}
  Tensor forward(){
    auto y=conv().forward();
    return y.reshape({n,count,y.size(1),y.size(2),y.size(3)}).transpose(1,2);
  }
  std::tuple<Tensor,Tensor> backward(const Tensor& grad,std::array<bool,2> mask){
    auto dy=grad.transpose(1,2).reshape({n*count,grad.size(1),grad.size(3),grad.size(4)});
    auto [dx,dw]=conv().backward(dy,mask);
    if(mask[0]){
      auto du=dx.reshape({n,count,c,k,h,w}).permute({0,2,1,4,5,3});
      dx=at::unfold_backward(du,{n,c,d+2*pad,h,w},2,k,step).narrow(2,pad,d);
    }
    if(mask[1])dw=dw.reshape({filters.size(0),filters.size(1)/k,k,filters.size(2),filters.size(3)});
    return {dx,dw};
  }
};

inline Tensor transpose(const Tensor& a,const Tensor& w,IntArrayRef pad,IntArrayRef outPad,IntArrayRef stride,IntArrayRef dil,int64_t groups){
  TORCH_CHECK(a.dim()==4&&w.dim()==4&&pad.size()==2&&outPad.size()==2&&stride.size()==2&&dil.size()==2&&groups>0&&groups<=INT_MAX,"invalid transpose convolution");
  auto extent=[&](int i){
    TORCH_CHECK(stride[i]>0&&stride[i]<=INT_MAX&&dil[i]>0&&dil[i]<=INT_MAX&&pad[i]>=0&&pad[i]<=INT_MAX&&outPad[i]>=0&&outPad[i]<stride[i],"invalid output padding");
    int64_t value=(a.size(i+2)-1)*stride[i]-2*pad[i]+dil[i]*(w.size(i+2)-1)+outPad[i]+1;
    TORCH_CHECK(value>0&&value<=INT_MAX,"invalid output dimension");
    return value;
  };
  auto shape=at::empty({a.size(0),w.size(1)*groups,extent(0),extent(1)},a.options());
  auto result=Conv(shape,w,pad,stride,dil,groups).backward(a,{true,false});
  return std::get<0>(result).contiguous(layout(a,w));
}

inline Tensor fused(const Tensor& a,const Tensor& b,const std::optional<Tensor>& bias,
    IntArrayRef stride,IntArrayRef pad,IntArrayRef dil,int64_t groups,
    const Tensor& z={},float alpha=0){
  c10::cuda::CUDAGuard guard(a.device());
  Conv op(a,b,pad,stride,dil,groups);
  auto y=at::empty({op.n,op.k,op.r,op.s},a.options());
  Tensor offset=bias&&bias->defined()?bias->contiguous():at::zeros({op.k},a.options());
  TORCH_CHECK(offset.device()==a.device()&&offset.scalar_type()==a.scalar_type()&&offset.dim()==1&&offset.numel()==op.k,"invalid bias");
  Desc bd;
  check(cudnnSetTensor4dDescriptor(bd,CUDNN_TENSOR_NCHW,dtype(a),1,op.k,1,1));
  Resource<cudnnActivationDescriptor_t,cudnnCreateActivationDescriptor,cudnnDestroyActivationDescriptor> act;
  check(cudnnSetActivationDescriptor(act,CUDNN_ACTIVATION_RELU,CUDNN_PROPAGATE_NAN,0));
  Tensor residual;
  if(z.defined()){match(y,z);residual=z.contiguous();}
  check(cudnnConvolutionBiasActivationForward(op.h,&op.one,op.x,op.input.data_ptr(),
    op.w,op.weight.data_ptr(),op.c,op.forward_algo(),op.scratch(),op.bytes,
    &alpha,op.y,residual.defined()?residual.data_ptr():nullptr,bd,offset.data_ptr(),act,op.y,y.data_ptr()));
  // Singleton filter dimensions may obscure the format requested by the input.
  auto fmt = MemoryFormat::ChannelsLast;
  return y.contiguous(a.suggest_memory_format()==fmt || b.suggest_memory_format()==fmt
                      ? fmt : MemoryFormat::Contiguous);
}
} // namespace
