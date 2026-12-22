#pragma once
#include <ATen/Context.h>
#include <ATen/ops/_cudnn_rnn.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/dropout.h>
#include <ATen/ops/flip.h>
#include <c10/core/GradMode.h>

namespace at::native::tinydnn_stack {
inline bool supported(const Tensor& x,const Tensor& h,TensorList params,
                      int64_t layers,bool both,bool bias) {
  if(!x.is_cuda() || !at::globalContext().userEnabledCuDNN() ||
     x.dim()!=3 || h.dim()!=3 || !x.numel() || !h.numel() ||
     x.scalar_type()!=h.scalar_type() || x.device()!=h.device() ||
     !(x.scalar_type()==kFloat || x.scalar_type()==kHalf || x.scalar_type()==kBFloat16) ||
     layers<=0 || layers>INT_MAX/8 || h.size(0)!=layers*(both?2:1) ||
     params.size()!=size_t(h.size(0)*(bias?4:2)) ||
     x.numel()>INT_MAX || h.size(2)>INT_MAX/8/x.size(0)/x.size(1))return false;
  for(auto& t:params)if(t.scalar_type()!=x.scalar_type() || t.device()!=x.device())return false;
  return true;
}

// Each direction is a differentiable upstream _cudnn_rnn. Splitting the stack
// keeps state, parameter gradients and inter-layer dropout under ATen autograd.
inline std::tuple<Tensor,Tensor,Tensor> run(int mode,Tensor x,const Tensor& hx,
      const Tensor& cx,TensorList params,bool bias,int64_t layers,double dropout,
      bool train,bool both,bool batchFirst) {
  int directions=both?2:1, stride=bias?4:2;
  auto dtype=x.scalar_type();
  if(batchFirst)x=x.transpose(0,1);
  TORCH_CHECK(hx.size(1)==x.size(1),"RNN batch dimension mismatch");
  auto H=hx.size(2);
  auto gates=mode==2?4:mode==3?3:1;
  std::vector<Tensor> hidden,cells;
  x=x.to(kFloat);
  for(int64_t layer=0;layer<layers;layer++){
    std::vector<Tensor> outputs;
    for(int dir=0;dir<directions;dir++){
      int64_t index=layer*directions+dir;
      std::vector<Tensor> weights;
      for(int j=0;j<stride;j++){
        const auto& w=params[index*stride+j];
        TORCH_CHECK(w.dim()==(j<2?2:1) && w.size(0)==gates*H &&
          (j>=2||w.size(1)==(j==0?x.size(2):H)),"RNN weight dimensions mismatch");
        weights.push_back(w.to(kFloat).contiguous());
      }
      auto state=hx.narrow(0,index,1).to(kFloat).contiguous();
      std::optional<Tensor> cell;
      if(cx.defined())cell=cx.narrow(0,index,1).to(kFloat).contiguous();
      auto input=dir?at::flip(x,{0}):x.contiguous();
      std::optional<Tensor> packed;
      if(bias && dtype==kFloat){
        int64_t total=0;
        bool contiguous=true;
        for(const auto& w:weights){
          contiguous&=w.is_alias_of(weights[0]) && w.storage_offset()==weights[0].storage_offset()+total;
          total+=w.numel();
        }
        if(contiguous)packed=weights[0].detach().as_strided({total},{1});
        else TORCH_WARN_ONCE("RNN module weights are not part of single contiguous chunk of memory. TinyDNN will repack this direction.");
      }
      auto result=at::_cudnn_rnn(input,weights,stride,packed,state,cell,
          mode,H,0,1,false,0.0,train||c10::GradMode::is_enabled(),false,
          {},std::nullopt);
      auto y=std::get<0>(result);
      outputs.push_back(dir?at::flip(y,{0}):y);
      hidden.push_back(std::get<1>(result));
      if(cell)cells.push_back(std::get<2>(result));
    }
    x=both?at::cat(outputs,2):outputs.front();
    if(layer+1<layers && train && dropout>0)x=at::dropout(x,dropout,true);
  }
  return { (batchFirst?x.transpose(0,1):x).to(dtype), at::cat(hidden,0).to(dtype),
           cells.empty()?Tensor():at::cat(cells,0).to(dtype) };
}
} // namespace
