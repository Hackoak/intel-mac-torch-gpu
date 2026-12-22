#include "internal.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {
template <class T> __device__ void store(T *p, float v, float a, float b) {
  *p = T(a * v + (b == 0.f ? 0.f : b * float(*p)));
}

#include "direct.cuh"
#include "transforms.cuh"

// Column-major matrices per group. Fold batch and output pixels together
// so the filter gradient reduces over all examples in a single FP32 GEMM.
template <class T, bool backward>
__global__ void patches(Plan p, const T *src, T *dest, float alpha,
                        float beta) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto x = p.x;
  auto w = p.w;
  auto y = p.y;
  auto d = p.conv;
  if constexpr (!backward) {
    if (i >= p.rows * p.cols * d.groups)
      return;
    int k = i / p.rows, m = i % p.rows;
    int r = (m / y.w % y.h) * d.sh - d.ph + (k / w.w % w.h) * d.dh;
    int s = (m % y.w) * d.sw - d.pw + (k % w.w) * d.dw;
    int n = m / (y.w * y.h), c = k / (w.h * w.w);
    dest[i] = (r >= 0 && r < x.h && s >= 0 && s < x.w)
                  ? src[((n * x.c + c) * x.h + r) * x.w + s]
                  : T(0.f);
  } else {
    if (i >= x.n * x.c * x.h * x.w)
      return;
    int n = i / (x.c * x.h * x.w), c = i / (x.h * x.w) % x.c;
    int r = i / x.w % x.h + d.ph, s = i % x.w + d.pw;
    float sum = 0;
    for (int a = 0; a < w.h; ++a)
      for (int b = 0; b < w.w; ++b) {
        int h = r - a * d.dh, j = s - b * d.dw;
        if (h < 0 || j < 0 || h % d.sh || j % d.sw || h / d.sh >= y.h ||
            j / d.sw >= y.w)
          continue;
        int m = (n * y.h + h / d.sh) * y.w + j / d.sw;
        sum += float(src[((c * w.h + a) * w.w + b) * p.rows + m]);
      }
    store(dest + i, sum, alpha, beta);
  }
}
template <class T, bool unpack>
__global__ void layout(Plan p, const T *src, T *dest, float a, float b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.rows * p.y.c)
    return;
  int plane = p.y.h * p.y.w;
  int j =
      (i / plane % p.y.c) * p.rows + i / (plane * p.y.c) * plane + i % plane;
  if constexpr (unpack)
    store(dest + i, float(src[j]), a, b);
  else
    dest[j] = src[i];
}

int grid(int n) { return (n - 1) / 256 + 1; }
// Avoid the im2col and BLAS round trip for a single input and output plane.
template<class T>
__global__ void planeConv(Plan p,const T* x,const T* w,T* y,float alpha,float beta){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=p.rows)return;
  int n=i/p.y.w/p.y.h;
  int h=(i/p.y.w%p.y.h)*p.conv.sh-p.conv.ph;
  int j=(i%p.y.w)*p.conv.sw-p.conv.pw;
  float sum=0;
  for(int r=0;r<p.w.h;r++){
    int a=h+r*p.conv.dh;
    if(a<0||a>=p.x.h)continue;
    for(int c=0;c<p.w.w;c++){
      int b=j+c*p.conv.dw;
      if(b>=0&&b<p.x.w)
        sum+=float(x[(n*p.x.h+a)*p.x.w+b])*float(w[r*p.w.w+c]);
    }
  }
  store(y+i,sum,alpha,beta);
}
template <class T>
cudnnStatus_t execute(Op op, cudnnHandle_t h, Plan p, const void *lhs,
                      const void *rhs, void *dest, void *workspace, float alpha,
                      float beta) {
  auto stream = h->stream;
  int m = p.rows, k = p.cols, n = p.channels, groups = p.conv.groups;
  if(!workspace){
    auto shape=op==Forward?p.y:(op==Data?p.x:p.w);
    directConv<T><<<grid(shape.n*shape.c*shape.h*shape.w),256,0,stream>>>(
        op,p,(const T*)lhs,(const T*)rhs,(T*)dest,alpha,beta);
    return cudaGetLastError()==cudaSuccess?CUDNN_STATUS_SUCCESS:CUDNN_STATUS_EXECUTION_FAILED;
  }
  if(op==Forward && p.x.c==1 && p.y.c==1 && p.cols<=49){
    planeConv<T><<<grid(m),256,0,stream>>>(p,(const T*)lhs,(const T*)rhs,(T*)dest,alpha,beta);
    return cudaGetLastError()==cudaSuccess?CUDNN_STATUS_SUCCESS:CUDNN_STATUS_EXECUTION_FAILED;
  }
  T *col = (T *)workspace;
  T *packed = col + ((size_t(m) * k * groups + 127) / 128 * 128);
  if (op != Data)
    patches<T, false><<<grid(m * k * groups), 256, 0, stream>>>(
        p, (const T *)lhs, col, 0, 0);
  if (op != Forward)
    layout<T, false><<<grid(m * n * groups), 256, 0, stream>>>(
        p, (const T *)rhs, packed, 0, 0);
  cudaDataType_t t = sizeof(T) == 4                ? CUDA_R_32F
                     : p.x.type == CUDNN_DATA_HALF ? CUDA_R_16F
                                                   : CUDA_R_16BF;
  float one = 1, zero = 0;
  for (int g = 0; g < groups; g++) {
    auto a = col + g * m * k;
    auto b = packed + g * m * n;
    const T *weight =
        op == Filter
            ? nullptr
            : static_cast<const T *>(op == Forward ? rhs : lhs) + g * k * n;
    auto status =
        op == Forward ? cublasGemmEx(h->blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                     &one, a, t, m, weight, t, k, &zero, b, t,
                                     m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
        : op == Data
            ? cublasGemmEx(h->blas, CUBLAS_OP_N, CUBLAS_OP_T, m, k, n, &one, b,
                           t, m, weight, t, k, &zero, a, t, m,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
            : cublasGemmEx(h->blas, CUBLAS_OP_T, CUBLAS_OP_N, k, n, m, &alpha,
                           a, t, m, b, t, m, &beta, (T *)dest + g * k * n, t, k,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
      return CUDNN_STATUS_EXECUTION_FAILED;
  }
  if (op == Forward)
    layout<T, true><<<grid(m * n * groups), 256, 0, stream>>>(
        p, packed, (T *)dest, alpha, beta);
  if (op == Data)
    patches<T, true><<<grid(p.x.n * p.x.c * p.x.h * p.x.w), 256, 0, stream>>>(
        p, col, (T *)dest, alpha, beta);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}

__device__ float reduce(float v, float *s) {
  int i = threadIdx.x;
  __syncthreads();
  s[i] = v;
  __syncthreads();
  for (int j = 128; j; j /= 2) {
    if (i < j)
      s[i] += s[i + j];
    __syncthreads();
  }
  return s[0];
}

// Spatial normalization. Population variance normalizes the batch, while
// the running estimate uses the unbiased correction.
template <class T> __global__ void norm_kernel(Norm mode, BN p) {
  __shared__ float scratch[256];
  int c = blockIdx.x, t = threadIdx.x, plane = p.x.h * p.x.w,
      count = plane * p.x.n;
  auto index = [&](int i) {
    return (i / plane * p.x.c + c) * plane + i % plane;
  };
  auto x = (const T *)p.input;
  auto y = (T *)p.output;
  auto dy = (const T *)p.dy;
  if (mode == Bias) {
    float sum = 0;
    for (int i = t; i < count; i += 256)
      sum += float(dy[index(i)]);
    sum = reduce(sum, scratch);
    if (!t)
      store(y + c, sum, p.alpha, p.beta);
    return;
  }
  float mean, inv;
  if (mode == Train) {
    float sum = 0;
    for (int i = t; i < count; i += 256)
      sum += float(x[index(i)]);
    mean = reduce(sum, scratch) / count;
    float sq = 0;
    for (int i = t; i < count; i += 256) {
      float z = float(x[index(i)]) - mean;
      sq += z * z;
    }
    float var = reduce(sq, scratch) / count;
    inv = rsqrtf(var + p.eps);
    if (!t) {
      if (p.running_mean) {
        store(p.running_mean + c, mean, p.factor, 1 - p.factor);
        store(p.running_var + c, var * count / (count - 1), p.factor,
              1 - p.factor);
      }
      if (p.save_mean) {
        p.save_mean[c] = mean;
        p.save_inv[c] = inv;
      }
    }
  } else {
    mean = p.mean[c];
    inv = mode == Grad ? p.inv[c] : rsqrtf(p.inv[c] + p.eps);
  }
  float scale = p.scale[c];
  if (mode == Grad) {
    float db = 0, ds = 0;
    for (int i = t; i < count; i += 256) {
      int j = index(i);
      float g = p.mask && !p.mask[j] ? 0.f : float(dy[j]);
      db += g;
      ds += g * (float(x[j]) - mean) * inv;
    }
    db = reduce(db, scratch);
    ds = reduce(ds, scratch);
    if (!t) {
      store(p.dscale + c, ds, p.pa, p.pb);
      store(p.dbias + c, db, p.pa, p.pb);
    }
    for (int i = t; i < count; i += 256) {
      int j = index(i);
      float z = (float(x[j]) - mean) * inv;
      float g = p.mask && !p.mask[j] ? 0.f : float(dy[j]);
      if (p.dz) store((T*)p.dz+j,g,p.alpha,p.beta);
      store(y + j, scale * inv * (g - (db + ds * z) / count),
            p.alpha, p.beta);
    }
  } else {
    for (int i = t; i < count; i += 256) {
      int j = index(i);
      float u = (float(x[j]) - mean) * inv * scale + p.bias[c];
      if (p.residual) u += float(((const T*)p.residual)[j]);
      if (p.mask) {
        bool active = !p.relu || u>0 || (p.propagate && isnan(u));
        p.mask[j] = active;
        if(!active) u=0;
      }
      store(y + j, u, p.alpha, p.beta);
    }
  }
}
} // namespace
cudnnStatus_t normalize(Norm mode, cudnnHandle_t h, BN p) {
  if (p.x.type == CUDNN_DATA_FLOAT)
    norm_kernel<float><<<p.x.c, 256, 0, h->stream>>>(mode, p);
  else if (p.x.type == CUDNN_DATA_HALF)
    norm_kernel<__half><<<p.x.c, 256, 0, h->stream>>>(mode, p);
  else
    norm_kernel<__nv_bfloat16><<<p.x.c, 256, 0, h->stream>>>(mode, p);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
cudnnStatus_t convolution(Op op, cudnnHandle_t h, Plan p, const void *a,
                          const void *b, void *c, void *ws, float alpha,
                          float beta) {
  if (p.x.type == CUDNN_DATA_FLOAT)
    return execute<float>(op, h, p, a, b, c, ws, alpha, beta);
  if (p.x.type == CUDNN_DATA_HALF)
    return execute<__half>(op, h, p, a, b, c, ws, alpha, beta);
  return execute<__nv_bfloat16>(op, h, p, a, b, c, ws, alpha, beta);
}

namespace {
__device__ float coordinate(int i, int n) {
  return n == 1 ? 0.f : 2.f * i / (n - 1) - 1.f;
}

__global__ void affineKernel(Shape s, const float *src, float *dst,
                             bool backward) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int area = s.h * s.w;
  if (backward) {
    if (i >= 6 * s.n)
      return;
    float sum = 0;
    for (int j = 0; j < area; j++) {
      float v = i % 3 == 0   ? coordinate(j % s.w, s.w)
                : i % 3 == 1 ? coordinate(j / s.w, s.h)
                             : 1.f;
      sum += src[2 * ((i / 6) * area + j) + i % 6 / 3] * v;
    }
    dst[i] = sum;
  } else {
    if (i >= 2 * s.n * area)
      return;
    int j = i / 2 % area;
    auto t = src + 6 * (i / 2 / area) + 3 * (i % 2);
    dst[i] = t[0] * coordinate(j % s.w, s.w) + t[1] * coordinate(j / s.w, s.h) +
             t[2];
  }
}

__global__ void scaleGrad(float *dx, int n, float b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    dx[i] = b == 0 ? 0 : b * dx[i];
}

// One thread per output pixel. Accumulate the two grid derivatives across
// channels.
__global__ void bilinear(Sample p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int area = p.y.h * p.y.w;
  if (i >= p.y.n * area)
    return;
  float x = (p.grid[2 * i] + 1) * (p.x.w - 1) * .5f;
  float y = (p.grid[2 * i + 1] + 1) * (p.x.h - 1) * .5f;
  bool inside = x >= -1 && x < p.x.w && y >= -1 && y < p.x.h;
  int u = inside ? int(floorf(x)) : 0, v = inside ? int(floorf(y)) : 0;
  float gx = 0, gy = 0;
  for (int c = 0; c < p.x.c; c++) {
    int plane = (i / area) * p.x.c + c, j = plane * area + i % area;
    float sum = 0;
    if (inside)
      for (int r = 0; r < 2; r++)
        for (int k = 0; k < 2; k++) {
          if (u + k < 0 || u + k >= p.x.w || v + r < 0 || v + r >= p.x.h)
            continue;
          int idx = (plane * p.x.h + v + r) * p.x.w + u + k;
          float wx = k ? x - u : 1 - (x - u), wy = r ? y - v : 1 - (y - v);
          if (p.dy) {
            float d = p.dy[j];
            atomicAdd(p.out + idx, p.a * d * wx * wy);
            gx += d * p.src[idx] * (k ? wy : -wy);
            gy += d * p.src[idx] * (r ? wx : -wx);
          } else
            sum += p.src[idx] * wx * wy;
        }
    if (!p.dy)
      store(p.out + j, sum, p.a, p.b);
  }
  if (p.dy) {
    store(p.dg + 2 * i, gx * (p.x.w - 1) * .5f, p.ag, p.bg);
    store(p.dg + 2 * i + 1, gy * (p.x.h - 1) * .5f, p.ag, p.bg);
  }
}

template <class T>
__global__ void post(Shape s, cudnnActivationStruct act, const T *bias, float a,
                     const T *z, T *dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= s.n * s.c * s.h * s.w)
    return;
  float v = float(dst[i]) + float(bias[i / (s.h * s.w) % s.c]);
  if (a != 0)
    v += a * float(z[i]);
  if (act.mode == CUDNN_ACTIVATION_RELU &&
      (v < 0 || (isnan(v) && act.nan == CUDNN_NOT_PROPAGATE_NAN)))
    v = 0;
  dst[i] = T(v);
}
} // namespace
cudnnStatus_t affine(cudnnHandle_t h, Shape s, const void *src, void *dst,
                     bool back) {
  affineKernel<<<grid(back ? s.n * 6 : s.n * s.h * s.w * 2), 256, 0,
                 h->stream>>>(s, (const float *)src, (float *)dst, back);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
cudnnStatus_t sample(cudnnHandle_t h, Sample p) {
  if (p.dy) {
    int n = p.x.n * p.x.c * p.x.h * p.x.w;
    scaleGrad<<<grid(n), 256, 0, h->stream>>>(p.out, n, p.b);
    if (cudaGetLastError() != cudaSuccess)
      return CUDNN_STATUS_EXECUTION_FAILED;
  }
  bilinear<<<grid(p.y.n * p.y.h * p.y.w), 256, 0, h->stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
cudnnStatus_t activate(cudnnHandle_t h, Shape s, cudnnActivationStruct act,
                       const void *b, float a, const void *z, void *y) {
  int blocks = grid(s.n * s.c * s.h * s.w);
#define POST(T)                                                                \
  post<<<blocks, 256, 0, h->stream>>>(s, act, (const T *)b, a, (const T *)z,   \
                                      (T *)y)
  if (s.type == CUDNN_DATA_FLOAT)
    POST(float);
  else if (s.type == CUDNN_DATA_HALF)
    POST(__half);
  else
    POST(__nv_bfloat16);
#undef POST
  return cudaGetLastError() == cudaSuccess ? CUDNN_STATUS_SUCCESS
                                           : CUDNN_STATUS_EXECUTION_FAILED;
}
#include "sequence.cuh"
#include "recurrent.cuh"

namespace {
template<class T>
__global__ void pointwiseKernel(Pointwise p,const T* x,const T* b,T* y) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=p.out.n*p.out.c*p.out.h*p.out.w)return;
  if(p.mode==tinyMatmul){
    int col=i%p.out.w, row=i/p.out.w%p.out.h;
    int batch=i/p.out.w/p.out.h, c=batch%p.out.c, n=batch/p.out.c;
    int left=((n%p.x.n*p.x.c+c%p.x.c)*p.x.h+row)*p.x.w;
    int right=(n%p.b.n*p.b.c+c%p.b.c)*p.b.h*p.b.w+col;
    float sum=0;
    for(int j=0;j<p.x.w;j++) sum+=float(x[left+j])*float(b[right+j*p.b.w]);
    y[i]=T(sum);
    return;
  }
  if(p.mode>=tinySum){
    // Reduce every axis where the output extent is 1 and the input's is not.
    auto o=p.out; auto s=p.x;
    int w=i%o.w,h=i/o.w%o.h,c=i/o.w/o.h%o.c,n=i/o.w/o.h/o.c;
    int rn=o.n==s.n?1:s.n, rc=o.c==s.c?1:s.c, rh=o.h==s.h?1:s.h, rw=o.w==s.w?1:s.w;
    float sum=p.mode==tinyMax?-INFINITY:0.f;
    for(int a=0;a<rn;a++) for(int b=0;b<rc;b++) for(int r=0;r<rh;r++) for(int q=0;q<rw;q++){
      int j=(((rn>1?a:n)*s.c+(rc>1?b:c))*s.h+(rh>1?r:h))*s.w+(rw>1?q:w);
      float v=float(x[j]);
      if(p.mode==tinyMax) { if(v>sum || isnan(v))sum=v; }
      else sum+=v;
    }
    y[i]=T(p.mode==tinyMean?sum/(rn*rc*rh*rw):sum);
    return;
  }
  float value=p.alpha*float(x[i]);
  if(p.mode==CUDNN_POINTWISE_RELU_FWD) {
    if(value<0)value=0;
  } else if(p.mode==CUDNN_POINTWISE_EXP)value=expf(value);
  else if(p.mode==CUDNN_POINTWISE_SQRT)value=sqrtf(value);
  else if(p.mode==CUDNN_POINTWISE_TANH_FWD)value=tanhf(value);
  else if(p.mode==CUDNN_POINTWISE_SIGMOID_FWD)value=1.f/(1.f+expf(-value));
  else if(p.mode==CUDNN_POINTWISE_GELU_FWD)value=.5f*value*(1.f+erff(value*.70710678118f));
  else if(b) {
    int w=i%p.x.w,h=(i/p.x.w)%p.x.h,c=(i/p.x.w/p.x.h)%p.x.c,n=i/p.x.w/p.x.h/p.x.c;
    int j=(((n%p.b.n)*p.b.c+c%p.b.c)*p.b.h+h%p.b.h)*p.b.w+w%p.b.w;
    float rhs=p.scale*float(b[j]);
    if(p.mode==CUDNN_POINTWISE_ADD)value+=rhs;
    else if(p.mode==CUDNN_POINTWISE_SUB)value-=rhs;
    else if(p.mode==CUDNN_POINTWISE_DIV)value/=rhs;
    else value*=rhs;
  }
  y[i]=T(value);
}
}
cudnnStatus_t pointwise(cudnnHandle_t h,Pointwise p,const void*x,const void*b,void*y){
  int blocks=grid(p.out.n*p.out.c*p.out.h*p.out.w);
#define RUN_PW(T) pointwiseKernel<<<blocks,256,0,h->stream>>>(p,(const T*)x,(const T*)b,(T*)y)
  if(p.x.type==CUDNN_DATA_FLOAT) RUN_PW(float);
  else if(p.x.type==CUDNN_DATA_HALF) RUN_PW(__half);
  else RUN_PW(__nv_bfloat16);
#undef RUN_PW
  return cudaGetLastError()==cudaSuccess?CUDNN_STATUS_SUCCESS:CUDNN_STATUS_EXECUTION_FAILED;
}

namespace {
__global__ void maxInt8(cudnnPoolingStruct p,Shape x,Shape y,bool xl,bool yl,
    const signed char* src,signed char* dst) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=y.n*y.c*y.h*y.w)return;
  int n=i/y.w/y.h/y.c,c=i/y.w/y.h%y.c;
  long long top=1LL*(i/y.w%y.h)*p.sh-p.ph,left=1LL*(i%y.w)*p.sw-p.pw;
  int best=-128;
  for(int r=top<0?0:int(top);r<x.h&&r<top+p.kh;++r)
    for(int s=left<0?0:int(left);s<x.w&&s<left+p.kw;++s){
      int pos=xl?((n*x.h+r)*x.w+s)*x.c+c:((n*x.c+c)*x.h+r)*x.w+s;
      best=max(best,int(src[pos]));
    }
  dst[yl?(n*y.h*y.w+i%(y.h*y.w))*y.c+c:i]=best;
}
}
cudnnStatus_t poolMax(cudaStream_t stream,cudnnPoolingStruct p,Shape x,Shape y,
    bool xl,bool yl,const void* src,void* dst) {
  maxInt8<<<grid(y.n*y.c*y.h*y.w),256,0,stream>>>(p,x,y,xl,yl,
      static_cast<const signed char*>(src),static_cast<signed char*>(dst));
  return cudaGetLastError()==cudaSuccess?CUDNN_STATUS_SUCCESS:CUDNN_STATUS_EXECUTION_FAILED;
}

cudnnStatus_t transformConv(Op op,cudnnHandle_t handle,Plan p,bool fft,const void*a,const void*b,void*out,float alpha,float beta){
  Tiles t{p,op,(const float*)a,(const float*)b};
  Shape y=op==Data?p.x:p.y;
  int th=fft?17-p.w.h:2,tw=fft?17-p.w.w:2;
  int count=op==Filter?p.w.n*p.w.c:y.n*y.c*((y.h-1)/th+1)*((y.w-1)/tw+1);
  if(fft)fftConv<<<count,256,0,handle->stream>>>(t,(float*)out,alpha,beta);
  else winogradConv<<<grid(count),256,0,handle->stream>>>(t,(float*)out,alpha,beta,count);
  return cudaGetLastError()==cudaSuccess?CUDNN_STATUS_SUCCESS:CUDNN_STATUS_EXECUTION_FAILED;
}
#include "element.cuh"
#include "mha.cuh"
#include "fused.cuh"
