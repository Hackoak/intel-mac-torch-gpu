// One element per thread. No CUDA libraries or model-specific kernels.
extern "C" __global__ void scaled_relu(const float *x, const float *y, float *output,
                                       int count, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float value = scale * x[i] + y[i];
        output[i] = value > 0.f ? value : 0.f;
    }
}
