// Lazy registration check: a library with kernels that are never launched
// must not contact the GPU at load or exit.
__global__ void never_launched(float *p) { p[0] = 1.f; }
int main() { return 0; }
