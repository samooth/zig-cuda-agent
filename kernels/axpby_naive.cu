#include <cuda_runtime.h>

// Naive baseline axpby used as the performance reference (stands in for the
// torch.compile baseline from the original Python workflow). One element per
// thread, no grid-stride loop, no tuning.

__global__ void axpby_naive_kernel(float* out, const float* a, const float* b, float alpha, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        out[i] = alpha * a[i] + b[i];
    }
}

extern "C" void axpby_naive_launcher(
    float* out,
    const float* a,
    const float* b,
    float alpha,
    int size,
    cudaStream_t stream
) {
    if (size <= 0) return;
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    axpby_naive_kernel<<<blocks, threads, 0, stream>>>(out, a, b, alpha, size);
}
