#include <cuda_runtime.h>

// Optimized axpby (memory-bound): 128-bit vectorized loads/stores (float4).
// One float4 = 4 elements per thread-iteration ⇒ 4× fewer memory instructions
// and fully-coalesced 128B transactions per warp (32 lanes × 16B).
// Tail (size % 4 != 0) handled by a scalar cleanup loop.
//
// configs:
//   0: float4 grid-stride, 256 threads, ~occupancy-limited blocks
//   1: float4 grid-stride, 128 threads
//   2: float4 grid-stride, 512 threads
//   3: float4, exactly-sized grid (one float4 per thread, no loop)
//  10: scalar grid-stride 256 (diagnostic baseline)

template <int THREADS, bool EXACT>
__global__ void axpby_f4_kernel(float* __restrict__ out,
                                const float* __restrict__ a,
                                const float* __restrict__ b,
                                float alpha, int n4) {
    const int tid = blockIdx.x * THREADS + threadIdx.x;
    const int stride = gridDim.x * THREADS;
    if (EXACT) {
        if (tid >= n4) return;
        const float4 av = *reinterpret_cast<const float4*>(a + (size_t)tid * 4);
        const float4 bv = *reinterpret_cast<const float4*>(b + (size_t)tid * 4);
        float4 ov;
        ov.x = alpha * av.x + bv.x;
        ov.y = alpha * av.y + bv.y;
        ov.z = alpha * av.z + bv.z;
        ov.w = alpha * av.w + bv.w;
        *reinterpret_cast<float4*>(out + (size_t)tid * 4) = ov;
        return;
    }
    for (int i = tid; i < n4; i += stride) {
        const float4 av = *reinterpret_cast<const float4*>(a + (size_t)i * 4);
        const float4 bv = *reinterpret_cast<const float4*>(b + (size_t)i * 4);
        float4 ov;
        ov.x = alpha * av.x + bv.x;
        ov.y = alpha * av.y + bv.y;
        ov.z = alpha * av.z + bv.z;
        ov.w = alpha * av.w + bv.w;
        *reinterpret_cast<float4*>(out + (size_t)i * 4) = ov;
    }
}

__global__ void axpby_tail_kernel(float* __restrict__ out,
                                  const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float alpha, int start, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (start + i < size) {
        const int idx = start + i;
        out[idx] = alpha * a[idx] + b[idx];
    }
}

__global__ void axpby_scalar_kernel(float* __restrict__ out,
                                    const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float alpha, int size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < size; i += stride) {
        out[i] = alpha * a[i] + b[i];
    }
}

extern "C" void axpby_launcher(
    float* out,
    const float* a,
    const float* b,
    float alpha,
    int size,
    int config,
    cudaStream_t stream
) {
    if (size <= 0) return;
    const int n4 = size >> 2;
    const int tail = size & 3;
    const int max_blocks = 32768; // keep grid resident; loop covers the rest

    switch (config) {
        case 1: {
            const int blocks = min((n4 + 127) / 128, max_blocks);
            if (n4 > 0) axpby_f4_kernel<128, false><<<blocks, 128, 0, stream>>>(out, a, b, alpha, n4);
            break;
        }
        case 2: {
            const int blocks = min((n4 + 511) / 512, max_blocks);
            if (n4 > 0) axpby_f4_kernel<512, false><<<blocks, 512, 0, stream>>>(out, a, b, alpha, n4);
            break;
        }
        case 3: { // exact grid, one float4 per thread
            if (n4 > 0) {
                const int blocks = (n4 + 255) / 256;
                axpby_f4_kernel<256, true><<<blocks, 256, 0, stream>>>(out, a, b, alpha, n4);
            }
            break;
        }
        case 10: { // scalar grid-stride diagnostic
            const int blocks = min((size + 255) / 256, max_blocks);
            axpby_scalar_kernel<<<blocks, 256, 0, stream>>>(out, a, b, alpha, size);
            return;
        }
        default: { // 0: float4 grid-stride, 256 threads
            const int blocks = min((n4 + 255) / 256, max_blocks);
            if (n4 > 0) axpby_f4_kernel<256, false><<<blocks, 256, 0, stream>>>(out, a, b, alpha, n4);
            break;
        }
    }

    if (tail > 0) {
        const int start = n4 * 4;
        const int blocks = (tail + 255) / 256;
        axpby_tail_kernel<<<blocks, 256, 0, stream>>>(out, a, b, alpha, start, size);
    }
}
