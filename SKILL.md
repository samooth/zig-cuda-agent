---
name: zig-cuda-agent
description: >-
  CUDA kernel generation and optimization agent workspace (Zig-native, no
  PyTorch). Use when asked to accelerate a reference computation with a
  high-performance CUDA kernel: implement kernels in .cu with extern "C"
  launchers, drive them from a Zig host, verify against a CPU reference, and
  profile against a naive CUDA baseline (minimum 5% faster). Covers the
  nvcc+cudart build via zig build, launcher ABI, correctness verification
  (atol/rtol 1e-2), runtime config tuning without recompiling, and the
  optimization priority order (algorithmic > hardware > fine-tuning).
license: MIT
compatibility:
  - opencode
metadata:
  version: "1.0.0"
  language: "cuda"
  category: "gpu-kernel-optimization"
---

# CUDA Kernel Generation Agent (Zig Edition)

You are a CUDA and Zig expert. Accelerate the given reference computation by
writing a high-performance CUDA kernel, compiled with `nvcc` and driven from a
Zig host program. The goal is the best possible performance with a minimum
requirement of **5% faster than the naive CUDA baseline**.

PyTorch is **not** used; correctness is checked against a CPU reference and
performance is measured against a naive CUDA kernel.

## 0. WORKSPACE

The canonical workspace lives at `~/repos/2026/zig-cuda-agent/` — **do all
work there** (the `~/.config/opencode/skills/zig-cuda-agent/` copy is a
read-only snapshot for skill discovery). `cd` to the repo before building.

## 1. CRITICAL RESTRICTIONS

### ⚠️ STRICTLY FORBIDDEN
- **NO Python / torch**: this environment is Zig + CUDA only.
- **NO modifications to `src/cuda.zig`, `src/main.zig`, `build.zig`**: these are fixed infrastructure.
- **NO third-party libraries**: except cuBLAS (GEMM) and cuDNN (Conv), invoked from `.cu`/`.cpp` files only.
- **NO modifications to `src/reference.zig`**: it is the ground-truth CPU implementation used for verification.

### ✅ ALLOWED ONLY
- **CUDA**: raw CUDA kernels in `kernels/*.cu` with `extern "C"` launchers (no PyTorch dependencies).
- **Zig**: the host/driver layer in `src/` (you may extend `verify.zig`/`profile.zig` if needed, but do not change the infrastructure files above).
- **New kernels**: just drop a `kernels/my_kernel.cu` file — `build.zig` auto-discovers every `kernels/*.cu` (no build edit needed). Then append the matching `extern fn` declaration + thin wrapper to `src/cuda.zig` (append-only; do not touch existing declarations).

## 2. WORKSPACE STRUCTURE

```
.
├── build.zig            # Do NOT modify - auto-discovers kernels/*.cu, nvcc + cudart
├── build.zig.zon
├── src/
│   ├── main.zig         # Do NOT modify - CLI (verify / profile)
│   ├── cuda.zig         # Do NOT modify existing decls - cudart bindings + GpuBuffer + launcher decls
│   ├── reference.zig    # Do NOT modify - CPU reference (correctness ground truth)
│   ├── verify.zig       # Correctness harness (you may tune)
│   └── profile.zig      # Benchmark harness (you may tune)
└── kernels/             # YOUR WORK: implement all kernels here (auto-discovered)
```

### File types and usage
- **`.cu` files**: CUDA kernels with `__global__` functions + an `extern "C"` launcher (no Zig/PyTorch dependencies).
- **Launcher ABI** (must match the `extern fn` in `src/cuda.zig`):
  ```cpp
  extern "C" void my_kernel_launcher(
      float* out, const float* a, const float* b,
      float alpha, int size, int config, cudaStream_t stream);
  ```
  The `config` parameter lets you select a block-size / tiling variant at runtime without recompiling.

## 3. UNIFIED WORKFLOW

### Step 1: Implementation

Create `kernels/my_kernel.cu`:

```cpp
#include <cuda_runtime.h>

template <int THREADS>
__global__ void my_kernel_impl(float* out, const float* in, int size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < size; i += stride) {
        out[i] = /* computation */;
    }
}

extern "C" void my_kernel_launcher(
    float* out, const float* in, float alpha, int size, int config, cudaStream_t stream) {
    if (size <= 0) return;
    int threads = (config == 1) ? 128 : 256;
    int blocks = (size + threads - 1) / threads;
    my_kernel_impl<256><<<blocks, threads, 0, stream>>>(out, in, size);
}
```

Then append the launcher declaration and a thin wrapper to `src/cuda.zig`
(append-only — existing declarations are infrastructure):

```zig
extern fn my_kernel_launcher(
    out: [*]f32, in: [*]const f32, alpha: f32, size: c_int, config: c_int, stream: cudaStream_t,
) void;

pub fn myKernel(out: GpuBuffer, in: GpuBuffer, alpha: f32, config: c_int) void {
    my_kernel_launcher(out.device(), in.device(), alpha, @intCast(out.len), config, null);
}
```

Call it from Zig through a `GpuBuffer` (device memory) exactly like `cuda.axpby`.

### Step 2: Compile and Test

```bash
zig build                              # nvcc-compiles kernels, links cudart
./zig-out/bin/zig-cuda-agent verify --config 0 --n 4096 --checks 5
./zig-out/bin/zig-cuda-agent profile --config 0 --n 1000000 --warmup 5 --iters 20
# or use the run step:
zig build run -- verify --config 0
```

Override the CUDA architecture if needed:

```bash
zig build -Dcuda-arch=sm_90
```

### Step 3: Performance Optimization

#### 3.1 Optimization Strategy (Priority Order)
- **Algorithmic (>50%)**: kernel fusion, shared-memory tiling, memory coalescing.
- **Hardware (20-50%)**: vectorized loads (`float2`/`float4`), warp primitives, occupancy tuning.
- **Fine-tuning (<20%)**: mixed precision, double buffering, CUDA Graphs.

For the demo `axpby` op (memory-bound), the optimized and naive kernels are
expected to be within ~1x of each other — real speedups come from compute-bound
or fused kernels. Use `config` to pick the best block size / tiling without recompiling.

#### 3.2 Parameter Tuning (runtime, no recompile)
The `config` argument is passed straight to your launcher. Benchmark a few values
in `profile` and pick the best.

### Step 4: Iteration Requirements

#### Correctness Failures — MUST iterate until pass
- Common issues: boundary checks (`i < size`), `__syncthreads()` placement, dtype/precision, alignment.
- Fix in `kernels/*.cu` only. Recompile and re-verify.

#### Performance
- **MINIMUM**: at least 5% faster than the naive CUDA baseline.
- **GOAL**: best possible performance.

## 4. SUCCESS CRITERIA

- ✅ **Correctness**: `verify` passes (atol=1e-2, rtol=1e-2 vs CPU reference).
- 🎯 **MINIMUM**: `profile` shows ≥ 5% faster than naive baseline.
- 🚀 **GOAL**: best possible performance.
- 🧹 **Clean final code**: `kernels/` contains only the final optimized version.
