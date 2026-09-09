# zig-cuda-agent

A **Zig-native** CUDA kernel-generation loop. It demonstrates the recommended
pattern for writing CUDA kernels in Zig projects:

- **Kernels stay in `.cu`** and are compiled with `nvcc` (robust, full CUDA feature
  support). Zig's experimental NVPTX backend is intentionally avoided.
- **The host/driver layer is Zig**, using the CUDA Runtime API (`cudart`) via
  minimal `extern` declarations in `src/cuda.zig` (no fragile `@cImport` of the
  CUDA headers).
- **`zig build` orchestrates everything**: it runs `nvcc` on `kernels/*.cu`, links
  the resulting objects into the Zig executable, and links `cudart`.
- **No PyTorch.** Correctness is checked against a CPU reference; performance is
  measured against a naive CUDA kernel (standing in for the original
  `torch.compile` baseline, which is unavailable in a Zig project).

## Layout

```
.
├── build.zig            # nvcc + cudart build orchestration
├── build.zig.zon
├── src/
│   ├── main.zig         # CLI: verify / profile
│   ├── cuda.zig         # cudart bindings + GpuBuffer + kernel launcher decls
│   ├── reference.zig    # CPU reference (correctness ground truth)
│   ├── verify.zig       # correctness harness
│   └── profile.zig      # benchmark harness (device-time + speedup)
├── kernels/
│   ├── axpby.cu         # optimized axpby + C launcher (grid-stride, config tuning)
│   └── axpby_naive.cu   # naive baseline axpby
└── SKILL.md             # agent instructions (CUDA kernel generation in Zig)
```

## Build & Run

Requires: Zig 0.16+, CUDA 12.x (`nvcc`) + a CUDA-capable GPU with `libcudart`.

```bash
zig build                              # compiles kernels with nvcc, links cudart

# Correctness vs CPU reference (atol=1e-2, rtol=1e-2)
./zig-out/bin/zig-cuda-agent verify --config 0 --n 4096 --checks 5

# Performance vs naive CUDA baseline
./zig-out/bin/zig-cuda-agent profile --config 0 --n 1000000 --warmup 5 --iters 20

# or via the build runner:
zig build run -- verify --config 0
zig build run -- profile --config 2 --n 2000000
```

Override the CUDA architecture if needed:

```bash
zig build -Dcuda-arch=sm_90
```

## Notes

- The example `axpby` op is memory-bound, so the optimized and naive kernels are
  expected to be within ~1x of each other. Real speedups come from compute-bound
  or fused kernels — see `SKILL.md` for the optimization workflow.
- Kernels are kept in `.cu` on purpose: it is the most robust path for Zig
  projects today, avoids reimplementing the CUDA/torch ABI, and lets the agent
  iterate on CUDA code directly.
- `build.zig` auto-discovers every `kernels/*.cu` — adding a kernel is a
  pure file drop-in, no build edit needed (then append its `extern fn`
  launcher declaration to `src/cuda.zig`).
