const std = @import("std");
const cuda = @import("cuda.zig");

const BenchCtx = struct {
    a: cuda.GpuBuffer,
    b: cuda.GpuBuffer,
    out: cuda.GpuBuffer,
    alpha: f32,
    config: c_int,
};

fn runOptimized(ctx: *const anyopaque) void {
    const c: *const BenchCtx = @ptrCast(@alignCast(ctx));
    cuda.axpby(c.out, c.a, c.b, c.alpha, c.config);
}

fn runNaive(ctx: *const anyopaque) void {
    const c: *const BenchCtx = @ptrCast(@alignCast(ctx));
    cuda.axpbyNaive(c.out, c.a, c.b, c.alpha);
}

fn measure(
    t: *cuda.GpuTimer,
    ctx: *const anyopaque,
    run_fn: *const fn (*const anyopaque) void,
    iters: usize,
) !f32 {
    var total: f32 = 0;
    var k: usize = 0;
    while (k < iters) : (k += 1) {
        try t.begin();
        run_fn(ctx);
        total += try t.endAndElapsed();
    }
    return total / @as(f32, @floatFromInt(iters));
}

/// Benchmark the optimized vs naive CUDA kernels and report device-time and
/// speedup. Stands in for utils/profiling.py (which compared against
/// torch.compile; here we use the naive kernel as the baseline).
pub fn run(allocator: std.mem.Allocator, config: c_int, n: usize, warmup_iters: usize, run_iters: usize) !void {
    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rng = prng.random();

    const a_host = try allocator.alloc(f32, n);
    defer allocator.free(a_host);
    const b_host = try allocator.alloc(f32, n);
    defer allocator.free(b_host);

    for (a_host) |*v| v.* = rng.floatNorm(f32) * 10.0;
    for (b_host) |*v| v.* = rng.floatNorm(f32) * 10.0;

    const alpha: f32 = 2.0;

    const a_dev = try cuda.GpuBuffer.alloc(n);
    defer a_dev.free() catch {};
    const b_dev = try cuda.GpuBuffer.alloc(n);
    defer b_dev.free() catch {};
    const out_dev = try cuda.GpuBuffer.alloc(n);
    defer out_dev.free() catch {};

    try a_dev.upload(a_host);
    try b_dev.upload(b_host);

    var ctx = BenchCtx{ .a = a_dev, .b = b_dev, .out = out_dev, .alpha = alpha, .config = config };
    const ctx_ptr: *const anyopaque = &ctx;

    var timer = try cuda.GpuTimer.init();
    defer timer.deinit() catch {};

    // Warmup (untimed), then timed iterations — mirrors utils/profiling.py,
    // which excludes warmup from the measured average.
    for (0..warmup_iters) |_| runOptimized(ctx_ptr);
    for (0..warmup_iters) |_| runNaive(ctx_ptr);
    try cuda.deviceSynchronize();

    const opt_ms = try measure(&timer, ctx_ptr, runOptimized, run_iters);
    const naive_ms = try measure(&timer, ctx_ptr, runNaive, run_iters);

    const opt_us = opt_ms * 1000.0;
    const naive_us = naive_ms * 1000.0;
    const speedup = naive_ms / opt_ms;

    std.debug.print(
        "Naive Baseline: {d:.3}us  Optimized(cfg {d}): {d:.3}us  Speedup: {d:.2}x\n",
        .{ naive_us, config, opt_us, speedup },
    );
    if (speedup < 1.0) {
        std.debug.print("NOTE: optimized is not faster than naive baseline.\n", .{});
    }
}
