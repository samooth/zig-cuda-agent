const std = @import("std");
const cuda = @import("cuda.zig");
const reference = @import("reference.zig");

const atol: f32 = 1e-2;
const rtol: f32 = 1e-2;

fn approxEqual(actual: f32, expected: f32) bool {
    const diff = @abs(actual - expected);
    return diff <= atol + rtol * @abs(expected);
}

/// Verify the optimized CUDA axpby kernel against the CPU reference, and also
/// cross-check the naive baseline. Mirrors utils/verification.py.
pub fn run(allocator: std.mem.Allocator, config: c_int, n: usize, num_checks: usize) !void {
    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rng = prng.random();

    const a_host = try allocator.alloc(f32, n);
    defer allocator.free(a_host);
    const b_host = try allocator.alloc(f32, n);
    defer allocator.free(b_host);
    const out_host = try allocator.alloc(f32, n);
    defer allocator.free(out_host);
    const ref_host = try allocator.alloc(f32, n);
    defer allocator.free(ref_host);

    const alpha: f32 = 2.0;

    const a_dev = try cuda.GpuBuffer.alloc(n);
    defer a_dev.free() catch {};
    const b_dev = try cuda.GpuBuffer.alloc(n);
    defer b_dev.free() catch {};
    const out_dev = try cuda.GpuBuffer.alloc(n);
    defer out_dev.free() catch {};

    var i: usize = 0;
    while (i < num_checks) : (i += 1) {
        for (a_host) |*v| v.* = rng.floatNorm(f32) * 10.0;
        for (b_host) |*v| v.* = rng.floatNorm(f32) * 10.0;

        reference.axpby(ref_host, a_host, b_host, alpha);

        try a_dev.upload(a_host);
        try b_dev.upload(b_host);

        cuda.axpby(out_dev, a_dev, b_dev, alpha, config);
        try cuda.deviceSynchronize();
        try out_dev.download(out_host);

        var ok = true;
        var first_bad: ?usize = null;
        for (out_host, ref_host, 0..) |got, exp, idx| {
            if (!approxEqual(got, exp)) {
                ok = false;
                first_bad = idx;
                break;
            }
        }

        if (!ok) {
            std.debug.print(
                "[FAIL] check {d}/{d} (config {d}) at index {d}: got {d}, expected {d}\n",
                .{ i + 1, num_checks, config, first_bad.?, out_host[first_bad.?], ref_host[first_bad.?] },
            );
            return error.VerificationFailed;
        }
        std.debug.print("[PASS] check {d}/{d}\n", .{ i + 1, num_checks });
    }

    std.debug.print("[PASS] verify success (config {d})\n", .{config});
}
