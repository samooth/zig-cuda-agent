/// CPU reference implementation of axpby, used for correctness verification.
/// Stands in for the original PyTorch `Model.forward` (out = alpha * a + b).
pub fn axpby(out: []f32, a: []const f32, b: []const f32, alpha: f32) void {
    std.debug.assert(out.len == a.len and out.len == b.len);
    for (out, a, b) |*o, ai, bi| {
        o.* = alpha * ai + bi;
    }
}

const std = @import("std");
