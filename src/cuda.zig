const std = @import("std");

// Minimal CUDA Runtime API (cudart) bindings needed by this project.
// We declare only the handful of functions we use rather than @cImport-ing the
// (huge, fragile) cuda_runtime.h header.

pub const cudaError_t = c_int;

pub const cudaMemcpyKind = enum(c_int) {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
    Default = 4,
};

pub const cudaStream_t = ?*anyopaque;
pub const cudaEvent_t = *anyopaque;

extern fn cudaMalloc(devPtr: **anyopaque, size: usize) cudaError_t;
extern fn cudaFree(devPtr: *anyopaque) cudaError_t;
extern fn cudaMemcpy(dst: ?*anyopaque, src: ?*const anyopaque, count: usize, kind: cudaMemcpyKind) cudaError_t;
extern fn cudaDeviceSynchronize() cudaError_t;
extern fn cudaGetErrorString(err: cudaError_t) [*:0]const u8;
extern fn cudaEventCreate(event: *cudaEvent_t) cudaError_t;
extern fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) cudaError_t;
extern fn cudaEventSynchronize(event: cudaEvent_t) cudaError_t;
extern fn cudaEventElapsedTime(ms: *f32, start: cudaEvent_t, end: cudaEvent_t) cudaError_t;
extern fn cudaEventDestroy(event: cudaEvent_t) cudaError_t;

// ---- CUDA kernel launchers (compiled from kernels/*.cu by nvcc) ----

extern fn axpby_launcher(
    out: [*]f32,
    a: [*]const f32,
    b: [*]const f32,
    alpha: f32,
    size: c_int,
    config: c_int,
    stream: cudaStream_t,
) void;

extern fn axpby_naive_launcher(
    out: [*]f32,
    a: [*]const f32,
    b: [*]const f32,
    alpha: f32,
    size: c_int,
    stream: cudaStream_t,
) void;

pub fn check(err: cudaError_t) !void {
    if (err != 0) {
        std.debug.print("CUDA error {d}: {s}\n", .{ err, cudaGetErrorString(err) });
        return error.CudaError;
    }
}

pub fn deviceSynchronize() !void {
    try check(cudaDeviceSynchronize());
}

/// A region of device memory holding `len` f32 values.
pub const GpuBuffer = struct {
    ptr: *anyopaque,
    len: usize,

    pub fn alloc(len: usize) !GpuBuffer {
        var p: *anyopaque = undefined;
        try check(cudaMalloc(&p, len * @sizeOf(f32)));
        return .{ .ptr = p, .len = len };
    }

    pub fn device(self: GpuBuffer) [*]f32 {
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn upload(self: GpuBuffer, host: []const f32) !void {
        std.debug.assert(host.len == self.len);
        try check(cudaMemcpy(self.ptr, host.ptr, host.len * @sizeOf(f32), .HostToDevice));
    }

    pub fn download(self: GpuBuffer, host: []f32) !void {
        std.debug.assert(host.len == self.len);
        try check(cudaMemcpy(host.ptr, self.ptr, host.len * @sizeOf(f32), .DeviceToHost));
    }

    pub fn free(self: GpuBuffer) !void {
        try check(cudaFree(self.ptr));
    }
};

/// Run the optimized axpby kernel (mirrors `ModelNew.forward`).
pub fn axpby(out: GpuBuffer, a: GpuBuffer, b: GpuBuffer, alpha: f32, config: c_int) void {
    axpby_launcher(out.device(), a.device(), b.device(), alpha, @intCast(out.len), config, null);
}

/// Run the naive baseline axpby kernel (performance reference).
pub fn axpbyNaive(out: GpuBuffer, a: GpuBuffer, b: GpuBuffer, alpha: f32) void {
    axpby_naive_launcher(out.device(), a.device(), b.device(), alpha, @intCast(out.len), null);
}

/// RAII-style CUDA event pair for timing kernel launches on the device.
pub const GpuTimer = struct {
    start: cudaEvent_t,
    end: cudaEvent_t,

    pub fn init() !GpuTimer {
        var s: *anyopaque = undefined;
        var e: *anyopaque = undefined;
        try check(cudaEventCreate(&s));
        try check(cudaEventCreate(&e));
        return .{ .start = s, .end = e };
    }

    pub fn begin(self: *GpuTimer) !void {
        try check(cudaEventRecord(self.start, null));
    }

    pub fn endAndElapsed(self: *GpuTimer) !f32 {
        try check(cudaEventRecord(self.end, null));
        try check(cudaEventSynchronize(self.end));
        var ms: f32 = 0;
        try check(cudaEventElapsedTime(&ms, self.start, self.end));
        return ms;
    }

    pub fn deinit(self: GpuTimer) !void {
        try check(cudaEventDestroy(self.start));
        try check(cudaEventDestroy(self.end));
    }
};
