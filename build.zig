const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // CUDA compute architecture. Override with -Dcuda-arch=sm_XX.
    const cuda_arch = b.option([]const u8, "cuda-arch", "CUDA compute architecture, e.g. sm_86") orelse "sm_86";

    // Auto-discover every kernels/*.cu: adding a kernel is a pure drop-in
    // (no build.zig edit needed).
    const kernels_dir = "kernels";

    var kernel_names: std.ArrayList([]const u8) = .empty;
    defer kernel_names.deinit(b.allocator);
    {
        var dir = b.build_root.handle.openDir(b.graph.io, kernels_dir, .{ .iterate = true }) catch
            @panic("zig-cuda-agent: cannot open kernels/ directory");
        defer dir.close(b.graph.io);
        var it = dir.iterate();
        while (it.next(b.graph.io) catch null) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.name, ".cu")) continue;
            const owned = b.allocator.dupe(u8, entry.name) catch @panic("OOM");
            kernel_names.append(b.allocator, owned) catch @panic("OOM");
        }
    }
    std.mem.sort([]const u8, kernel_names.items, {}, lessThanStr);

    // Compile each CUDA kernel to an object file with nvcc. The objects are
    // linked into the Zig executable and reference libcudart at link time.
    var kernel_objs: std.ArrayList(std.Build.LazyPath) = .empty;
    defer kernel_objs.deinit(b.allocator);

    for (kernel_names.items) |name| {
        const nvcc = b.addSystemCommand(&.{
            "nvcc",
            "-O3",
            "--use_fast_math",
            "-arch",
            cuda_arch,
            "-Xcompiler",
            "-fPIC",
            "-c",
        });
        nvcc.addFileArg(b.path(b.pathJoin(&.{ kernels_dir, name })));
        nvcc.addArg("-o");
        const stem = name[0 .. name.len - 3]; // strip ".cu"
        const obj = nvcc.addOutputFileArg(b.pathJoin(&.{ stem, ".o" }));
        kernel_objs.append(b.allocator, obj) catch @panic("OOM");
    }

    const exe = b.addExecutable(.{
        .name = "zig-cuda-agent",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });

    for (kernel_objs.items) |obj| {
        exe.root_module.addObjectFile(obj);
    }
    exe.root_module.linkSystemLibrary("cudart", .{});

    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    const run_step = b.step("run", "Run the zig-cuda-agent CLI (pass args after --)");
    run_step.dependOn(&run_cmd.step);
}

fn lessThanStr(_: void, a: []const u8, c: []const u8) bool {
    return std.mem.lessThan(u8, a, c);
}
