const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // CUDA compute architecture (RTX 3080 = sm_86). Override with -Dcuda-arch=sm_XX.
    const cuda_arch = b.option([]const u8, "cuda-arch", "CUDA compute architecture, e.g. sm_86") orelse "sm_86";

    const kernels_dir = "kernels";
    const kernel_specs = [_]struct { src: []const u8, obj: []const u8 }{
        .{ .src = "axpby.cu", .obj = "axpby.o" },
        .{ .src = "axpby_naive.cu", .obj = "axpby_naive.o" },
    };

    // Compile each CUDA kernel to an object file with nvcc. The objects are
    // linked into the Zig executable and reference libcudart at link time.
    var kernel_objs: [kernel_specs.len]std.Build.LazyPath = undefined;
    for (kernel_specs, 0..) |spec, i| {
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
        nvcc.addFileArg(b.path(b.pathJoin(&.{ kernels_dir, spec.src })));
        nvcc.addArg("-o");
        kernel_objs[i] = nvcc.addOutputFileArg(spec.obj);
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

    for (kernel_objs) |obj| {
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
