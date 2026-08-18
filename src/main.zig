const std = @import("std");
const verify = @import("verify.zig");
const profile = @import("profile.zig");

const default_n: usize = 1 * 128;
const default_config: c_int = 0;

fn parseUsize(args: [][:0]const u8, flag: []const u8, default: usize) usize {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], flag)) {
            if (i + 1 >= args.len) return default;
            return std.fmt.parseUnsigned(usize, args[i + 1], 10) catch default;
        }
    }
    return default;
}

fn parseConfig(args: [][:0]const u8) c_int {
    return @intCast(parseUsize(args, "--config", default_config));
}

pub fn main(init: std.process.Init) !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    var it = std.process.Args.Iterator.init(init.minimal.args);
    var args: std.ArrayList([:0]const u8) = .empty;
    defer args.deinit(allocator);
    while (it.next()) |arg| {
        try args.append(allocator, arg);
    }
    const argv = args.items;

    if (argv.len < 2) {
        usage();
        std.process.exit(1);
    }

    const cmd = argv[1];
    if (std.mem.eql(u8, cmd, "verify")) {
        const n = parseUsize(argv, "--n", default_n);
        const config = parseConfig(argv);
        const checks = parseUsize(argv, "--checks", 5);
        try verify.run(allocator, config, n, checks);
    } else if (std.mem.eql(u8, cmd, "profile")) {
        const n = parseUsize(argv, "--n", default_n);
        const config = parseConfig(argv);
        const warmup = parseUsize(argv, "--warmup", 5);
        const iters = parseUsize(argv, "--iters", 10);
        try profile.run(allocator, config, n, warmup, iters);
    } else {
        std.debug.print("unknown command: {s}\n\n", .{cmd});
        usage();
        std.process.exit(1);
    }
}

fn usage() void {
    std.debug.print(
        \\usage: zig-cuda-agent <command> [options]
        \\
        \\commands:
        \\  verify   [--config N] [--n N] [--checks N]
        \\  profile  [--config N] [--n N] [--warmup N] [--iters N]
        \\
    , .{});
}
